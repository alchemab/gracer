"""Tests for the build orchestration: presets, config validation, the build
itself, install, lockfiles and progress reporting."""

import json
import sys
import warnings
from pathlib import Path

import pytest
import yaml
from _data import run_python
from typer.testing import CliRunner

from gracer.cli import app
from gracer.exceptions import DatabaseError, GracerWarning
from gracer.germline_db.builder.config import (
    _PINNED_GENEDB_VERSION,
    _PINNED_VQUEST_VERSION,
    VALID_PRESETS,
    _expand_presets,
    _resolve_config,
    _validate_build_config,
)
from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME
from gracer.paths import DB_DIR, GERMLINE_JSON, HMM_DIR

runner = CliRunner()


def _staged_build(tmp_path, *, igblast: bool):
    """A build directory as _install receives it, optionally with BLAST databases."""

    staged = tmp_path / "staged"
    (staged / "hmms").mkdir(parents=True)
    (staged / "alignments").mkdir()
    for rel in ("alignments/database.json", "build_info.yml", _LOCKFILE_NAME):
        (staged / rel).write_text("new")
    if igblast:
        for name in ("igblast", "igblast_nt"):
            (staged / name).mkdir()
            (staged / name / "V.pin").write_text("new")
    return staged


def _live_db(tmp_path, monkeypatch, *, igblast: bool):
    """A live database directory holding the previous build's BLAST databases."""
    from gracer.germline_db.builder import pipeline

    db = tmp_path / "db"
    db.mkdir()
    monkeypatch.setattr(pipeline, "_DB_DIR", db)
    monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
    monkeypatch.setattr(pipeline, "_IGBLAST_DB_DIR", db / "igblast")
    monkeypatch.setattr(pipeline, "_IGBLAST_NT_DB_DIR", db / "igblast_nt")
    if igblast:
        for name in ("igblast", "igblast_nt"):
            (db / name).mkdir()
            (db / name / "V.pin").write_text("old")
    return db


def test_skipped_igblast_build_removes_stale_databases(monkeypatch, tmp_path):
    """Without makeblastdb the previous build's BLAST databases must go: the
    igblast backends would otherwise run against different germlines."""
    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    staged = _staged_build(tmp_path, igblast=False)
    monkeypatch.setattr(pipeline._ncbi, "find_tool", lambda name: None)
    with pytest.warns(GracerWarning, match="removing the previous IgBLAST databases"):
        pipeline._build_igblast_dbs(staged)
    pipeline._install(staged)
    assert not (db / "igblast").exists() and not (db / "igblast_nt").exists()
    assert (db / "database.json").read_text() == "new"


def test_a_failed_igblast_build_says_the_previous_database_goes(monkeypatch, tmp_path):
    """The install then removed the previous build's BLAST database without
    a word; only the makeblastdb-missing case said so."""
    from gracer.germline_db.builder import igblast, pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    staged = _staged_build(tmp_path, igblast=False)
    monkeypatch.setattr(pipeline._ncbi, "find_tool", lambda _name: "/usr/bin/makeblastdb")

    def fail(_db_json, _out, *_germlines_dir):
        raise RuntimeError("makeblastdb failed for V genes")

    monkeypatch.setattr(igblast, "build", fail)
    monkeypatch.setattr(igblast, "build_nt", fail)
    with pytest.warns(GracerWarning, match="previous protein IgBLAST database is removed"):
        pipeline._build_igblast_dbs(staged)
    pipeline._install(staged)
    assert not (db / "igblast").exists()


def test_igblast_databases_are_swapped_in_with_the_rest(monkeypatch, tmp_path):
    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    pipeline._install(_staged_build(tmp_path, igblast=True))
    for name in ("igblast", "igblast_nt"):
        assert (db / name / "V.pin").read_text() == "new"
    assert sorted(p.name for p in db.iterdir() if p.name.startswith(".")) == []


def _overlayfs_replace(db):
    """os.replace as overlayfs does it for a container image's database: a
    directory already in the database (a lower layer) will not rename from
    where it is. Each is marked by a file inside it, not by inode: Linux
    reuses a freed inode at once, so a directory the swap places could take
    a lower one's number."""
    import errno
    import os

    real = os.replace
    for path in db.iterdir():
        if path.is_dir():
            (path / ".lower-layer").write_text("")

    def replace(src, dst):
        src = Path(src)
        # A copy or backup (another name, or under staging) is upper layer.
        at_home = src.parent == db and not src.name.startswith(".")
        if at_home and (src / ".lower-layer").is_file():
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(src, dst)

    return replace


def test_install_replaces_a_database_baked_into_an_image(monkeypatch, tmp_path):
    """`db build --force` and `db add` in a container failed with EXDEV."""
    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    (db / "hmms").mkdir()
    (db / "hmms" / "germline.hmm").write_text("old")
    monkeypatch.setattr(pipeline.os, "replace", _overlayfs_replace(db))
    pipeline._install(_staged_build(tmp_path, igblast=True))
    assert (db / "igblast" / "V.pin").read_text() == "new"
    assert not (db / "hmms" / "germline.hmm").exists()  # the staged hmms/ is empty
    assert sorted(p.name for p in db.iterdir() if p.name.startswith(".")) == []


def test_a_failed_copy_aside_leaves_the_database_whole(monkeypatch, tmp_path):
    import shutil

    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    monkeypatch.setattr(pipeline.os, "replace", _overlayfs_replace(db))
    real_rmtree = shutil.rmtree

    def rmtree(path, *a, **k):
        if Path(path) == db / "igblast_nt":
            raise OSError(5, "I/O error")
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(pipeline.shutil, "rmtree", rmtree)
    with pytest.raises(OSError, match="I/O error"):
        pipeline._install(_staged_build(tmp_path, igblast=True))
    # The rollback could not remove what the failed rmtree left of the live
    # entry, so the marker stays and readers refuse the database; a real
    # failed rmtree leaves it half deleted. The next install (here, its
    # recovery once the disk works) puts the previous database back whole.
    assert (db / ".install-incomplete").exists()
    monkeypatch.setattr(pipeline.shutil, "rmtree", real_rmtree)
    assert pipeline._recover_interrupted_install()
    for name in ("igblast", "igblast_nt"):
        assert (db / name / "V.pin").read_text() == "old"
    assert not (db / ".install-incomplete").exists()


def test_ctrl_c_right_after_a_rename_is_rolled_back(monkeypatch, tmp_path):
    """The rollback listed each entry after moving it, so Ctrl-C between
    setting the live database.json aside and that append left it only in its
    backup, unrestored, and removed the marker that would have flagged it."""
    import os

    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=False)
    (db / "hmms").mkdir()
    (db / "hmms" / "germline.hmm").write_text("old")
    for name in ("database.json", "build_info.yml", pipeline._LOCKFILE_NAME):
        (db / name).write_text("old")
    real = os.replace

    def replace(src, dst):
        real(src, dst)
        if Path(src) == db / "database.json":  # just set aside, not yet listed
            raise KeyboardInterrupt

    monkeypatch.setattr(pipeline.os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        pipeline._install(_staged_build(tmp_path, igblast=False))
    assert (db / "database.json").read_text() == "old"
    assert (db / "hmms" / "germline.hmm").read_text() == "old"
    assert not (db / ".install-incomplete").exists()


def test_interrupted_igblast_build_leaves_the_live_database(monkeypatch, tmp_path):
    """Ctrl-C while makeblastdb runs used to leave a V-only protein database
    and no install marker; the igblast backends then ran it without J calls.
    The BLAST databases are now built off to the side, so the live ones are
    untouched until the swap."""
    from gracer.germline_db.builder import igblast, pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    staged = _staged_build(tmp_path, igblast=False)
    monkeypatch.setattr(pipeline._ncbi, "find_tool", lambda _name: "/usr/bin/makeblastdb")

    def build(db_json, output_dir):
        output_dir.mkdir()
        (output_dir / "V.pin").write_text("partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(igblast, "build", build)
    with pytest.raises(KeyboardInterrupt):
        pipeline._build_igblast_dbs(staged)
    for name in ("igblast", "igblast_nt"):
        assert sorted(p.name for p in (db / name).iterdir()) == ["V.pin"]
        assert (db / name / "V.pin").read_text() == "old"
    assert not (db / ".install-incomplete").exists()


@pytest.fixture
def mid_install():
    """The test database as a build leaves it while swapping a new one in."""
    marker = DB_DIR / ".install-incomplete"
    marker.touch()
    yield
    marker.unlink(missing_ok=True)


@pytest.mark.usefixtures("mid_install")
def test_igblast_backends_refuse_a_database_mid_install():
    from gracer.annotation import igblast

    for db_dir in (igblast._igblast_db_dir, igblast._igblast_nt_db_dir):
        with pytest.raises(DatabaseError, match="interrupted while replacing it"):
            db_dir()


def test_build_database_reporter_receives_steps():
    """build_database threads its reporter down to the step messages."""
    from gracer.germline_db.builder import _common, steps

    seen: list[str] = []

    with _common._reporting(seen.append):
        # A step module imported _report from _common before the build began
        # and must still reach the reporter installed for it.
        steps._report("[bold cyan]\\[1/5][/bold cyan] Something")
    assert seen == ["[bold cyan]\\[1/5][/bold cyan] Something"]

    # Restored afterwards: a library default that discards.
    _common._report("dropped")
    assert len(seen) == 1


# ── Preset expansion tests ────────────────────────────────────────────────────


class TestExpandPresets:
    def test_valid_presets_registered(self):
        assert set(VALID_PRESETS) == {"antibody", "tcr", "vhh", "vnar", "vertebrate"}

    def test_preset_enum_matches_registry(self):
        # gracer/cli/db.py declares Preset statically so mypy/typer can see the
        # members; this pins it to the _PRESETS registry it mirrors.
        from gracer.cli.db import Preset

        assert {p.value for p in Preset} == set(VALID_PRESETS)

    def test_antibody_preset_uses_genedb_only(self):
        # The antibody preset was flipped from OGRDB to IMGT/GENE-DB as the
        # default source; OGRDB is now opt-in via an explicit build config.
        cfg = _expand_presets(["antibody"])
        assert "ogrdb" not in cfg
        assert cfg["gene_db"]["species"]
        assert "v_quest" not in cfg
        labels = [s["label"] for s in cfg["gene_db"]["species"]]
        assert labels == ["Homo sapiens"]
        for entry in cfg["gene_db"]["species"]:
            assert entry["loci"] == ["IGH", "IGK", "IGL"]

    def test_tcr_preset_uses_genedb_only(self):
        cfg = _expand_presets(["tcr"])
        assert "ogrdb" not in cfg
        assert cfg["gene_db"]["species"]
        assert "v_quest" not in cfg
        assert cfg["gene_db"]["species"] == [
            {"label": "Homo sapiens", "loci": ["TRA", "TRB", "TRG", "TRD"]}
        ]

    def test_vhh_preset_vicugna_igh_only(self):
        cfg = _expand_presets(["vhh"])
        assert "ogrdb" not in cfg
        assert cfg["gene_db"]["species"]
        assert "v_quest" not in cfg
        assert cfg["gene_db"]["species"] == [{"label": "Vicugna pacos", "loci": ["IGH"]}]

    def test_vnar_preset_uses_v_quest_only(self):
        cfg = _expand_presets(["vnar"])
        assert "ogrdb" not in cfg
        assert "gene_db" not in cfg
        assert cfg["v_quest"]["species"]
        assert cfg["v_quest"]["species"] == [{"label": "Chondrichthyes", "loci": ["IGH"]}]

    def test_vertebrate_preset_spans_the_clades(self):
        cfg = _expand_presets(["vertebrate"])
        assert "ogrdb" not in cfg
        labels = [s["label"] for s in cfg["gene_db"]["species"]]
        assert labels == [
            "Homo sapiens",
            "Mus musculus",
            "Oryctolagus cuniculus",
            "Vicugna pacos",
            "Gallus gallus",
            "Oncorhynchus mykiss",
            "Danio rerio",
        ]
        assert cfg["v_quest"]["species"] == [{"label": "Chondrichthyes", "loci": ["IGH"]}]
        for entry in cfg["gene_db"]["species"]:
            assert set(entry["loci"]) <= {"IGH", "IGK", "IGL"}

    def test_combined_presets_merge(self):
        cfg = _expand_presets(["antibody", "tcr", "vhh", "vnar"])
        assert "ogrdb" not in cfg
        assert cfg["gene_db"]["species"]
        assert cfg["v_quest"]["species"]
        # antibody (human IG) + tcr (human TR) + vhh (alpaca) = 3
        assert len(cfg["gene_db"]["species"]) == 3
        assert len(cfg["v_quest"]["species"]) == 1

    def test_overlapping_presets_list_each_entry_once(self):
        """vertebrate repeats vnar's and antibody's entries verbatim; merged
        twice, the V-QUEST IGH files were fetched twice and the lockfile
        listed both copies."""
        alone = _expand_presets(["vertebrate"])
        cfg = _expand_presets(["vnar", "antibody", "vertebrate"])
        for source in ("gene_db", "v_quest"):
            entries = cfg[source]["species"]
            assert [e for i, e in enumerate(entries) if e in entries[:i]] == []
            assert sorted(map(repr, entries)) == sorted(map(repr, alone[source]["species"]))

    def test_unknown_preset_errors(self):
        from gracer import DatabaseError

        with pytest.raises(DatabaseError):
            _expand_presets(["notarealpreset"])


class TestBuildPresetCli:
    @pytest.mark.offline
    def test_preset_and_build_config_combine(self, tmp_path):
        """Presets, a config and species requests layer into one config; they
        used to be mutually exclusive, so "human plus rat" meant writing human
        into the config by hand."""
        cfg = tmp_path / "build_config.yml"
        cfg.write_text(
            "gene_db:\n  species:\n    - label: Rattus norvegicus\n      loci: [IGH]\n"
            "filters:\n  exclude_partial: none\n"
        )
        merged, _ = _resolve_config(str(cfg), ["antibody"], False, False, species=["Ovis aries"])
        labels = [e["label"] for e in merged["gene_db"]["species"]]
        assert labels == ["Homo sapiens", "Rattus norvegicus"]
        # Entries naming no version get gracer's pin, like the preset's.
        assert {e["version"] for e in merged["gene_db"]["species"]} == {_PINNED_GENEDB_VERSION}
        assert merged["species"] == [{"label": "Ovis aries"}]
        assert merged["filters"] == {"exclude_partial": "none"}

    @pytest.mark.offline
    def test_species_request_replaces_entries_for_that_species(self):
        """A request says where its loci come from, so it replaces what an
        earlier input listed for the same species, in any source: --loci IGH
        builds human IGH only."""
        merged, _ = _resolve_config(
            "", ["antibody"], False, False, species=[{"label": "Homo sapiens", "loci": ["IGH"]}]
        )
        assert merged["gene_db"]["species"] == []
        assert merged["species"] == [{"label": "Homo sapiens", "loci": ["IGH"]}]

    @pytest.mark.offline
    def test_yaml_presets_key(self, tmp_path):
        cfg = tmp_path / "build_config.yml"
        cfg.write_text("presets: [vhh]\nspecies: [Rattus norvegicus]\n")
        merged, _ = _resolve_config(str(cfg), None, False, False)
        assert [e["label"] for e in merged["gene_db"]["species"]] == ["Vicugna pacos"]
        assert merged["species"] == [{"label": "Rattus norvegicus"}]

    @pytest.mark.offline
    def test_latest_resolves_unversioned_entries_only(self, tmp_path):
        cfg = tmp_path / "build_config.yml"
        cfg.write_text(
            "gene_db:\n  species:\n    - Rattus norvegicus\n"
            "    - label: Felis catus\n      version: '2024-06-01'\n"
        )
        merged, _ = _resolve_config(str(cfg), None, False, True)
        assert [e["version"] for e in merged["gene_db"]["species"]] == ["latest", "2024-06-01"]

    def test_unknown_preset_errors(self):
        result = runner.invoke(app, ["db", "build", "--preset", "bogus", "--force"])
        assert result.exit_code != 0
        assert "Invalid value for '--preset'" in result.output


# ── Build integration tests ───────────────────────────────────────────────────
# These make real HTTP requests of their own (marked ``network``). The CLI
# builds replace the installed test database, so they run under
# preserve_test_database. V-QUEST has no CLI build test here, so its fetcher is
# exercised directly.


def _ogrdb_config(tmp_path: Path) -> Path:
    cfg = {
        "ogrdb": {
            "enabled": True,
            "version": "latest",
            "species": ["Homo sapiens"],
        },
    }
    p = tmp_path / "build_config.yml"
    p.write_text(yaml.dump(cfg))
    return p


def _genedb_config(tmp_path: Path) -> Path:
    cfg = {
        "gene_db": {
            "enabled": True,
            "version": _PINNED_GENEDB_VERSION,
            "species": ["Oryctolagus cuniculus"],
        },
    }
    p = tmp_path / "build_config.yml"
    p.write_text(yaml.dump(cfg))
    return p


@pytest.mark.network
def test_build_with_vquest(tmp_path):
    """Download Chondrichthyes IGH from the vquest-releases archive, at the
    release gracer pins: with no version, it fetched the newest, so an
    upstream release could break it with nothing in gracer changed."""
    from gracer.germline_db.builder.config import _PINNED_VQUEST_VERSION
    from gracer.germline_db.sources.vquest import main as vquest_main

    resolved, written = vquest_main(
        species=[{"label": "Chondrichthyes", "loci": ["IGH"], "version": _PINNED_VQUEST_VERSION}],
        output_dir=tmp_path,
    )

    # Chondrichthyes covers 8 elasmobranch taxa; nurse shark is the largest
    # bucket and a stable name to key the assertion on.
    fasta_dir = tmp_path / "fasta"
    assert "Ginglymostoma_cirratum" in written
    assert (fasta_dir / "Ginglymostoma_cirratum_HV.fasta").exists()
    assert "IGHV" in (fasta_dir / "Ginglymostoma_cirratum_HV.fasta").read_text()
    assert resolved and resolved[0]["label"] == "Chondrichthyes"
    assert resolved[0]["version"] == _PINNED_VQUEST_VERSION
    # The lockfile is written from these entries; without the loci a rebuild
    # would fetch every locus.
    assert resolved[0]["loci"] == ["IGH"]


def _ogrdb_plan(ogrdb_species):
    """A build plan that fetches only *ogrdb_species* from OGRDB."""
    from gracer.germline_db.builder.steps import _SourcePlan

    return _SourcePlan(
        genedb_entries=[],
        ogrdb_species=ogrdb_species,
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )


@pytest.mark.offline
def test_lockfile_keeps_ogrdb_loci(tmp_path):
    """A loci-restricted OGRDB entry is pinned with its loci, so a rebuild from
    the lockfile does not fetch the other loci at "latest". Two entries for one
    label and strain that differ only in loci stay two entries."""
    from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME, _write_lockfile
    from gracer.germline_db.builder.steps import _Fetched

    plan = _ogrdb_plan(
        [
            {"label": "Mus musculus", "strains": ["C57BL/6"], "loci": ["IGH"]},
            {"label": "Mus musculus", "strains": ["C57BL/6"], "loci": ["IGK"]},
            "Homo sapiens",
        ]
    )
    fetched = _Fetched(
        genedb_entries=[],
        ogrdb_set_versions={
            ("Mus musculus", "C57BL/6", ("IGH",)): {"Mouse IGH C57BL/6": 3},
            ("Mus musculus", "C57BL/6", ("IGK",)): {"Mouse IGK C57BL/6": 2},
            ("Homo sapiens", None, None): {"Human IGH": 7},
        },
        vquest_entries=[],
    )
    _write_lockfile(tmp_path, plan, fetched, {"gracer_version": "x"})
    species = yaml.safe_load((tmp_path / _LOCKFILE_NAME).read_text())["ogrdb"]["species"]
    assert species == [
        {
            "label": "Mus musculus",
            "strains": ["C57BL/6"],
            "loci": ["IGH"],
            "set_versions": {"Mouse IGH C57BL/6": 3},
        },
        {
            "label": "Mus musculus",
            "strains": ["C57BL/6"],
            "loci": ["IGK"],
            "set_versions": {"Mouse IGK C57BL/6": 2},
        },
        {"label": "Homo sapiens", "set_versions": {"Human IGH": 7}},
    ]


def _fake_ogrdb_listing(monkeypatch, ogrdb):
    """OGRDB's species list, offline."""
    monkeypatch.setattr(ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus musculus", "id": "2"}])


@pytest.mark.offline
def test_ogrdb_lockfile_pins_reach_their_own_loci_entry(tmp_path, monkeypatch):
    """Rebuilding from a lockfile fetches each OGRDB entry at its own pins,
    even when another entry shares its label and strain."""
    from gracer.germline_db.builder.steps import _fetch_sources
    from gracer.germline_db.sources import ogrdb

    seen = {}

    def fake_fetch(label, **kwargs):
        seen[label] = kwargs["pinned_set_versions"]
        return {}, {}

    _fake_ogrdb_listing(monkeypatch, ogrdb)
    monkeypatch.setattr(ogrdb, "fetch_species", fake_fetch)
    plan = _ogrdb_plan(
        [
            {"label": "Mus musculus", "loci": ["IGH"], "set_versions": {"Mouse IGH": 3}},
            {"label": "Mus musculus", "loci": ["IGK"], "set_versions": {"Mouse IGK": 2}},
        ]
    )
    _fetch_sources(plan, tmp_path)
    assert seen == {"Mus musculus": {"Mouse IGH": 3, "Mouse IGK": 2}}


@pytest.mark.offline
def test_ogrdb_entry_listed_twice_with_different_pins_fails(tmp_path, monkeypatch):
    """Two items for one label, strain and loci would share one pin slot; a
    second, different set_versions must not silently replace the first."""
    from gracer.germline_db.builder.steps import _fetch_sources
    from gracer.germline_db.sources import ogrdb

    _fake_ogrdb_listing(monkeypatch, ogrdb)
    entry = {"label": "Mus musculus", "strains": ["C57BL/6"], "loci": ["IGH"]}
    plan = _ogrdb_plan(
        [
            {**entry, "set_versions": {"Mouse IGH": 3}},
            {**entry, "set_versions": {"Mouse IGH": 2}},
        ]
    )
    with pytest.raises(DatabaseError, match=r"strains: \[C57BL/6\]; loci: \[IGH\]\) twice"):
        _fetch_sources(plan, tmp_path)


@pytest.mark.offline
def test_vquest_fills_a_chain_genedb_lacks(tmp_path, monkeypatch):
    """Source priority is per species and chain, decided by what each source
    wrote. GENE-DB has sheep IGK but no IGH V or J (only an IGHD), so V-QUEST
    supplies sheep IGH and is kept out of IGK. V-QUEST used to drop every
    chain of a species GENE-DB was asked for, leaving sheep without IGH.

    IGH then comes from V-QUEST alone: GENE-DB's stray IGHD is replaced, and
    GENE-DB's "no V or J for IGH" warning, which used to fire before V-QUEST
    ran, is not given."""
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import genedb, vquest

    def fake_genedb(species, output_dir, nt_output_dir):
        genedb._write_bucket_dir(
            {
                ("Ovis_aries", "K", "V"): [("GENEDB|IGKV1*01", "DIQM")],
                ("Ovis_aries", "K", "J"): [("GENEDB|IGKJ1*01", "FGQG")],
                ("Ovis_aries", "H", "D"): [("GENEDB|IGHD1*01", "GY")],
            },
            output_dir,
            "fasta",
        )
        return species

    records = {
        "IGHV": ("V-REGION", "ATG" * 10),
        "IGHJ": ("J-REGION", "TGGACGTTCGGTGGAGGCACCAAGCTGGAAATCAAA"),
        "IGHD": ("D-REGION", "GGTTACTATGGT"),
        "IGKV": ("V-REGION", "ATG" * 10),
    }

    def fake_download(_release, _dir, _ig_or_tr, prefix):
        if prefix not in records:
            return None
        region, nt = records[prefix]
        return f">A|{prefix}1-1*01|Ovis aries|F|{region}|||||||||| | \n{nt}\n"

    monkeypatch.setattr(genedb, "main", fake_genedb)
    monkeypatch.setattr(vquest, "resolve_release", lambda v: ("2026-08-17_VQUEST_1", "1"))
    monkeypatch.setattr(vquest, "_download_fasta", fake_download)
    monkeypatch.setattr(
        vquest,
        "list_release_files",
        lambda _r: tuple(f"Ovis_aries/IG/{prefix}.fasta.gz" for prefix in records),
    )
    plan = _SourcePlan(
        genedb_entries=[{"label": "Ovis aries", "loci": ["IGH", "IGK"]}],
        ogrdb_species=[],
        ogrdb_version="latest",
        vquest_species=[{"label": "Ovis aries"}],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", GracerWarning)
        _fetch_sources(plan, tmp_path)
    fasta = tmp_path / "fasta"
    assert "IGHV1-1*01" in (fasta / "Ovis_aries_HV.fasta").read_text()
    assert "IGHJ1-1*01" in (fasta / "Ovis_aries_HJ.fasta").read_text()
    d_genes = (fasta / "Ovis_aries_HD.fasta").read_text()
    assert "IGHD1-1*01" in d_genes and "IGHD1*01" not in d_genes
    assert "IGKV1-1*01" not in (fasta / "Ovis_aries_KV.fasta").read_text()


@pytest.mark.offline
def test_genedb_locus_no_source_supplies_still_warns(tmp_path, monkeypatch):
    """The warning moved to after every source wrote; with nothing filling
    the locus it must still be given."""
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import genedb

    def fake_genedb(species, output_dir, nt_output_dir):
        genedb._write_bucket_dir(
            {("Ovis_aries", "K", "V"): [("GENEDB|IGKV1*01", "DIQM")]}, output_dir, "fasta"
        )
        return species

    monkeypatch.setattr(genedb, "main", fake_genedb)
    plan = _SourcePlan(
        genedb_entries=[{"label": "Ovis aries", "loci": ["IGK"]}],
        ogrdb_species=[],
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    with pytest.warns(GracerWarning, match="'Ovis aries' produced no J genes for IGK"):
        _fetch_sources(plan, tmp_path)


def test_test_database_uses_the_preset_genedb_release():
    """The suite numbers against the GENE-DB release users get from a preset."""
    cfg = yaml.safe_load((Path(__file__).parent / "test_build_config.yml").read_text())
    assert cfg["gene_db"]["version"] == _PINNED_GENEDB_VERSION


@pytest.mark.network
def test_genedb_mouse_ig_is_complete(tmp_path):
    """The vertebrate preset's bare ``Mus musculus`` label must reach the
    strain-labelled records: every IG locus gets V and J genes."""
    from gracer.germline_db.sources import genedb as fetch_genedb

    fetch_genedb.main(
        species=[
            {
                "label": "Mus musculus",
                "loci": ["IGH", "IGK", "IGL"],
                "version": _PINNED_GENEDB_VERSION,
            }
        ],
        output_dir=tmp_path,
    )
    fasta_dir = tmp_path / "fasta"
    for chain, min_v in (("H", 300), ("K", 100), ("L", 3)):
        for gene in ("V", "J"):
            path = fasta_dir / f"Mus_musculus_{chain}{gene}.fasta"
            assert path.exists(), path.name
        n_v = (fasta_dir / f"Mus_musculus_{chain}V.fasta").read_text().count(">")
        assert n_v >= min_v, (chain, n_v)


@pytest.mark.network
@pytest.mark.usefixtures("preserve_test_database")
def test_cli_build_with_ogrdb(tmp_path):
    """Full CLI build from OGRDB: verify database.json and HMM database are installed."""
    config = _ogrdb_config(tmp_path)
    result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])
    assert result.exit_code == 0, result.output

    germlines = json.loads((GERMLINE_JSON).read_text())
    assert "Homo sapiens" in germlines["V"]["H"]
    assert (HMM_DIR / "germline.hmm").exists()


# ── Robustness: malformed configs must fail cleanly, never traceback ──────────


class TestMalformedBuildConfig:
    """A bad config is a user error: DatabaseError, not AttributeError/TypeError.

    The CLI only catches DatabaseError, so anything else reaches the user as a
    raw traceback.
    """

    @pytest.mark.parametrize(
        "cfg",
        [
            pytest.param(None, id="empty_yaml_document"),
            pytest.param(["Homo sapiens"], id="top_level_list"),
            pytest.param("gene_db", id="top_level_string"),
            pytest.param({"gene_db": "yes"}, id="source_block_is_string"),
            pytest.param({"gene_db": ["Homo sapiens"]}, id="source_block_is_list"),
            pytest.param({"ogrdb": 1}, id="source_block_is_number"),
            pytest.param(
                {"gene_db": {"enabled": True, "species": "Homo sapiens"}},
                id="species_is_string",
            ),
            pytest.param({"gene_db": {"enabled": True, "species": 5}}, id="species_is_number"),
            pytest.param(
                {"gene_db": {"enabled": True, "species": [1, 2]}},
                id="species_item_is_number",
            ),
            pytest.param(
                {"gene_db": {"enabled": True, "species": [None]}},
                id="species_item_is_null",
            ),
            pytest.param(
                {"gene_db": {"enabled": True, "species": [{"label": "X", "loci": "IGH"}]}},
                id="loci_is_string",
            ),
            pytest.param(
                {"gene_db": {"enabled": True, "species": [{"label": "X", "loci": 7}]}},
                id="loci_is_number",
            ),
            pytest.param(
                {"gene_db": {"enabled": True, "species": [{"label": "X", "loci": [["IGH"]]}]}},
                id="loci_item_unhashable",
            ),
            pytest.param(
                {"ogrdb": {"enabled": False, "species": ["Homo sapiens"]}},
                id="ogrdb_species_but_disabled",
            ),
            pytest.param(
                {"ogrdb": {"enabled": False, "species": ["Homo sapiens"]}},
                id="ogrdb_species_under_enabled_false",
            ),
            pytest.param({"gene_db": {"version": "May 2026"}}, id="gene_db_version_malformed"),
            pytest.param({"v_quest": {"version": "2026/05"}}, id="v_quest_version_malformed"),
            pytest.param({"filters": "yes"}, id="filters_is_string"),
            pytest.param({"custom_fasta": "/tmp/x.fasta"}, id="custom_fasta_is_string"),
            pytest.param({"custom_fasta": [42]}, id="custom_fasta_item_is_number"),
            pytest.param(
                {"custom_fasta": [{"sequence_type": "nt"}]}, id="custom_fasta_without_path"
            ),
            pytest.param(
                {"custom_fasta": [{"path": "x.fasta", "sequence_type": "NT"}]},
                id="custom_fasta_sequence_type_unknown",
            ),
            # A newer schema read as v1 would quietly build something else.
            pytest.param({"schema_version": 2}, id="schema_version_newer"),
        ],
    )
    def test_raises_database_error_not_traceback(self, cfg):
        with pytest.raises(DatabaseError):
            _validate_build_config(cfg)

    @pytest.mark.offline
    @pytest.mark.parametrize(
        "cfg,match",
        [
            pytest.param(
                {"gene_db": {"enabled": "false", "species": ["Homo sapiens"]}},
                "gene_db.enabled must be true or false",
                id="enabled_is_string",
            ),
            pytest.param(
                {"filters": {"exclude_pseudogenes": "false"}, "custom_fasta": ["a.fa"]},
                "filters.exclude_pseudogenes must be true or false",
                id="exclude_pseudogenes_is_string",
            ),
            pytest.param(
                {"filters": {"exclude_pseudogenes": None}, "custom_fasta": ["a.fa"]},
                "filters.exclude_pseudogenes must be true or false",
                id="exclude_pseudogenes_is_blank",
            ),
            pytest.param(
                {"filters": {"exclude_partial": "3prime"}, "custom_fasta": ["a.fa"]},
                "filters.exclude_partial must be one of",
                id="exclude_partial_unknown",
            ),
        ],
    )
    def test_switches_are_checked_with_the_config(self, cfg, match):
        """A switch used to be read by truthiness when the build was planned,
        so the string 'false' enabled a source or kept the pseudogene filter
        on, and a blank one turned the filter off; an unknown exclude_partial
        passed validation and failed only at planning."""

        with pytest.raises(DatabaseError, match=match):
            _validate_build_config(cfg)

    @pytest.mark.offline
    @pytest.mark.parametrize("source", ["ogrdb", "gene_db", "v_quest"])
    @pytest.mark.parametrize(
        "entry",
        [{"loci": ["IGH"]}, {"label": None}, {"label": 5}, {"label": " "}, "", "  "],
        ids=["no_label", "null", "int", "blank", "empty_string", "blank_string"],
    )
    def test_species_entry_without_a_label_is_refused(self, source, entry):
        """Each source failed differently, and only after network work:
        V-QUEST as "download failed: 'label'", GENE-DB after downloading the
        whole release, OGRDB by dropping the entry or with an AttributeError."""

        with pytest.raises(DatabaseError, match="every species entry names one"):
            _validate_build_config({source: {"enabled": True, "species": [entry]}})

    @pytest.mark.offline
    @pytest.mark.parametrize("source", ["ogrdb", "gene_db", "v_quest"])
    def test_listing_species_enables_the_source(self, source):
        """A section with species and no `enabled` key used to fail asking for
        `enabled: true`; listing species is asking for the source."""
        from gracer.germline_db.builder.config import _canonical

        cfg = {source: {"species": ["Rattus norvegicus"]}}
        _validate_build_config(cfg)
        assert [e["label"] for e in _canonical(cfg, False)[source]["species"]] == [
            "Rattus norvegicus"
        ]

    @pytest.mark.offline
    def test_species_under_a_disabled_source_still_fail(self):
        cfg = {"gene_db": {"enabled": False, "species": ["Rattus norvegicus"]}}
        with pytest.raises(DatabaseError, match="gene_db.enabled is false"):
            _validate_build_config(cfg)

    @pytest.mark.parametrize("version", [True, 0, -1, "3"])
    def test_ogrdb_version_must_be_a_positive_integer(self, version):
        """`version: true` used to pass (a bool is an int) and be read as set 1."""
        cfg = {"ogrdb": {"enabled": True, "version": version, "species": ["Homo sapiens"]}}
        with pytest.raises(DatabaseError, match="ogrdb.version must be a positive integer"):
            _validate_build_config(cfg)

    def test_empty_config_file_via_cli(self, tmp_path):
        """An empty/comment-only build config fails cleanly through the CLI."""
        cfg = tmp_path / "empty.yml"
        cfg.write_text("# nothing here\n")
        result = runner.invoke(app, ["db", "build", "--build-config", str(cfg), "--force"])
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "build config is empty" in result.output


class TestBuildConfigTemplate:
    """`gracer db init-config` writes the shipped template, which must build."""

    def test_template_is_valid(self):
        from gracer.paths import PIPELINE_DIR

        cfg = yaml.safe_load((PIPELINE_DIR / "build_config_template.yml").read_text())
        _validate_build_config(cfg)

    def test_init_config_writes_it_and_will_not_overwrite(self, tmp_path):
        from gracer.paths import PIPELINE_DIR

        dest = tmp_path / "build_config.yml"
        result = runner.invoke(app, ["db", "init-config", str(dest)])
        assert result.exit_code == 0, result.output
        assert dest.read_text() == (PIPELINE_DIR / "build_config_template.yml").read_text()

        result = runner.invoke(app, ["db", "init-config", str(dest)])
        assert result.exit_code == 1
        assert "already exists" in result.output


class TestNothingToBuild:
    """A build must name its germlines. The old implicit default tracked the
    newest GENE-DB release, and a build_config.yml in the working directory
    silently overrode it, so `gracer db build` meant different things by date
    and by directory."""

    def test_no_source_errors_with_the_choices(self, tmp_path, monkeypatch):
        # A build_config.yml in the working directory is no longer picked up.
        monkeypatch.chdir(tmp_path)
        (tmp_path / "build_config.yml").write_text("gene_db: {enabled: false}\n")

        result = runner.invoke(app, ["db", "build", "--force"])
        assert result.exit_code == 1, result.output
        assert "nothing to build" in result.output
        for choice in ("--preset", "--build-config", "--custom-fasta", "init-config"):
            assert choice in result.output

    def test_python_api_errors_too(self):
        from gracer import DatabaseError, build_database

        with pytest.raises(DatabaseError, match="nothing to build"):
            build_database(force=True)


def test_build_database_stays_the_function():
    """`gracer.build_database` is the public function, whatever was imported first.

    The pipeline package used to be named build_database too, and importing a
    submodule binds the package onto its parent. Anything that loaded it —
    list_genedb_available, or number() through numbering/hmm.py — then left
    `gracer.build_database` as the package, and calling it raised TypeError.
    """

    code = (
        "import gracer\n"
        "gracer.list_genedb_available\n"
        "gracer.number\n"
        "import gracer.numbering.hmm\n"
        "from gracer import build_database\n"
        "assert callable(gracer.build_database), gracer.build_database\n"
        "assert callable(build_database), build_database\n"
    )
    run_python(code)


def test_db_dir_follows_the_environment(tmp_path):
    """GRACER_DB_DIR moves the database out of the package directory."""

    out = run_python(
        "from gracer.paths import DB_DIR, HMM_DIR; print(DB_DIR); print(HMM_DIR)",
        GRACER_DB_DIR=str(tmp_path / "db"),
    ).split()
    assert out == [str(tmp_path / "db"), str(tmp_path / "db" / "hmms")]


class TestDegenerateBuild:
    """Sources that fetch successfully but yield no alignable V genes."""

    @pytest.mark.usefixtures("preserve_test_database")
    def test_j_only_custom_fasta_fails_with_actionable_message(self, tmp_path):
        """A custom FASTA with no V-REGION must not surface a raw pyhmmer error."""
        fasta = tmp_path / "jonly.fasta"
        fasta.write_text(">X|IGHJ1*01|Homo sapiens|F|J-REGION|x|x\nWGQGTLVTVSS\n")

        result = runner.invoke(app, ["db", "build", "--custom-fasta", str(fasta), "--force"])
        assert result.exit_code != 0
        assert "Could not determine format" not in result.output
        assert "no alignments were produced" in result.output

    @pytest.mark.usefixtures("preserve_test_database")
    def test_v_only_custom_fasta_is_told_j_is_missing(self, tmp_path):
        """It was told no V-REGION survived, though its V genes were read."""
        v = "K" * 22 + "C" + "K" * 80 + "C" + "K" * 4  # Cys at IMGT 23 and 104
        fasta = tmp_path / "vonly.fasta"
        fasta.write_text(f">X1|IGHV1-1*01|Felis catus|F|V-REGION|x|x\n{v}\n")
        result = runner.invoke(app, ["db", "build", "--custom-fasta", str(fasta), "--force"])
        assert result.exit_code != 0
        assert "V genes were read, but no species and chain has both" in result.output


class TestFetchNetworkFailure:
    """Every remote source must report unreachability the same, clean way."""

    @pytest.mark.parametrize("exc_name", ["ConnectionError", "Timeout"])
    @pytest.mark.parametrize("source", ["gene_db", "ogrdb"])
    def test_unreachable_source_reports_cleanly(self, tmp_path, source, exc_name):
        from unittest import mock

        import requests

        from gracer.germline_db.builder.pipeline import _build_database

        cfg = tmp_path / "cfg.yml"
        if source == "gene_db":
            cfg.write_text(
                "schema_version: 1\n"
                "gene_db:\n  enabled: true\n  version: '2026-05-11'\n"
                "  species:\n    - label: Homo sapiens\n      loci: [IGH]\n"
            )
            expected = "IMGT/GENE-DB"
        else:
            cfg.write_text(
                "schema_version: 1\n"
                "gene_db: {enabled: false}\n"
                "ogrdb:\n  enabled: true\n  version: latest\n"
                "  species:\n    - label: Homo sapiens\n"
            )
            expected = "OGRDB"

        exc = getattr(requests, exc_name)("simulated network failure")
        with (
            mock.patch("requests.get", side_effect=exc),
            mock.patch("requests.Session.get", side_effect=exc),
        ):
            with pytest.raises(DatabaseError) as excinfo:
                _build_database(force=True, build_config=str(cfg))

        assert f"Could not reach {expected}" in str(excinfo.value)
        assert exc_name in str(excinfo.value)


class TestInstallIsCrashSafe:
    """A crash while installing must leave the previous database usable.

    hmms/, database.json and their metadata have to move together — new HMMs
    paired with the previous database.json is as broken as no HMMs at all, and
    `db info` reads build_info.yml and the lockfile, so new germlines under the
    previous metadata would report a build that is not on disk.
    """

    def _fingerprint(self):
        import hashlib

        files = ("hmms/germline.hmm", "database.json", "build_info.yml", _LOCKFILE_NAME)
        return tuple(
            hashlib.sha256((DB_DIR / f).read_bytes()).hexdigest() if (DB_DIR / f).exists() else None
            for f in files
        )

    def _leftovers(self):
        # .build.lock stays by design: it is the lock, not a staged entry.
        return sorted(
            p.name for p in DB_DIR.iterdir() if p.name.startswith(".") and p.name != ".build.lock"
        )

    @pytest.mark.network
    @pytest.mark.usefixtures("preserve_test_database")
    @pytest.mark.parametrize("failing_step", ["staging_copy", "last_swap"])
    def test_failed_install_rolls_back(self, tmp_path, failing_step):
        import os
        import shutil
        from unittest import mock

        from gracer.germline_db.builder.pipeline import _build_database

        config = _genedb_config(tmp_path)  # different species from the test DB
        before = self._fingerprint()
        assert None not in before, "expected an installed database to protect"

        real_copytree = shutil.copytree

        def exploding_copytree(src, dst, *args, **kwargs):
            if Path(dst).name == "hmms" and Path(dst).parent.name.startswith(".staging-"):
                raise OSError(28, "No space left on device")
            return real_copytree(src, dst, *args, **kwargs)

        real_replace = os.replace
        failed = []

        def exploding_replace(src, dst):
            # The new lockfile is placed last, so everything else has been
            # swapped by then and the whole rollback runs. Fails once, like a
            # transient I/O error, so the rollback's own renames go through.
            if not failed and Path(dst) == DB_DIR / _LOCKFILE_NAME:
                failed.append(dst)
                raise OSError(5, "I/O error")
            return real_replace(src, dst)

        if failing_step == "staging_copy":
            patcher = mock.patch("shutil.copytree", side_effect=exploding_copytree)
        else:
            patcher = mock.patch("os.replace", side_effect=exploding_replace)

        # Reported as a DatabaseError (a CLI error line, not a traceback).
        with patcher:
            with pytest.raises(DatabaseError, match="previous database was kept"):
                _build_database(force=True, build_config=str(config))

        assert self._fingerprint() == before, "database was not restored intact"
        assert self._leftovers() == [], "staging directories were left behind"

    @staticmethod
    def _failing_install(tmp_path):
        """Run _install on a staged build whose first copy fails (a full disk)."""
        import shutil
        from unittest import mock

        from gracer.germline_db.builder import pipeline

        staged = _staged_build(tmp_path, igblast=False)
        with mock.patch.object(shutil, "copytree", side_effect=OSError(28, "full")):
            with pytest.raises(OSError):
                pipeline._install(staged)

    @pytest.mark.offline
    @pytest.mark.parametrize(
        "placed, previous_had_lockfile",
        [(1, True), (4, False)],
        ids=["killed_after_first_rename", "killed_before_unlinking_marker"],
    )
    def test_install_killed_mid_swap_is_rolled_back_first(
        self, tmp_path, monkeypatch, placed, previous_had_lockfile
    ):
        """A build killed after placing some entries leaves each beside its
        backup, so no backup looks orphaned. The next install must still put
        the previous database back before anything else, even when it then
        fails itself, rather than discard the backups as stale."""

        db = _live_db(tmp_path, monkeypatch, igblast=False)
        names = ["hmms", "database.json", "build_info.yml", _LOCKFILE_NAME]
        previous = names if previous_had_lockfile else names[:-1]

        def write(path, text):
            if path.name.endswith(("hmms", "hmms.backup")):
                path.mkdir()
                (path / "germline.hmm").write_text(text)
            else:
                path.write_text(text)

        for i, name in enumerate(names):
            if i < placed:
                write(db / name, f"new {name}")
                if name in previous:
                    write(db / f".{name}.backup", f"old {name}")
            elif name in previous:
                write(db / name, f"old {name}")
        # What the killed install wrote before its first rename: the entries
        # the previous database lacked. Empty in the first case, which is
        # also how a marker from an older gracer reads.
        (db / ".install-incomplete").write_text(
            "".join(f"{n}\n" for n in names if n not in previous)
        )

        self._failing_install(tmp_path)

        def read(name):
            path = db / name
            return (path / "germline.hmm").read_text() if name == "hmms" else path.read_text()

        assert {n: read(n) for n in names if (db / n).exists()} == {n: f"old {n}" for n in previous}
        assert not [p.name for p in db.iterdir() if p.name.startswith(".")]

    @pytest.mark.offline
    def test_backups_without_a_marker_are_stale(self, tmp_path, monkeypatch):
        """The marker goes only after a swap or its rollback completes, so a
        backup left without one (a kill while discarding them) is the replaced
        database: the live one is whole and stays."""
        db = _live_db(tmp_path, monkeypatch, igblast=False)
        (db / "database.json").write_text("new db")
        (db / ".database.json.backup").write_text("old db")

        self._failing_install(tmp_path)

        assert (db / "database.json").read_text() == "new db"
        assert not [p.name for p in db.iterdir() if p.name.startswith(".")]

    @pytest.mark.offline
    def test_orphaned_backups_are_restored_not_deleted(self, tmp_path, monkeypatch):
        """A rollback that failed partway leaves backups with no live entry
        beside them, and the marker: the backups are the previous database, so
        the next install puts them all back before doing anything else."""

        db = _live_db(tmp_path, monkeypatch, igblast=False)
        (db / ".install-incomplete").touch()
        (db / ".hmms.backup").mkdir()
        (db / ".hmms.backup" / "germline.hmm").write_text("old hmm")
        (db / "hmms").mkdir()  # the failed build's, left live
        (db / "hmms" / "germline.hmm").write_text("new hmm")
        (db / ".database.json.backup").write_text("old db")  # no live entry
        (db / ".build_info.yml.backup").write_text("old info")
        (db / f".{_LOCKFILE_NAME}.backup").write_text("old lock")

        self._failing_install(tmp_path)

        assert (db / "hmms" / "germline.hmm").read_text() == "old hmm"
        assert (db / "database.json").read_text() == "old db"
        assert (db / "build_info.yml").read_text() == "old info"
        assert (db / _LOCKFILE_NAME).read_text() == "old lock"
        assert not [p.name for p in db.iterdir() if p.name.startswith(".")]

    @pytest.mark.offline
    @pytest.mark.parametrize("new_build", ["dead", "fresh"])
    def test_history_keeps_the_lockfile_of_the_database_put_back(
        self, tmp_path, monkeypatch, new_build
    ):
        """A build killed after placing its lockfile, before dropping the
        marker, leaves its own lockfile live and the previous one as a backup.
        The next build replaces the previous database, which it puts back
        first, so that is the lockfile history must keep: not the dead
        build's, and not nothing when the new build repeats the dead one."""
        from gracer.germline_db.builder import pipeline

        def info(stamp, sha):
            return {"built_at": stamp, "hmm_sha256": sha * 64, "database_sha256": sha * 64}

        old_info = info("2025-01-01T00:00:00Z", "a")
        dead_info = info("2026-11-01T00:00:00Z", "b")
        new_info = dead_info if new_build == "dead" else info("2026-11-02T00:00:00Z", "c")
        old_lock = yaml.dump({"build_info": old_info})

        db = tmp_path / "db"
        for prefix, built in (("", dead_info), (".", old_info)):
            suffix = ".backup" if prefix else ""
            (db / f"{prefix}hmms{suffix}").mkdir(parents=True)
            (db / f"{prefix}database.json{suffix}").write_text("database.json")
            (db / f"{prefix}build_info.yml{suffix}").write_text(yaml.dump(built))
            (db / f"{prefix}{_LOCKFILE_NAME}{suffix}").write_text(yaml.dump({"build_info": built}))
        (db / ".install-incomplete").touch()  # the previous database had every entry
        self._stub_build(monkeypatch, tmp_path, db, new_info)
        pipeline._build_database(force=True, presets=["antibody"])

        assert [p.read_text() for p in pipeline.previous_lockfiles()] == [old_lock]

    @staticmethod
    def _stub_build(monkeypatch, tmp_path, db, new_info=None):
        """Point the pipeline at *db* and replace every build step after the
        guard, staging a minimal database described by *new_info*."""
        from gracer.germline_db.builder import lockfile, pipeline

        if new_info is None:
            new_info = {"built_at": "2026-11-08T00:00:00Z", "hmm_sha256": "c" * 64}

        def stage(tmpdir, *_args):
            (tmpdir / "hmms").mkdir()
            (tmpdir / "alignments").mkdir()
            (tmpdir / "alignments" / "database.json").write_text("new")
            (tmpdir / "build_info.yml").write_text(yaml.dump(new_info))
            (tmpdir / _LOCKFILE_NAME).write_text(yaml.dump({"build_info": new_info}))

        for module in (pipeline, lockfile):
            monkeypatch.setattr(module, "_DB_DIR", db)
        monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
        monkeypatch.setattr(pipeline, "_HMM_DIR", db / "hmms")
        monkeypatch.setattr(pipeline, "_HISTORY_DIR", db / "history")
        monkeypatch.setattr(pipeline, "_resolve_config", lambda *_args, **_kw: ({}, tmp_path))
        monkeypatch.setattr(pipeline, "expand_species", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_summarise", lambda *_args: [])
        monkeypatch.setattr(pipeline, "_plan_sources", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_fetch_sources", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_build_hmms", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_hash_build", lambda _tmpdir: new_info)
        monkeypatch.setattr(pipeline, "_check_reproduces", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_write_lockfile", stage)
        monkeypatch.setattr(pipeline, "_forget_loaded_database", lambda: None)
        monkeypatch.setattr(pipeline, "_build_igblast_dbs", lambda _tmpdir: None)

    @pytest.mark.offline
    def test_force_guard_sees_the_database_a_killed_swap_moved_aside(self, tmp_path, monkeypatch):
        """Killed right after moving hmms aside, an install leaves no live
        hmms. The next build without --force must still refuse, naming the
        database it would replace, and leave that database put back."""
        from gracer.germline_db.builder import pipeline

        db = tmp_path / "db"
        (db / ".hmms.backup").mkdir(parents=True)
        (db / ".hmms.backup" / "germline.hmm").write_text("old hmm")
        (db / "database.json").write_text("old db")
        (db / "build_info.yml").write_text(yaml.dump({"built_at": "2026-09-14T00:00:00Z"}))
        species = [{"label": "Homo sapiens", "loci": ["IGH", "IGK", "IGL"]}]
        (db / _LOCKFILE_NAME).write_text(
            yaml.dump({"gene_db": {"enabled": True, "species": species}})
        )
        (db / ".install-incomplete").touch()  # the previous database had every entry
        self._stub_build(monkeypatch, tmp_path, db)

        with pytest.raises(DatabaseError, match="already installed") as exc:
            pipeline._build_database(presets=["tcr"])
        assert "Homo sapiens (IGH, IGK, IGL)" in str(exc.value)
        assert (db / "hmms" / "germline.hmm").read_text() == "old hmm"
        assert (db / "database.json").read_text() == "old db"
        assert not [p.name for p in db.iterdir() if p.name.startswith(".install")]
        assert not (db / ".hmms.backup").exists()

    @pytest.mark.offline
    def test_killed_first_install_needs_no_force(self, tmp_path, monkeypatch):
        """A first install killed mid-swap had no database to replace: recovery
        clears what it placed, and the next build goes ahead without --force."""
        from gracer.germline_db.builder import pipeline

        db = tmp_path / "db"
        (db / "hmms").mkdir(parents=True)  # the dead build's, placed first
        (db / ".install-incomplete").write_text(
            "".join(f"{n}\n" for n in ("hmms", "database.json", "build_info.yml", _LOCKFILE_NAME))
        )
        self._stub_build(monkeypatch, tmp_path, db)

        pipeline._build_database(presets=["tcr"])

        assert (db / "database.json").read_text() == "new"
        assert not (db / ".install-incomplete").exists()
        assert pipeline.previous_lockfiles() == []


@pytest.mark.network
class TestLockfileReproduction:
    """Rebuilding from a lockfile is checked against its hashes before install.

    A mismatch used to be found only after the new database had replaced the
    installed one, so a failed reproduction cost the user their working build.
    """

    def _fingerprint(self):
        return (HMM_DIR / "germline.hmm").read_bytes(), GERMLINE_JSON.read_bytes()

    def _stale_lockfile(self, tmp_path, **build_info):
        cfg = yaml.safe_load(_genedb_config(tmp_path).read_text())
        cfg["build_info"] = {
            "built_at": "2000-01-01T00:00:00Z",
            "gracer_version": "0.0.1",
            **build_info,
        }
        config = tmp_path / "stale.lock.yml"
        config.write_text(yaml.dump(cfg))
        return config

    @pytest.mark.usefixtures("preserve_test_database")
    def test_mismatch_leaves_the_installed_database(self, tmp_path):
        bogus = "deadbeef" + "0" * 56
        config = self._stale_lockfile(tmp_path, hmm_sha256=bogus, database_sha256=bogus)
        before = self._fingerprint()

        result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])
        assert result.exit_code == 1, result.output
        assert "does not reproduce" in result.output
        assert "hmm_sha256" in result.output and "database_sha256" in result.output
        assert "left unchanged" in result.output and "--allow-mismatch" in result.output
        # Names the cause once, in the error, rather than also as a warning.
        assert "0.0.1" in result.output
        assert "this lockfile was written by" not in result.output
        assert self._fingerprint() == before

    @pytest.mark.usefixtures("preserve_test_database")
    def test_allow_mismatch_installs_and_records_the_real_build(self, tmp_path):
        """The lockfile written afterwards describes the database on disk, not
        the one that was asked for, so committing it adopts the new build."""
        bogus = "deadbeef" + "0" * 56
        config = self._stale_lockfile(tmp_path, hmm_sha256=bogus)

        result = runner.invoke(
            app, ["db", "build", "--build-config", str(config), "--force", "--allow-mismatch"]
        )
        assert result.exit_code == 0, result.output
        assert "Installing it anyway" in result.output
        assert "Oryctolagus cuniculus" in json.loads(GERMLINE_JSON.read_text())["V"]["H"]

        exported = yaml.safe_load((DB_DIR / _LOCKFILE_NAME).read_text())
        actual = yaml.safe_load((DB_DIR / "build_info.yml").read_text())
        # build_info.yml also keeps the contents summary, which the lockfile,
        # a recipe for the build, leaves out.
        assert actual.pop("contents")
        assert exported["build_info"] == actual
        assert actual["hmm_sha256"] != bogus
        assert len(actual["database_sha256"]) == 64


class TestPresetsArePinned:
    """Two people on the same gracer must get the same database from a preset.

    Tracking "latest" made a preset build a different database every upstream
    release, with nothing to warn either party — the pin only used to come into
    existence once somebody exported and shared a lockfile.
    """

    def test_preset_versions_are_pinned_not_latest(self):
        assert _expand_presets(["antibody"])["gene_db"]["version"] == _PINNED_GENEDB_VERSION
        assert _expand_presets(["vnar"])["v_quest"]["version"] == _PINNED_VQUEST_VERSION
        assert _PINNED_GENEDB_VERSION != "latest"
        assert _PINNED_VQUEST_VERSION != "latest"

    def test_vquest_pin_reaches_the_fetch(self, tmp_path):
        # The pin used to stop at the config: _plan_sources passed the species
        # list on without the global version, so a vnar build fetched "latest".
        from gracer.germline_db.builder.steps import _plan_sources

        plan = _plan_sources(_expand_presets(["vnar"]), tmp_path, [])
        assert [s["version"] for s in plan.vquest_species] == [_PINNED_VQUEST_VERSION]

    def test_vquest_per_species_version_wins(self, tmp_path):
        from gracer.germline_db.builder.steps import _plan_sources

        cfg = _expand_presets(["vnar"])
        cfg["v_quest"]["species"] = [
            {"label": "Chondrichthyes", "version": "2026-08-17"},
            "Homo sapiens",
        ]
        plan = _plan_sources(cfg, tmp_path, [])
        assert [s["version"] for s in plan.vquest_species] == [
            "2026-08-17",
            cfg["v_quest"]["version"],
        ]

    def test_latest_opts_out_of_the_pin(self):
        assert _expand_presets(["antibody"], latest=True)["gene_db"]["version"] == "latest"
        assert _expand_presets(["vnar"], latest=True)["v_quest"]["version"] == "latest"

    def test_latest_without_a_preset_errors(self):
        # A build config or lockfile carries its own versions; --latest there would
        # silently contradict them.
        result = runner.invoke(app, ["db", "build", "--latest", "--force"])
        assert result.exit_code == 1, result.output
        assert "preset" in result.output


@pytest.mark.offline
@pytest.mark.parametrize("failing", ["protein", "nucleotide"])
def test_failed_igblast_build_stages_only_the_other_database(tmp_path, monkeypatch, failing):
    """A build failing after a gene type was written would leave a database the
    igblast backends run without complaint, so it is not staged. The other one
    is: igblastp reads only the protein database and igblastn only the
    nucleotide one, and a database.json from protein-only sources cannot
    give a nucleotide one at all."""
    from gracer.germline_db.builder import igblast, pipeline

    _live_db(tmp_path, monkeypatch, igblast=False)
    staged = _staged_build(tmp_path, igblast=False)
    dirs = {"protein": staged / "igblast", "nucleotide": staged / "igblast_nt"}
    monkeypatch.setattr(pipeline._ncbi, "find_tool", lambda _name: "/usr/bin/makeblastdb")

    def builder(kind):
        def build(db_json, output_dir, *_germlines_dir):
            output_dir.mkdir()
            (output_dir / "V.pin").write_text("")
            if kind == failing:
                raise RuntimeError("makeblastdb failed for J genes")

        return build

    monkeypatch.setattr(igblast, "build", builder("protein"))
    monkeypatch.setattr(igblast, "build_nt", builder("nucleotide"))
    with pytest.warns(GracerWarning, match=f"IgBLAST {failing} database build failed"):
        pipeline._build_igblast_dbs(staged)

    (kept,) = set(dirs) - {failing}
    assert not dirs[failing].exists()
    assert (dirs[kept] / "V.pin").exists()


def test_downloads_retry_transient_failures():
    from gracer.germline_db.sources._http import session

    retry = session.get_adapter("https://example.org").max_retries
    assert retry.total == 3
    assert {429, 500, 502, 503, 504} <= set(retry.status_forcelist)


class TestRebuildFriction:
    """What a user hits when a database is already installed, a build is
    already running, or the directory cannot be written."""

    def test_existing_database_names_its_contents_and_how_to_combine(self):
        from gracer.germline_db.builder.pipeline import _build_database

        with pytest.raises(DatabaseError) as exc:
            _build_database(presets=["tcr"])
        message = str(exc.value)
        assert "already installed" in message
        assert "Homo sapiens" in message  # what the test database holds
        assert "gracer db add" in message
        assert "--preset antibody --preset tcr" in message
        assert "--force" in message

    def test_a_second_build_into_one_directory_is_refused(self, tmp_path, monkeypatch):
        from gracer.germline_db.builder import pipeline

        monkeypatch.setattr(pipeline, "_DB_DIR", tmp_path)
        with pipeline._exclusive_build():
            with pytest.raises(DatabaseError, match="another `gracer db build`"):
                with pipeline._exclusive_build():
                    pass
        # Released on exit: the next build gets it.
        with pipeline._exclusive_build():
            pass

    def test_another_users_lock_file_still_locks(self, tmp_path, monkeypatch):
        import os

        from gracer.germline_db.builder import pipeline

        if os.geteuid() == 0:
            pytest.skip("root writes through permission bits")
        monkeypatch.setattr(pipeline, "_DB_DIR", tmp_path)
        lock = tmp_path / pipeline._BUILD_LOCK
        lock.touch()
        lock.chmod(0o444)  # as another user's 0644 file looks to this one
        with pipeline._exclusive_build():
            with pytest.raises(DatabaseError, match="another `gracer db build`"):
                with pipeline._exclusive_build():
                    pass

    def test_an_undeletable_backup_is_set_aside(self, tmp_path, monkeypatch):
        import os

        from gracer.germline_db.builder import pipeline

        if os.geteuid() == 0:
            pytest.skip("root deletes through permission bits")
        monkeypatch.setattr(pipeline, "_DB_DIR", tmp_path)
        backup = pipeline._backup("hmms")
        locked = backup / "sub"
        locked.mkdir(parents=True)
        (locked / "ALL.hmm").touch()
        locked.chmod(0o500)  # its file cannot be deleted, as another user's
        try:
            with pytest.warns(GracerWarning, match="could not delete"):
                pipeline._clear_backup("hmms")
            assert not os.path.lexists(backup)
            [aside] = tmp_path.glob(".hmms.stale-*")
            assert (aside / "hmms" / "sub" / "ALL.hmm").exists()
        finally:
            for sub in tmp_path.glob("**/sub"):
                sub.chmod(0o700)

    def test_filesystem_without_locks_builds_with_a_warning(self, tmp_path, monkeypatch):
        import errno

        from gracer.germline_db.builder import pipeline

        def no_locks(*_args):
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(pipeline, "_DB_DIR", tmp_path)
        monkeypatch.setattr(pipeline.fcntl, "flock", no_locks)
        entered = False
        with pytest.warns(GracerWarning, match=r"does not support file locking \(No locks"):
            with pipeline._exclusive_build():
                entered = True
        assert entered

    def test_unwritable_directory_fails_before_any_download(self, tmp_path, monkeypatch):
        import os

        from gracer.germline_db.builder import pipeline

        if os.geteuid() == 0:
            pytest.skip("root writes through permission bits")
        db = tmp_path / "db"
        db.mkdir()
        db.chmod(0o500)
        monkeypatch.setattr(pipeline, "_DB_DIR", db)
        try:
            with pytest.raises(DatabaseError, match="GRACER_DB_DIR"):
                with pipeline._exclusive_build():
                    pass
        finally:
            db.chmod(0o700)

    def test_removing_igblast_without_makeblastdb_says_so(self, tmp_path, monkeypatch):
        from gracer.germline_db.builder import pipeline

        _live_db(tmp_path, monkeypatch, igblast=True)
        monkeypatch.setattr(pipeline._ncbi, "find_tool", lambda _name: None)
        with pytest.warns(GracerWarning, match="removing the previous IgBLAST databases"):
            pipeline._build_igblast_dbs(_staged_build(tmp_path, igblast=False))


class TestReplacedLockfileHistory:
    """A --force rebuild keeps the replaced database's lockfile, so the
    database a user's earlier results came from can be rebuilt."""

    OLD = {"built_at": "2026-10-13T09:41:02Z", "hmm_sha256": "a" * 64, "database_sha256": "b" * 64}
    NEW = {"built_at": "2026-11-02T10:00:00Z", "hmm_sha256": "c" * 64, "database_sha256": "d" * 64}

    def _keep(self, monkeypatch, tmp_path, text, new_info):
        from gracer.germline_db.builder import _common, pipeline

        monkeypatch.setattr(pipeline, "_HISTORY_DIR", tmp_path / "history")
        messages: list[str] = []
        with _common._reporting(messages.append):
            pipeline._keep_replaced_lockfile(text, new_info)
        return pipeline, messages

    def test_kept_under_its_build_date_with_the_rebuild_command(self, monkeypatch, tmp_path):
        text = yaml.dump({"schema_version": 1, "build_info": self.OLD})
        pipeline, messages = self._keep(monkeypatch, tmp_path, text, self.NEW)
        kept = tmp_path / "history" / "gracer-build.2026-10-13T09-41-02Z.lock.yml"
        assert kept.read_text() == text  # byte for byte, rebuildable as is
        assert f"gracer db build --build-config {kept} --force" in messages[-1]
        assert pipeline.previous_lockfiles() == [kept]

    def test_rebuilding_the_same_database_keeps_nothing(self, monkeypatch, tmp_path):
        text = yaml.dump({"build_info": self.OLD})
        pipeline, messages = self._keep(monkeypatch, tmp_path, text, dict(self.OLD))
        assert not messages
        assert pipeline.previous_lockfiles() == []

    def test_no_lockfile_to_keep_says_nothing(self, monkeypatch, tmp_path):
        pipeline, messages = self._keep(monkeypatch, tmp_path, None, self.NEW)
        assert not messages
        assert pipeline.previous_lockfiles() == []

    def test_a_write_failure_only_warns(self, monkeypatch, tmp_path):
        (tmp_path / "history").write_text("a file where the directory should be")
        text = yaml.dump({"build_info": self.OLD})
        with pytest.warns(GracerWarning, match="could not keep the replaced database's lockfile"):
            self._keep(monkeypatch, tmp_path, text, self.NEW)


@pytest.mark.offline
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks, FIFOs and mode bits")
class TestSharedDatabaseDirectory:
    """Another user who can write a shared GRACER_DB_DIR plants links, FIFOs
    and lockfiles there; a build must neither write through them nor hang."""

    OLD = TestReplacedLockfileHistory.OLD
    NEW = TestReplacedLockfileHistory.NEW

    def _keep(self, monkeypatch, db, text):
        from gracer.germline_db.builder import _common, pipeline

        monkeypatch.setattr(pipeline, "_HISTORY_DIR", db / "history")
        messages: list[str] = []
        with _common._reporting(messages.append):
            pipeline._keep_replaced_lockfile(text, self.NEW)
        return messages

    def test_built_at_cannot_name_a_path_outside_history(self, monkeypatch, tmp_path):
        db = tmp_path / "db"
        db.mkdir()
        text = yaml.dump({"build_info": {**self.OLD, "built_at": "x/../../../ESCAPED"}})
        self._keep(monkeypatch, db, text)
        assert not list(tmp_path.rglob("ESCAPED*"))
        # Named by when it was replaced instead.
        [kept] = (db / "history").iterdir()
        assert kept.name == "gracer-build.2026-11-02T10-00-00Z.lock.yml"
        assert kept.read_text() == text

    def test_a_planted_link_at_the_history_name_is_not_followed(self, monkeypatch, tmp_path):
        db = tmp_path / "db"
        (db / "history").mkdir(parents=True)
        target = tmp_path / "victim" / "rc"
        target.parent.mkdir()
        (db / "history" / "gracer-build.2026-10-13T09-41-02Z.lock.yml").symlink_to(target)
        with pytest.warns(GracerWarning, match="not a regular file"):
            messages = self._keep(monkeypatch, db, yaml.dump({"build_info": self.OLD}))
        assert not target.exists()
        assert not messages  # no claim that it was kept

    def test_a_history_dir_that_is_a_link_is_refused(self, monkeypatch, tmp_path):
        db = tmp_path / "db"
        db.mkdir()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (db / "history").symlink_to(elsewhere)
        with pytest.warns(GracerWarning, match="could not keep"):
            self._keep(monkeypatch, db, yaml.dump({"build_info": self.OLD}))
        assert not list(elsewhere.iterdir())

    def test_the_rebuild_command_is_quoted(self, monkeypatch, tmp_path):
        import shlex

        db = tmp_path / "a db; rm -rf ~"
        db.mkdir()
        messages = self._keep(monkeypatch, db, yaml.dump({"build_info": self.OLD}))
        kept = db / "history" / "gracer-build.2026-10-13T09-41-02Z.lock.yml"
        assert f"--build-config {shlex.quote(str(kept))} --force" in messages[-1]

    @pytest.mark.parametrize("plant", ["fifo", "dangling_link"])
    def test_the_build_lock_must_be_a_regular_file(self, monkeypatch, tmp_path, plant):
        import os

        from gracer.germline_db.builder import pipeline

        monkeypatch.setattr(pipeline, "_DB_DIR", tmp_path)
        target = tmp_path / "victim"
        if plant == "fifo":
            os.mkfifo(tmp_path / ".build.lock")
        else:
            (tmp_path / ".build.lock").symlink_to(target)
        # A FIFO used to block here until something opened it for reading.
        with pytest.raises(DatabaseError, match="not a regular file"):
            with pipeline._exclusive_build():
                pass
        assert not target.exists()

    def test_a_planted_link_at_the_marker_is_not_written_through(self, monkeypatch, tmp_path):
        from gracer.germline_db.builder import pipeline

        db = _live_db(tmp_path, monkeypatch, igblast=False)
        (db / "database.json").write_text("old")
        target = tmp_path / "victim"
        (db / ".install-incomplete").symlink_to(target)
        with pytest.raises(OSError, match="not a regular file"):
            pipeline._install(_staged_build(tmp_path, igblast=False))
        assert not target.exists()
        assert (db / "database.json").read_text() == "old"

    def test_the_install_stages_where_nothing_can_be_planted(self, monkeypatch, tmp_path):
        """The old fixed staging names followed a link re-planted during the
        slow hmms copy; they are no longer used at all."""
        from gracer.germline_db.builder import pipeline

        db = _live_db(tmp_path, monkeypatch, igblast=False)
        target = tmp_path / "victim"
        target.write_text("theirs")
        real_copytree = pipeline.shutil.copytree

        def copy_then_plant(src, dst, *args, **kwargs):
            # What a co-user's busy loop does while hmms is being copied.
            real_copytree(src, dst, *args, **kwargs)
            (db / ".database.json.incoming").symlink_to(target)

        monkeypatch.setattr(pipeline.shutil, "copytree", copy_then_plant)
        pipeline._install(_staged_build(tmp_path, igblast=False))
        assert target.read_text() == "theirs"
        assert (db / "database.json").read_text() == "new"
        assert not [p for p in db.iterdir() if p.name.startswith(".staging-")]

    def test_a_link_at_a_backup_name_does_not_block_the_install(self, monkeypatch, tmp_path):
        from gracer.germline_db.builder import pipeline

        db = _live_db(tmp_path, monkeypatch, igblast=False)
        (db / "hmms").mkdir()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "keep").write_text("theirs")
        (db / ".hmms.backup").symlink_to(elsewhere)
        pipeline._install(_staged_build(tmp_path, igblast=False))
        assert (db / "database.json").read_text() == "new"
        assert (elsewhere / "keep").read_text() == "theirs"
        assert not (db / ".hmms.backup").is_symlink()

    def test_a_group_writable_directory_warns_at_build(self, monkeypatch, tmp_path):
        from gracer.germline_db.builder import pipeline

        db = tmp_path / "db"
        db.mkdir()
        db.chmod(0o775)
        monkeypatch.setattr(pipeline, "_DB_DIR", db)
        with pytest.warns(GracerWarning, match="writable by its group"):
            with pipeline._exclusive_build():
                pass
        db.chmod(0o755)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pipeline._exclusive_build():
                pass

    def test_a_world_writable_directory_warns_once_per_process_at_load(self, tmp_path):
        from gracer.runner import notices

        db = tmp_path / "db"
        db.mkdir()
        db.chmod(0o777)
        notices._warn_shared_db.cache_clear()
        try:
            with pytest.warns(GracerWarning, match="its group and all users") as caught:
                notices._maybe_warn_shared_db(db)
                notices._maybe_warn_shared_db(db)
            assert len(caught) == 1
        finally:
            notices._warn_shared_db.cache_clear()


class TestPressedHmmsMatchTheText:
    """The runtime loads the pressed copy, and the lockfile's hmm_sha256 pins
    the text, so the build must press the models the text holds, rounded
    probabilities and printed calibration included, not the in-memory ones."""

    def test_pressed_models_equal_the_text(self):
        import numpy as np
        import pyhmmer

        path = HMM_DIR / "germline.hmm"
        with pyhmmer.plan7.HMMFile(path) as f:
            assert f.is_pressed()
            pressed = list(f)
        with pyhmmer.plan7.HMMFile(path, db=False) as f:
            text = list(f)
        assert [h.name for h in pressed] == [h.name for h in text]
        for got, want in zip(pressed, text, strict=True):
            for field in ("match_emissions", "insert_emissions", "transition_probabilities"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(got, field)), np.asarray(getattr(want, field)), field
                )
            assert got.evalue_parameters.as_vector() == want.evalue_parameters.as_vector()


class TestBuildForgetsTheReplacedDatabase:
    """A build replaces the database on disk; numbering in the same process
    (a notebook) must then read the new one, not what it cached."""

    def test_caches_are_dropped_and_reload(self):
        from gracer.annotation import germline
        from gracer.germline_db.builder.pipeline import _forget_loaded_database
        from gracer.numbering import hmm

        germline._ensure_loaded()
        hmm._get_hmms()
        germline.usual_j_end("H", germline.all_species[0])
        species_before = list(germline.all_species)
        assert germline._loaded and hmm._hmm_cache

        _forget_loaded_database()
        assert not germline._loaded
        assert not germline.all_germlines and not germline.all_species
        assert not germline._germline_np
        assert not hmm._hmm_cache
        assert not germline._j_end_cache

        germline._ensure_loaded()
        assert germline.all_species == species_before


class TestUnknownConfigKeys:
    """An unread key changes what gets built without a word (`locus:` builds
    every locus), so every level refuses keys it does not know."""

    @pytest.mark.parametrize(
        "cfg, match",
        [
            (
                {"genedb": {"enabled": True}},
                r"unknown key 'genedb' in the build config\. Did you mean 'gene_db'\?",
            ),
            (
                {"gene_db": {"enabled": True, "verison": "latest", "species": ["Homo sapiens"]}},
                r"'verison' in gene_db\. Did you mean 'version'\?",
            ),
            (
                {
                    "gene_db": {
                        "enabled": True,
                        "species": [{"label": "Homo sapiens", "locus": ["IGH"]}],
                    }
                },
                r"'locus' in gene_db\.species entries\. Did you mean 'loci'\?",
            ),
            (
                {"filters": {"exclude_pseudogene": True}, "custom_fasta": ["a.fa"]},
                r"'exclude_pseudogene' in filters\. Did you mean 'exclude_pseudogenes'\?",
            ),
            (
                {"custom_fasta": [{"path": "a.fa", "sha": "x"}]},
                r"'sha' in custom_fasta entries\. Did you mean 'sha256'\?",
            ),
        ],
    )
    def test_refused_with_suggestion(self, cfg, match):
        with pytest.raises(DatabaseError, match=match):
            _validate_build_config(cfg)

    def test_every_preset_and_the_written_lockfile_pass(self):
        for preset in VALID_PRESETS:
            _validate_build_config(_expand_presets([preset]))
        _validate_build_config(yaml.safe_load((DB_DIR / _LOCKFILE_NAME).read_text()))


class TestLockfileMismatchAdvice:
    """Each way out of a failed reproduction is one step, and says why."""

    def _fasta(self, tmp_path):
        fasta = tmp_path / "mine.fa"
        fasta.write_text(">a\nA\n")
        return fasta

    def test_changed_custom_fasta_points_at_allow_mismatch(self, tmp_path):
        from gracer.germline_db.builder.steps import _plan_custom_fasta

        self._fasta(tmp_path)
        cfg = {"custom_fasta": [{"path": "mine.fa", "sha256": "0" * 64}]}
        with pytest.raises(DatabaseError, match="rerun with --allow-mismatch"):
            _plan_custom_fasta(cfg, tmp_path, [])
        with pytest.warns(GracerWarning, match="Building from it anyway"):
            (planned,) = _plan_custom_fasta(cfg, tmp_path, [], allow_mismatch=True)
        assert planned.recorded_sha256 == "0" * 64 != planned.sha256

    def test_cause_names_the_changed_custom_fasta_not_upstream(self, tmp_path):
        from gracer.germline_db.builder.lockfile import _mismatch_cause
        from gracer.germline_db.builder.steps import _plan_custom_fasta

        self._fasta(tmp_path)
        cfg = {
            "gene_db": {"enabled": False},
            "custom_fasta": [{"path": "mine.fa", "sha256": "0" * 64}],
        }
        with pytest.warns(GracerWarning, match="Building from it anyway"):
            planned = _plan_custom_fasta(cfg, tmp_path, [], allow_mismatch=True)

        class Plan:
            custom_fasta = planned

        cause = _mismatch_cause(cfg, Plan())
        assert "mine.fa differs" in cause
        assert "upstream" not in cause
        assert "upstream" in _mismatch_cause({"gene_db": {"species": ["Homo sapiens"]}}, None)


@pytest.mark.usefixtures("mid_install")
def test_numbering_refuses_a_database_mid_install():
    """A build killed between the install renames leaves new HMMs beside the
    previous database.json; numbering must refuse that, not mix the two."""
    from gracer.numbering import hmm

    hmm._forget_database()
    try:
        with pytest.raises(DatabaseError, match="interrupted while replacing it"):
            hmm._get_hmms()
    finally:
        hmm._forget_database()


@pytest.mark.offline
def test_lockfile_with_a_non_ascii_path_round_trips_as_utf8(tmp_path, monkeypatch):
    """The lockfile records custom FASTA paths verbatim but was written and
    read in the locale's encoding: on Windows a path the code page lacks
    failed the build at its very end, and one it had was written in a form a
    UTF-8 platform could not read back."""
    from gracer.germline_db.builder import lockfile, pipeline

    fasta = "/data/αβ-Ðanio/germlines.fasta"
    built = {
        "built_at": "2026-10-13T09:41:02Z",
        "hmm_sha256": "a" * 64,
        "database_sha256": "b" * 64,
    }
    lock = {**_expand_presets([]), "custom_fasta": [{"path": fasta}], "build_info": built}

    db = tmp_path / "db"
    db.mkdir()
    for module in (pipeline, lockfile):
        monkeypatch.setattr(module, "_DB_DIR", db)
    monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
    monkeypatch.setattr(pipeline, "_HISTORY_DIR", db / "history")
    (db / "build_info.yml").write_bytes(yaml.dump(built).encode())
    lockfile._dump_lockfile(lock, db / lockfile._LOCKFILE_NAME)
    assert fasta in (db / lockfile._LOCKFILE_NAME).read_bytes().decode("utf-8")

    assert pipeline.get_database_info()["sources"]["custom_fasta"] == [{"path": fasta}]
    exported = lockfile.export_lockfile(tmp_path / "out.yml")
    cfg, _ = _resolve_config(str(exported), None, False, False)
    assert cfg["custom_fasta"] == [{"path": fasta}]

    pipeline._keep_replaced_lockfile(pipeline._read_installed_lockfile(), {})
    [kept] = pipeline.previous_lockfiles()
    assert kept.read_bytes() == (db / lockfile._LOCKFILE_NAME).read_bytes()


# Not offline: mid_install marks the session's test database, which the
# session build creates.
@pytest.mark.usefixtures("mid_install")
def test_metadata_commands_refuse_a_database_mid_install(tmp_path):
    """db info, export-lock and validate read the same half-swapped files as
    numbering: metadata from one build next to germlines from another."""
    from gracer.germline_db.builder import lockfile, pipeline

    with pytest.raises(DatabaseError, match="interrupted while replacing it"):
        pipeline.get_database_info()
    with pytest.raises(DatabaseError, match="interrupted while replacing it"):
        lockfile.export_lockfile(tmp_path / "out.yml")
    assert not (tmp_path / "out.yml").exists()

    for args in (["validate"], ["db", "info"], ["db", "export-lock", str(tmp_path / "x.yml")]):
        result = runner.invoke(app, args)
        assert result.exit_code == 1, args
        assert "interrupted while replacing it" in result.output, args


def test_portable_composition_matches_hmmer():
    """The COMPO gracer writes is HMMER's, recomputed without float32 fusing."""
    import pyhmmer

    from gracer.germline_db.builder.steps import _set_portable_composition

    alphabet = pyhmmer.easel.Alphabet.amino()
    seqs = ["QVQLVQSGAEVKKPGASVKVSCKAS", "EVQLVESGGGLVQPGGSLRLSCAAS", "QVQLQESGPGLVKPSETLSLTCTVS"]
    msa = pyhmmer.easel.TextMSA(
        name=b"t",
        sequences=[
            pyhmmer.easel.TextSequence(name=str(i).encode(), sequence=s) for i, s in enumerate(seqs)
        ],
    )
    msa.reference = "x" * len(seqs[0])
    builder = pyhmmer.plan7.Builder(alphabet, architecture="hand")
    hmm, _, _ = builder.build_msa(msa.digitize(alphabet), pyhmmer.plan7.Background(alphabet))
    hmmer = list(hmm.composition)
    _set_portable_composition(hmm)
    assert list(hmm.composition) == pytest.approx(hmmer, abs=1e-6)


def _small_hmm():
    import pyhmmer

    alphabet = pyhmmer.easel.Alphabet.amino()
    seqs = ["QVQLVQSGAEVKKPGASVKVSCKAS", "EVQLVESGGGLVQPGGSLRLSCAAS", "QVQLQESGPGLVKPSETLSLTCTVS"]
    msa = pyhmmer.easel.TextMSA(
        name=b"t",
        sequences=[
            pyhmmer.easel.TextSequence(name=str(i).encode(), sequence=s) for i, s in enumerate(seqs)
        ],
    )
    msa.reference = "x" * len(seqs[0])
    builder = pyhmmer.plan7.Builder(alphabet, architecture="hand")
    hmm, _, _ = builder.build_msa(msa.digitize(alphabet), pyhmmer.plan7.Background(alphabet))
    hmm.creation_time = None
    hmm.command_line = None
    return hmm


@pytest.mark.parametrize(
    ("bits", "printed"),
    [
        # Probabilities of the all-species GENE-DB lockfile whose -logf glibc
        # rounds to the other side of the 5th decimal (macOS prints these).
        (0x3D48D07D, "3.01539"),
        (0x3DD306CB, "2.27263"),
        (0x3D8211A1, "2.75656"),
    ],
)
def test_prob_field_is_correctly_rounded(bits, printed):
    import struct

    from gracer.germline_db.builder.steps import _prob_field

    (p,) = struct.unpack("<f", struct.pack("<I", bits))
    assert _prob_field(p) == printed


def test_prob_field_zero_and_one():
    from gracer.germline_db.builder.steps import _prob_field

    assert (_prob_field(0.0), _prob_field(1.0)) == ("*", "0.00000")


def test_write_hmms_reprints_only_probability_fields(tmp_path):
    """The file is pyhmmer's text with each probability field re-printed by
    _prob_field: every other line and column is HMMER's, and it reads back."""
    import io

    import pyhmmer

    from gracer.germline_db.builder.steps import _prob_field, _write_hmms

    hmms = [_small_hmm(), _small_hmm()]
    hmms[1].name = "u"
    path = tmp_path / "germline.hmm"
    _write_hmms(hmms, path)
    ours = path.read_text().split("\n")
    buffer = io.BytesIO()
    for hmm in hmms:
        hmm.write(buffer)
    hmmer = buffer.getvalue().decode().split("\n")
    assert len(ours) == len(hmmer)
    for a, b in zip(ours, hmmer):
        assert len(a.split()) == len(b.split())
        for x, y in zip(a.split(), b.split()):
            assert x == y or abs(float(x) - float(y)) < 1.5e-5, (a, b)
    node1 = next(line for line in ours if line.startswith("      1 "))
    want = [_prob_field(float(p)) for p in hmms[0].match_emissions[1]]
    assert node1.split()[1 : 1 + len(want)] == want
    with pyhmmer.plan7.HMMFile(path) as fh:
        assert [h.name for h in fh] == ["t", "u"]


def test_reprint_refuses_an_unexpected_layout():
    from gracer.germline_db.builder.steps import _reprint

    with pytest.raises(DatabaseError, match="not laid out as gracer expects"):
        _reprint("      1   9.00000  1.00000", [0.5, 0.5], "t")


def test_write_hmms_refuses_text_missing_a_model(tmp_path):
    """If pyhmmer's text held fewer models than were built, re-printing would
    pair fields with the wrong model; the build stops and writes nothing."""
    from gracer.germline_db.builder.steps import _write_hmms

    class Unwritten:
        def __init__(self, hmm):
            self.name = hmm.name

        def write(self, fh):
            pass

    path = tmp_path / "germline.hmm"
    with pytest.raises(DatabaseError, match="fewer models than were built"):
        _write_hmms([_small_hmm(), Unwritten(_small_hmm())], path)
    assert not path.exists()


class TestHmmOnlyMismatch:
    """Same germlines: the HMM file differs only through how it was computed
    or printed (a calibration digit apart on another platform, an older gracer
    that printed through the system logf), an edited lockfile or another
    build under the same version. It fails as any mismatch does, and
    --allow-mismatch installs it."""

    A, B = "a" * 64, "b" * 64

    def _check(self, expected, got, allow_mismatch=False):
        from gracer.germline_db.builder.lockfile import _check_reproduces

        info = {"built_at": "x", "gracer_version": "9.9.9", **got}
        _check_reproduces({"build_info": expected}, info, allow_mismatch)

    SAME = {"gracer_version": "9.9.9", "hmm_sha256": A, "database_sha256": A}

    def test_same_germlines_and_gracer_fail_naming_the_causes(self):
        with pytest.raises(DatabaseError, match="calibration can come out a last digit"):
            self._check(self.SAME, {"hmm_sha256": self.B, "database_sha256": self.A})

    @pytest.mark.parametrize("version", ["1.0.0", "1.2.0"])
    def test_lockfile_of_a_gracer_printing_with_logf_names_linux(self, version):
        expected = {**self.SAME, "gracer_version": version}
        with pytest.raises(DatabaseError, match="1.2.0 and earlier printed"):
            self._check(expected, {"hmm_sha256": self.B, "database_sha256": self.A})

    def test_later_gracer_does_not_blame_logf(self):
        expected = {**self.SAME, "gracer_version": "1.3.0"}
        with pytest.raises(DatabaseError) as err:
            self._check(expected, {"hmm_sha256": self.B, "database_sha256": self.A})
        assert "logf" not in str(err.value) and "maths library" not in str(err.value)

    def test_allow_mismatch_installs_it(self):
        with pytest.warns(GracerWarning, match="Installing it anyway"):
            self._check(
                self.SAME, {"hmm_sha256": self.B, "database_sha256": self.A}, allow_mismatch=True
            )

    @pytest.mark.parametrize(
        "expected",
        [
            # Different germlines.
            {"gracer_version": "9.9.9", "hmm_sha256": A, "database_sha256": B},
            # Different gracer: its HMM inputs may differ.
            {"gracer_version": "1.0.0", "hmm_sha256": A, "database_sha256": A},
            # Written before database_sha256: nothing vouches for the inputs.
            {"gracer_version": "9.9.9", "hmm_sha256": A},
            # No gracer version: nothing vouches for the same gracer.
            {"hmm_sha256": A, "database_sha256": A},
        ],
        ids=["germlines", "gracer", "no-database-hash", "no-gracer-version"],
    )
    def test_otherwise_still_fails(self, expected):
        with pytest.raises(DatabaseError, match="does not reproduce"):
            self._check(expected, {"hmm_sha256": self.B, "database_sha256": self.A})

    def test_different_germlines_under_one_version_name_a_development_build(self):
        """Between releases one version number covers many builds, so a
        changed database.json is not necessarily an upstream change."""
        expected = {"gracer_version": "9.9.9", "hmm_sha256": self.A, "database_sha256": self.A}
        with pytest.raises(DatabaseError, match="different build under the same version"):
            self._check(expected, {"hmm_sha256": self.A, "database_sha256": self.B})


def test_db_add_passes_allow_mismatch(monkeypatch):
    """A changed custom FASTA fails `db add` with advice to pass
    --allow-mismatch, so `db add` has to accept it (review M6)."""
    from gracer.germline_db.builder import pipeline

    seen = {}
    monkeypatch.setattr(pipeline, "build_database", lambda **kw: seen.update(kw))
    result = runner.invoke(app, ["db", "add", "--species", "Homo sapiens", "--allow-mismatch"])
    assert result.exit_code == 0, result.output
    assert seen["allow_mismatch"] is True and seen["add"] is True


@pytest.mark.offline
@pytest.mark.parametrize(
    "source, host", [("OGRDB", "ogrdb.airr-community.org"), ("V-QUEST", "github.com")]
)
def test_a_non_json_reply_names_the_host_the_source_uses(source, host):
    """Every source's message said to check github.com, OGRDB's included."""
    import json

    from gracer.germline_db.builder.steps import _fetch_errors

    with pytest.raises(DatabaseError, match=f"reach {host}"):
        with _fetch_errors(source, source):
            raise json.JSONDecodeError("Expecting value", "<html>", 0)


@pytest.mark.offline
@pytest.mark.parametrize(
    "status, token, hint",
    [
        (403, None, "set GITHUB_TOKEN"),
        (429, "t", "GITHUB_TOKEN is set"),
        (401, "t", "rejected GITHUB_TOKEN"),
    ],
)
def test_a_github_refusal_mentions_the_token(monkeypatch, status, token, hint):
    """A bare "403 Client Error" said nothing of the hourly limit or the fix."""
    import requests

    from gracer.germline_db.builder.steps import _fetch_errors

    if token:
        monkeypatch.setenv("GITHUB_TOKEN", token)
    else:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    response = requests.Response()
    response.status_code = status
    response.url = "https://api.github.com/repos/x/y/contents/releases"
    with pytest.raises(DatabaseError, match=hint):
        with _fetch_errors("IMGT V-QUEST", "V-QUEST"):
            raise requests.HTTPError(f"{status} Client Error", response=response)


@pytest.mark.offline
def test_a_refusal_from_another_host_gets_no_token_hint():
    import requests

    from gracer.germline_db.builder.steps import _fetch_errors

    response = requests.Response()
    response.status_code = 403
    response.url = "https://ogrdb.airr-community.org/api/species"
    with pytest.raises(DatabaseError) as caught:
        with _fetch_errors("OGRDB", "OGRDB"):
            raise requests.HTTPError("403 Client Error", response=response)
    assert "GITHUB_TOKEN" not in str(caught.value)


@pytest.mark.offline
def test_a_chain_with_v_but_no_j_is_attributed_to_its_source(tmp_path, monkeypatch):
    """Only chains with both V and J were attributed, so the contents table
    showed a V-only one's source as "unknown"."""
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import genedb

    def fake_genedb(species, output_dir, nt_output_dir):
        genedb._write_bucket_dir(
            {
                ("Canis_lupus_familiaris", "K", "V"): [
                    ("G|IGKV1*01|Canis lupus familiaris|F|", "DIQM")
                ]
            },
            output_dir,
            "fasta",
        )
        return species

    monkeypatch.setattr(genedb, "main", fake_genedb)
    monkeypatch.setattr(genedb, "warn_unbuildable", lambda *_a: None)
    plan = _SourcePlan(
        genedb_entries=[{"label": "Canis lupus familiaris"}],
        ogrdb_species=[],
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    fetched = _fetch_sources(plan, tmp_path)
    assert fetched.chain_sources[("Canis_lupus_familiaris", "K")] == ["GENE-DB"]


@pytest.mark.network
@pytest.mark.parametrize(
    ("species", "expected"),
    [
        # GENE-DB has sheep IGK and IGL but no IGH V or J; V-QUEST has IGH.
        ("Ovis aries", {"gene_db": ["IGK", "IGL"], "v_quest": ["IGH"]}),
        ("Rattus norvegicus", {"gene_db": ["IGH", "IGK", "IGL"]}),
        ("Chondrichthyes", {"v_quest": ["IGH"]}),
    ],
)
def test_species_resolve_against_the_live_pinned_releases(species, expected):
    """The listings expand_species reads, live, at the releases gracer pins
    (stable unless the pins move or an archive rewrites a release)."""
    # Here, not in test_build_requests.py: that module is all offline, and
    # `pytest -m offline` selected these live tests with it.
    from gracer.germline_db.builder.config import _resolve_config
    from gracer.germline_db.builder.expand import expand_species

    cfg, _ = _resolve_config("", None, False, False, species=[species])
    expand_species(cfg, latest=False)
    # IG only: a bare label takes TCR too, wherever a source has it.
    got = {
        source: [
            locus for e in cfg[source]["species"] for locus in e["loci"] if locus.startswith("IG")
        ]
        for source in ("gene_db", "ogrdb", "v_quest")
    }
    assert {source: loci for source, loci in got.items() if loci} == expected


@pytest.mark.offline
def test_a_damaged_install_marker_is_still_recovered(monkeypatch, tmp_path):
    """A marker that was not UTF-8 raised UnicodeDecodeError on every build."""
    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=False)
    (db / "database.json").write_text("new")
    (db / ".database.json.backup").write_text("old")
    (db / ".install-incomplete").write_bytes(b"\xff\xfe\x00junk\n")
    assert pipeline._recover_interrupted_install()
    assert (db / "database.json").read_text() == "old"
    assert not (db / ".install-incomplete").exists()


@pytest.mark.offline
@pytest.mark.parametrize("igblast", [True, False])
def test_database_info_says_which_igblast_databases_are_installed(monkeypatch, tmp_path, igblast):
    """Nothing said so; the igblast backends found out when run."""
    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=igblast)
    (db / "hmms").mkdir()
    (db / "hmms" / "germline.hmm").write_text("hmm")
    (db / "build_info.yml").write_text("hmm_sha256: x\n")
    if igblast:
        (db / "igblast" / "V.pdb").write_text("")
    info = pipeline.get_database_info()
    assert info["igblast"] == {"protein": igblast, "nucleotide": False}


@pytest.mark.offline
def test_part_of_a_locus_from_a_later_source_is_not_mixed_in(tmp_path, monkeypatch):
    """A GENE-DB V-only locus and a later source's J-only one combined into
    one locus from two sources, which name alleles differently."""
    from gracer.germline_db.builder._common import _reporting
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import genedb, vquest

    def fake_genedb(species, output_dir, nt_output_dir):
        genedb._write_bucket_dir(
            {("Ovis_aries", "L", "V"): [("G|IGLV1*01|Ovis aries|F|", "DIQM")]}, output_dir, "fasta"
        )
        return species

    monkeypatch.setattr(genedb, "main", fake_genedb)
    monkeypatch.setattr(genedb, "warn_unbuildable", lambda *_a: None)
    monkeypatch.setattr(vquest, "resolve_release", lambda v: ("2026-08-17_VQUEST_1", "1"))
    monkeypatch.setattr(vquest, "list_release_files", lambda _r: ("Ovis_aries/IG/IGLJ.fasta.gz",))
    monkeypatch.setattr(
        vquest,
        "_download_fasta",
        lambda *_a: (
            ">A|IGLJ1-1*01|Ovis aries|F|J-REGION|||||||||| | \nTGGACGTTCGGTGGAGGCACCAAGCTGGAAATCAAA\n"
        ),
    )
    plan = _SourcePlan(
        genedb_entries=[{"label": "Ovis aries", "loci": ["IGL"]}],
        ogrdb_species=[],
        ogrdb_version="latest",
        vquest_species=[{"label": "Ovis aries"}],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    lines: list[str] = []
    with _reporting(lines.append):
        _fetch_sources(plan, tmp_path)
    assert not (tmp_path / "fasta" / "Ovis_aries_LJ.fasta").exists()
    assert any("Left out part of a locus" in line and "Ovis aries IGL" in line for line in lines)


@pytest.mark.offline
def test_an_unknown_ogrdb_label_fails_before_the_genedb_download(tmp_path, monkeypatch):
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import genedb, ogrdb

    def no_download(*_a, **_k):
        raise AssertionError("GENE-DB was downloaded before OGRDB's labels were checked")

    monkeypatch.setattr(genedb, "main", no_download)
    monkeypatch.setattr(ogrdb, "list_ogrdb_species", lambda: [{"label": "Homo sapiens", "id": "1"}])
    plan = _SourcePlan(
        genedb_entries=[{"label": "Homo sapiens"}],
        ogrdb_species=["Homo sapien"],
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    with pytest.raises(DatabaseError, match="Homo sapien"):
        _fetch_sources(plan, tmp_path)
