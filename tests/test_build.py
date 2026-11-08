"""Tests for the build orchestration: presets, config validation, the build
itself, install, lockfiles and progress reporting."""

import json
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from gracer.cli import app
from gracer.exceptions import DatabaseError
from gracer.germline_db.builder.config import (
    _PRESET_GENEDB_VERSION,
    VALID_PRESETS,
    _expand_presets,
)
from gracer.paths import DB_DIR, GERMLINE_JSON, HMM_DIR

runner = CliRunner()


def _staged_build(tmp_path, *, igblast: bool):
    """A build directory as _install receives it, optionally with BLAST databases."""
    from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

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
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    pipeline._build_igblast_dbs(staged)
    pipeline._install(staged)
    assert not (db / "igblast").exists() and not (db / "igblast_nt").exists()
    assert (db / "database.json").read_text() == "new"


def test_igblast_databases_are_swapped_in_with_the_rest(monkeypatch, tmp_path):
    from gracer.germline_db.builder import pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    pipeline._install(_staged_build(tmp_path, igblast=True))
    for name in ("igblast", "igblast_nt"):
        assert (db / name / "V.pin").read_text() == "new"
    assert sorted(p.name for p in db.iterdir() if p.name.startswith(".")) == []


def test_interrupted_igblast_build_leaves_the_live_database(monkeypatch, tmp_path):
    """Ctrl-C while makeblastdb runs used to leave a V-only protein database
    and no install marker; the igblast backends then ran it without J calls.
    The BLAST databases are now built off to the side, so the live ones are
    untouched until the swap."""
    from gracer.germline_db.builder import igblast, pipeline

    db = _live_db(tmp_path, monkeypatch, igblast=True)
    staged = _staged_build(tmp_path, igblast=False)
    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: "/usr/bin/makeblastdb")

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


def test_igblast_backends_refuse_a_database_mid_install(tmp_path, monkeypatch):
    from gracer.annotation import igblast

    marker = tmp_path / ".install-incomplete"
    marker.touch()
    monkeypatch.setattr(igblast, "INSTALL_MARKER", marker)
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
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"]["enabled"] is True
        assert cfg["v_quest"] == {"enabled": False}
        labels = [s["label"] for s in cfg["gene_db"]["species"]]
        assert labels == ["Homo sapiens"]
        for entry in cfg["gene_db"]["species"]:
            assert entry["loci"] == ["IGH", "IGK", "IGL"]

    def test_tcr_preset_uses_genedb_only(self):
        cfg = _expand_presets(["tcr"])
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"]["enabled"] is True
        assert cfg["v_quest"] == {"enabled": False}
        for entry in cfg["gene_db"]["species"]:
            assert entry["loci"] == ["TRA", "TRB", "TRG", "TRD"]

    def test_vhh_preset_vicugna_igh_only(self):
        cfg = _expand_presets(["vhh"])
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"]["enabled"] is True
        assert cfg["v_quest"] == {"enabled": False}
        assert cfg["gene_db"]["species"] == [{"label": "Vicugna pacos", "loci": ["IGH"]}]

    def test_vnar_preset_uses_v_quest_only(self):
        cfg = _expand_presets(["vnar"])
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"] == {"enabled": False}
        assert cfg["v_quest"]["enabled"] is True
        assert cfg["v_quest"]["species"] == [{"label": "Chondrichthyes", "loci": ["IGH"]}]

    def test_vertebrate_preset_spans_the_clades(self):
        cfg = _expand_presets(["vertebrate"])
        assert cfg["ogrdb"] == {"enabled": False}
        labels = [s["label"] for s in cfg["gene_db"]["species"]]
        assert labels == [
            "Homo sapiens",
            "Mus musculus",
            "Oryctolagus cuniculus",
            "Vicugna pacos",
            "Gallus gallus",
            "Oncorhynchus mykiss",
        ]
        assert cfg["v_quest"]["species"] == [{"label": "Chondrichthyes", "loci": ["IGH"]}]
        for entry in cfg["gene_db"]["species"]:
            assert set(entry["loci"]) <= {"IGH", "IGK", "IGL"}

    def test_combined_presets_merge(self):
        cfg = _expand_presets(["antibody", "tcr", "vhh", "vnar"])
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"]["enabled"] is True
        assert cfg["v_quest"]["enabled"] is True
        # antibody (human) + tcr (human, mouse) + vhh (alpaca) = 4
        assert len(cfg["gene_db"]["species"]) == 4
        assert len(cfg["v_quest"]["species"]) == 1

    def test_unknown_preset_errors(self):
        from gracer import DatabaseError

        with pytest.raises(DatabaseError):
            _expand_presets(["notarealpreset"])


class TestBuildPresetCli:
    def test_preset_with_build_config_errors(self, tmp_path):
        cfg = tmp_path / "build_config.yml"
        cfg.write_text("ogrdb:\n  species: []\n")
        result = runner.invoke(
            app,
            ["db", "build", "--preset", "tcr", "--build-config", str(cfg), "--force"],
        )
        assert result.exit_code != 0
        assert "mutually exclusive" in result.output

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
        "gene_db": {"enabled": False, "version": "latest", "species": []},
    }
    p = tmp_path / "build_config.yml"
    p.write_text(yaml.dump(cfg))
    return p


def _genedb_config(tmp_path: Path) -> Path:
    cfg = {
        "ogrdb": {"species": []},
        "gene_db": {
            "enabled": True,
            "version": _PRESET_GENEDB_VERSION,
            "species": ["Oryctolagus cuniculus"],
        },
    }
    p = tmp_path / "build_config.yml"
    p.write_text(yaml.dump(cfg))
    return p


@pytest.mark.network
def test_build_with_vquest(tmp_path):
    """Download Chondrichthyes IGH from the vquest-releases archive."""
    from gracer.germline_db.sources.vquest import main as vquest_main

    resolved, written = vquest_main(
        species=[{"label": "Chondrichthyes", "loci": ["IGH"]}],
        output_dir=tmp_path,
    )

    # Chondrichthyes covers 8 elasmobranch taxa; nurse shark is the largest
    # bucket and a stable name to key the assertion on.
    fasta_dir = tmp_path / "fasta"
    assert "Ginglymostoma_cirratum" in written
    assert (fasta_dir / "Ginglymostoma_cirratum_HV.fasta").exists()
    assert "IGHV" in (fasta_dir / "Ginglymostoma_cirratum_HV.fasta").read_text()
    assert resolved and resolved[0]["label"] == "Chondrichthyes"
    # The lockfile is written from these entries; without the loci a rebuild
    # would fetch every locus.
    assert resolved[0]["loci"] == ["IGH"]


@pytest.mark.offline
def test_lockfile_keeps_ogrdb_loci(tmp_path):
    """A loci-restricted OGRDB entry is pinned with its loci, so a rebuild from
    the lockfile does not fetch the other loci at "latest". Two entries for one
    label and strain that differ only in loci stay two entries."""
    from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME, _write_lockfile
    from gracer.germline_db.builder.steps import _Fetched, _SourcePlan

    plan = _SourcePlan(
        genedb_entries=[],
        ogrdb_species=[
            {"label": "Mus musculus", "strains": ["C57BL/6"], "loci": ["IGH"]},
            {"label": "Mus musculus", "strains": ["C57BL/6"], "loci": ["IGK"]},
            "Homo sapiens",
        ],
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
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


@pytest.mark.offline
def test_ogrdb_lockfile_pins_reach_their_own_loci_entry(tmp_path, monkeypatch):
    """Rebuilding from a lockfile hands each OGRDB entry its own pins, even
    when another entry shares its label and strain."""
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import ogrdb

    seen = {}

    def fake_main(**kwargs):
        seen.update(kwargs["pre_resolved"])
        return set(), {}

    monkeypatch.setattr(ogrdb, "main", fake_main)
    plan = _SourcePlan(
        genedb_entries=[],
        ogrdb_species=[
            {"label": "Mus musculus", "loci": ["IGH"], "set_versions": {"Mouse IGH": 3}},
            {"label": "Mus musculus", "loci": ["IGK"], "set_versions": {"Mouse IGK": 2}},
        ],
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    _fetch_sources(plan, tmp_path)
    assert seen == {
        ("Mus musculus", None, ("IGH",)): {"Mouse IGH": 3},
        ("Mus musculus", None, ("IGK",)): {"Mouse IGK": 2},
    }


@pytest.mark.offline
def test_ogrdb_entry_listed_twice_with_different_pins_fails(tmp_path, monkeypatch):
    """Two items for one label, strain and loci would share one pin slot; a
    second, different set_versions must not silently replace the first."""
    from gracer.germline_db.builder.steps import _fetch_sources, _SourcePlan
    from gracer.germline_db.sources import ogrdb

    monkeypatch.setattr(ogrdb, "main", lambda **_kwargs: (set(), {}))
    entry = {"label": "Mus musculus", "strains": ["C57BL/6"], "loci": ["IGH"]}
    plan = _SourcePlan(
        genedb_entries=[],
        ogrdb_species=[
            {**entry, "set_versions": {"Mouse IGH": 3}},
            {**entry, "set_versions": {"Mouse IGH": 2}},
        ],
        ogrdb_version="latest",
        vquest_species=[],
        custom_fasta=[],
        exclude_pseudogenes=True,
        exclude_partial="5prime",
    )
    with pytest.raises(DatabaseError, match=r"strains: \[C57BL/6\]; loci: \[IGH\]\) twice"):
        _fetch_sources(plan, tmp_path)


def test_test_database_uses_the_preset_genedb_release():
    """The suite numbers against the GENE-DB release users get from a preset."""
    cfg = yaml.safe_load((Path(__file__).parent / "test_build_config.yml").read_text())
    assert cfg["gene_db"]["version"] == _PRESET_GENEDB_VERSION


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
                "version": _PRESET_GENEDB_VERSION,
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


@pytest.mark.network
@pytest.mark.usefixtures("preserve_test_database")
def test_cli_build_with_genedb(tmp_path):
    """Full CLI build from GENE-DB: verify database.json and HMM database are installed."""
    config = _genedb_config(tmp_path)
    result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])
    assert result.exit_code == 0, result.output

    germlines = json.loads((GERMLINE_JSON).read_text())
    assert "Oryctolagus cuniculus" in germlines["V"]["H"]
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
                {"ogrdb": {"species": ["Homo sapiens"]}},
                id="ogrdb_species_without_enabled",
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
        from gracer.exceptions import DatabaseError
        from gracer.germline_db.builder.config import _validate_build_config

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
        from gracer.exceptions import DatabaseError
        from gracer.germline_db.builder.config import _validate_build_config

        with pytest.raises(DatabaseError, match=match):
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
        from gracer.germline_db.builder.config import _validate_build_config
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
    import subprocess
    import sys

    code = (
        "import gracer\n"
        "gracer.list_genedb_available\n"
        "gracer.number\n"
        "import gracer.numbering.hmm\n"
        "from gracer import build_database\n"
        "assert callable(gracer.build_database), gracer.build_database\n"
        "assert callable(build_database), build_database\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_db_dir_follows_the_environment(tmp_path):
    """GRACER_DB_DIR moves the database out of the package directory."""
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from gracer.paths import DB_DIR, HMM_DIR; print(DB_DIR); print(HMM_DIR)",
        ],
        env={**__import__("os").environ, "GRACER_DB_DIR": str(tmp_path / "db")},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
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


class TestFetchNetworkFailure:
    """Every remote source must report unreachability the same, clean way."""

    @pytest.mark.parametrize("exc_name", ["ConnectionError", "Timeout"])
    @pytest.mark.parametrize("source", ["gene_db", "ogrdb"])
    def test_unreachable_source_reports_cleanly(self, tmp_path, source, exc_name):
        from unittest import mock

        import requests

        from gracer.exceptions import DatabaseError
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

        files = ("hmms/germline.hmm", "database.json", "build_info.yml", "gracer-build.lock.yml")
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
            if ".hmms.incoming" in str(dst):
                raise OSError(28, "No space left on device")
            return real_copytree(src, dst, *args, **kwargs)

        real_replace = os.replace
        failed = []

        def exploding_replace(src, dst):
            # The new lockfile is placed last, so everything else has been
            # swapped by then and the whole rollback runs. Fails once, like a
            # transient I/O error, so the rollback's own renames go through.
            if not failed and Path(dst) == DB_DIR / "gracer-build.lock.yml":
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
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

        staged = tmp_path / "staged"
        (staged / "hmms").mkdir(parents=True)
        (staged / "alignments").mkdir()
        for rel in ("alignments/database.json", "build_info.yml", _LOCKFILE_NAME):
            (staged / rel).write_text("staged")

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
        from gracer.germline_db.builder import pipeline
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

        db = tmp_path / "db"
        db.mkdir()
        monkeypatch.setattr(pipeline, "_DB_DIR", db)
        monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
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
        from gracer.germline_db.builder import pipeline

        db = tmp_path / "db"
        db.mkdir()
        monkeypatch.setattr(pipeline, "_DB_DIR", db)
        monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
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
        from gracer.germline_db.builder import pipeline
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

        db = tmp_path / "db"
        db.mkdir()
        monkeypatch.setattr(pipeline, "_DB_DIR", db)
        monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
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
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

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

        def stage(tmpdir, *_args):
            (tmpdir / "hmms").mkdir()
            (tmpdir / "alignments").mkdir()
            (tmpdir / "alignments" / "database.json").write_text("new")
            (tmpdir / "build_info.yml").write_text(yaml.dump(new_info))
            (tmpdir / _LOCKFILE_NAME).write_text(yaml.dump({"build_info": new_info}))

        monkeypatch.setattr(pipeline, "_DB_DIR", db)
        monkeypatch.setattr(pipeline, "_HMM_DIR", db / "hmms")
        monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
        monkeypatch.setattr(pipeline, "_HISTORY_DIR", db / "history")
        monkeypatch.setattr(pipeline, "_resolve_config", lambda *_args: ({}, tmp_path))
        monkeypatch.setattr(pipeline, "_plan_sources", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_fetch_sources", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_build_hmms", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_hash_build", lambda _tmpdir: new_info)
        monkeypatch.setattr(pipeline, "_check_reproduces", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_write_lockfile", stage)
        monkeypatch.setattr(pipeline, "_forget_loaded_database", lambda: None)
        monkeypatch.setattr(pipeline, "_build_igblast_dbs", lambda _tmpdir: None)
        pipeline._build_database(force=True, presets=["antibody"])

        assert [p.read_text() for p in pipeline.previous_lockfiles()] == [old_lock]

    @staticmethod
    def _stub_build(monkeypatch, tmp_path, db):
        """Point the pipeline at *db* and replace every build step after the
        guard, staging a minimal database."""
        from gracer.germline_db.builder import lockfile, pipeline
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

        new_info = {"built_at": "2026-11-08T00:00:00Z", "hmm_sha256": "c" * 64}

        def stage(tmpdir, *_args):
            (tmpdir / "hmms").mkdir()
            (tmpdir / "alignments").mkdir()
            (tmpdir / "alignments" / "database.json").write_text("new")
            (tmpdir / "build_info.yml").write_text(yaml.dump(new_info))
            (tmpdir / _LOCKFILE_NAME).write_text(yaml.dump({"build_info": new_info}))

        for module in (pipeline, lockfile):
            monkeypatch.setattr(module, "_DB_DIR", db)
            monkeypatch.setattr(module, "_INSTALL_MARKER", db / ".install-incomplete")
        monkeypatch.setattr(pipeline, "_HMM_DIR", db / "hmms")
        monkeypatch.setattr(pipeline, "_HISTORY_DIR", db / "history")
        monkeypatch.setattr(pipeline, "_resolve_config", lambda *_args: ({}, tmp_path))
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
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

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
        from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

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

        exported = yaml.safe_load((DB_DIR / "gracer-build.lock.yml").read_text())
        actual = yaml.safe_load((DB_DIR / "build_info.yml").read_text())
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
        from gracer.germline_db.builder.config import (
            _PRESET_GENEDB_VERSION,
            _PRESET_VQUEST_VERSION,
        )

        assert _expand_presets(["antibody"])["gene_db"]["version"] == _PRESET_GENEDB_VERSION
        assert _expand_presets(["vnar"])["v_quest"]["version"] == _PRESET_VQUEST_VERSION
        assert _PRESET_GENEDB_VERSION != "latest"
        assert _PRESET_VQUEST_VERSION != "latest"

    def test_vquest_pin_reaches_the_fetch(self, tmp_path):
        # The pin used to stop at the config: _plan_sources passed the species
        # list on without the global version, so a vnar build fetched "latest".
        from gracer.germline_db.builder.config import _PRESET_VQUEST_VERSION
        from gracer.germline_db.builder.steps import _plan_sources

        plan = _plan_sources(_expand_presets(["vnar"]), tmp_path, [])
        assert [s["version"] for s in plan.vquest_species] == [_PRESET_VQUEST_VERSION]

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
    from gracer.germline_db.builder import _common, igblast, pipeline

    _live_db(tmp_path, monkeypatch, igblast=False)
    staged = _staged_build(tmp_path, igblast=False)
    dirs = {"protein": staged / "igblast", "nucleotide": staged / "igblast_nt"}
    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: "/usr/bin/makeblastdb")

    def builder(kind):
        def build(db_json, output_dir):
            output_dir.mkdir()
            (output_dir / "V.pin").write_text("")
            if kind == failing:
                raise RuntimeError("makeblastdb failed for J genes")

        return build

    monkeypatch.setattr(igblast, "build", builder("protein"))
    monkeypatch.setattr(igblast, "build_nt", builder("nucleotide"))
    messages: list[str] = []
    with _common._reporting(messages.append):
        pipeline._build_igblast_dbs(staged)

    (kept,) = set(dirs) - {failing}
    assert not dirs[failing].exists()
    assert (dirs[kept] / "V.pin").exists()
    assert f"IgBLAST {failing} database build failed" in messages[-1]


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

    def test_filesystem_without_locks_builds_with_a_warning(self, tmp_path, monkeypatch):
        import errno

        from gracer.germline_db.builder import _common, pipeline

        if not hasattr(pipeline, "fcntl"):
            pytest.skip("no locking on Windows")

        def no_locks(*_args):
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr(pipeline, "_DB_DIR", tmp_path)
        monkeypatch.setattr(pipeline.fcntl, "flock", no_locks)
        messages: list[str] = []
        entered = False
        with _common._reporting(messages.append):
            with pipeline._exclusive_build():
                entered = True
        assert entered
        assert "does not support file locking (No locks available)" in messages[-1]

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
        from gracer.germline_db.builder import _common, pipeline

        _live_db(tmp_path, monkeypatch, igblast=True)
        monkeypatch.setattr(pipeline.shutil, "which", lambda _name: None)
        messages: list[str] = []
        with _common._reporting(messages.append):
            pipeline._build_igblast_dbs(_staged_build(tmp_path, igblast=False))
        assert "removing the previous IgBLAST databases" in messages[-1]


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
        _, messages = self._keep(monkeypatch, tmp_path, text, self.NEW)
        assert "could not keep the replaced database's lockfile" in messages[-1]


class TestBuildForgetsTheReplacedDatabase:
    """A build replaces the database on disk; numbering in the same process
    (a notebook) must then read the new one, not what it cached."""

    def test_caches_are_dropped_and_reload(self):
        from gracer.annotation import germline
        from gracer.germline_db.builder.pipeline import _forget_loaded_database
        from gracer.numbering import hmm

        germline._ensure_loaded()
        hmm._get_hmms()
        hmm.get_hmm_length(germline.all_species[0], "H")
        species_before = list(germline.all_species)
        assert germline._loaded and hmm._hmm_cache

        _forget_loaded_database()
        assert not germline._loaded
        assert not germline.all_germlines and not germline.all_species
        assert not germline._germline_np
        assert not hmm._hmm_cache
        assert hmm.get_hmm_length.cache_info().currsize == 0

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
        from gracer.germline_db.builder.config import _validate_build_config

        with pytest.raises(DatabaseError, match=match):
            _validate_build_config(cfg)

    def test_every_preset_and_the_written_lockfile_pass(self):
        from gracer.germline_db.builder.config import VALID_PRESETS, _validate_build_config

        for preset in VALID_PRESETS:
            _validate_build_config(_expand_presets([preset]))
        _validate_build_config(yaml.safe_load((DB_DIR / "gracer-build.lock.yml").read_text()))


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
        planned = _plan_custom_fasta(cfg, tmp_path, [], allow_mismatch=True)

        class Plan:
            custom_fasta = planned

        cause = _mismatch_cause(cfg, Plan())
        assert "mine.fa differs" in cause
        assert "upstream" not in cause
        assert "upstream" in _mismatch_cause({"gene_db": {"enabled": True}}, None)


def test_numbering_refuses_a_database_mid_install(tmp_path, monkeypatch):
    """A build killed between the install renames leaves new HMMs beside the
    previous database.json; numbering must refuse that, not mix the two."""
    from gracer.numbering import hmm

    marker = tmp_path / ".install-incomplete"
    marker.touch()
    monkeypatch.setattr(hmm, "INSTALL_MARKER", marker)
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
    from gracer.germline_db.builder.config import _expand_presets, _resolve_config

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
        monkeypatch.setattr(module, "_INSTALL_MARKER", db / ".install-incomplete")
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


@pytest.mark.offline
def test_metadata_commands_refuse_a_database_mid_install(tmp_path, monkeypatch):
    """db info, export-lock and validate read the same half-swapped files as
    numbering: metadata from one build next to germlines from another."""
    import gracer.paths
    from gracer.germline_db.builder import lockfile, pipeline

    marker = tmp_path / ".install-incomplete"
    marker.touch()
    for module in (pipeline, lockfile):
        monkeypatch.setattr(module, "_INSTALL_MARKER", marker)
    # Modules bind the marker path at import. Imported here, before the patch,
    # validate's lazy imports would bind the temporary marker for good: only
    # gracer.paths would be restored, and every later run in the process would
    # read as an interrupted install. So import them first and patch each copy.
    import gracer.annotation.igblast
    import gracer.runner.core  # noqa: F401  (pulls in runner.domains, numbering.hmm)

    real = gracer.paths.INSTALL_MARKER
    for name, module in list(sys.modules.items()):
        if name.startswith("gracer") and getattr(module, "INSTALL_MARKER", None) is real:
            monkeypatch.setattr(module, "INSTALL_MARKER", marker)

    with pytest.raises(DatabaseError, match="interrupted while replacing it"):
        pipeline.get_database_info()
    with pytest.raises(DatabaseError, match="interrupted while replacing it"):
        lockfile.export_lockfile(tmp_path / "out.yml")
    assert not (tmp_path / "out.yml").exists()

    for args in (["validate"], ["db", "info"], ["db", "export-lock", str(tmp_path / "x.yml")]):
        result = runner.invoke(app, args)
        assert result.exit_code == 1, args
        assert "interrupted while replacing it" in result.output, args
