"""Tests for building from species requests, combining inputs, adding to an
installed database, and the contents summary (offline: every source listing
is stubbed)."""

import json

import pytest
import yaml
from typer.testing import CliRunner

from gracer.cli import app
from gracer.exceptions import DatabaseError, GracerWarning
from gracer.germline_db.builder.config import (
    _PINNED_GENEDB_VERSION,
    _PINNED_VQUEST_VERSION,
    _canonical,
    _resolve_config,
)
from gracer.germline_db.builder.lockfile import _LOCKFILE_NAME

pytestmark = pytest.mark.offline
runner = CliRunner()

# What each stubbed source carries: label → {locus: (V, J)}.
_GENEDB = {
    "Homo sapiens": {"IGH": (5, 2), "IGK": (5, 2), "IGL": (5, 2), "TRA": (5, 2), "TRB": (5, 2)},
    "Ovis aries": {"IGK": (5, 1), "IGL": (5, 1), "IGH": (0, 0)},
    "Macaca mulatta": {"IGH": (5, 2), "IGK": (5, 2), "IGL": (5, 2)},
    "Rattus norvegicus": {"IGH": (5, 2), "IGK": (5, 2), "IGL": (5, 2)},
}
_OGRDB = {"Macaca mulatta": ["IGH", "IGK", "IGL"], "Homo sapiens": ["IGH", "IGK", "IGL"]}
_VQUEST = {"Ovis_aries": ["IGH", "IGK", "IGL"], "Chondrichthyes": ["IGH"]}


@pytest.fixture
def sources(monkeypatch):
    """Stub every listing expand_species reads, counting the calls."""
    from gracer.germline_db.sources import list_available, ogrdb, vquest

    calls = {"genedb": 0, "ogrdb_species": 0, "ogrdb_sets": 0, "vquest": 0}

    def genedb_listing(date, *_filters):
        calls["genedb"] += 1
        entries = [
            {
                "label": label,
                "strains": 0,
                "loci": sorted(loci),
                "counts": {locus: {"V": v, "J": j} for locus, (v, j) in loci.items()},
            }
            for label, loci in _GENEDB.items()
        ]
        return date or "2026-11-09", entries

    def ogrdb_species():
        calls["ogrdb_species"] += 1
        return [{"label": label, "id": label} for label in _OGRDB]

    def ogrdb_sets(species_id):
        calls["ogrdb_sets"] += 1
        return [{"locus": locus} for locus in _OGRDB[species_id]]

    def vquest_files(release_dir):
        calls["vquest"] += 1
        return tuple(
            f"{d}/IG/{locus}{g}.fasta.gz"
            for d, loci in _VQUEST.items()
            for locus in loci
            for g in "VJ"
        )

    monkeypatch.setattr(list_available, "list_genedb_available", genedb_listing)
    monkeypatch.setattr(ogrdb, "list_ogrdb_species", ogrdb_species)
    monkeypatch.setattr(ogrdb, "list_germline_sets", ogrdb_sets)
    monkeypatch.setattr(vquest, "resolve_release", lambda v: (f"{v}_VQUEST", v or "latest"))
    monkeypatch.setattr(vquest, "list_release_files", vquest_files)
    # The group files an unknown label's error reads; a test that needs a
    # member patches its own. Unstubbed, that error went to the network.
    monkeypatch.setattr(vquest, "_download_fasta", lambda *_a: None)
    return calls


def _expand(species, latest=False):
    from gracer.germline_db.builder.expand import expand_species

    cfg, _ = _resolve_config("", None, False, latest, species=species)
    expand_species(cfg, latest)
    return {
        source: [(e["label"], e["loci"], e.get("version")) for e in cfg[source]["species"]]
        for source in ("gene_db", "ogrdb", "v_quest")
    }


class TestExpandSpecies:
    def test_each_locus_from_the_first_source_with_v_and_j(self, sources):
        """GENE-DB has sheep IGK and IGL but no IGH V or J; V-QUEST has IGH."""
        out = _expand(["Ovis aries"])
        assert out["gene_db"] == [("Ovis aries", ["IGK", "IGL"], _PINNED_GENEDB_VERSION)]
        assert out["v_quest"] == [("Ovis aries", ["IGH"], _PINNED_VQUEST_VERSION)]
        assert out["ogrdb"] == []

    def test_genedb_first_by_default_and_no_lower_listing_needed(self, sources):
        out = _expand(["Rattus norvegicus"])
        assert out["gene_db"] == [
            ("Rattus norvegicus", ["IGH", "IGK", "IGL"], _PINNED_GENEDB_VERSION)
        ]
        # GENE-DB has no rat TCR, so the others were asked; OGRDB, IG-only,
        # needed no set listing for that.
        assert sources["ogrdb_sets"] == 0

    def test_source_override_goes_first_and_falls_back(self, sources):
        """OGRDB has rhesus IG only; asked for TRB too, GENE-DB supplies it."""
        out = _expand([{"label": "Homo sapiens", "loci": ["IGH", "TRB"], "source": "ogrdb"}])
        assert out["ogrdb"] == [("Homo sapiens", ["IGH"], None)]
        assert out["gene_db"] == [("Homo sapiens", ["TRB"], _PINNED_GENEDB_VERSION)]

    def test_no_loci_means_every_locus_for_every_species(self, sources):
        """No loci used to mean IG, plus TCR for human and mouse only."""
        _GENEDB["Macaca mulatta"]["TRB"] = (5, 2)
        try:
            rhesus = _expand(["Macaca mulatta"])["gene_db"][0][1]
        finally:
            del _GENEDB["Macaca mulatta"]["TRB"]
        assert rhesus == ["IGH", "IGK", "IGL", "TRB"]

    def test_latest(self, sources):
        out = _expand(["Ovis aries"], latest=True)
        assert out["gene_db"][0][2] == "latest" and out["v_quest"][0][2] == "latest"

    def test_hint_names_ogrdb_when_genedb_supplies_a_species_it_has(self, sources):
        from gracer.germline_db.builder._common import _reporting

        lines: list[str] = []
        with _reporting(lines.append):
            _expand(["Macaca mulatta"])
        assert any("OGRDB also has Macaca mulatta" in line for line in lines)
        # One species-list call, not a set listing per species.
        assert sources["ogrdb_sets"] == 0

    def test_ogrdb_down_does_not_fail_a_species_genedb_supplies(self, sources, monkeypatch):
        """The hint was the only OGRDB call, and its failure failed the build."""
        import requests

        from gracer.germline_db.sources import ogrdb

        def down():
            sources["ogrdb_species"] += 1
            raise requests.ConnectionError("down")

        monkeypatch.setattr(ogrdb, "list_ogrdb_species", down)
        out = _expand(["Macaca mulatta", "Rattus norvegicus"])
        assert [label for label, _, _ in out["gene_db"]] == ["Macaca mulatta", "Rattus norvegicus"]
        # Not retried for the second species.
        assert sources["ogrdb_species"] == 1

    def test_explicit_locus_no_source_has_warns(self, sources):
        with pytest.warns(GracerWarning, match="no source has both V and J genes for Rattus"):
            _expand([{"label": "Rattus norvegicus", "loci": ["IGH", "TRG"]}])

    def test_unknown_label_fails_with_suggestions_from_every_source(self, sources):
        with pytest.raises(DatabaseError) as exc:
            _expand(["Ovis aris", "rattus norvegicus", "Chondrichthye", "Lama glama"])
        message = str(exc.value)
        assert "'Ovis aris' (did you mean 'Ovis aries'?)" in message
        assert "(did you mean 'Rattus norvegicus'?)" in message
        assert "(did you mean 'Chondrichthyes'?)" in message
        assert "'Lama glama'\n" in message


class TestCombineAndAdd:
    def test_add_layers_the_request_over_the_installed_lockfile(self):
        installed = {
            "filters": {"exclude_partial": "none"},
            "gene_db": {
                "enabled": True,
                "species": [{"label": "Homo sapiens", "loci": ["IGH"], "version": "2026-01-01"}],
            },
            "build_info": {"hmm_sha256": "a" * 64},
        }
        cfg, _ = _resolve_config(
            "", ["vhh"], False, False, species=["Rattus norvegicus"], base=installed
        )
        assert [e["label"] for e in cfg["gene_db"]["species"]] == ["Homo sapiens", "Vicugna pacos"]
        # The installed entry keeps its own release, and its filters stay.
        assert cfg["gene_db"]["species"][0]["version"] == "2026-01-01"
        assert cfg["filters"] == {"exclude_partial": "none"}
        assert "build_info" not in cfg
        assert cfg["species"] == [{"label": "Rattus norvegicus"}]

    def test_add_with_loci_keeps_the_species_other_installed_loci(self):
        installed = {
            "gene_db": {"species": [{"label": "Ovis aries", "loci": ["IGK", "IGL"]}]},
            "v_quest": {"species": [{"label": "Ovis aries", "loci": ["IGH"]}]},
            "ogrdb": {"species": ["Ovis aries"]},
        }
        request = [{"label": "Ovis aries", "loci": ["IGL"]}]
        cfg, _ = _resolve_config("", None, False, False, species=request, base=installed)
        assert [e["loci"] for e in cfg["gene_db"]["species"]] == [["IGK"]]
        assert [e["loci"] for e in cfg["v_quest"]["species"]] == [["IGH"]]
        # A bare OGRDB entry stands for its IG loci, less the one taken over.
        assert [e["loci"] for e in cfg["ogrdb"]["species"]] == [["IGH", "IGK"]]
        assert cfg["species"] == request
        # A bare request still replaces the whole species.
        bare, _ = _resolve_config("", None, False, False, species=["Ovis aries"], base=installed)
        assert all(not bare[s]["species"] for s in ("gene_db", "v_quest", "ogrdb"))

    def test_add_with_loci_replaces_a_presets_entries_whole(self):
        # Within the request, --loci means only those loci, as in `db build`;
        # only what is installed keeps its other loci.
        installed = {"gene_db": {"species": [{"label": "Homo sapiens", "loci": ["TRB"]}]}}
        request = [{"label": "Homo sapiens", "loci": ["IGH"]}]
        cfg, _ = _resolve_config("", ["antibody"], False, False, species=request, base=installed)
        assert [e["loci"] for e in cfg["gene_db"]["species"]] == [["TRB"]]

    def test_add_with_only_custom_fasta_keeps_the_installed_request(self):
        installed = {
            "filters": {"exclude_partial": "none"},
            "gene_db": {"species": [{"label": "Homo sapiens", "loci": ["IGH"]}]},
        }
        cfg, _ = _resolve_config("", None, True, False, base=installed)
        assert [e["label"] for e in cfg["gene_db"]["species"]] == ["Homo sapiens"]
        assert cfg["filters"] == {"exclude_partial": "none"}

    def test_a_lockfile_alone_keeps_its_hashes_to_check(self, tmp_path):
        lock = tmp_path / "lock.yml"
        lock.write_text(
            yaml.dump({**_canonical({}, False), "build_info": {"hmm_sha256": "a" * 64}})
        )
        alone, _ = _resolve_config(str(lock), None, False, False)
        combined, _ = _resolve_config(str(lock), ["vhh"], False, False)
        assert alone["build_info"] == {"hmm_sha256": "a" * 64}
        assert "build_info" not in combined

    def test_presets_do_not_override_a_configs_filters(self, tmp_path):
        cfg = tmp_path / "c.yml"
        cfg.write_text("filters:\n  exclude_pseudogenes: false\ncustom_fasta: [a.fa]\n")
        merged, _ = _resolve_config(str(cfg), ["antibody"], False, False)
        assert merged["filters"] == {"exclude_pseudogenes": False}

    def test_two_ogrdb_versions_fail(self, tmp_path):
        a = tmp_path / "a.yml"
        a.write_text("ogrdb:\n  version: 3\n  species: [Homo sapiens]\n")
        with pytest.raises(DatabaseError, match="OGRDB takes one version per build"):
            _resolve_config(
                str(a),
                None,
                False,
                False,
                base={"ogrdb": {"version": 2, "species": ["Mus musculus"]}},
            )


class TestOneConfigFile:
    def test_a_request_replaces_the_files_own_source_section(self, tmp_path):
        cfg = tmp_path / "c.yml"
        cfg.write_text(
            "species:\n  - label: Ovis aries\n    source: v_quest\n"
            "ogrdb:\n  species: [Ovis aries, Homo sapiens]\n"
        )
        merged, _ = _resolve_config(str(cfg), None, False, False)
        # OGRDB is fetched first and would win over the requested source.
        assert [e["label"] for e in merged["ogrdb"]["species"]] == ["Homo sapiens"]
        assert merged["species"] == [{"label": "Ovis aries", "source": "v_quest"}]

    def test_a_block_version_covers_the_presets_entries(self, tmp_path):
        cfg = tmp_path / "c.yml"
        cfg.write_text(
            "presets: [antibody]\ngene_db:\n  version: '2024-01-01'\n"
            "  species:\n    - label: Felis catus\n      version: '2025-01-01'\n"
        )
        merged, _ = _resolve_config(str(cfg), None, False, False)
        versions = {e["label"]: e["version"] for e in merged["gene_db"]["species"]}
        assert versions["Homo sapiens"] == "2024-01-01"
        assert versions["Felis catus"] == "2025-01-01"  # its own wins

    def test_an_ogrdb_version_beside_presets_is_not_a_conflict(self, tmp_path):
        cfg = tmp_path / "c.yml"
        cfg.write_text("presets: [antibody]\nogrdb:\n  version: 3\n  species: [Mus musculus]\n")
        merged, _ = _resolve_config(str(cfg), None, False, False)
        assert merged["ogrdb"].get("version") == 3


class TestSetVersions:
    @pytest.mark.parametrize(
        "value, message",
        [
            ({"Human IGH": [1]}, "must be a positive integer"),
            ({"Human IGH": ".."}, "must be a positive integer"),
            ({"Human IGH": True}, "must be a positive integer"),
            ({"Human IGH": 0}, "must be a positive integer"),
            ([1], "must map germline set names"),
            ({}, "must map germline set names"),
            (None, "must map germline set names"),
        ],
    )
    def test_bad_set_versions_fail(self, value, message):
        from gracer.germline_db.builder.config import _validate_build_config

        entry = {"label": "Homo sapiens", "set_versions": value}
        with pytest.raises(DatabaseError, match=message):
            _validate_build_config({"ogrdb": {"species": [entry]}})

    def test_good_set_versions_pass(self):
        from gracer.germline_db.builder.config import _validate_build_config

        entry = {"label": "Homo sapiens", "set_versions": {"Human IGH": 3}}
        _validate_build_config({"ogrdb": {"species": [entry]}})


class TestStrains:
    def test_genedb_strains_become_imgt_strain_labels(self, tmp_path):
        """GENE-DB takes `strains:` as OGRDB does; IMGT files a strain's
        records under "Species_Strain"."""
        cfg = tmp_path / "c.yml"
        cfg.write_text(
            "gene_db:\n  species:\n    - label: Bos taurus\n      strains: [Holstein, Hereford]\n"
            "      loci: [IGH]\n"
        )
        merged, _ = _resolve_config(str(cfg), None, False, False)
        assert [(e["label"], e["loci"]) for e in merged["gene_db"]["species"]] == [
            ("Bos taurus_Holstein", ["IGH"]),
            ("Bos taurus_Hereford", ["IGH"]),
        ]

    @pytest.mark.parametrize("strains", [[], [""], 5, [3]])
    def test_bad_strains_fail(self, strains):
        from gracer.germline_db.builder.config import _validate_build_config

        with pytest.raises(DatabaseError, match="must be a strain name or a list"):
            _validate_build_config(
                {"gene_db": {"species": [{"label": "Bos taurus", "strains": strains}]}}
            )


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


# The installed test database's files, and their hashes.
_INSTALLED_HASHES = {"hmm_sha256": _sha("old hmm"), "database_sha256": _sha("old db")}


class TestRerunsAndAdds:
    """A rerun of the installed database's request needs no --force, and an
    identical result is not reinstalled."""

    @pytest.fixture
    def db(self, tmp_path, monkeypatch):
        from gracer.germline_db.builder import lockfile, pipeline

        db = tmp_path / "db"
        (db / "hmms").mkdir(parents=True)
        (db / "hmms" / "germline.hmm").write_text("old hmm")
        (db / "database.json").write_text("old db")
        (db / "build_info.yml").write_text(yaml.dump(_INSTALLED_HASHES))
        for module in (pipeline, lockfile):
            monkeypatch.setattr(module, "_DB_DIR", db)
        monkeypatch.setattr(pipeline, "_INSTALL_MARKER", db / ".install-incomplete")
        monkeypatch.setattr(pipeline, "_HMM_DIR", db / "hmms")
        monkeypatch.setattr(pipeline, "_HISTORY_DIR", db / "history")
        return db

    def _install_lock(self, db, presets):
        from gracer.germline_db.builder.config import _expand_presets

        lock = _canonical(_expand_presets(presets), False)
        lock["build_info"] = dict(_INSTALLED_HASHES)
        (db / _LOCKFILE_NAME).write_text(yaml.dump(lock))

    def test_preset_rerun_is_a_no_op_without_downloading(self, db, monkeypatch):
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])

        def no_fetch(*_args):
            raise AssertionError("nothing should be fetched")

        monkeypatch.setattr(pipeline, "_fetch_sources", no_fetch)
        lines: list[str] = []
        pipeline._build_database(presets=["antibody"], reporter=lines.append)
        assert any("Already installed" in line for line in lines)
        assert (db / "hmms" / "germline.hmm").read_text() == "old hmm"

    def test_a_damaged_database_is_rebuilt_by_a_rerun(self, db, monkeypatch):
        """A rerun matched the lockfile alone, so a truncated HMM file or a
        lost database.json was reported as "nothing to do"."""
        from gracer.exceptions import GracerWarning
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        (db / "database.json").unlink()
        self._stub_identical_build(monkeypatch)
        installed = []
        monkeypatch.setattr(pipeline, "_write_lockfile", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_build_igblast_dbs", lambda _tmp: None)
        monkeypatch.setattr(pipeline, "_install", lambda tmp: installed.append(tmp))
        monkeypatch.setattr(pipeline, "_keep_replaced_lockfile", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_forget_loaded_database", lambda: None)
        with pytest.warns(GracerWarning, match="do not match its lockfile"):
            pipeline._build_database(presets=["antibody"], reporter=lambda _line: None)
        # Installed, though the rebuild has the lockfile's hashes.
        assert installed

    def test_an_edited_hmm_file_is_not_a_rerun(self, db):
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        assert pipeline._installed_intact(pipeline._installed_lockfile())
        (db / "hmms" / "germline.hmm").write_text("old hm")
        assert not pipeline._installed_intact(pipeline._installed_lockfile())

    @pytest.mark.parametrize("damage", ["[unclosed\n", "- a list\n"])
    @pytest.mark.parametrize("damaged", [_LOCKFILE_NAME, "build_info.yml"])
    def test_damaged_metadata_is_an_error_not_a_traceback(self, db, tmp_path, damage, damaged):
        """db info and export-lock raised yaml or attribute errors."""
        from gracer.germline_db.builder import lockfile, pipeline

        self._install_lock(db, ["antibody"])
        (db / damaged).write_text(damage)
        with pytest.raises(DatabaseError, match="installed"):
            pipeline.get_database_info()
        if damaged == _LOCKFILE_NAME:
            with pytest.raises(DatabaseError, match="installed lockfile"):
                lockfile.export_lockfile(tmp_path / "out.yml")

    def test_a_full_disk_is_an_error_not_a_traceback(self, db, monkeypatch):
        import errno

        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])

        def full(*_args):
            raise OSError(errno.ENOSPC, "No space left on device", "/tmp/x/fasta/a.fasta")

        monkeypatch.setattr(pipeline, "_fetch_sources", full)
        monkeypatch.setattr(pipeline, "expand_species", lambda *_a: None)
        with pytest.raises(DatabaseError, match="ran out of disk space"):
            pipeline._build_database(presets=["tcr"], force=True, reporter=lambda _l: None)
        assert (db / "hmms" / "germline.hmm").read_text() == "old hmm"

    def test_an_unreadable_custom_fasta_is_an_error(self, tmp_path):
        import os

        from gracer.germline_db.builder.steps import _plan_sources

        if os.geteuid() == 0:
            pytest.skip("root reads through permission bits")
        fasta = tmp_path / "x.fasta"
        fasta.write_text(">a\nA\n")
        fasta.chmod(0)
        cfg, base = _resolve_config("", None, True, False)
        with pytest.raises(DatabaseError, match="cannot read custom_fasta"):
            _plan_sources(cfg, base, [str(fasta)], False)

    def test_a_rerun_needs_neither_the_lock_nor_write_access(self, db):
        # Job-array reruns used to fight over the lock, and a read-only
        # database (a container as another user) failed outright.
        import os

        from gracer.germline_db.builder import pipeline

        if os.geteuid() == 0:
            pytest.skip("root writes through permission bits")
        self._install_lock(db, ["antibody"])
        lines: list[str] = []
        with pipeline._exclusive_build():  # another build's lock, held
            db.chmod(0o500)
            try:
                pipeline._build_database(presets=["antibody"], reporter=lines.append)
            finally:
                db.chmod(0o700)
        assert any("Already installed" in line for line in lines)

    def test_a_marker_sends_a_rerun_through_the_lock(self, db, monkeypatch):
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        (db / ".install-incomplete").write_text("")
        locked: list[bool] = []
        real = pipeline._exclusive_build

        def watched():
            locked.append(True)
            return real()

        monkeypatch.setattr(pipeline, "_exclusive_build", watched)
        pipeline._build_database(presets=["antibody"], reporter=lambda _line: None)
        assert locked == [True]

    def test_a_lockfile_with_custom_fasta_is_not_a_rerun(self, db, tmp_path):
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        fasta = tmp_path / "extra.fasta"
        fasta.write_text(">x\nA\n")
        with pytest.raises(DatabaseError, match="already installed"):
            pipeline._build_database(
                build_config=str(db / _LOCKFILE_NAME),
                cli_custom_fasta=[str(fasta)],
                reporter=lambda _line: None,
            )
        cfg, _ = _resolve_config(str(db / _LOCKFILE_NAME), None, True, False)
        assert "build_info" not in cfg  # no stale hashes to fail a --force build

    def test_a_different_request_still_needs_force_or_add(self, db):
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        with pytest.raises(DatabaseError, match="gracer db add"):
            pipeline._build_database(presets=["tcr"])

    def _stub_identical_build(self, monkeypatch):
        from gracer.germline_db.builder import pipeline

        for name in ("_plan_sources", "_fetch_sources", "_build_hmms", "_check_reproduces"):
            monkeypatch.setattr(pipeline, name, lambda *_args: None)
        monkeypatch.setattr(pipeline, "expand_species", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_summarise", lambda *_args: [])
        monkeypatch.setattr(
            pipeline,
            "_hash_build",
            lambda _tmp: dict(_INSTALLED_HASHES),
        )

    def test_force_reinstalls_an_identical_build(self, db, monkeypatch):
        """docs/igblast.md: rebuilding with --force once makeblastdb is on PATH
        is how a database gets its BLAST databases; skipping the identical
        install would leave them out."""
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        self._stub_identical_build(monkeypatch)
        installed = []
        monkeypatch.setattr(pipeline, "_write_lockfile", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_build_igblast_dbs", lambda _tmp: None)
        monkeypatch.setattr(pipeline, "_install", lambda tmp: installed.append(tmp))
        monkeypatch.setattr(pipeline, "_keep_replaced_lockfile", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_forget_loaded_database", lambda: None)
        pipeline._build_database(presets=["antibody"], force=True)
        assert installed

    @pytest.mark.parametrize("outcome", ["swapped", "flagged", "kept"])
    def test_an_install_error_is_reported_by_what_it_left(self, db, monkeypatch, outcome):
        """ "The previous database was kept." was said of every OSError from
        the install, including one from cleaning up after a completed swap."""
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        self._stub_identical_build(monkeypatch)
        new = {"hmm_sha256": "c" * 64, "database_sha256": "d" * 64}
        monkeypatch.setattr(pipeline, "_hash_build", lambda _tmp: dict(new))
        for name in ("_write_lockfile", "_build_igblast_dbs", "_keep_replaced_lockfile"):
            monkeypatch.setattr(pipeline, name, lambda *_a: None)
        monkeypatch.setattr(pipeline, "_forget_loaded_database", lambda: None)

        def install(_tmp):
            if outcome == "swapped":
                lock = yaml.safe_load((db / _LOCKFILE_NAME).read_text())
                (db / _LOCKFILE_NAME).write_text(yaml.dump({**lock, "build_info": new}))
            elif outcome == "flagged":
                (db / ".install-incomplete").write_text("")
            raise OSError(5, "I/O error")

        monkeypatch.setattr(pipeline, "_install", install)
        build = lambda: pipeline._build_database(  # noqa: E731
            presets=["antibody"], force=True, reporter=lambda _l: None
        )
        if outcome == "swapped":
            with pytest.warns(GracerWarning, match="installed the new database.*clean up"):
                build()
        else:
            message = (
                "refused until the next" if outcome == "flagged" else "previous database was kept"
            )
            with pytest.raises(DatabaseError, match=message):
                build()

    def test_identical_build_is_not_reinstalled(self, db, monkeypatch):
        from gracer.germline_db.builder import pipeline

        self._install_lock(db, ["antibody"])
        for name in ("_plan_sources", "_fetch_sources", "_build_hmms", "_check_reproduces"):
            monkeypatch.setattr(pipeline, name, lambda *_args: None)
        monkeypatch.setattr(pipeline, "expand_species", lambda *_args: None)
        monkeypatch.setattr(pipeline, "_summarise", lambda *_args: [])
        monkeypatch.setattr(
            pipeline,
            "_hash_build",
            lambda _tmp: dict(_INSTALLED_HASHES),
        )

        def no_install(*_args):
            raise AssertionError("an identical build must not be installed")

        monkeypatch.setattr(pipeline, "_install", no_install)
        lines: list[str] = []
        pipeline._build_database(presets=["tcr"], add=True, reporter=lines.append)
        assert any("is this build" in line for line in lines)


def test_summary_counts_alleles_per_species_and_locus(tmp_path):
    from gracer.germline_db.builder.steps import _Fetched, _summarise

    (tmp_path / "alignments").mkdir()
    (tmp_path / "alignments" / "database.json").write_text(
        json.dumps(
            {
                "V": {
                    "H": {"Ovis aries": {"IGHV1*01": "", "IGHV2*01": ""}},
                    "K": {"Ovis aries": {"IGKV1*01": ""}},
                },
                "J": {"H": {"Ovis aries": {"IGHJ1*01": ""}}},
                "D": {
                    "H": {"Ovis aries": {"IGHD1*01_f1": "", "IGHD1*01_rf2": "", "IGHD2*01_f1": ""}}
                },
            }
        )
    )
    fetched = _Fetched(
        [],
        {},
        [],
        {("Ovis_aries", "H"): ["V-QUEST", "custom FASTA"], ("Ovis_aries", "K"): ["GENE-DB"]},
    )
    rows = _summarise(tmp_path, fetched)
    assert rows == [
        {
            "species": "Ovis aries",
            "locus": "IGH",
            "source": "V-QUEST + custom FASTA",
            "V": 2,
            "J": 1,
            "D": 2,
        },
        {"species": "Ovis aries", "locus": "IGK", "source": "GENE-DB", "V": 1, "J": 0, "D": 0},
    ]


def test_summary_notes_congeners_sharing_a_locus():
    """`db add` makes it easy to pile up close species, which split the
    species column between them; the summary says so."""
    from gracer.germline_db.builder._common import _reporting
    from gracer.germline_db.builder.steps import _report_summary

    rows = [
        {"species": s, "locus": locus, "source": "GENE-DB", "V": 1, "J": 1, "D": 0}
        for s, locus in (
            ("Macaca mulatta", "IGH"),
            ("Macaca fascicularis", "IGH"),
            ("Macaca mulatta", "IGK"),
            ("Homo sapiens", "IGH"),
        )
    ]
    lines: list[str] = []
    with _reporting(lines.append):
        _report_summary(rows)
    notes = [line for line in lines if "Note:" in line]
    assert len(notes) == 1
    assert "Macaca mulatta and Macaca fascicularis both supply IGH" in notes[0]


def test_a_release_is_named_once_per_build():
    """Resolving species and fetching both resolve a release; the build
    named it twice."""
    from gracer.germline_db.builder._common import _report_once, _reporting

    lines: list[str] = []
    with _reporting(lines.append):
        _report_once("  V-QUEST release: x")
        _report_once("  V-QUEST release: x")
    with _reporting(lines.append):
        _report_once("  V-QUEST release: x")
    assert lines == ["  V-QUEST release: x"] * 2


class TestCli:
    def test_loci_without_species_fails(self):
        result = runner.invoke(app, ["db", "build", "--preset", "antibody", "--loci", "IGH"])
        assert result.exit_code != 0
        assert "--loci and --source apply to --species" in result.output

    def test_species_options_reach_the_api(self, monkeypatch):
        from gracer.germline_db.builder import pipeline

        seen = {}
        monkeypatch.setattr(pipeline, "build_database", lambda **kw: seen.update(kw))
        result = runner.invoke(
            app,
            [
                "db",
                "add",
                "--species",
                "Macaca mulatta",
                "--species",
                "Ovis aries",
                "--loci",
                "igh,igk",
                "--loci",
                "IGL",
                "--source",
                "ogrdb",
            ],
        )
        assert result.exit_code == 0, result.output
        assert seen["add"] is True
        assert seen["species"] == [
            {"label": label, "loci": ["IGH", "IGK", "IGL"], "source": "ogrdb"}
            for label in ("Macaca mulatta", "Ovis aries")
        ]


@pytest.mark.parametrize(
    "content, message",
    [
        (b"presets: [antibody\n", "is not valid YAML"),
        (b"\xff\xfepresets: [antibody]\n", "is not UTF-8 text"),
        (b"presets: [antibody]\n---\npresets: [tcr]\n", "but found another document"),
        # YAML keeps the last, so this built TCR alone without a word.
        (b"presets: [antibody]\npresets: [tcr]\n", r"key 'presets' \(line 2\) twice"),
        (b"gene_db:\n  species:\n    - label: Bos taurus\n      label: Ovis aries\n", "'label'"),
    ],
    ids=["syntax", "utf16", "two_documents", "repeated_key", "repeated_nested_key"],
)
def test_a_broken_config_fails_with_a_message(tmp_path, content, message):
    """Each was a traceback from yaml or the codec."""
    path = tmp_path / "c.yml"
    path.write_bytes(content)
    with pytest.raises(DatabaseError, match=message):
        _resolve_config(str(path), None, False, False)


@pytest.mark.parametrize(
    "build_info, message",
    [("abc", "build_info must be a mapping"), ({"hmm_sha256": [1]}, "build_info.hmm_sha256")],
)
def test_a_bad_build_info_fails_before_the_build(build_info, message):
    """It was read only after a whole build, and a string crashed there."""
    from gracer.germline_db.builder.config import _validate_build_config

    cfg = {"gene_db": {"species": ["Homo sapiens"]}, "build_info": build_info}
    with pytest.raises(DatabaseError, match=message):
        _validate_build_config(cfg)


@pytest.mark.parametrize("entry", [{"path": 123}, {"path": "a.fa", "sha256": 5}])
def test_a_custom_fasta_path_or_hash_that_is_not_a_string_fails(entry):
    """path: 123 is a number in YAML; it was a TypeError traceback."""
    from gracer.germline_db.builder.config import _validate_build_config

    with pytest.raises(DatabaseError, match="must be a string"):
        _validate_build_config({"custom_fasta": [entry]})


def test_an_ogrdb_entry_asking_for_tcr_loci_fails_validation():
    """It passed, OGRDB was fetched, and the build failed late saying no
    V-REGION survived."""
    from gracer.germline_db.builder.config import _validate_build_config

    entry = {"label": "Homo sapiens", "loci": ["IGH", "TRB"]}
    with pytest.raises(DatabaseError, match="ogrdb carries IG germline sets only.*TRB"):
        _validate_build_config({"ogrdb": {"species": [entry]}})


def test_a_request_no_source_supplies_says_so_not_config_keys(sources):
    """The error named ogrdb.species and the like, which a --species user
    never wrote; the warning before it says which locus no source has."""
    from gracer.germline_db.builder.expand import expand_species
    from gracer.germline_db.builder.steps import _plan_sources

    cfg, base = _resolve_config(
        "", None, False, False, species=[{"label": "Rattus norvegicus", "loci": ["TRG"]}]
    )
    with pytest.warns(GracerWarning, match="no source has both V and J"):
        expand_species(cfg, False)
    with pytest.raises(DatabaseError, match="nothing to build") as caught:
        _plan_sources(cfg, base, [], False)
    assert "ogrdb.species" not in str(caught.value)


def test_an_unknown_label_in_a_vquest_group_names_the_group(sources, monkeypatch):
    """A build's contents list a group's species by name, but only the group
    is a label; asking for the species said no source carries it."""
    from gracer.germline_db.sources import vquest

    def group_v(_release, group, _kind, prefix):
        assert group == "Chondrichthyes" and prefix == "IGHV"
        return ">M1|IGHV1S1*01|Ginglyomostoma cirratum|(F)|V-REGION|\nQV\n"

    monkeypatch.setattr(vquest, "_download_fasta", group_v)
    with pytest.raises(
        DatabaseError, match="'Ginglymostoma cirratum' is in the V-QUEST group 'Chondrichthyes'"
    ):
        _expand(["Ginglymostoma cirratum"])


def test_printed_rebuild_commands_quote_a_path_with_a_space(tmp_path):
    """Copied from the message, the command split the path at the space."""
    import shlex

    from gracer.germline_db.builder.config import interrupted_install_message
    from gracer.runner.notices import _db_version_message

    db = tmp_path / "my db"
    db.mkdir()
    (db / "build_info.yml").write_text("gracer_version: 0.1.0\n")
    quoted = shlex.quote(str(db / "gracer-build.lock.yml"))
    assert f"--build-config {quoted} --force" in interrupted_install_message(db)
    message = _db_version_message(db)
    assert message is not None and f"--build-config {quoted} --force" in message


@pytest.mark.parametrize("user_filter, shown", [("", 2), ("ignore", 0)])
def test_a_repeated_build_warning_is_shown_each_time(user_filter, shown):
    """Python shows a warning once per message per process by default, so a
    second build in a notebook with the same problem said nothing. A filter
    the caller sets still wins. A fresh interpreter, out of pytest's own."""
    import subprocess
    import sys

    code = (
        "import warnings\n"
        + (f"warnings.filterwarnings({user_filter!r})\n" if user_filter else "")
        + "from gracer.germline_db.builder._common import _warn\n"
        "for _ in range(2):\n"
        "    _warn('the same problem')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stderr.count("the same problem") == shown


def test_a_misspelt_build_info_key_is_refused():
    """hmm_sha265 was read as no hash, and the rebuild checked against nothing."""
    from gracer.germline_db.builder.config import _validate_build_config

    cfg = {"gene_db": {"species": ["Homo sapiens"]}, "build_info": {"hmm_sha265": "a" * 64}}
    with pytest.raises(DatabaseError, match="unknown key 'hmm_sha265'.*Did you mean 'hmm_sha256'"):
        _validate_build_config(cfg)


def test_a_build_info_without_hashes_says_nothing_was_checked():
    from gracer.germline_db.builder.lockfile import _check_reproduces

    with pytest.warns(GracerWarning, match="could not be checked"):
        _check_reproduces(
            {"build_info": {"gracer_version": "1.0.0"}}, {"gracer_version": "1.0.0"}, False
        )
