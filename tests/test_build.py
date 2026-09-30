"""Tests for the build pipeline: OGRDB, GENE-DB, and V-QUEST sources."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from gracer.build_database.fetch_genedb import (
    _accumulate_buckets,
    _write_buckets,
    normalise_species,
)
from gracer.build_database.fetch_ogrdb import (
    _expand_species_items,
    _make_header,
    _parse_species_item,
    _translate,
    _translate_gapped_nt,
    validate_species,
    write_fastas,
)
from gracer.cli import app
from gracer.paths import DB_DIR, GERMLINE_JSON, HMM_DIR
from gracer.build_database.pipeline import VALID_PRESETS, _expand_presets

runner = CliRunner()


# ── Synthetic FASTA helpers ───────────────────────────────────────────────────


def _make_v_seq() -> str:
    """108 AA V-gene sequence with C at IMGT positions 23 (idx 22) and 104 (idx 103)."""
    seq = ["A"] * 108
    seq[22] = "C"
    seq[103] = "C"
    return "".join(seq)


def _make_j_seq() -> str:
    """14 AA J-gene sequence (right-justified to 20 by format_j_genes)."""
    return "WGQGTLVTVSSATK"


def _imgt_header(accession: str, allele: str, species: str, region: str) -> str:
    """Build a 15-field IMGT pipe-separated FASTA header."""
    return "|".join(
        [
            accession,
            allele,
            species,
            "F",
            region,
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            " ",
            " ",
        ]
    )


def _write_synthetic_fastas(
    output_dir: Path, species_key: str, chain: str, species_label: str
) -> None:
    """Write minimal V and J FASTA files suitable for format_alignments.main."""
    fasta_dir = output_dir / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    v_header = _imgt_header("X12345", f"IG{chain}V1-1*01", species_label, "V-REGION")
    (fasta_dir / f"{species_key}_{chain}V.fasta").write_text(
        f">{v_header}\n{_make_v_seq()}\n"
    )

    j_header = _imgt_header("X67890", f"IG{chain}J1*01", species_label, "J-REGION")
    (fasta_dir / f"{species_key}_{chain}J.fasta").write_text(
        f">{j_header}\n{_make_j_seq()}\n"
    )


# ── fetch_ogrdb pure-function unit tests ─────────────────────────────────────


class TestTranslateGappedNt:
    def test_simple_codon(self):
        assert _translate_gapped_nt("ATG") == "M"

    def test_gap_codon_becomes_dot(self):
        assert _translate_gapped_nt("...") == "."

    def test_mixed_gap_and_real(self):
        assert _translate_gapped_nt("ATG...TTT") == "M.F"

    def test_stop_codon_truncates(self):
        assert _translate_gapped_nt("ATGTAATTT") == "M"

    def test_frame_offset(self):
        # frame=1 skips the first nucleotide: CATG → ATG = M
        assert _translate_gapped_nt("XATG", frame=1) == "M"


class TestTranslate:
    def test_basic(self):
        assert _translate("ATGTTT") == "MF"

    def test_strips_dashes(self):
        assert _translate("ATG-TTT") == "MF"

    def test_strips_dots(self):
        assert _translate("ATG.TTT") == "MF"

    def test_stop_truncates(self):
        assert _translate("ATGTAATTT") == "M"

    def test_frame_offset(self):
        # frame=1 skips first base: XATGTTT → ATGTTT = MF
        assert _translate("XATGTTT", frame=1) == "MF"


class TestMakeHeader:
    def test_v_functional(self):
        h = _make_header("IGHV1-2*01", "Homo sapiens", "V", True)
        assert "|IGHV1-2*01|" in h
        assert "|Homo sapiens|" in h
        assert "|F|" in h
        assert "|V-REGION|" in h

    def test_j_orf(self):
        h = _make_header("IGHJ1*01", "Mus musculus", "J", False)
        assert "|ORF|" in h
        assert "|J-REGION|" in h

    def test_c_region(self):
        h = _make_header("IGHC*01", "Homo sapiens", "C", True)
        assert "|C|" in h


class TestParseSpeciesItem:
    def test_string_item(self):
        label, strain = _parse_species_item("Homo sapiens")
        assert label == "Homo sapiens"
        assert strain is None

    def test_dict_without_strain(self):
        label, strain = _parse_species_item({"label": "Mus musculus"})
        assert label == "Mus musculus"
        assert strain is None

    def test_dict_with_strain(self):
        label, strain = _parse_species_item(
            {"label": "Mus musculus", "strains": "C57BL/6"}
        )
        assert label == "Mus musculus"
        assert strain == "C57BL/6"


class TestExpandSpeciesItems:
    def test_string_item_becomes_label_dict(self):
        result = _expand_species_items(["Homo sapiens"])
        assert result == [{"label": "Homo sapiens"}]

    def test_list_strains_expanded(self):
        result = _expand_species_items(
            [{"label": "Mus musculus", "strains": ["C57BL/6", "BALB/c"]}]
        )
        assert result == [
            {"label": "Mus musculus", "strains": "C57BL/6"},
            {"label": "Mus musculus", "strains": "BALB/c"},
        ]

    def test_scalar_strains_coerced_to_list(self):
        result = _expand_species_items(
            [{"label": "Mus musculus", "strains": "C57BL/6"}]
        )
        assert result == [{"label": "Mus musculus", "strains": "C57BL/6"}]

    def test_no_strains_passthrough(self):
        result = _expand_species_items([{"label": "Homo sapiens"}])
        assert result == [{"label": "Homo sapiens"}]


class TestValidateSpecies:
    def test_valid_species(self):
        validate_species(["Homo sapiens", "Mus musculus", "Macaca mulatta"])

    def test_unknown_species_raises(self):
        with pytest.raises(ValueError, match="Unknown species"):
            validate_species(["Canis lupus"])


class TestWriteFastas:
    def test_creates_fasta_files(self, tmp_path):
        buckets = {
            ("Homo_sapiens", "H", "V"): [
                (_make_header("IGHV1-2*01", "Homo sapiens", "V", True), "MKVS")
            ],
            ("Homo_sapiens", "H", "J"): [
                (_make_header("IGHJ1*01", "Homo sapiens", "J", True), "WGQGT")
            ],
        }
        written = write_fastas(buckets, output_dir=tmp_path)
        fasta_dir = tmp_path / "fasta"
        assert "Homo_sapiens" in written
        assert (fasta_dir / "Homo_sapiens_HV.fasta").exists()
        assert (fasta_dir / "Homo_sapiens_HJ.fasta").exists()

    def test_returns_written_species_set(self, tmp_path):
        buckets = {("Mus_musculus", "H", "V"): [("hdr", "SEQ")]}
        assert write_fastas(buckets, output_dir=tmp_path) == {"Mus_musculus"}

    def test_appends_to_existing_file(self, tmp_path):
        buckets1 = {("Homo_sapiens", "H", "V"): [("h1", "SEQ1")]}
        buckets2 = {("Homo_sapiens", "H", "V"): [("h2", "SEQ2")]}
        write_fastas(buckets1, output_dir=tmp_path)
        write_fastas(buckets2, output_dir=tmp_path)
        content = (tmp_path / "fasta" / "Homo_sapiens_HV.fasta").read_text()
        assert "SEQ1" in content
        assert "SEQ2" in content


# ── fetch_genedb pure-function unit tests ─────────────────────────────────────


class TestNormaliseSpecies:
    def test_known_species(self):
        assert normalise_species("Homo sapiens") == "Homo_sapiens"
        assert normalise_species("Rattus norvegicus") == "Rattus_norvegicus"
        assert normalise_species("Oryctolagus cuniculus") == "Oryctolagus_cuniculus"

    def test_unknown_species_returns_none(self):
        assert normalise_species("Felis catus") is None

    def test_breed_suffix_stripped(self):
        # "Mus musculus_C57BL6" → rsplit("_",1)[0] = "Mus musculus" → "Mus_musculus"
        assert normalise_species("Mus musculus_C57BL6") == "Mus_musculus"

    def test_strips_whitespace(self):
        assert normalise_species("  Homo sapiens  ") == "Homo_sapiens"


def _split_and_write(nt_fasta_text, label_chains=None, output_dir=None):
    """Parse, translate and write per-species/chain FASTA files, as
    fetch_genedb.main does for each release."""
    buckets = {}
    _accumulate_buckets(nt_fasta_text, label_chains, buckets, None)
    _write_buckets(buckets, output_dir, None, None)


class TestSplitAndWrite:
    # NT sequences: V uses gapped NT (IMGT-style), J uses plain NT with codon_start=1 (field 7)
    _FASTA = (
        ">X12345|IGHV1-1*01|Rattus norvegicus|F|V-REGION|||||||||| | \n"
        + "ATG" * 10
        + "\n"
        ">X67890|IGHJ1*01|Rattus norvegicus|F|J-REGION||||||1||||| | \n"
        "TGGGGTCAGGGCACCCTGGTCACC\n"
    )

    def test_writes_fasta_files(self, tmp_path):
        _split_and_write(self._FASTA, output_dir=tmp_path)
        outdir = tmp_path / "fasta"
        assert len(list(outdir.glob("*.fasta"))) > 0

    def test_correct_species_in_filename(self, tmp_path):
        _split_and_write(self._FASTA, output_dir=tmp_path)
        outdir = tmp_path / "fasta"
        names = {f.name for f in outdir.glob("*.fasta")}
        assert any("Rattus_norvegicus" in n for n in names)

    def test_species_filter_includes(self, tmp_path):
        _split_and_write(
            self._FASTA, label_chains={"Rattus norvegicus": None}, output_dir=tmp_path
        )
        outdir = tmp_path / "fasta"
        assert any("Rattus_norvegicus" in f.name for f in outdir.glob("*.fasta"))

    def test_species_filter_excludes(self, tmp_path):
        _split_and_write(
            self._FASTA, label_chains={"Homo sapiens": None}, output_dir=tmp_path
        )
        outdir = tmp_path / "fasta"
        assert not any("Rattus_norvegicus" in f.name for f in outdir.glob("*.fasta"))


class TestFetchGenedbMainReturnShape:
    """Guard the contract that `fetch_genedb.main` preserves optional per-entry
    fields (notably ``loci``) in its returned resolved entries.

    Dropping ``loci`` here silently corrupts the resolved lockfile: a
    TCR-only Homo sapiens gene_db entry loses its ``loci`` field, and on
    rebuild the OGRDB dedup then drops it entirely (because OGRDB already
    covers Homo sapiens IG), producing a different HMM database.
    """

    @pytest.fixture(autouse=True)
    def _stub_network(self, monkeypatch):
        from gracer.build_database import fetch_genedb

        monkeypatch.setattr(
            fetch_genedb, "resolve_release", lambda v: "2026-05-11_stub"
        )
        monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: "")
        monkeypatch.setattr(fetch_genedb, "_accumulate_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_genedb, "_write_buckets", lambda *a, **k: None)

    def test_preserves_loci_field(self, tmp_path):
        from gracer.build_database import fetch_genedb

        out = fetch_genedb.main(
            species=[
                {"label": "Homo sapiens",
                 "loci": ["TRA", "TRB", "TRG", "TRD"],
                 "version": "latest"}
            ],
            output_dir=tmp_path,
        )
        assert out == [
            {"label": "Homo sapiens",
             "loci": ["TRA", "TRB", "TRG", "TRD"],
             "version": "2026-05-11"}
        ]

    def test_rewrites_version_to_resolved_date(self, tmp_path):
        from gracer.build_database import fetch_genedb

        out = fetch_genedb.main(
            species=[{"label": "Vicugna pacos", "version": "latest"}],
            output_dir=tmp_path,
        )
        assert out[0]["version"] == "2026-05-11"

    def test_string_species_becomes_label_dict(self, tmp_path):
        from gracer.build_database import fetch_genedb

        out = fetch_genedb.main(species=["Mus musculus"], output_dir=tmp_path)
        assert out == [{"label": "Mus musculus", "version": "2026-05-11"}]


def test_archive_listing_is_fetched_once_per_process():
    """Every build lists the archive, even a pinned one; unauthenticated GitHub
    API calls are limited to 60 an hour, so the listing must be cached."""
    from unittest import mock
    from gracer.build_database import _http

    resp = mock.Mock(json=lambda: [{"name": "2026-05-11_x", "type": "dir"}])
    # mock.patch.object, not monkeypatch: monkeypatch's undo leaves the bound
    # method set on the instance, shadowing later patches of requests.Session.get.
    with mock.patch.object(_http.session, "get", return_value=resp) as get:
        # A URL no build uses, so the real cached listings are left alone.
        url = "https://api.github.com/repos/example/cache-test/contents"
        assert _http.list_archive_dirs(url) == ("2026-05-11_x",)
        assert _http.list_archive_dirs(url) == ("2026-05-11_x",)
    assert get.call_count == 1


# ── fetch_vquest pure-function unit tests ────────────────────────────────────


class TestResolveRelease:
    """Guard the pin-form contract: `latest`, IMGT release string, or
    archive date must all resolve to the same release, and unknown pins
    raise ValueError.
    """

    _SAMPLE = [
        ("2026-08-17", "202631-1", "2026-08-17_VQUEST_202631-1"),
        ("2026-08-10", "202630-2", "2026-08-10_VQUEST_202630-2"),
    ]

    @pytest.fixture(autouse=True)
    def _stub_list(self, monkeypatch):
        from gracer.build_database import fetch_vquest

        monkeypatch.setattr(
            fetch_vquest, "list_releases", lambda: sorted(self._SAMPLE)
        )

    def test_latest_picks_newest(self):
        from gracer.build_database import fetch_vquest

        assert fetch_vquest.resolve_release(None) == (
            "2026-08-17_VQUEST_202631-1", "202631-1",
        )
        assert fetch_vquest.resolve_release("latest") == (
            "2026-08-17_VQUEST_202631-1", "202631-1",
        )

    def test_pin_by_imgt_release(self):
        from gracer.build_database import fetch_vquest

        assert fetch_vquest.resolve_release("202630-2") == (
            "2026-08-10_VQUEST_202630-2", "202630-2",
        )

    def test_pin_by_archive_date(self):
        from gracer.build_database import fetch_vquest

        assert fetch_vquest.resolve_release("2026-08-10") == (
            "2026-08-10_VQUEST_202630-2", "202630-2",
        )

    def test_unknown_pin_raises(self):
        from gracer.build_database import fetch_vquest

        with pytest.raises(ValueError, match="No V-QUEST release found"):
            fetch_vquest.resolve_release("9999-01-01")


class TestFetchVquestMainReturnShape:
    """Guard that ``fetch_vquest.main`` rewrites ``version`` to the canonical
    IMGT release string regardless of input pin form, and accepts bare-string
    species items for parity with ``fetch_genedb.main``.
    """

    @pytest.fixture(autouse=True)
    def _stub_network(self, monkeypatch):
        from gracer.build_database import fetch_vquest

        monkeypatch.setattr(
            fetch_vquest, "resolve_release",
            lambda v: ("2026-08-17_VQUEST_202631-1", "202631-1"),
        )
        monkeypatch.setattr(
            fetch_vquest, "_download_fasta",
            lambda *a, **k: ">stub|IGHV1*01|Chondrichthyes|F|V-REGION\nACGT\n",
        )
        monkeypatch.setattr(fetch_vquest, "_accumulate_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_vquest, "_write_buckets", lambda *a, **k: None)

    def test_version_rewritten_to_canonical_imgt_string(self, tmp_path):
        from gracer.build_database import fetch_vquest

        for pin in ("latest", "202631-1", "2026-08-17"):
            resolved, _ = fetch_vquest.main(
                species=[{"label": "Chondrichthyes", "loci": ["IGH"], "version": pin}],
                output_dir=tmp_path,
            )
            assert resolved == [{"label": "Chondrichthyes", "version": "202631-1"}]

    def test_string_species_becomes_label_dict(self, tmp_path):
        from gracer.build_database import fetch_vquest

        resolved, _ = fetch_vquest.main(
            species=["Chondrichthyes"], output_dir=tmp_path,
        )
        assert resolved == [{"label": "Chondrichthyes", "version": "202631-1"}]


# ── Preset expansion tests ────────────────────────────────────────────────────


class TestExpandPresets:
    def test_valid_presets_registered(self):
        assert set(VALID_PRESETS) == {"antibody", "tcr", "vhh", "vnar"}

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
        assert labels == ["Homo sapiens", "Mus musculus"]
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
        assert cfg["gene_db"]["species"] == [
            {"label": "Vicugna pacos", "loci": ["IGH"]}
        ]

    def test_vnar_preset_uses_v_quest_only(self):
        cfg = _expand_presets(["vnar"])
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"] == {"enabled": False}
        assert cfg["v_quest"]["enabled"] is True
        assert cfg["v_quest"]["species"] == [
            {"label": "Chondrichthyes", "loci": ["IGH"]}
        ]

    def test_combined_presets_merge(self):
        cfg = _expand_presets(["antibody", "tcr", "vhh", "vnar"])
        assert cfg["ogrdb"] == {"enabled": False}
        assert cfg["gene_db"]["enabled"] is True
        assert cfg["v_quest"]["enabled"] is True
        # antibody (human, mouse) + tcr (human, mouse) + vhh (alpaca) = 5
        assert len(cfg["gene_db"]["species"]) == 5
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
# These tests make real HTTP requests and modify the installed germlines/HMMs.
# Run after `pip install` when a build has not yet been performed, or with
# --force to trigger a fresh download.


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
        "gene_db": {"enabled": True, "version": "latest", "species": ["Oryctolagus cuniculus"]},
    }
    p = tmp_path / "build_config.yml"
    p.write_text(yaml.dump(cfg))
    return p


def test_build_with_ogrdb(tmp_path):
    """Download Homo sapiens germlines from OGRDB and verify FASTA output."""
    from gracer.build_database.fetch_ogrdb import main as ogrdb_main

    written, _ = ogrdb_main(
        species=["Homo sapiens"], version="latest", output_dir=tmp_path
    )

    fasta_dir = tmp_path / "fasta"
    assert "Homo_sapiens" in written
    assert (fasta_dir / "Homo_sapiens_HV.fasta").exists()
    assert (fasta_dir / "Homo_sapiens_HJ.fasta").exists()
    assert "IGHV" in (fasta_dir / "Homo_sapiens_HV.fasta").read_text()


def test_build_with_genedb(tmp_path):
    """Download Oryctolagus cuniculus germlines from GENE-DB and verify FASTA output."""
    from gracer.build_database.fetch_genedb import main as genedb_main

    genedb_main(
        species=[{"label": "Oryctolagus cuniculus", "version": "latest"}],
        output_dir=tmp_path,
    )

    fasta_dir = tmp_path / "fasta"
    assert (fasta_dir / "Oryctolagus_cuniculus_HV.fasta").exists()
    assert (fasta_dir / "Oryctolagus_cuniculus_HJ.fasta").exists()
    assert "IGHV" in (fasta_dir / "Oryctolagus_cuniculus_HV.fasta").read_text()


def test_build_with_vquest(tmp_path):
    """Download Chondrichthyes IGH from the vquest-releases archive."""
    from gracer.build_database.fetch_vquest import main as vquest_main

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


@pytest.mark.usefixtures("preserve_test_database")
def test_cli_build_with_ogrdb(tmp_path):
    """Full CLI build from OGRDB: verify database.json and HMM database are installed."""
    config = _ogrdb_config(tmp_path)
    result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])
    assert result.exit_code == 0, result.output

    germlines = json.loads(
        (GERMLINE_JSON).read_text()
    )
    assert "Homo sapiens" in germlines["V"]["H"]
    assert (
        HMM_DIR / "germline.hmm"
    ).exists()


@pytest.mark.usefixtures("preserve_test_database")
def test_cli_build_with_genedb(tmp_path):
    """Full CLI build from GENE-DB: verify database.json and HMM database are installed."""
    config = _genedb_config(tmp_path)
    result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])
    assert result.exit_code == 0, result.output

    germlines = json.loads(
        (GERMLINE_JSON).read_text()
    )
    assert "Oryctolagus cuniculus" in germlines["V"]["H"]
    assert (
        HMM_DIR / "germline.hmm"
    ).exists()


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
            pytest.param(
                {"gene_db": {"enabled": True, "species": 5}}, id="species_is_number"
            ),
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
        ],
    )
    def test_raises_database_error_not_traceback(self, cfg):
        from gracer.exceptions import DatabaseError
        from gracer.build_database.pipeline import _validate_build_config

        with pytest.raises(DatabaseError):
            _validate_build_config(cfg)

    def test_empty_config_file_via_cli(self, tmp_path):
        """An empty/comment-only build config fails cleanly through the CLI."""
        cfg = tmp_path / "empty.yml"
        cfg.write_text("# nothing here\n")
        result = runner.invoke(app, ["db", "build", "--build-config", str(cfg), "--force"])
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "build config is empty" in result.output


class TestShippedConfigs:
    """Configs gracer ships must load without warnings or errors."""

    def test_default_config_is_valid_and_priority_accepted(self):
        import yaml

        from gracer.build_database.pipeline import (
            _ACCEPTED_PRIORITIES, _validate_build_config,
        )
        from gracer.paths import PIPELINE_DIR

        cfg = yaml.safe_load((PIPELINE_DIR / "default_build_config.yml").read_text())
        _validate_build_config(cfg)
        assert cfg["source_priority"] in _ACCEPTED_PRIORITIES

    def test_preset_priority_accepted(self):
        from gracer.build_database.pipeline import (
            _ACCEPTED_PRIORITIES, _expand_presets,
        )

        assert _expand_presets(["antibody"])["source_priority"] in _ACCEPTED_PRIORITIES


class TestDegenerateBuild:
    """Sources that fetch successfully but yield no alignable V genes."""

    @pytest.mark.usefixtures("preserve_test_database")
    def test_j_only_custom_fasta_fails_with_actionable_message(self, tmp_path):
        """A custom FASTA with no V-REGION must not surface a raw pyhmmer error."""
        fasta = tmp_path / "jonly.fasta"
        fasta.write_text(">X|IGHJ1*01|Homo sapiens|F|J-REGION|x|x\nWGQGTLVTVSS\n")

        result = runner.invoke(
            app, ["db", "build", "--custom-fasta", str(fasta), "--force"]
        )
        assert result.exit_code != 0
        assert "Could not determine format" not in result.output
        assert "no alignments were produced" in result.output


class TestFetchNetworkFailure:
    """Every remote source must report unreachability the same, clean way."""

    @pytest.mark.parametrize("exc_name", ["ConnectionError", "Timeout"])
    @pytest.mark.parametrize("source", ["gene_db", "ogrdb"])
    def test_unreachable_source_reports_cleanly(self, tmp_path, source, exc_name):
        import requests
        from unittest import mock
        from gracer.exceptions import DatabaseError
        from gracer.build_database.pipeline import _build_database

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
        with mock.patch("requests.get", side_effect=exc), mock.patch(
            "requests.Session.get", side_effect=exc
        ):
            with pytest.raises(DatabaseError) as excinfo:
                _build_database(force=True, build_config=str(cfg))

        assert f"Could not reach {expected}" in str(excinfo.value)
        assert exc_name in str(excinfo.value)


class TestInstallIsCrashSafe:
    """A crash while installing must leave the previous database usable.

    hmms/ and database.json have to move together — new HMMs paired with the
    previous database.json is as broken as no HMMs at all — and `db info` reads
    build_info.yml, so a half-installed database would otherwise report the
    previous build as healthy while numbering fails.
    """

    def _fingerprint(self):
        import hashlib

        db = DB_DIR
        hmm, js = db / "hmms" / "germline.hmm", db / "database.json"
        return (
            hashlib.sha256(hmm.read_bytes()).hexdigest() if hmm.exists() else None,
            hashlib.sha256(js.read_bytes()).hexdigest() if js.exists() else None,
        )

    def _leftovers(self):
        db = DB_DIR
        return sorted(p.name for p in db.iterdir() if p.name.startswith("."))

    @pytest.mark.usefixtures("preserve_test_database")
    @pytest.mark.parametrize("failing_step", ["staging_copy", "json_swap"])
    def test_failed_install_rolls_back(self, tmp_path, failing_step):
        import shutil
        from unittest import mock
        from gracer.build_database.pipeline import _build_database

        config = _genedb_config(tmp_path)  # different species from the test DB
        before = self._fingerprint()
        assert before[0] is not None, "expected an installed database to protect"

        real_copytree = shutil.copytree

        def exploding_copytree(src, dst, *args, **kwargs):
            if ".hmms.incoming" in str(dst):
                raise OSError(28, "No space left on device")
            return real_copytree(src, dst, *args, **kwargs)

        if failing_step == "staging_copy":
            patcher = mock.patch("shutil.copytree", side_effect=exploding_copytree)
        else:
            patcher = mock.patch("os.replace", side_effect=OSError(5, "I/O error"))

        with patcher:
            with pytest.raises(OSError):
                _build_database(force=True, build_config=str(config))

        assert self._fingerprint() == before, "database was not restored intact"
        assert self._leftovers() == [], "staging directories were left behind"


class TestExportedLockfileDescribesTheBuild:
    """The exported lockfile must describe the database beside it.

    ``resolved_cfg`` starts as a copy of the supplied config, so the lockfile used
    to inherit that config's ``build_info`` verbatim — giving it a hash the new
    database does not have. Rebuilding from a lockfile and diffing it against the
    exported one then matched tautologically, while genuine drift (upstream
    germline data, pyhmmer, gracer) stayed recorded as the old hash in the very
    file people share to reproduce a build.
    """

    @pytest.mark.usefixtures("preserve_test_database")
    def test_supplied_hash_is_not_echoed_into_the_exported_lockfile(self, tmp_path):
        bogus = "deadbeef" + "0" * 56
        cfg = yaml.safe_load(_genedb_config(tmp_path).read_text())
        cfg["build_info"] = {
            "built_at": "2000-01-01T00:00:00Z",
            "gracer_version": "0.0.1",
            "hmm_sha256": bogus,
        }
        config = tmp_path / "stale.lock.yml"
        config.write_text(yaml.dump(cfg))

        result = runner.invoke(
            app, ["db", "build", "--build-config", str(config), "--force"]
        )
        # Failing to reproduce a lockfile exits non-zero, but the database is
        # installed first — the lockfile beside it must still be truthful.
        assert result.exit_code == 1, result.output
        assert bogus in result.output
        assert "does not reproduce" in result.output

        db = DB_DIR
        exported = yaml.safe_load((db / "gracer-build.lock.yml").read_text())
        actual = yaml.safe_load((db / "build_info.yml").read_text())

        assert exported["build_info"]["hmm_sha256"] == actual["hmm_sha256"], (
            "exported lockfile records a hash the database does not have"
        )
        assert exported["build_info"]["hmm_sha256"] != bogus
        assert exported["build_info"]["built_at"] == actual["built_at"]
        assert exported["build_info"]["gracer_version"] == actual["gracer_version"]

    @pytest.mark.usefixtures("preserve_test_database")
    def test_version_difference_is_warned_about_alongside_the_error(self, tmp_path):
        """A lockfile from another gracer explains the mismatch but does not excuse it."""
        cfg = yaml.safe_load(_genedb_config(tmp_path).read_text())
        cfg["build_info"] = {
            "built_at": "2000-01-01T00:00:00Z",
            "gracer_version": "0.0.1",
            "hmm_sha256": "deadbeef" + "0" * 56,
        }
        config = tmp_path / "old.lock.yml"
        config.write_text(yaml.dump(cfg))

        result = runner.invoke(
            app, ["db", "build", "--build-config", str(config), "--force"]
        )
        assert result.exit_code == 1, result.output
        assert "0.0.1" in result.output
        # Names the cause rather than leaving the user to guess.
        assert "different" in result.output and "gracer" in result.output


class TestPresetsArePinned:
    """Two people on the same gracer must get the same database from a preset.

    Tracking "latest" made a preset build a different database every upstream
    release, with nothing to warn either party — the pin only used to come into
    existence once somebody exported and shared a lockfile.
    """

    def test_preset_versions_are_pinned_not_latest(self):
        from gracer.build_database.pipeline import (
            _PRESET_GENEDB_VERSION,
            _PRESET_VQUEST_VERSION,
        )

        assert _expand_presets(["antibody"])["gene_db"]["version"] == _PRESET_GENEDB_VERSION
        assert _expand_presets(["vnar"])["v_quest"]["version"] == _PRESET_VQUEST_VERSION
        assert _PRESET_GENEDB_VERSION != "latest"
        assert _PRESET_VQUEST_VERSION != "latest"

    def test_latest_opts_out_of_the_pin(self):
        assert _expand_presets(["antibody"], latest=True)["gene_db"]["version"] == "latest"
        assert _expand_presets(["vnar"], latest=True)["v_quest"]["version"] == "latest"

    def test_latest_without_a_preset_errors(self):
        # A build config or lockfile carries its own versions; --latest there would
        # silently contradict them.
        result = runner.invoke(app, ["db", "build", "--latest", "--force"])
        assert result.exit_code == 1, result.output
        assert "preset" in result.output
