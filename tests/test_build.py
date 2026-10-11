"""Tests for the build pipeline: OGRDB, GENE-DB, and V-QUEST sources."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from gracer.germline_db.sources.genedb import (
    _accumulate_buckets,
    _write_buckets,
    normalise_species,
)
from gracer.germline_db.sources.ogrdb import (
    _expand_species_items,
    _make_header,
    _parse_species_item,
    validate_species,
    write_fastas,
)
from gracer.cli import app
from gracer.paths import DB_DIR, GERMLINE_JSON, HMM_DIR
from gracer.germline_db.builder.config import VALID_PRESETS, _expand_presets

runner = CliRunner()


# ── fetch_ogrdb pure-function unit tests ─────────────────────────────────────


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

    def test_species_outside_the_map(self):
        assert normalise_species("Felis catus") == "Felis_catus"

    def test_breed_suffix_stripped(self):
        assert normalise_species("Mus musculus_C57BL6") == "Mus_musculus"

    def test_strain_suffix_stripped_for_species_outside_the_map(self):
        # Used to keep the strain, so each strain built its own HMM and V and J
        # could land in different strains (gorilla KB3781: 39 IGHV, no IGHJ).
        assert normalise_species("Gorilla gorilla gorilla_Kamilah") == "Gorilla_gorilla_gorilla"
        assert normalise_species("Rattus norvegicus_BN; Sprague-Dawley") == "Rattus_norvegicus"
        assert normalise_species("Gallus gallus_Red Jungle fowl") == "Gallus_gallus"

    def test_subspecies_keeps_its_own_key(self):
        assert normalise_species("Mus musculus castaneus") == "Mus_musculus_castaneus"

    def test_misspelling_maps_to_the_correct_key(self):
        assert normalise_species("Ginglyomostoma cirratum") == "Ginglymostoma_cirratum"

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


class TestStrainLabels:
    """IMGT labels most alleles with a strain (``Mus musculus_C57BL/6``), so a
    bare species label must select every strain. Exact matching kept 7 of 678
    mouse IGHV and no IGLJ, and the default build shipped no mouse K/L HMMs."""

    _FASTA = (
        ">A|IGHV1-1*01|Mus musculus_C57BL/6|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">B|IGHV1-2*01|Mus musculus_BALB/c|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">C|IGHV1-3*01|Mus musculus|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">D|IGKV1-1*01|Mus musculus_BALB/c|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">E|IGHV9-9*01|Mus musculus castaneus|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">F|IGHV8-8*01|Mustela putorius furo|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
    )

    @staticmethod
    def _alleles(fasta, label_chains):
        buckets = {}
        _accumulate_buckets(fasta, label_chains, buckets, None)
        return {hdr.split("|")[1] for recs in buckets.values() for hdr, _ in recs}

    def test_bare_species_selects_all_strains(self):
        got = self._alleles(self._FASTA, {"Mus musculus": None})
        assert got == {"IGHV1-1*01", "IGHV1-2*01", "IGHV1-3*01", "IGKV1-1*01"}

    def test_strain_label_selects_that_strain_only(self):
        got = self._alleles(self._FASTA, {"Mus musculus_BALB/c": None})
        assert got == {"IGHV1-2*01", "IGKV1-1*01"}

    def test_subspecies_and_shared_prefix_taxa_are_not_strains(self):
        got = self._alleles(self._FASTA, {"Mus musculus": None})
        assert "IGHV9-9*01" not in got  # Mus musculus castaneus
        assert "IGHV8-8*01" not in got  # Mustela putorius furo

    def test_bare_and_strain_entries_union_their_loci(self):
        got = self._alleles(
            self._FASTA,
            {"Mus musculus": frozenset({"K"}), "Mus musculus_BALB/c": frozenset({"H"})},
        )
        # BALB/c H from its own entry, every strain's K from the bare entry.
        assert got == {"IGHV1-2*01", "IGKV1-1*01"}

    def test_strains_share_the_species_output_key(self):
        buckets = {}
        _accumulate_buckets(self._FASTA, {"Mus musculus": None}, buckets, None)
        assert {key for key, _, _ in buckets} == {"Mus_musculus"}

    def test_strains_merge_for_species_outside_the_map(self):
        fasta = (
            ">G|IGHV1-1*01|Canis lupus familiaris_Boxer|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
            ">H|IGHV1-2*01|Canis lupus familiaris_boxer|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
            ">I|IGKV1-1*01|Canis lupus familiaris_Basenji|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        )
        buckets = {}
        _accumulate_buckets(fasta, {"Canis lupus familiaris": None}, buckets, None)
        assert {key for key, _, _ in buckets} == {"Canis_lupus_familiaris"}


class TestWarnUnbuildable:
    def _warn(self, label_chains, keys):
        from gracer.germline_db.sources.genedb import _warn_unbuildable
        buckets = {k: [("h", "S")] for k in keys}
        _warn_unbuildable(label_chains, buckets)

    def test_warns_for_locus_missing_j(self):
        with pytest.warns(UserWarning, match=r"'Mus musculus' produced no J genes for IGL"):
            self._warn(
                {"Mus musculus": frozenset({"H", "L"})},
                [("Mus_musculus", "H", "V"), ("Mus_musculus", "H", "J"),
                 ("Mus_musculus", "L", "V")],
            )

    def test_silent_when_every_locus_has_v_and_j(self, recwarn):
        self._warn(
            {"Mus musculus": frozenset({"H"})},
            [("Mus_musculus", "H", "V"), ("Mus_musculus", "H", "J")],
        )
        assert not recwarn.list

    def test_strains_that_complement_each_other_pass(self, recwarn):
        # One strain brings V and another J; both land in one species key,
        # which is what an HMM is built from.
        self._warn(
            {"Bos taurus_Holstein": frozenset({"H"}), "Bos taurus_Hereford": frozenset({"H"})},
            [("Bos_taurus", "H", "V"), ("Bos_taurus", "H", "J")],
        )
        assert not recwarn.list

    def test_all_chain_entry_warns_only_when_nothing_is_buildable(self):
        with pytest.warns(UserWarning, match="matched no locus with both V and J"):
            self._warn({"Sus scrofa": None}, [("Sus_scrofa", "H", "V")])


def test_list_genedb_available_folds_strains_into_bare_species(monkeypatch):
    from gracer.germline_db.sources import genedb as fetch_genedb
    from gracer.germline_db.sources.list_available import list_genedb_available

    monkeypatch.setattr(fetch_genedb, "resolve_release", lambda d: "2026-09-14_stub")
    monkeypatch.setattr(
        fetch_genedb, "download_nt_fasta", lambda d: TestStrainLabels._FASTA
    )
    _, entries = list_genedb_available()
    by_label = {e["label"]: e for e in entries}
    assert by_label["Mus musculus"]["counts"]["IGH"] == {"V": 3}
    assert by_label["Mus musculus"]["strains"] == 2
    assert by_label["Mus musculus_BALB/c"]["counts"]["IGH"] == {"V": 1}
    assert by_label["Mus musculus_BALB/c"]["strains"] == 0
    # A subspecies is its own row and does not feed the species row.
    assert by_label["Mus musculus castaneus"]["counts"]["IGH"] == {"V": 1}


def test_list_vquest_available_counts_per_directory(monkeypatch):
    from gracer.germline_db.sources import vquest as fetch_vquest
    from gracer.germline_db.sources.list_available import list_vquest_available

    files = {
        "Chondrichthyes/IG/IGHV.fasta.gz": ">a|IGHV1*01|Ginglymostoma cirratum|F|V-REGION|\n"
                                           ">b|IGHV2*01|Hydrolagus colliei|F|V-REGION|\n",
        "Chondrichthyes/IG/IGHJ.fasta.gz": ">c|IGHJ1*01|Ginglymostoma cirratum|F|J-REGION|\n",
        "Mus_musculus_C57BL6J/TR/TRBV.fasta.gz": ">d|TRBV1*01|Mus musculus|F|V-REGION|\n",
        # Iota is not a locus the build fetches.
        "Danio_rerio/IG/IGIV.fasta.gz": ">e|IGIV1*01|Danio rerio|F|V-REGION|\n",
    }
    monkeypatch.setattr(
        fetch_vquest, "resolve_release", lambda v: ("2026-09-21_VQUEST_202639-1", "202639-1")
    )
    monkeypatch.setattr(fetch_vquest, "list_release_files", lambda d: list(files))
    monkeypatch.setattr(
        fetch_vquest, "_download_fasta",
        lambda rel, dir_name, ig_or_tr, gene: files[f"{dir_name}/{ig_or_tr}/{gene}.fasta.gz"],
    )
    release, entries = list_vquest_available()
    assert release == "202639-1"
    assert entries == [
        {"label": "Chondrichthyes", "loci": ["IGH"], "counts": {"IGH": {"V": 2, "J": 1}}},
        # The label round-trips to the directory name through label_to_key.
        {"label": "Mus musculus C57BL6J", "loci": ["TRB"], "counts": {"TRB": {"V": 1}}},
    ]


def test_skipped_igblast_build_removes_stale_databases(monkeypatch, tmp_path):
    """Without makeblastdb the previous build's BLAST databases must go: the
    igblast backends would otherwise run against different germlines."""
    from gracer.germline_db.builder import pipeline

    nt, aa = tmp_path / "igblast_nt", tmp_path / "igblast"
    for d in (nt, aa):
        d.mkdir()
        (d / "V.pin").write_text("stale")
    monkeypatch.setattr(pipeline, "_IGBLAST_DB_DIR", aa)
    monkeypatch.setattr(pipeline, "_IGBLAST_NT_DB_DIR", nt)
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    pipeline._build_igblast_dbs()
    assert not aa.exists() and not nt.exists()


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
        from gracer.germline_db.sources import genedb as fetch_genedb

        monkeypatch.setattr(
            fetch_genedb, "resolve_release", lambda v: "2026-05-11_stub"
        )
        monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: "")
        monkeypatch.setattr(fetch_genedb, "_accumulate_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_genedb, "_write_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_genedb, "_warn_unbuildable", lambda *a, **k: None)

    def test_preserves_loci_field(self, tmp_path):
        from gracer.germline_db.sources import genedb as fetch_genedb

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
        from gracer.germline_db.sources import genedb as fetch_genedb

        out = fetch_genedb.main(
            species=[{"label": "Vicugna pacos", "version": "latest"}],
            output_dir=tmp_path,
        )
        assert out[0]["version"] == "2026-05-11"

    def test_string_species_becomes_label_dict(self, tmp_path):
        from gracer.germline_db.sources import genedb as fetch_genedb

        out = fetch_genedb.main(species=["Mus musculus"], output_dir=tmp_path)
        assert out == [{"label": "Mus musculus", "version": "2026-05-11"}]


def test_archive_listing_is_fetched_once_per_process():
    """Every build lists the archive, even a pinned one; unauthenticated GitHub
    API calls are limited to 60 an hour, so the listing must be cached."""
    from unittest import mock
    from gracer.germline_db.sources import _http

    resp = mock.Mock(json=lambda: [{"name": "2026-05-11_x", "type": "dir"}])
    # mock.patch.object, not monkeypatch: monkeypatch's undo leaves the bound
    # method set on the instance, shadowing later patches of requests.Session.get.
    with mock.patch.object(_http.session, "get", return_value=resp) as get:
        # A URL no build uses, so the real cached listings are left alone.
        url = "https://api.github.com/repos/example/cache-test/contents"
        assert _http.list_archive_dirs(url) == ("2026-05-11_x",)
        assert _http.list_archive_dirs(url) == ("2026-05-11_x",)
    assert get.call_count == 1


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
        from gracer.germline_db.sources import vquest as fetch_vquest

        monkeypatch.setattr(
            fetch_vquest, "list_releases", lambda: sorted(self._SAMPLE)
        )

    def test_latest_picks_newest(self):
        from gracer.germline_db.sources import vquest as fetch_vquest

        assert fetch_vquest.resolve_release(None) == (
            "2026-08-17_VQUEST_202631-1", "202631-1",
        )
        assert fetch_vquest.resolve_release("latest") == (
            "2026-08-17_VQUEST_202631-1", "202631-1",
        )

    def test_pin_by_imgt_release(self):
        from gracer.germline_db.sources import vquest as fetch_vquest

        assert fetch_vquest.resolve_release("202630-2") == (
            "2026-08-10_VQUEST_202630-2", "202630-2",
        )

    def test_pin_by_archive_date(self):
        from gracer.germline_db.sources import vquest as fetch_vquest

        assert fetch_vquest.resolve_release("2026-08-10") == (
            "2026-08-10_VQUEST_202630-2", "202630-2",
        )

    def test_unknown_pin_raises(self):
        from gracer.germline_db.sources import vquest as fetch_vquest

        with pytest.raises(ValueError, match="No V-QUEST release found"):
            fetch_vquest.resolve_release("9999-01-01")


class TestFetchVquestMainReturnShape:
    """Guard that ``fetch_vquest.main`` rewrites ``version`` to the canonical
    IMGT release string regardless of input pin form, and accepts bare-string
    species items for parity with ``fetch_genedb.main``.
    """

    @pytest.fixture(autouse=True)
    def _stub_network(self, monkeypatch):
        from gracer.germline_db.sources import vquest as fetch_vquest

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
        from gracer.germline_db.sources import vquest as fetch_vquest

        for pin in ("latest", "202631-1", "2026-08-17"):
            resolved, _ = fetch_vquest.main(
                species=[{"label": "Chondrichthyes", "loci": ["IGH"], "version": pin}],
                output_dir=tmp_path,
            )
            assert resolved == [{"label": "Chondrichthyes", "version": "202631-1"}]

    def test_string_species_becomes_label_dict(self, tmp_path):
        from gracer.germline_db.sources import vquest as fetch_vquest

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
# These make real HTTP requests. The CLI builds replace the installed test
# database, so they run under preserve_test_database. V-QUEST has no CLI build
# test here, so its fetcher is exercised directly.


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


def test_genedb_mouse_ig_is_complete(tmp_path):
    """The antibody preset's bare ``Mus musculus`` label must reach the
    strain-labelled records: every IG locus gets V and J genes."""
    from gracer.germline_db.sources import genedb as fetch_genedb
    from gracer.germline_db.builder.config import _PRESET_GENEDB_VERSION

    fetch_genedb.main(
        species=[{"label": "Mus musculus", "loci": ["IGH", "IGK", "IGL"],
                  "version": _PRESET_GENEDB_VERSION}],
        output_dir=tmp_path,
    )
    fasta_dir = tmp_path / "fasta"
    for chain, min_v in (("H", 300), ("K", 100), ("L", 3)):
        for gene in ("V", "J"):
            path = fasta_dir / f"Mus_musculus_{chain}{gene}.fasta"
            assert path.exists(), path.name
        n_v = (fasta_dir / f"Mus_musculus_{chain}V.fasta").read_text().count(">")
        assert n_v >= min_v, (chain, n_v)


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
            pytest.param({"custom_fasta": [{"sequence_type": "nt"}]}, id="custom_fasta_without_path"),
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
        [sys.executable, "-c", "from gracer.paths import DB_DIR, HMM_DIR; print(DB_DIR); print(HMM_DIR)"],
        env={**__import__("os").environ, "GRACER_DB_DIR": str(tmp_path / "db")},
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == [str(tmp_path / "db"), str(tmp_path / "db" / "hmms")]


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
        with mock.patch("requests.get", side_effect=exc), mock.patch(
            "requests.Session.get", side_effect=exc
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
        db = DB_DIR
        return sorted(p.name for p in db.iterdir() if p.name.startswith("."))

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

        with patcher:
            with pytest.raises(OSError):
                _build_database(force=True, build_config=str(config))

        assert self._fingerprint() == before, "database was not restored intact"
        assert self._leftovers() == [], "staging directories were left behind"


class TestLockfileReproduction:
    """Rebuilding from a lockfile is checked against its hashes before install.

    A mismatch used to be found only after the new database had replaced the
    installed one, so a failed reproduction cost the user their working build.
    """

    def _fingerprint(self):
        return (HMM_DIR / "germline.hmm").read_bytes(), GERMLINE_JSON.read_bytes()

    def _stale_lockfile(self, tmp_path, **build_info):
        cfg = yaml.safe_load(_genedb_config(tmp_path).read_text())
        cfg["build_info"] = {"built_at": "2000-01-01T00:00:00Z", "gracer_version": "0.0.1", **build_info}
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

    def test_latest_opts_out_of_the_pin(self):
        assert _expand_presets(["antibody"], latest=True)["gene_db"]["version"] == "latest"
        assert _expand_presets(["vnar"], latest=True)["v_quest"]["version"] == "latest"

    def test_latest_without_a_preset_errors(self):
        # A build config or lockfile carries its own versions; --latest there would
        # silently contradict them.
        result = runner.invoke(app, ["db", "build", "--latest", "--force"])
        assert result.exit_code == 1, result.output
        assert "preset" in result.output


class TestPartialFlag:
    """IMGT's partial field must survive the fetchers' header rewrite, or
    exclude_partial cannot see it. It used to be written empty, so the filter
    never dropped a GENE-DB, OGRDB or V-QUEST record."""

    _FASTA = (
        ">A|IGKV9-1*01|Rattus norvegicus|F|V-REGION|1..300|300 nt|1| | | | |300+0=300| | |\n"
        + "ATG" * 10 + "\n"
        ">B|IGKV9-1*02|Rattus norvegicus|F|V-REGION|1..250|250 nt|1| | | | |250+50=300|partial in 5'| |\n"
        + "ATG" * 10 + "\n"
        ">C|IGKV9-1*03|Rattus norvegicus|F|V-REGION|1..280|280 nt|1| | | | |280+20=300|partial in 3'| |\n"
        + "ATG" * 10 + "\n"
        ">D|IGKV9-1*04|Rattus norvegicus|F|V-REGION|1..230|230 nt|1| | | | |230+70=300|partial in 5' and in 3' | |\n"
        + "ATG" * 10 + "\n"
    )

    @pytest.mark.parametrize("mode,kept", [
        ("none", {"*01", "*02", "*03", "*04"}),
        ("5prime", {"*01", "*03"}),
        ("all", {"*01"}),
    ])
    def test_filter_reads_the_flag_through_the_rewrite(self, tmp_path, mode, kept):
        from gracer.germline_db.alignments.formatting import read_alignment

        _split_and_write(self._FASTA, output_dir=tmp_path)
        (fasta,) = (tmp_path / "fasta").glob("*KV.fasta")
        alleles = read_alignment(fasta, read_all=True, region_name="V-REGION", exclude_partial=mode)
        assert {allele[-3:] for _, allele in alleles} == kept

    def test_unflagged_header_is_unchanged(self):
        from gracer.germline_db._imgt import make_header

        assert make_header("S", "A", "SP", "F", "R") == "S|A|SP|F|R||||||||||| | |"

    @pytest.mark.parametrize("value,mode", [
        (False, "none"), (True, "all"), ("none", "none"), ("5prime", "5prime"), ("all", "all"),
    ])
    def test_config_values(self, value, mode):
        from gracer.germline_db.builder.steps import _partial_mode

        assert _partial_mode(value) == mode

    def test_config_rejects_unknown_value(self):
        from gracer.germline_db.builder.steps import _partial_mode
        from gracer.exceptions import DatabaseError

        with pytest.raises(DatabaseError, match="exclude_partial"):
            _partial_mode("3prime")
