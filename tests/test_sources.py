"""Tests for the germline sources: the OGRDB, IMGT/GENE-DB and V-QUEST
fetchers, their archive plumbing and the availability listings."""

import pytest
import requests

from gracer.germline_db.sources.genedb import (
    _accumulate_buckets,
    _write_bucket_dir,
    _write_buckets,
    normalise_species,
)
from gracer.germline_db.sources.ogrdb import (
    _expand_species_items,
    _make_header,
    validate_species,
)

# Neither the network nor the test database (see conftest.build_database).
pytestmark = pytest.mark.offline


def vquest_listing(*dirs):
    """A stub for vquest.list_release_files: every gene file, for *dirs*."""
    from gracer.germline_db.sources import vquest

    return lambda _release: tuple(
        f"{d}/{'IG' if g.startswith('IG') else 'TR'}/{g}.fasta.gz"
        for d in dirs
        for genes in vquest._LOCUS_GENES.values()
        for g in genes
    )


# ── sources.ogrdb pure-function unit tests ─────────────────────────────────────


class TestLookupGapped:
    _GAPPED = {"IGHV1-2*02": "CAG...GTG", "IGLV0-DXAF*00": "CAG...CTG"}

    def test_exact(self):
        from gracer.germline_db.sources.ogrdb import _lookup_gapped

        assert _lookup_gapped(self._GAPPED, "IGHV1-2*02") == "CAG...GTG"

    def test_label_without_allele_matches_the_family_numbered_key(self):
        from gracer.germline_db.sources.ogrdb import _lookup_gapped

        assert _lookup_gapped(self._GAPPED, "IGLV-DXAF") == "CAG...CTG"

    def test_missing_allele_does_not_take_a_siblings_sequence(self):
        from gracer.germline_db.sources.ogrdb import _lookup_gapped

        assert _lookup_gapped(self._GAPPED, "IGHV1-2*05") is None


class TestFetchSpeciesFailuresAreFatal:
    """A config build has no lockfile hash to catch a missing set, so a fetch
    that fails must stop the build rather than install a partial database."""

    _SET = {"germline_set_id": "S1", "germline_set_name": "Human IGH", "locus": "IGH"}

    @pytest.fixture
    def ogrdb(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: [dict(self._SET)])
        monkeypatch.setattr(ogrdb, "get_germline_set_versions", lambda _id: [1])
        return ogrdb

    def test_unknown_species(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        monkeypatch.setattr(ogrdb, "list_ogrdb_species", lambda: [])
        with pytest.raises(ValueError, match="not found in OGRDB"):
            ogrdb.fetch_species("Homo sapiens")

    def test_a_pin_for_a_set_ogrdb_lacks_fails(self, ogrdb):
        # Pins are looked up by set name; a misspelt one was skipped without
        # a word, and the set fetched at its newest version.
        with pytest.raises(ValueError, match=r"names 'IGHV'.*Its sets: Human IGH"):
            ogrdb.fetch_species("Homo sapiens", species_id="1", pinned_set_versions={"IGHV": 1})

    def test_set_fetch(self, ogrdb, monkeypatch):
        def boom(*_a):
            raise RuntimeError("503")

        monkeypatch.setattr(ogrdb, "get_germline_set", boom)
        with pytest.raises(RuntimeError, match="503"):
            ogrdb.fetch_species("Homo sapiens", species_id="1")

    def test_gapped_fetch(self, ogrdb, monkeypatch):
        data = {"GermlineSet": [{"allele_descriptions": [{"sequence_type": "V", "label": "V"}]}]}
        monkeypatch.setattr(ogrdb, "get_germline_set", lambda *_a: data)

        def boom(*_a):
            raise RuntimeError("404")

        monkeypatch.setattr(ogrdb, "_fetch_gapped_fasta", boom)
        with pytest.raises(RuntimeError, match="404"):
            ogrdb.fetch_species("Homo sapiens", species_id="1")


class TestPinnedEntryFetchesOnlyItsSets:
    """A `version: 5` build skips a set that stops at v4; its lockfile pins
    only the sets it took, and the rebuild fetched the skipped one at latest."""

    _SETS = [
        {"germline_set_id": "H", "germline_set_name": "Human IGH", "locus": "IGH"},
        {"germline_set_id": "L", "germline_set_name": "Human IGL", "locus": "IGL"},
    ]

    @pytest.fixture
    def fetched(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        calls: list[tuple[str, str]] = []

        def get_set(set_id, version):
            calls.append((set_id, version))
            return {"GermlineSet": [{"allele_descriptions": []}]}

        monkeypatch.setattr(
            ogrdb, "list_ogrdb_species", lambda: [{"label": "Homo sapiens", "id": "1"}]
        )
        monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: [dict(s) for s in self._SETS])
        monkeypatch.setattr(
            ogrdb, "get_germline_set_versions", lambda i: [1, 2, 3, 4] + [5] * (i == "H")
        )
        monkeypatch.setattr(ogrdb, "get_germline_set", get_set)
        monkeypatch.setattr(ogrdb, "_fetch_gapped_fasta", lambda *_a: {})
        return ogrdb, calls

    def test_a_set_the_lockfile_does_not_pin_is_not_fetched(self, fetched, tmp_path):
        ogrdb, calls = fetched
        entry = {"label": "Homo sapiens", "set_versions": {"Human IGH": 5}}
        ogrdb.main(species=[entry], output_dir=tmp_path, nt_output_dir=tmp_path)
        assert calls == [("H", "5")]

    def test_an_unpinned_entry_beside_it_still_fetches_every_set(self, fetched, tmp_path):
        ogrdb, calls = fetched
        pinned = {"label": "Homo sapiens", "loci": ["IGH"], "set_versions": {"Human IGH": 5}}
        ogrdb.main(species=[pinned, "Homo sapiens"], output_dir=tmp_path, nt_output_dir=tmp_path)
        assert sorted(calls) == [("H", "5"), ("L", "4")]


class TestFetchSpeciesOmittedAlleles:
    """An allele OGRDB lists without a usable sequence (a V with no gapped
    record) cannot be built; leaving it out must not go unnoticed."""

    @pytest.fixture
    def ogrdb(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        set_meta = {"germline_set_id": "S1", "germline_set_name": "Human IGH", "locus": "IGH"}
        descs = [
            {"sequence_type": "V", "label": label, "functional": True}
            for label in ("IGHV1-2*02", "IGHV1-2*05")
        ]
        monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: [dict(set_meta)])
        monkeypatch.setattr(ogrdb, "get_germline_set_versions", lambda _id: [1])
        monkeypatch.setattr(
            ogrdb,
            "get_germline_set",
            lambda *_a: {"GermlineSet": [{"allele_descriptions": descs}]},
        )
        return ogrdb

    def test_partially_gapped_set_names_the_left_out_alleles(self, ogrdb, monkeypatch):
        from gracer.exceptions import GracerWarning

        monkeypatch.setattr(ogrdb, "_fetch_gapped_fasta", lambda *_a: {"IGHV1-2*02": "CAGGTGCAG"})
        with pytest.warns(GracerWarning, match=r"Human IGH v1: left out 1 allele.*IGHV1-2\*05"):
            buckets, _ = ogrdb.fetch_species("Homo sapiens", species_id="1")
        headers = buckets[("Homo_sapiens", "H", "V")]
        assert [h.split("|")[1] for h, _ in headers] == ["IGHV1-2*02"]

    def test_complete_set_is_silent(self, ogrdb, monkeypatch, recwarn):
        monkeypatch.setattr(
            ogrdb,
            "_fetch_gapped_fasta",
            lambda *_a: {"IGHV1-2*02": "CAGGTGCAG", "IGHV1-2*05": "CAGGTGCAA"},
        )
        # IGH only: the fixture has no IGK or IGL set, which is now warned of.
        ogrdb.fetch_species("Homo sapiens", species_id="1", entries=[(None, ("IGH",))])
        assert not recwarn.list


# The starts of OGRDB human IGHG1*03 (IGHC v1), IGHJ4*02 (IGH_VDJ) and IGKJ1*01,
# and IGKC's whole exon. Each C exon starts mid-codon: the J-C splice
# completes its first codon with the J's last nucleotide.
_IGHG1_NT = (
    "CCTCCACCAAGGGCCCATCGGTCTTCCCCCTGGCACCCTCCTCCAAGAGCACCTCTGGGGGCACAGCGGCCC"
    "TGGGCTGCCTGGTCAAGGACTACTTCCCCGAACCGGTGACGGTGTCGTGG"
)
_IGHJ4_NT = "ACTACTTTGACTACTGGGGCCAGGGAACCCTGGTCACCGTCTCCTCAG"
_IGKC_NT = (
    "GAACTGTGGCTGCACCATCTGTCTTCATCTTCCCGCCATCTGATGAGCAGTTGAAATCTGGAACTGCCTCTG"
    "TTGTGTGCCTGCTGAATAACTTCTATCCCAGAGAGGCCAAAGTACAGTGGAAGGTGGATAACGCCCTCCAAT"
    "CGGGTAACTCCCAGGAGAGTGTCACAGAGCAGGACAGCAAGGACAGCACCTACAGCCTCAGCAGCACCCTGA"
    "CGCTGAGCAAAGCAGACTACGAGAAACACAAAGTCTACGCCTGCGAAGTCACCCATCAGGGCCTGAGCTCGC"
    "CCGTCACAAAGAGCTTCAACAGGGGAGAGTGTTAG"
)
_IGKJ1_NT = "GTGGACGTTCGGCCAAGGGACCAAGGTGGAAATCAAAC"


class TestCTranslation:
    """C references must start with the residue right after the J, as a
    read's C tail does: frame 0 of an exon that starts mid-codon reads
    PPPRAH… for IgG1's ASTKGP…, and a C call could then never be made."""

    @pytest.mark.parametrize(
        ("c_nt", "j_nt", "j_frame", "start"),
        [(_IGHG1_NT, _IGHJ4_NT, 2, "ASTKGPSVFPLAPSS"), (_IGKC_NT, _IGKJ1_NT, 1, "RTVAAPSVFIFPPS")],
    )
    def test_split_codon_is_rebuilt_from_the_j(self, c_nt, j_nt, j_frame, start):
        from gracer.germline_db.translate import _c_translation, _j_leftover

        assert _c_translation(c_nt, _j_leftover(j_nt, j_frame)).startswith(start)

    def test_without_a_j_the_split_residue_is_left_out(self):
        from gracer.germline_db.translate import _c_translation

        assert _c_translation(_IGKC_NT, None).startswith("TVAAPSVF")

    def test_an_exon_in_frame_is_read_as_is(self):
        from gracer.germline_db.translate import _c_translation

        assert _c_translation("GCC" + _IGHG1_NT[2:], "").startswith("ASTKGPSVFP")

    def test_ogrdb_c_set_read_before_its_j_set(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        sets = {
            "C": (
                "IGHC",
                [{"sequence_type": "C", "label": "IGHG1*03", "coding_sequence": _IGHG1_NT}],
            ),
            "J": (
                "IGH_VDJ",
                [
                    {
                        "sequence_type": "J",
                        "label": "IGHJ4*02",
                        "coding_sequence": _IGHJ4_NT,
                        "j_codon_frame": "1",
                    }
                ],
            ),
        }
        meta = [
            {"germline_set_id": sid, "germline_set_name": name, "locus": "IGH"}
            for sid, (name, _) in sets.items()
        ]
        monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: meta)
        monkeypatch.setattr(ogrdb, "get_germline_set_versions", lambda _id: [1])
        monkeypatch.setattr(
            ogrdb,
            "get_germline_set",
            lambda sid, _v: {"GermlineSet": [{"allele_descriptions": sets[sid][1]}]},
        )
        buckets, _ = ogrdb.fetch_species("Homo sapiens", species_id="1")
        [(header, aa)] = buckets[("Homo_sapiens", "H", "C")]
        assert header.split("|")[1] == "IGHG1*03"
        assert aa.startswith("ASTKGPSVFPLAPSS")


def _genedb_record(allele, region, nt, functional="F", partial=" ", species="Homo sapiens"):
    """A GENE-DB FASTA record with the fields gracer reads filled in."""
    return (
        f">X|{allele}|{species}|{functional}|{region}|1..{len(nt)}|{len(nt)} nt|1| | | | |"
        f"{len(nt)}+0={len(nt)}|{partial}| |\n{nt}\n"
    )


class TestGenedbCGenes:
    """GENE-DB stores C genes one record per exon. Only the first exon is taken
    (CH1, C-REGION, EX1), and it is translated as OGRDB's C genes are."""

    # GENE-DB's CH1 already opens with the J's last nucleotide (field 6 reads
    # "g,210..502" for IGHG1*01), so it reads in frame.
    _IGHG1_CH1 = "G" + _IGHG1_NT
    # TRAC*01 EX1 (X02883): an `n` stands in for the J's last nucleotide,
    # which differs between TRAJ genes.
    _TRAC_EX1 = (
        "natatccagaaccctgaccctgccgtgtaccagctgagagactctaaatccagtgacaagtctgtctgcc"
        "tattcaccgattttgattctcaaacaaatgtgtcacaaagtaaggattct"
    )
    # TRAJ3*01, codon_start 2: one nucleotide is left after its last codon.
    _TRAJ3 = "ggggtacagcagtgcttccaagataatctttggatcagggaccagactcagcatccggccaa"

    def _buckets(self, fasta, label_chains=None):
        buckets = {}
        _accumulate_buckets(fasta, label_chains, buckets, None)
        return buckets

    def test_first_exon_only(self):
        fasta = (
            _genedb_record("IGHG1*01", "CH1", self._IGHG1_CH1)
            + _genedb_record("IGHG1*01", "H", "GAGCCCAAATCTTGTGACAAAACTCACACATGC")
            + _genedb_record("IGHG1*01", "CH2", _IGHG1_NT)
            + _genedb_record("IGHG1*01", "M1", _IGHG1_NT)
            + _genedb_record("IGKC*01", "C-REGION", "C" + _IGKC_NT)
            # Not IG or TR C genes: lambda-like and an MHC domain.
            + _genedb_record("IGLL1*01", "C-LIKE", _IGHG1_NT)
            + _genedb_record("HLA-A*01", "C-REGION", _IGHG1_NT)
        )
        buckets = self._buckets(fasta)
        assert set(buckets) == {("Homo_sapiens", "H", "C"), ("Homo_sapiens", "K", "C")}
        [(header, aa)] = buckets[("Homo_sapiens", "H", "C")]
        assert aa.startswith("ASTKGPSVFPLAPSS")
        # Region "C", as OGRDB writes it: formatting reads that as a whole C gene.
        assert header.split("|")[1:5] == ["IGHG1*01", "Homo sapiens", "F", "C"]
        [(_, igkc)] = buckets[("Homo_sapiens", "K", "C")]
        assert igkc.startswith("RTVAAPSVFIFPPS")

    def test_placeholder_is_filled_from_the_j(self):
        fasta = _genedb_record("TRAC*01", "EX1", self._TRAC_EX1) + (
            ">X|TRAJ3*01|Homo sapiens|F|J-REGION|504..565|62 nt|2| | | | |62+0=62| | |\n"
            f"{self._TRAJ3}\n"
        )
        [(_, aa)] = self._buckets(fasta)[("Homo_sapiens", "A", "C")]
        assert aa.startswith("NIQNPDPAVYQLRDSKSSDK")

    def test_without_a_j_the_split_residue_is_left_out(self):
        fasta = _genedb_record("TRAC*01", "EX1", self._TRAC_EX1)
        [(_, aa)] = self._buckets(fasta)[("Homo_sapiens", "A", "C")]
        assert aa.startswith("IQNPDPAVYQ")

    def test_chain_and_species_filters_apply(self):
        fasta = _genedb_record("IGHG1*01", "CH1", self._IGHG1_CH1) + _genedb_record(
            "IGKC*01", "C-REGION", "C" + _IGKC_NT
        )
        assert set(self._buckets(fasta, {"Homo sapiens": frozenset("K")})) == {
            ("Homo_sapiens", "K", "C")
        }
        assert self._buckets(fasta, {"Mus musculus": None}) == {}

    @pytest.mark.parametrize("mode, kept", [("5prime", {"*01", "*03"}), ("all", {"*01"})])
    def test_formatting_keeps_a_short_first_exon_and_reads_the_partial_flag(
        self, tmp_path, mode, kept
    ):
        """A CH1 is under 100 residues for IgG. Formatting drops C records that
        short as exon fragments unless their region is C, so the region matters."""
        from gracer.germline_db.alignments.formatting import read_alignment

        fasta = (
            _genedb_record("IGHG1*01", "CH1", self._IGHG1_CH1)
            # Shifted: c_call compares from the first residue, so it would misscore.
            + _genedb_record("IGHG1*02", "CH1", _IGHG1_NT[10:], partial="partial in 5'")
            + _genedb_record("IGHG1*03", "CH1", self._IGHG1_CH1[:90], partial="partial in 3'")
        )
        _split_and_write(fasta, output_dir=tmp_path)
        alleles = read_alignment(
            tmp_path / "fasta" / "Homo_sapiens_HC.fasta", region_name="C", exclude_partial=mode
        )
        assert {allele[-3:] for _, allele in alleles} == kept
        assert len(alleles[("Homo sapiens", "IGHG1*01")]) < 100

    def test_untranslatable_c_gene_is_left_out_with_a_warning(self):
        from gracer import GracerWarning

        # A stop in frame 0, and too short for a codon in the other two.
        fasta = _genedb_record("IGHG9*01", "CH1", "TAG")
        with pytest.warns(GracerWarning, match=r"left out 1 C allele.*IGHG9\*01"):
            assert self._buckets(fasta) == {}


class TestFetchSpeciesStrains:
    """Mouse in OGRDB: heavy and light chains are filed under different strain
    names, the light-chain J genes sit in sets filed under no strain, and a
    few temporary labels name different genes in different strains."""

    _SETS = [
        ("H6", "C57BL/6", "IGH", [("V", "IGHV1-1*01", "CAGGTGCAG"), ("J", "IGHJ1*01", None)]),
        (
            "K6J",
            "C57BL/6J",
            "IGK",
            [("V", "IGKV-AAAA", "GACATCCAG"), ("V", "IGKV-YKPT", "CAAATTGTT")],
        ),
        (
            "KNZB",
            "NZB/BlNJ",
            "IGK",
            [("V", "IGKV-AAAA", "GACATCCAG"), ("V", "IGKV-YKPT", "GATATTCAG")],
        ),
        ("KJ", "", "IGK", [("J", "IGKJ1*01", None)]),
    ]
    _J_NT = "TGGACGTTCGGTGGAGGCACCAAGCTGGAAATCAAA"

    @pytest.fixture
    def ogrdb(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        sets = {sid: (sub, locus, alleles) for sid, sub, locus, alleles in self._SETS}
        meta = [
            {
                "germline_set_id": sid,
                "germline_set_name": f"{sub or 'all strains'} {locus} {sid}",
                "locus": locus,
                "species_subgroup": sub,
            }
            for sid, sub, locus, _ in self._SETS
        ]
        monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: meta)
        monkeypatch.setattr(ogrdb, "get_germline_set_versions", lambda _id: [1])

        def get_set(sid, _ver):
            descs = [
                {"sequence_type": t, "label": lab, "functional": True}
                | ({} if t == "V" else {"coding_sequence": self._J_NT, "j_codon_frame": "1"})
                for t, lab, _nt in sets[sid][2]
            ]
            return {"GermlineSet": [{"allele_descriptions": descs}]}

        monkeypatch.setattr(ogrdb, "get_germline_set", get_set)
        monkeypatch.setattr(
            ogrdb,
            "_fetch_gapped_fasta",
            lambda sid, _ver: {lab: nt for t, lab, nt in sets[sid][2] if t == "V"},
        )
        return ogrdb

    @staticmethod
    def _names(buckets, chain, gene_type):
        return [h.split("|")[1] for h, _ in buckets.get(("Mus_musculus", chain, gene_type), [])]

    def test_bare_species_takes_every_strain(self, ogrdb):
        buckets, vers = ogrdb.fetch_species("Mus musculus", species_id="2")
        assert self._names(buckets, "H", "V") == ["IGHV1-1*01"]
        assert self._names(buckets, "K", "J") == ["IGKJ1*01"]
        assert len(vers) == 4

    def test_a_chain_a_higher_source_supplies_is_not_fetched(self, ogrdb, monkeypatch):
        """Priority is per species and chain: GENE-DB supplying mouse IGK
        keeps OGRDB's IGK sets out without costing it IGH."""
        fetched = []
        get_set = ogrdb.get_germline_set
        monkeypatch.setattr(
            ogrdb, "get_germline_set", lambda sid, ver: fetched.append(sid) or get_set(sid, ver)
        )
        buckets, vers = ogrdb.fetch_species(
            "Mus musculus", species_id="2", supplied={("Mus_musculus", "K"): "GENE-DB"}
        )
        assert fetched == ["H6"]
        assert {chain for _, chain, _ in buckets} == {"H"}
        assert len(vers) == 1

    def test_a_strain_still_gets_the_strain_free_sets(self, ogrdb):
        buckets, _ = ogrdb.fetch_species(
            "Mus musculus", entries=[("C57BL/6J", None)], species_id="2"
        )
        assert self._names(buckets, "K", "J") == ["IGKJ1*01"]
        assert ("Mus_musculus", "H", "V") not in buckets

    def test_shared_allele_once_and_colliding_label_kept_per_strain(self, ogrdb):
        buckets, _ = ogrdb.fetch_species(
            "Mus musculus", entries=[("C57BL/6J", None), ("NZB/BlNJ", None)], species_id="2"
        )
        assert self._names(buckets, "K", "V") == [
            "IGKV-AAAA",
            "IGKV-YKPT_C57BL-6J",
            "IGKV-YKPT_NZB-BlNJ",
        ]

    def test_unknown_strain(self, ogrdb):
        with pytest.raises(ValueError, match="Strain 'BALB/c' not found"):
            ogrdb.fetch_species("Mus musculus", entries=[("BALB/c", None)], species_id="2")

    def test_main_pins_each_strain_with_the_strain_free_sets(self, ogrdb, tmp_path, monkeypatch):
        monkeypatch.setattr(
            ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus musculus", "id": "2"}]
        )
        _, per_entry = ogrdb.main(
            species=[{"label": "Mus musculus", "strains": ["C57BL/6", "C57BL/6J"]}],
            output_dir=tmp_path,
        )
        assert sorted(per_entry[("Mus musculus", "C57BL/6", None)]) == [
            "C57BL/6 IGH H6",
            "all strains IGK KJ",
        ]
        assert sorted(per_entry[("Mus musculus", "C57BL/6J", None)]) == [
            "C57BL/6J IGK K6J",
            "all strains IGK KJ",
        ]
        kj = (tmp_path / "fasta" / "Mus_musculus_KJ.fasta").read_text()
        assert kj.count(">") == 1  # the strain-free set, written once

    @pytest.mark.parametrize(
        "species,message",
        [
            # The bare IGH entry covers no strain's other loci, so C57BL/6 is
            # still fetched for them and named.
            (
                [
                    {"label": "Mus musculus", "loci": ["IGH"]},
                    {"label": "Mus musculus", "strains": ["C57BL/6"]},
                ],
                "Fetching OGRDB: Mus musculus (strains=C57BL/6)",
            ),
            # A bare entry for every locus covers the strain entry outright.
            (
                ["Mus musculus", {"label": "Mus musculus", "strains": ["C57BL/6"]}],
                "Fetching OGRDB: Mus musculus",
            ),
        ],
    )
    def test_main_names_the_strains_it_fetches(
        self, ogrdb, tmp_path, monkeypatch, species, message
    ):
        from gracer.germline_db.builder._common import _reporting

        monkeypatch.setattr(
            ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus musculus", "id": "2"}]
        )
        lines: list[str] = []
        with _reporting(lines.append):
            ogrdb.main(species=species, output_dir=tmp_path)
        assert [line.strip() for line in lines if "Fetching OGRDB" in line] == [message]

    def test_main_pins_entries_that_differ_only_in_loci_apart(self, ogrdb, tmp_path, monkeypatch):
        monkeypatch.setattr(
            ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus musculus", "id": "2"}]
        )
        _, per_entry = ogrdb.main(
            species=[
                {"label": "Mus musculus", "loci": ["IGH"]},
                {"label": "Mus musculus", "loci": ["IGK"]},
            ],
            output_dir=tmp_path,
        )
        assert sorted(per_entry[("Mus musculus", None, ("IGH",))]) == ["C57BL/6 IGH H6"]
        assert sorted(per_entry[("Mus musculus", None, ("IGK",))]) == [
            "C57BL/6J IGK K6J",
            "NZB/BlNJ IGK KNZB",
            "all strains IGK KJ",
        ]

    @staticmethod
    def _main(ogrdb, monkeypatch, tmp_path, species, pins):
        """Run ogrdb.main with *pins* ({(label, strain, loci): set_versions})
        on the species entries they belong to, as a lockfile carries them."""

        def key(item):
            strains = item.get("strains")
            strain = strains[0] if isinstance(strains, list) else strains
            return item["label"], strain, tuple(item["loci"]) if item.get("loci") else None

        species = [
            {**item, "set_versions": pins[key(item)]} if key(item) in pins else item
            for item in species
        ]
        monkeypatch.setattr(
            ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus musculus", "id": "2"}]
        )
        fetched = []
        get_set = ogrdb.get_germline_set
        monkeypatch.setattr(
            ogrdb,
            "get_germline_set",
            lambda sid, ver: fetched.append((sid, ver)) or get_set(sid, ver),
        )
        _, per_entry = ogrdb.main(species=species, output_dir=tmp_path)
        return fetched, per_entry

    def test_main_keeps_the_pins_of_a_strain_entry_a_bare_one_covers(
        self, ogrdb, tmp_path, monkeypatch
    ):
        """A bare entry fetches the strain's sets for it, so it fetches them
        at the strain entry's pins, and the lockfile records them there."""
        fetched, per_entry = self._main(
            ogrdb,
            monkeypatch,
            tmp_path,
            [{"label": "Mus musculus"}, {"label": "Mus musculus", "strains": ["C57BL/6"]}],
            {("Mus musculus", "C57BL/6", None): {"C57BL/6 IGH H6": 2}},
        )
        assert ("H6", "2") in fetched
        assert per_entry[("Mus musculus", None, None)]["C57BL/6 IGH H6"] == 2

    @pytest.mark.parametrize("bare_pin, ok", [(1, True), (2, False)])
    def test_main_pins_a_set_two_entries_pin_once(self, ogrdb, tmp_path, monkeypatch, bare_pin, ok):
        """Entries pinning one set to the same version (as gracer's own
        lockfiles do) pass; different versions fail naming both entries."""
        species = [{"label": "Mus musculus"}, {"label": "Mus musculus", "loci": ["IGK"]}]
        pins = {
            ("Mus musculus", None, None): {"all strains IGK KJ": bare_pin},
            ("Mus musculus", None, ("IGK",)): {"all strains IGK KJ": 1},
        }
        if ok:
            self._main(ogrdb, monkeypatch, tmp_path, species, pins)
            return
        with pytest.raises(
            ValueError,
            match=r"version 2 by the 'Mus musculus' entry and to 1 by the 'Mus musculus' entry \(loci: \[IGK\]\)",
        ):
            self._main(ogrdb, monkeypatch, tmp_path, species, pins)

    _ALL_SETS = ["C57BL/6 IGH H6", "C57BL/6J IGK K6J", "NZB/BlNJ IGK KNZB", "all strains IGK KJ"]

    @pytest.mark.parametrize(
        "species, pins",
        [
            (
                [{"label": "Mus musculus"}, {"label": "Mus musculus", "loci": ["IGK"]}],
                {
                    ("Mus musculus", None, None): _ALL_SETS,
                    ("Mus musculus", None, ("IGK",)): _ALL_SETS[1:],
                },
            ),
            (
                [
                    {"label": "Mus musculus", "strains": ["C57BL/6J"], "loci": ["IGK"]},
                    {"label": "Mus musculus"},
                ],
                {
                    ("Mus musculus", "C57BL/6J", ("IGK",)): [
                        "C57BL/6J IGK K6J",
                        "all strains IGK KJ",
                    ],
                    ("Mus musculus", None, None): _ALL_SETS,
                },
            ),
        ],
    )
    def test_main_writes_the_sets_entries_share_once(
        self, ogrdb, tmp_path, monkeypatch, species, pins
    ):
        """Entries for one species whose loci overlap ask for some sets twice;
        each set is written once, and a label two strains use for different
        genes is kept apart whichever entry asked for which strain."""
        monkeypatch.setattr(
            ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus musculus", "id": "2"}]
        )
        _, per_entry = ogrdb.main(species=species, output_dir=tmp_path)
        fasta = tmp_path / "fasta"
        kv = (fasta / "Mus_musculus_KV.fasta").read_text().splitlines()
        assert [line.split("|")[1] for line in kv if line.startswith(">")] == [
            "IGKV-AAAA",
            "IGKV-YKPT_C57BL-6J",
            "IGKV-YKPT_NZB-BlNJ",
        ]
        assert (fasta / "Mus_musculus_KJ.fasta").read_text().count(">") == 1
        assert {key: sorted(vers) for key, vers in per_entry.items()} == pins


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


@pytest.mark.parametrize(
    "item, expanded",
    [
        ("Homo sapiens", [{"label": "Homo sapiens"}]),
        ({"label": "Homo sapiens"}, [{"label": "Homo sapiens"}]),
        (
            {"label": "Mus musculus", "strains": "C57BL/6"},
            [{"label": "Mus musculus", "strains": "C57BL/6"}],
        ),
        (
            {"label": "Mus musculus", "strains": ["C57BL/6", "BALB/c"]},
            [
                {"label": "Mus musculus", "strains": "C57BL/6"},
                {"label": "Mus musculus", "strains": "BALB/c"},
            ],
        ),
    ],
)
def test_expand_species_items(item, expanded):
    assert _expand_species_items([item]) == expanded


class TestValidateSpecies:
    @pytest.fixture(autouse=True)
    def _ogrdb_species(self, monkeypatch):
        from gracer.germline_db.sources import ogrdb

        listed = [{"label": "Homo sapiens"}, {"label": "Mus musculus"}, {"label": "Macaca mulatta"}]
        monkeypatch.setattr(ogrdb, "list_ogrdb_species", lambda: listed)

    def test_valid_species(self):
        validate_species(["Homo sapiens", "Mus musculus", "Macaca mulatta"])

    def test_unknown_species_raises(self):
        with pytest.raises(ValueError, match="OGRDB carries no species labelled"):
            validate_species(["Canis lupus"])

    def test_unknown_species_suggests_the_close_label(self):
        with pytest.raises(
            ValueError, match=r"'Macaca mulata' \(did you mean 'Macaca mulatta'\?\)"
        ):
            validate_species(["Macaca mulata"])

    def test_unreachable_ogrdb_is_an_error_not_a_guess(self, monkeypatch):
        """A hard-coded fallback list passed species OGRDB had dropped and
        refused ones it had added; failing to reach OGRDB now says so."""
        from gracer.germline_db.sources import ogrdb

        def unreachable():
            raise requests.ConnectionError("offline")

        monkeypatch.setattr(ogrdb, "list_ogrdb_species", unreachable)
        with pytest.raises(requests.ConnectionError):
            validate_species(["Homo sapiens"])
        # A caller that has the list does not need OGRDB.
        validate_species(["Homo sapiens"], available={"Homo sapiens"})


class TestWriteFastas:
    def test_writes_one_file_per_chain_and_gene_and_returns_the_species(self, tmp_path):
        buckets = {
            ("Homo_sapiens", "H", "V"): [
                (_make_header("IGHV1-2*01", "Homo sapiens", "V", True), "MKVS")
            ],
            ("Homo_sapiens", "H", "J"): [
                (_make_header("IGHJ1*01", "Homo sapiens", "J", True), "WGQGT")
            ],
        }
        assert _write_bucket_dir(buckets, tmp_path, "fasta") == {"Homo_sapiens"}
        fasta_dir = tmp_path / "fasta"
        assert (fasta_dir / "Homo_sapiens_HV.fasta").exists()
        assert (fasta_dir / "Homo_sapiens_HJ.fasta").exists()

    def test_buildable_chains_need_both_v_and_j(self, tmp_path):
        """A chain counts as supplied once its V and J files are written; a
        species key may itself hold underscores."""
        from gracer.germline_db.sources.genedb import buildable_chains

        buckets = {
            (species, chain, gene): [("h", "SEQ")]
            for species, chain, genes in (
                ("Homo_sapiens", "H", "VJD"),
                ("Homo_sapiens", "K", "V"),
                ("Ovis_aries", "H", "D"),
                ("Gorilla_gorilla_gorilla", "L", "VJ"),
            )
            for gene in genes
        }
        _write_bucket_dir(buckets, tmp_path, "fasta")
        assert buildable_chains(tmp_path) == {
            ("Homo_sapiens", "H"),
            ("Gorilla_gorilla_gorilla", "L"),
        }

    def test_appends_to_existing_file(self, tmp_path):
        buckets1 = {("Homo_sapiens", "H", "V"): [("h1", "SEQ1")]}
        buckets2 = {("Homo_sapiens", "H", "V"): [("h2", "SEQ2")]}
        _write_bucket_dir(buckets1, tmp_path, "fasta")
        _write_bucket_dir(buckets2, tmp_path, "fasta")
        content = (tmp_path / "fasta" / "Homo_sapiens_HV.fasta").read_text()
        assert "SEQ1" in content
        assert "SEQ2" in content

    def test_non_ascii_header_round_trips(self, tmp_path):
        """The fetched FASTAs were written and read in the locale's encoding,
        so on Windows a header character the code page lacks failed the build."""
        from gracer.germline_db._imgt import make_header
        from gracer.germline_db.alignments.formatting import read_alignment, read_nt_records

        header = make_header("XαÐ", "IGHV1-2*01", "Homo sapiens", "F", "V-REGION")
        _write_bucket_dir({("Homo_sapiens", "H", "V"): [(header, "MKVS")]}, tmp_path, "fasta")
        _write_bucket_dir({("Homo_sapiens", "H", "V"): [(header, "ATG")]}, tmp_path, "fasta_nt")

        fasta = tmp_path / "fasta" / "Homo_sapiens_HV.fasta"
        assert header in fasta.read_bytes().decode("utf-8")
        assert read_alignment(fasta, region_name="V-REGION") == {
            ("Homo sapiens", "IGHV1-2*01"): "MKVS"
        }
        assert read_nt_records(tmp_path / "fasta_nt" / "Homo_sapiens_HV.fasta") == {
            ("Homo_sapiens", "IGHV1-2*01"): (header, "ATG")
        }


# ── sources.genedb pure-function unit tests ─────────────────────────────────────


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
        ">X12345|IGHV1-1*01|Rattus norvegicus|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">X67890|IGHJ1*01|Rattus norvegicus|F|J-REGION||||||1||||| | \n"
        "TGGGGTCAGGGCACCCTGGTCACC\n"
    )

    @pytest.mark.parametrize(
        "label_chains, written",
        [(None, True), ({"Rattus norvegicus": None}, True), ({"Homo sapiens": None}, False)],
        ids=["no_filter", "filter_includes", "filter_excludes"],
    )
    def test_species_filter(self, tmp_path, label_chains, written):
        _split_and_write(self._FASTA, label_chains=label_chains, output_dir=tmp_path)
        names = [f.name for f in (tmp_path / "fasta").glob("*.fasta")]
        assert any("Rattus_norvegicus" in n for n in names) is written


def test_ogrdb_listing_counts_what_each_label_builds(monkeypatch):
    """OGRDB files mouse IGKV under a strain and IGKJ under none. Counted set
    by set, neither row had both V and J, so `list-species` hid mouse light
    chains that a bare label, or ``strains: [C57BL/6J]``, does build."""
    from gracer.germline_db.sources import list_available
    from gracer.germline_db.sources import ogrdb as fetch_ogrdb

    sets = {
        "H6": ("C57BL/6", "IGH", [("V", "IGHV1"), ("J", "IGHJ1")]),
        "HB": ("BALB/c", "IGH", [("V", "IGHV1"), ("V", "IGHV2"), ("J", "IGHJ1")]),
        "K6J": ("C57BL/6J", "IGK", [("V", "IGKV1")]),
        "KJ": ("", "IGK", [("J", "IGKJ1"), ("J", "IGKJ2")]),
    }
    monkeypatch.setattr(fetch_ogrdb, "list_ogrdb_species", lambda: [{"label": "Mus", "id": 1}])
    monkeypatch.setattr(
        fetch_ogrdb,
        "list_germline_sets",
        lambda _id: [
            {"germline_set_id": sid, "locus": locus, "species_subgroup": sub}
            for sid, (sub, locus, _) in sets.items()
        ],
    )
    monkeypatch.setattr(
        fetch_ogrdb,
        "get_germline_set",
        lambda sid, _v: {
            "GermlineSet": [
                {
                    "allele_descriptions": [
                        {"sequence_type": t, "label": lab} for t, lab in sets[sid][2]
                    ]
                }
            ]
        },
    )
    rows = {e["strain"]: e for e in list_available.list_ogrdb_available()}
    assert rows[None]["strains"] == 3
    # IGHV1 in two strains counts once.
    assert rows[None]["counts"] == {"IGH": {"V": 2, "J": 1}, "IGK": {"V": 1, "J": 2}}
    assert rows["C57BL/6J"]["counts"] == {"IGK": {"V": 1, "J": 2}}
    assert rows["BALB/c"]["counts"] == {"IGH": {"V": 2, "J": 1}, "IGK": {"J": 2}}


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
            ">G|IGHV1-1*01|Canis lupus familiaris_Boxer|F|V-REGION|||||||||| | \n"
            + "ATG" * 10
            + "\n"
            ">H|IGHV1-2*01|Canis lupus familiaris_boxer|F|V-REGION|||||||||| | \n"
            + "ATG"
            * 10
            + "\n"
            ">I|IGKV1-1*01|Canis lupus familiaris_Basenji|F|V-REGION|||||||||| | \n"
            + "ATG" * 10
            + "\n"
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
                [
                    ("Mus_musculus", "H", "V"),
                    ("Mus_musculus", "H", "J"),
                    ("Mus_musculus", "L", "V"),
                ],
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
    monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: TestStrainLabels._FASTA)
    _, entries = list_genedb_available()
    by_label = {e["label"]: e for e in entries}
    assert by_label["Mus musculus"]["counts"]["IGH"] == {"V": 3}
    assert by_label["Mus musculus"]["strains"] == 2
    assert by_label["Mus musculus_BALB/c"]["counts"]["IGH"] == {"V": 1}
    assert by_label["Mus musculus_BALB/c"]["strains"] == 0
    # A subspecies is its own row and does not feed the species row.
    assert by_label["Mus musculus castaneus"]["counts"]["IGH"] == {"V": 1}


def test_list_genedb_available_counts_what_the_filters_keep(monkeypatch):
    """Species requests judge GENE-DB on what the build keeps: a locus the
    filters empty must not be assigned to it. A label with nothing left is
    still listed, so it reads as carried rather than unknown."""
    from gracer.germline_db.sources import genedb as fetch_genedb
    from gracer.germline_db.sources.list_available import list_genedb_available

    fasta = (
        ">A|IGHV1-1*01|Ovis aries|P|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">B|IGHJ1*01|Ovis aries|F|J-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ">C|IGKV1*01|Lama glama|P|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
    )
    monkeypatch.setattr(fetch_genedb, "resolve_release", lambda d: "2026-09-14_stub")
    monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: fasta)
    _, raw = list_genedb_available()
    _, kept = list_genedb_available(None, exclude_pseudogenes=True)
    assert {e["label"]: e["counts"] for e in raw}["Ovis aries"]["IGH"] == {"V": 1, "J": 1}
    by_label = {e["label"]: e["counts"] for e in kept}
    assert by_label["Ovis aries"]["IGH"] == {"J": 1}
    assert by_label["Lama glama"] == {}


def test_list_species_query_skips_other_species_sets(monkeypatch):
    from gracer.germline_db.sources import list_available
    from gracer.germline_db.sources import ogrdb as fetch_ogrdb

    listed = []
    monkeypatch.setattr(
        fetch_ogrdb,
        "list_ogrdb_species",
        lambda: [{"label": "Homo sapiens", "id": 1}, {"label": "Macaca mulatta", "id": 2}],
    )
    monkeypatch.setattr(fetch_ogrdb, "list_germline_sets", lambda sp_id: listed.append(sp_id) or [])
    list_available.list_ogrdb_available("MACACA")
    assert listed == [2]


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
        fetch_vquest,
        "_download_fasta",
        lambda rel, dir_name, ig_or_tr, gene: files[f"{dir_name}/{ig_or_tr}/{gene}.fasta.gz"],
    )
    release, entries = list_vquest_available()
    assert release == "202639-1"
    assert entries == [
        {"label": "Chondrichthyes", "loci": ["IGH"], "counts": {"IGH": {"V": 2, "J": 1}}},
        # The label round-trips to the directory name through label_to_key.
        {"label": "Mus musculus C57BL6J", "loci": ["TRB"], "counts": {"TRB": {"V": 1}}},
    ]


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

        monkeypatch.setattr(fetch_genedb, "resolve_release", lambda v: "2026-05-11_stub")
        monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: "")
        monkeypatch.setattr(fetch_genedb, "_accumulate_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_genedb, "_write_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_genedb, "_check_labels_carried", lambda *a, **k: None)

    def test_preserves_loci_field(self, tmp_path):
        from gracer.germline_db.sources import genedb as fetch_genedb

        out = fetch_genedb.main(
            species=[
                {"label": "Homo sapiens", "loci": ["TRA", "TRB", "TRG", "TRD"], "version": "latest"}
            ],
            output_dir=tmp_path,
        )
        assert out == [
            {
                "label": "Homo sapiens",
                "loci": ["TRA", "TRB", "TRG", "TRD"],
                "version": "2026-05-11_stub",
            }
        ]

    def test_rewrites_version_to_the_release_directory(self, tmp_path):
        """The lockfile records the directory name, which pins the release
        with no GitHub API call; the date alone needs one."""
        from gracer.germline_db.sources import genedb as fetch_genedb

        out = fetch_genedb.main(
            species=[{"label": "Vicugna pacos", "version": "latest"}],
            output_dir=tmp_path,
        )
        assert out[0]["version"] == "2026-05-11_stub"

    def test_string_species_becomes_label_dict(self, tmp_path):
        from gracer.germline_db.sources import genedb as fetch_genedb

        out = fetch_genedb.main(species=["Mus musculus"], output_dir=tmp_path)
        assert out == [{"label": "Mus musculus", "version": "2026-05-11_stub"}]


class TestOneLabelAtTwoReleases:
    """Human IG at one release beside human TCR at another (a preset plus a
    `--latest` add) took IG and TCR from both releases, mixing them."""

    @pytest.fixture
    def asked(self, monkeypatch):
        from gracer.germline_db.sources import genedb as fetch_genedb

        asked: dict[str, object] = {}
        monkeypatch.setattr(fetch_genedb, "resolve_release", lambda v: f"rel-{v}")
        monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: d)
        monkeypatch.setattr(
            fetch_genedb,
            "_accumulate_buckets",
            lambda text, chains, *_a: asked.update({text: chains}),
        )
        monkeypatch.setattr(fetch_genedb, "_write_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_genedb, "_check_labels_carried", lambda *a, **k: None)
        return asked

    def test_each_release_supplies_only_its_own_loci(self, asked, tmp_path):
        from gracer.germline_db.sources import genedb as fetch_genedb

        fetch_genedb.main(
            species=[
                {"label": "Homo sapiens", "loci": ["IGH"], "version": "A"},
                {"label": "Homo sapiens", "loci": ["TRB"], "version": "B"},
            ],
            output_dir=tmp_path,
        )
        assert asked == {
            "rel-A": {"Homo sapiens": frozenset({"H"})},
            "rel-B": {"Homo sapiens": frozenset({"B"})},
        }

    @pytest.mark.parametrize("second_loci", [["IGH", "IGK"], None])
    def test_one_locus_at_two_releases_fails(self, asked, tmp_path, second_loci):
        from gracer.germline_db.sources import genedb as fetch_genedb

        second = {"label": "Homo sapiens", "version": "B"}
        if second_loci:
            second["loci"] = second_loci
        with pytest.raises(ValueError, match="two releases, rel-A and rel-B, for (IGH|every)"):
            fetch_genedb.main(
                species=[{"label": "Homo sapiens", "loci": ["IGH"], "version": "A"}, second],
                output_dir=tmp_path,
            )
        assert asked == {}  # nothing downloaded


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


def test_a_github_reply_that_is_not_a_listing_is_a_download_error():
    """GitHub answers some failures with an object; iterating it was an
    AttributeError traceback."""
    from unittest import mock

    from gracer.germline_db.sources import _http

    resp = mock.Mock(json=lambda: {"message": "Not Found"})
    with mock.patch.object(_http.session, "get", return_value=resp):
        with pytest.raises(RuntimeError, match="not a directory listing: Not Found"):
            _http.list_archive_dirs("https://api.github.com/repos/example/shape-test/contents")


@pytest.mark.parametrize("reply", [{"other": []}, ["x"], {"species": "x"}])
def test_an_ogrdb_reply_of_another_shape_is_a_download_error_and_not_kept(
    reply, monkeypatch, tmp_path
):
    """It was a KeyError or TypeError traceback, and kept as the last good
    copy for offline rebuilds."""
    from gracer.germline_db.sources import ogrdb

    monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(ogrdb, "_request", lambda _url: reply)
    with pytest.raises(RuntimeError, match="not the 'species' list expected"):
        ogrdb.list_ogrdb_species()
    assert not list(tmp_path.rglob("*.gz"))


def test_release_file_listing_sends_the_github_token(monkeypatch):
    """`db list-species` lists a V-QUEST release through the GitHub API, so it
    needs the token's higher limit as much as a build does."""
    from unittest import mock

    from gracer.germline_db.sources import _http, vquest

    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    resp = mock.Mock(json=lambda: {"tree": []})
    vquest.list_release_files.cache_clear()
    with mock.patch.object(_http.session, "get", return_value=resp) as get:
        assert vquest.list_release_files("x") == ()
    vquest.list_release_files.cache_clear()
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer tok"


def test_github_token_newline_is_stripped(monkeypatch):
    """A token from `$(cat token-file)` or a secrets file keeps its newline;
    requests then refuses the header and prints it, token included."""
    import requests

    from gracer.germline_db.sources import _http

    monkeypatch.setenv("GITHUB_TOKEN", "tok\n")
    headers = _http._github_headers()
    assert headers["Authorization"] == "Bearer tok"
    requests.Request("GET", "https://api.github.com", headers=headers).prepare()


# ── sources.vquest pure-function unit tests ────────────────────────────────────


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

        monkeypatch.setattr(fetch_vquest, "list_releases", lambda: sorted(self._SAMPLE))

    @pytest.mark.parametrize(
        "pin, expected",
        [
            (None, ("2026-08-17_VQUEST_202631-1", "202631-1")),
            ("latest", ("2026-08-17_VQUEST_202631-1", "202631-1")),
            ("202630-2", ("2026-08-10_VQUEST_202630-2", "202630-2")),  # IMGT release
            ("2026-08-10", ("2026-08-10_VQUEST_202630-2", "202630-2")),  # archive date
        ],
    )
    def test_pin_forms_resolve(self, pin, expected):
        from gracer.germline_db.sources import vquest as fetch_vquest

        assert fetch_vquest.resolve_release(pin) == expected

    def test_a_release_directory_resolves_without_listing(self, monkeypatch):
        """A lockfile's pin: no GitHub API call (60 an hour without a token)."""
        from gracer.germline_db.sources import genedb, vquest

        def no_listing():
            raise AssertionError("no API listing for a full release name")

        monkeypatch.setattr(vquest, "list_releases", no_listing)
        monkeypatch.setattr(genedb, "list_releases", no_listing)
        assert vquest.resolve_release("2026-08-17_VQUEST_202631-1") == (
            "2026-08-17_VQUEST_202631-1",
            "202631-1",
        )
        assert genedb.resolve_release("2026-09-14_GENEDB_202637-7") == "2026-09-14_GENEDB_202637-7"
        # Archive releases before 2022-11 carry other prefixes; a build from
        # one records its name in the lockfile all the same.
        assert genedb.resolve_release("2019-07-03_WBM_201926-0") == "2019-07-03_WBM_201926-0"

    def test_an_old_release_directory_passes_validation(self):
        from gracer.germline_db.builder.config import _validate_build_config

        for release in ("2019-07-03_WBM_201926-0", "2022-01-17_JH-GeneDL_20222-7"):
            _validate_build_config(
                {"gene_db": {"species": [{"label": "Homo sapiens", "version": release}]}}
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
            fetch_vquest,
            "resolve_release",
            lambda v: ("2026-08-17_VQUEST_202631-1", "202631-1"),
        )
        monkeypatch.setattr(
            fetch_vquest,
            "_download_fasta",
            lambda *a, **k: ">stub|IGHV1*01|Chondrichthyes|F|V-REGION\nACGT\n",
        )
        monkeypatch.setattr(fetch_vquest, "list_release_files", vquest_listing("Chondrichthyes"))
        monkeypatch.setattr(fetch_vquest, "_accumulate_buckets", lambda *a, **k: None)
        monkeypatch.setattr(fetch_vquest, "_write_buckets", lambda *a, **k: None)

    def test_version_rewritten_to_the_release_directory(self, tmp_path):
        from gracer.germline_db.sources import vquest as fetch_vquest

        for pin in ("latest", "202631-1", "2026-08-17"):
            resolved, _ = fetch_vquest.main(
                species=[{"label": "Chondrichthyes", "loci": ["IGH"], "version": pin}],
                output_dir=tmp_path,
            )
            assert resolved == [
                {
                    "label": "Chondrichthyes",
                    "version": "2026-08-17_VQUEST_202631-1",
                    "loci": ["IGH"],
                }
            ]

    def test_string_species_becomes_label_dict(self, tmp_path):
        from gracer.germline_db.sources import vquest as fetch_vquest

        resolved, _ = fetch_vquest.main(
            species=["Chondrichthyes"],
            output_dir=tmp_path,
        )
        assert resolved == [{"label": "Chondrichthyes", "version": "2026-08-17_VQUEST_202631-1"}]


class TestVquestTcrLoci:
    """A V-QUEST entry builds TCR germlines for any species: named, or by
    naming no loci at all. TCR used to come only for human and mouse unless
    named, a rule that read as "no loci means antibodies only"."""

    _TRAV = ">A|TRAV1-1*01|Macaca mulatta|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"

    @pytest.fixture(autouse=True)
    def _stub_network(self, monkeypatch):
        from gracer.germline_db.sources import vquest as fetch_vquest

        monkeypatch.setattr(
            fetch_vquest,
            "resolve_release",
            lambda v: ("2026-08-17_VQUEST_202631-1", "202631-1"),
        )
        monkeypatch.setattr(fetch_vquest, "_download_fasta", lambda *a: self._TRAV)
        monkeypatch.setattr(fetch_vquest, "list_release_files", vquest_listing("Macaca_mulatta"))

    def test_explicit_tcr_loci(self, tmp_path):
        from gracer.germline_db.sources import vquest as fetch_vquest

        _, written = fetch_vquest.main(
            species=[{"label": "Macaca mulatta", "loci": ["TRA"]}], output_dir=tmp_path
        )
        assert written == {"Macaca_mulatta"}
        assert (tmp_path / "fasta" / "Macaca_mulatta_AV.fasta").exists()

    def test_unknown_label_fails_before_any_download(self, tmp_path, monkeypatch):
        """A typo used to make ~20 requests that 404ed before a generic error."""
        from gracer.germline_db.sources import vquest as fetch_vquest

        def no_download(*_args):
            raise AssertionError("nothing should be downloaded")

        monkeypatch.setattr(fetch_vquest, "_download_fasta", no_download)
        with pytest.raises(
            ValueError, match=r"'Macaca mulata' \(did you mean 'Macaca mulatta'\?\)"
        ):
            fetch_vquest.main(species=[{"label": "Macaca mulata"}], output_dir=tmp_path)

    def test_bare_label_takes_tcr_too(self, tmp_path):
        from gracer.germline_db.sources import vquest as fetch_vquest

        _, written = fetch_vquest.main(species=[{"label": "Macaca mulatta"}], output_dir=tmp_path)
        assert written == {"Macaca_mulatta"}


class TestPartialFlag:
    """IMGT's partial field must survive the fetchers' header rewrite, or
    exclude_partial cannot see it. It used to be written empty, so the filter
    never dropped a GENE-DB, OGRDB or V-QUEST record."""

    _FASTA = (
        ">A|IGKV9-1*01|Rattus norvegicus|F|V-REGION|1..300|300 nt|1| | | | |300+0=300| | |\n"
        + "ATG" * 10
        + "\n"
        ">B|IGKV9-1*02|Rattus norvegicus|F|V-REGION|1..250|250 nt|1| | | | |250+50=300|partial in 5'| |\n"
        + "ATG"
        * 10
        + "\n"
        ">C|IGKV9-1*03|Rattus norvegicus|F|V-REGION|1..280|280 nt|1| | | | |280+20=300|partial in 3'| |\n"
        + "ATG"
        * 10
        + "\n"
        ">D|IGKV9-1*04|Rattus norvegicus|F|V-REGION|1..230|230 nt|1| | | | |230+70=300|partial in 5' and in 3' | |\n"
        + "ATG" * 10
        + "\n"
    )

    @pytest.mark.parametrize(
        "mode,kept",
        [
            ("none", {"*01", "*02", "*03", "*04"}),
            ("5prime", {"*01", "*03"}),
            ("all", {"*01"}),
        ],
    )
    def test_filter_reads_the_flag_through_the_rewrite(self, tmp_path, mode, kept):
        from gracer.germline_db.alignments.formatting import read_alignment

        _split_and_write(self._FASTA, output_dir=tmp_path)
        (fasta,) = (tmp_path / "fasta").glob("*KV.fasta")
        alleles = read_alignment(fasta, region_name="V-REGION", exclude_partial=mode)
        assert {allele[-3:] for _, allele in alleles} == kept

    def test_nt_germlines_follow_the_build_filters(self, tmp_path):
        """The nucleotide germlines igblastn is built from used to keep the
        pseudogenes and partial references the filters drop from V, and the
        3'-partial references that stop before IMGT 104, which formatting
        drops from V whatever the filters say."""
        import json

        from gracer.germline_db.alignments import formatting

        codons = ["AAG"] * 108
        codons[22] = codons[103] = "TGT"  # the conserved Cys at IMGT 23 and 104
        v_nt = "".join(codons)
        tail = " | | | | |324+0=324|{}| |"
        fasta = (
            "".join(
                f">{acc}|IGHV1-1*{n}|Homo sapiens|{func}|V-REGION|1..324|324 nt|1"
                + tail.format(partial)
                + f"\n{v_nt}\n"
                for acc, n, func, partial in (
                    ("A", "01", "F", " "),
                    ("B", "02", "P", " "),
                    ("C", "03", "F", "partial in 5'"),
                    ("D", "04", "ORF", " "),
                )
            )
            + (
                # Kept by the 5prime filter, but stops before the Cys at IMGT 104.
                ">F|IGHV1-1*05|Homo sapiens|F|V-REGION|1..300|300 nt|1| | | | |300+0=300|partial in 3'| |\n"
                f"{v_nt[:300]}\n"
            )
            + (
                ">E|IGHJ1*01|Homo sapiens|F|J-REGION|1..42|42 nt|1| | | | |42+0=42| | |\n"
                "TGGGGTCAGGGTACCCTGGTGACCGTGAGCAGCGCCACCAAG\n"
            )
        )
        aa, nt = {}, {}
        _accumulate_buckets(fasta, None, aa, nt)
        _write_buckets(aa, tmp_path, nt, tmp_path)
        (tmp_path / "alignments").mkdir()
        formatting.main(work_dir=tmp_path, exclude_pseudogenes=True, exclude_partial="5prime")
        db = json.loads((tmp_path / "alignments" / "database.json").read_text())
        assert set(db["V_nt"]["H"]["Homo sapiens"]) == set(db["V"]["H"]["Homo sapiens"])
        assert set(db["V"]["H"]["Homo sapiens"]) == {"IGHV1-1*01"}

    def test_unflagged_header_is_unchanged(self):
        from gracer.germline_db._imgt import make_header

        assert make_header("S", "A", "SP", "F", "R") == "S|A|SP|F|R||||||||||| | |"

    @pytest.mark.parametrize(
        "value,mode",
        [
            (False, "none"),
            (True, "all"),
            ("none", "none"),
            ("5prime", "5prime"),
            ("all", "all"),
        ],
    )
    def test_config_values(self, value, mode):
        from gracer.germline_db.builder.config import _partial_mode

        assert _partial_mode(value) == mode

    def test_config_rejects_unknown_value(self):
        from gracer.exceptions import DatabaseError
        from gracer.germline_db.builder.config import _partial_mode

        with pytest.raises(DatabaseError, match="exclude_partial"):
            _partial_mode("3prime")


# ── J reading frame ────────────────────────────────────────────────────────────


class TestJFrame:
    """_j_frame overrides a source's J frame only for the one frame that reads
    an FR4 (W/F-G-x-G near the end); see its docstring for the alleles."""

    # GENE-DB 2026-05-11 gives IGLJ2A*01 codon_start 1; IGLJ2*01, identical, has 2.
    IGLJ2A = "tgtggtattcggcggagggaccaagctgaccgtcctag"
    # V-QUEST headers carry no codon_start, so every shark J arrived as frame 0.
    HETERODONTUS_IGHJ1 = "acgccatggactactggggacaagggaccatggtgacggtgactgcag"
    # No frame reads W/F-G-x-G: the declared frame stands.
    ORECTOLOBUS_IGHJ1 = "cccgagaaaggagttggcaccgtactgaccgtgagaa"
    TRAJ35 = "gataggctttgggaatgtgctgcattgcgggtccggcactcaagtgattgttttaccac"

    def test_wrong_codon_start_is_corrected(self):
        from gracer.germline_db.translate import _j_frame, _translate

        assert _j_frame(self.IGLJ2A, 0) == 1
        assert _translate(self.IGLJ2A, 1) == "VVFGGGTKLTVL"

    def test_missing_codon_start_is_found(self):
        from gracer.germline_db.translate import _j_frame, _translate

        assert _j_frame(self.HETERODONTUS_IGHJ1, 0) == 2
        assert _translate(self.HETERODONTUS_IGHJ1, 2) == "AMDYWGQGTMVTVTA"

    def test_correct_frame_is_kept(self):
        from gracer.germline_db.translate import _j_frame

        assert _j_frame(self.IGLJ2A, 1) == 1

    @pytest.mark.parametrize("nt, declared", [(ORECTOLOBUS_IGHJ1, 0), (TRAJ35, 1)])
    def test_no_motif_in_any_frame_keeps_the_declared_frame(self, nt, declared):
        from gracer.germline_db.translate import _j_frame

        assert _j_frame(nt, declared) == declared

    def test_genedb_record_translates_in_the_corrected_frame(self):
        from gracer.germline_db.sources.genedb import _aa_records, _classify_record

        header = "IMGT000293|IGLJ2A*01|Homo sapiens|F|J-REGION|901540..901577|38 nt|1| | | | |38+0=38| | |"
        (c,) = _classify_record(header, None)
        assert c.j_frame == 0
        assert [aa for _, aa in _aa_records(c, self.IGLJ2A)] == ["VVFGGGTKLTVL"]


class TestGenedbRequestedLabels:
    """A label GENE-DB does not carry builds nothing, so it fails, and names
    the label that was probably meant."""

    CARRIED = {"Homo sapiens", "Mus musculus", "Mus musculus_C57BL/6", "Vicugna pacos"}

    def _check(self, *labels):
        from gracer.germline_db.sources.genedb import _check_labels_carried

        _check_labels_carried(labels, self.CARRIED)

    def test_carried_labels_pass(self):
        self._check("Homo sapiens", "Mus musculus_C57BL/6")

    def test_wrong_case_suggests_the_carried_spelling(self):
        with pytest.raises(ValueError, match=r"'homo sapiens' \(did you mean 'Homo sapiens'\?\)"):
            self._check("homo sapiens")

    def test_typo_suggests_close_labels(self):
        with pytest.raises(ValueError, match=r"'Homo sapien' \(did you mean 'Homo sapiens'\?\)"):
            self._check("Homo sapien", "Mus musculus")

    def test_pasted_strain_note_suggests_the_bare_label(self):
        """`list-species` prints bare labels with a "(+N strains)" note, which
        got copied into configs along with the label."""
        with pytest.raises(ValueError, match=r"\(did you mean 'Mus musculus'\?\)"):
            self._check("Mus musculus (+64 strains)")

    def test_main_fails_on_a_label_the_release_lacks(self, monkeypatch, tmp_path):
        from gracer.germline_db.sources import genedb as fetch_genedb

        monkeypatch.setattr(fetch_genedb, "resolve_release", lambda v: "2026-05-11_stub")
        monkeypatch.setattr(
            fetch_genedb,
            "download_nt_fasta",
            lambda d: ">A|IGHV1-2*01|Homo sapiens|F|V-REGION|||||||||| | \nATG\n",
        )
        with pytest.raises(ValueError, match="'Homo sapien'"):
            fetch_genedb.main(species=[{"label": "Homo sapien"}], output_dir=tmp_path)


def test_genedb_missing_date_lists_nearest_not_all():
    from gracer.germline_db.sources.genedb import nearest_dates

    dates = ["2013-01-20", "2020-01-31", "2026-08-31", "2026-09-07", "2026-09-14", "2026-09-21"]
    assert nearest_dates(dates, "2026-09-10") == [
        "2026-08-31",
        "2026-09-07",
        "2026-09-14",
        "2026-09-21",
    ]
    assert nearest_dates(dates, "2000-01-01") == ["2013-01-20", "2020-01-31"]
    assert nearest_dates(dates, "2030-01-01") == ["2026-09-14", "2026-09-21"]


def test_non_json_reply_names_the_source_and_likely_cause():
    import json

    from gracer.exceptions import DatabaseError
    from gracer.germline_db.builder.steps import _fetch_errors

    with pytest.raises(DatabaseError, match="IMGT/GENE-DB download failed: .*proxy"):
        with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
            raise json.JSONDecodeError("Expecting value", "<html>", 0)


@pytest.mark.parametrize(
    "exc", [KeyError("species"), OSError(28, "No space left on device")], ids=repr
)
def test_unexpected_errors_are_not_called_download_failures(exc):
    """A bug or a full disk while writing the fetched FASTAs used to be
    reported as '<source> download failed', with the traceback hidden."""
    from gracer.germline_db.builder.steps import _fetch_errors

    with pytest.raises(type(exc)):
        with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
            raise exc


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(requests.HTTPError("503 Server Error"), id="http_error"),
        pytest.param(RuntimeError("No releases found"), id="no_releases"),
    ],
)
def test_source_errors_still_name_the_source(exc):
    from gracer.exceptions import DatabaseError
    from gracer.germline_db.builder.steps import _fetch_errors

    with pytest.raises(DatabaseError, match="IMGT/GENE-DB download failed"):
        with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
            raise exc


def test_release_without_a_fasta_is_a_source_error(monkeypatch):
    from gracer.exceptions import DatabaseError
    from gracer.germline_db.builder.steps import _fetch_errors
    from gracer.germline_db.sources import genedb

    monkeypatch.setattr(genedb, "fetch_text", lambda url: None)
    with pytest.raises(DatabaseError, match="download failed: No FASTA"):
        with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
            genedb.download_nt_fasta("2026-09-14")


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda gz: gz[:20], id="cut_off"),  # EOFError
        pytest.param(lambda gz: gz[:10] + bytes(len(gz) - 10), id="bad_deflate"),  # zlib.error
        pytest.param(lambda gz: gz[:-8] + bytes(8), id="bad_crc"),  # gzip.BadGzipFile
    ],
)
def test_a_damaged_gzip_download_is_a_source_failure(damage):
    """A truncated or corrupt gzip reply is the source's fault, so it is
    reported as a failed download naming the URL, not as a traceback."""
    import gzip
    import re
    from unittest import mock

    from gracer.exceptions import DatabaseError
    from gracer.germline_db.builder.steps import _fetch_errors
    from gracer.germline_db.sources import _http

    gz = gzip.compress(b">IGHV1-2*01\n" + b"CAGGTGCAG" * 200)
    resp = mock.Mock(status_code=200, content=damage(gz))
    url = "https://example.org/IMGTGENEDB-ReferenceSequences.fasta.gz"
    match = f"IMGT/GENE-DB download failed: .*{re.escape(url)}"
    with mock.patch.object(_http.session, "get", return_value=resp):
        with pytest.raises(DatabaseError, match=match):
            with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
                _http.fetch_text(url)


def test_ogrdb_gapped_fasta_skips_a_header_with_no_allele():
    """A bare '>' in OGRDB's gapped FASTA raised IndexError and failed the build."""
    from unittest import mock

    from gracer.germline_db.sources import ogrdb

    text = ">IGHV1-2*02|x\nCAG\nGTG\n>\nAAA\n> IGHV1-3*01\nTTT\n"
    resp = mock.Mock(text=text, raise_for_status=lambda: None)
    with mock.patch.object(ogrdb.session, "get", return_value=resp):
        seqs = ogrdb._fetch_gapped_fasta("set", "1")
    assert seqs == {"IGHV1-2*02": "CAGGTG", "IGHV1-3*01": "TTT"}


class TestDownloadCache:
    """Releases never change, so a cached copy makes a rebuild work offline
    and costs no GitHub API call (60 an hour without a token)."""

    def test_second_fetch_comes_from_the_cache(self, tmp_path, monkeypatch):
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        calls = []
        fetch = lambda: calls.append(1) or "ACGT"  # noqa: E731
        assert _http.cached_text("genedb/r1/x", fetch) == "ACGT"
        assert _http.cached_text("genedb/r1/x", fetch) == "ACGT"
        assert calls == [1]
        assert (tmp_path / "genedb" / "r1" / "x.gz").is_file()

    def test_a_404_is_not_cached_and_a_corrupt_entry_is_refetched(self, tmp_path, monkeypatch):
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        assert _http.cached_text("k", lambda: None) is None
        assert not (tmp_path / "k.gz").exists()
        (tmp_path / "k.gz").write_bytes(b"not gzip")
        assert _http.cached_text("k", lambda: "fresh") == "fresh"
        assert _http.cached_text("k", lambda: "unused") == "fresh"

    def test_a_portal_page_is_refused_and_not_kept(self, tmp_path, monkeypatch):
        """A captive portal or proxy can answer 200 with its own page; kept,
        it was served as the release on every later build (review M14)."""
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        check = _http.fasta_check("https://example/x.fasta")
        portal = "<html><body>Sign in to the network</body></html>"
        with pytest.raises(RuntimeError, match="did not return FASTA"):
            _http.cached_text("k", lambda: portal, check)
        assert not (tmp_path / "k.gz").exists()
        assert _http.cached_text("k", lambda: ">a\nACGT\n", check) == ">a\nACGT\n"

    def test_a_portal_page_kept_before_the_check_is_refetched(self, tmp_path, monkeypatch):
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        _http.cached_text("k", lambda: "<html>portal</html>")  # no check: kept
        check = _http.fasta_check("https://example/x.fasta")
        assert _http.cached_text("k", lambda: ">a\nAC\n", check) == ">a\nAC\n"
        assert _http.cached_text("k", lambda: "unused", check) == ">a\nAC\n"

    def test_an_empty_entry_is_a_miss_and_empty_text_is_not_kept(self, tmp_path, monkeypatch):
        """A zero-byte entry was served as valid, empty content (review M15)."""
        import gzip

        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        (tmp_path / "k.gz").write_bytes(b"")
        assert _http.cached_text("k", lambda: "fresh") == "fresh"
        (tmp_path / "e.gz").write_bytes(gzip.compress(b""))
        assert _http.cached_text("e", lambda: "fresh") == "fresh"
        assert _http.cached_text("n", lambda: "") == ""
        assert not (tmp_path / "n.gz").exists()

    def test_entries_follow_the_umask_not_0600(self, tmp_path, monkeypatch):
        """mkstemp makes files 0600, so a cache shared through
        GRACER_CACHE_DIR was unreadable to every user but its writer."""
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(_http, "_UMASK", 0o022)
        _http.cached_text("k", lambda: "x")
        assert (tmp_path / "k.gz").stat().st_mode & 0o777 == 0o644

    @pytest.mark.parametrize(
        "key", ["ogrdb/x/../../escaped/airr.json", "/abs/k", "a//b", "a/./b", "a\\..\\b"]
    )
    def test_a_key_that_could_leave_the_cache_is_not_cached(self, tmp_path, monkeypatch, key):
        """Keys hold names from the network (an OGRDB set id or version);
        '..' in one reached outside the cache directory."""
        from gracer.germline_db.sources import _http

        root = tmp_path / "cache"
        monkeypatch.setenv("GRACER_CACHE_DIR", str(root))
        calls = []
        assert _http.cached_text(key, lambda: calls.append(1) or "x") == "x"
        assert _http.cached_text(key, lambda: calls.append(1) or "x") == "x"
        assert calls == [1, 1]
        assert not list(tmp_path.rglob("*.gz"))

    def test_empty_setting_turns_it_off(self, tmp_path, monkeypatch):
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", "")
        assert _http.cache_dir() is None
        calls = []
        _http.cached_text("k", lambda: calls.append(1) or "x")
        _http.cached_text("k", lambda: calls.append(1) or "x")
        assert calls == [1, 1]

    def test_genedb_release_offline_from_the_cache(self, tmp_path, monkeypatch):
        """With the release pinned by its directory name, nothing goes to the
        network once the release is cached."""
        from gracer.germline_db.sources import genedb

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(genedb, "fetch_text", lambda url: ">a\nACGT\n")
        genedb.download_nt_fasta.cache_clear()
        first = genedb.download_nt_fasta("2026-09-14_GENEDB_test")

        def offline(url):
            raise AssertionError("went to the network")

        monkeypatch.setattr(genedb, "fetch_text", offline)
        genedb.download_nt_fasta.cache_clear()
        assert genedb.download_nt_fasta("2026-09-14_GENEDB_test") == first
        genedb.download_nt_fasta.cache_clear()

    def test_genedb_and_vquest_refuse_a_portal_page(self, tmp_path, monkeypatch):
        from gracer.germline_db.sources import genedb, vquest

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        portal = lambda url, **kw: "<html>Sign in</html>"  # noqa: E731
        monkeypatch.setattr(genedb, "fetch_text", portal)
        monkeypatch.setattr(vquest, "fetch_text", portal)
        genedb.download_nt_fasta.cache_clear()
        with pytest.raises(RuntimeError, match="did not return FASTA"):
            genedb.download_nt_fasta("2026-09-14_GENEDB_test")
        genedb.download_nt_fasta.cache_clear()
        with pytest.raises(RuntimeError, match="did not return FASTA"):
            vquest._download_fasta("2026-08-17_VQUEST_test", "Homo_sapiens", "IG", "IGHV")
        assert not list(tmp_path.rglob("*.gz"))

    def test_listing_falls_back_to_the_last_good_copy_only_when_unreachable(
        self, tmp_path, monkeypatch
    ):
        """OGRDB's lists change upstream, so they are fetched every build; the
        copy kept last time is used only when OGRDB cannot be reached."""
        from gracer.germline_db.sources import _http

        monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
        assert _http.last_good_text("l", lambda: "v1", "list") == "v1"
        assert _http.last_good_text("l", lambda: "v2", "list") == "v2"

        def unreachable():
            raise requests.ConnectionError("offline")

        assert _http.last_good_text("l", unreachable, "list") == "v2"
        with pytest.raises(requests.ConnectionError):
            _http.last_good_text("never-kept", unreachable, "list")

        def broken():
            raise requests.HTTPError("500")

        with pytest.raises(requests.HTTPError):
            _http.last_good_text("l", broken, "list")


class TestPinnedReleases:
    """The releases gracer pins are fetched at a fixed archive commit, which
    a force-push or a recreated repository cannot change (audit F1)."""

    def test_every_pin_has_a_commit(self):
        from gracer.germline_db.builder.config import (
            _PINNED_GENEDB_VERSION,
            _PINNED_VQUEST_VERSION,
        )
        from gracer.germline_db.sources import _pinned

        for version in (_PINNED_GENEDB_VERSION, _PINNED_VQUEST_VERSION):
            commit = _pinned.ref(version)
            assert len(commit) == 40 and int(commit, 16) >= 0, f"{version} has no commit"

    def test_genedb_fetches_a_pinned_release_at_its_commit(self, monkeypatch):
        from gracer.germline_db.builder.config import _PINNED_GENEDB_VERSION
        from gracer.germline_db.sources import _pinned, genedb

        urls: list[str] = []
        monkeypatch.setattr(genedb, "fetch_text", lambda url: urls.append(url) or ">x\nACGT\n")
        for version, ref in (
            (_PINNED_GENEDB_VERSION, _pinned.ref(_PINNED_GENEDB_VERSION)),
            ("2024-01-01_GENEDB_test", "main"),
        ):
            urls.clear()
            genedb.download_nt_fasta.cache_clear()
            try:
                genedb.download_nt_fasta(version)
            finally:
                genedb.download_nt_fasta.cache_clear()
            assert urls and all(f"/{ref}/releases/{version}/" in u for u in urls)

    def test_vquest_lists_and_fetches_a_pinned_release_at_its_commit(self, monkeypatch):
        from gracer.germline_db.builder.config import _PINNED_VQUEST_VERSION
        from gracer.germline_db.sources import _pinned, vquest

        commit = _pinned.ref(_PINNED_VQUEST_VERSION)
        assert f"/{commit}/releases/" in vquest._fasta_url(
            _PINNED_VQUEST_VERSION, "Chondrichthyes", "IG", "IGHV"
        )
        assert "/main/releases/" in vquest._fasta_url("2024-01-01_VQUEST_x", "H", "IG", "IGHV")

        seen: list[str] = []

        class _Resp:
            def raise_for_status(self) -> None:
                pass

            def json(self) -> dict[str, object]:
                return {"tree": [{"type": "blob", "path": "H/IG/IGHV.fasta.gz"}]}

        # On the class: monkeypatch "restores" an instance attribute it added
        # by setting the original bound method on the instance, which then
        # shadowed every later test's mock.patch("requests.Session.get").
        monkeypatch.setattr(
            type(vquest.session), "get", lambda self, url, **k: seen.append(url) or _Resp()
        )
        monkeypatch.setenv("GRACER_CACHE_DIR", "")
        vquest.list_release_files.cache_clear()
        try:
            assert vquest.list_release_files(_PINNED_VQUEST_VERSION) == ("H/IG/IGHV.fasta.gz",)
        finally:
            vquest.list_release_files.cache_clear()
        assert seen and seen[0].endswith(f"/git/trees/{commit}:releases/{_PINNED_VQUEST_VERSION}")


def test_a_cache_directory_that_cannot_be_traversed_is_a_miss(monkeypatch, tmp_path):
    """is_file() raised PermissionError there, failing the build."""
    import os

    from gracer.germline_db.sources import _http

    if os.geteuid() == 0:
        pytest.skip("root traverses through permission bits")
    monkeypatch.setenv("GRACER_CACHE_DIR", str(tmp_path))
    (tmp_path / "genedb").mkdir()
    (tmp_path / "genedb").chmod(0)
    try:
        assert _http.cached_text("genedb/r/f", lambda: ">x\nA\n") == ">x\nA\n"
    finally:
        (tmp_path / "genedb").chmod(0o755)


def test_retry_after_is_capped():
    """GitHub's rate limit can ask for hours; a build sat through it
    silently. Capped, the retries run out and the build reports the 429."""
    from urllib3 import HTTPResponse

    from gracer.germline_db.sources import _http

    resp = HTTPResponse(status=429, headers={"Retry-After": "21600"})
    assert _http._retry.get_retry_after(resp) == _http._MAX_RETRY_AFTER
    assert _http._retry.new(total=1).get_retry_after(resp) == _http._MAX_RETRY_AFTER
    short = HTTPResponse(status=429, headers={"Retry-After": "2"})
    assert _http._retry.get_retry_after(short) == 2


def test_a_build_forgets_the_release_listings(monkeypatch):
    """In a long-lived process (a notebook) the listing was cached for good,
    so a later --latest build never saw a newer release."""
    from unittest import mock

    from gracer.germline_db.builder import pipeline
    from gracer.germline_db.sources import _http

    resp = mock.Mock(json=lambda: [{"name": "r1", "type": "dir"}])
    resp.raise_for_status = lambda: None
    _http.list_archive_dirs.cache_clear()
    with mock.patch.object(_http.session, "get", return_value=resp):
        _http.list_archive_dirs("https://api.github.com/x")
    assert _http.list_archive_dirs.cache_info().currsize == 1
    pipeline._clear_download_caches()
    assert _http.list_archive_dirs.cache_info().currsize == 0


def test_list_species_does_not_say_an_unreachable_source_lacks_the_species(monkeypatch, capsys):
    """ "no label contains 'rattus'" was printed under a source that could
    not be reached, as if it had answered without the species."""
    from gracer.germline_db.sources import list_available

    def down(*_a, **_k):
        raise RuntimeError("unreachable")

    for name in ("list_ogrdb_available", "list_genedb_available", "list_vquest_available"):
        monkeypatch.setattr(list_available, name, down)
    assert not list_available.print_available_species(query="rattus")
    out = capsys.readouterr().out
    assert out.count("Could not") == 3
    assert "no label contains" not in out


def test_list_species_says_a_source_that_answered_lacks_the_species(monkeypatch, capsys):
    from gracer.germline_db.sources import list_available

    monkeypatch.setattr(list_available, "list_ogrdb_available", lambda *_a, **_k: [])
    monkeypatch.setattr(list_available, "list_genedb_available", lambda *_a, **_k: ("d", []))
    monkeypatch.setattr(list_available, "list_vquest_available", lambda *_a, **_k: ("r", []))
    assert list_available.print_available_species(query="rattus")
    assert capsys.readouterr().out.count("no label contains 'rattus'") == 3


def test_a_locus_ogrdb_lacks_is_a_warning_python_callers_see(monkeypatch):
    """It was a progress line only, which build_database() callers do not see."""
    from gracer.exceptions import GracerWarning
    from gracer.germline_db.sources import ogrdb

    monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: [])
    with pytest.warns(GracerWarning, match="missing IG loci in OGRDB: IGK, IGL"):
        ogrdb.fetch_species("Homo sapiens", species_id="1", entries=[(None, ("IGK", "IGL"))])


def test_custom_fasta_records_left_out_are_a_warning(tmp_path):
    from gracer.exceptions import GracerWarning
    from gracer.germline_db.sources.custom_fasta import process_custom_fasta

    v = "K" * 22 + "C" + "K" * 80 + "C" + "K" * 4
    good = [f">X{i}|IGHV1-{i}*01|Felis catus|F|V-REGION|x\n{v}\n" for i in range(4)]
    fasta = tmp_path / "g.fasta"
    fasta.write_text("".join(good) + ">bad header\nQV\n")
    with pytest.warns(GracerWarning, match="skipped 1 record"):
        process_custom_fasta(fasta, tmp_path)


@pytest.mark.parametrize("functional, warned", [(False, False), (True, True)])
def test_a_v_opening_with_a_stop_codon_is_warned_of_only_when_functional(
    monkeypatch, recwarn, functional, warned
):
    """Every mouse IGH build warned that IGHV-DUV7 and IGHV-6CYM had no
    usable sequence (a V needs an IMGT-gapped record); both have one, opening
    with a stop codon, and are non-functional, which the default filters
    drop anyway."""
    from gracer.exceptions import GracerWarning
    from gracer.germline_db.builder._common import _reporting
    from gracer.germline_db.sources import ogrdb

    set_meta = {"germline_set_id": "S1", "germline_set_name": "BALB/c IGH", "locus": "IGH"}
    descs = [
        {"sequence_type": "V", "label": "IGHV1-2*02", "functional": True},
        {"sequence_type": "V", "label": "IGHV-DUV7", "functional": functional},
    ]
    monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: [dict(set_meta)])
    monkeypatch.setattr(ogrdb, "get_germline_set_versions", lambda _id: [3])
    monkeypatch.setattr(
        ogrdb, "get_germline_set", lambda *_a: {"GermlineSet": [{"allele_descriptions": descs}]}
    )
    monkeypatch.setattr(
        ogrdb,
        "_fetch_gapped_fasta",
        lambda *_a: {"IGHV1-2*02": "CAGGTGCAG", "IGHV0-DUV7*00": "TAGGTTAAGCTG"},
    )
    lines: list[str] = []
    with _reporting(lines.append):
        ogrdb.fetch_species("Mus musculus", species_id="1", entries=[(None, ("IGH",))])
    gracer_warnings = [w for w in recwarn.list if issubclass(w.category, GracerWarning)]
    assert bool(gracer_warnings) is warned
    if not warned:
        assert any("opens with a stop codon: IGHV-DUV7" in line for line in lines)


def test_a_vquest_entry_warns_of_named_loci_its_directory_lacks(monkeypatch, tmp_path):
    """Asked for IGH and IGK, a directory with IGH only built IGH alone,
    without a word."""
    from gracer.exceptions import GracerWarning
    from gracer.germline_db.sources import vquest

    monkeypatch.setattr(vquest, "resolve_release", lambda v: ("2026-08-17_VQUEST_1", "1"))
    monkeypatch.setattr(
        vquest,
        "list_release_files",
        lambda _r: ("Ovis_aries/IG/IGHV.fasta.gz", "Ovis_aries/IG/IGHJ.fasta.gz"),
    )

    def download(_release, _dir, _kind, prefix):
        region = "V-REGION" if prefix.endswith("V") else "J-REGION"
        nt = "ATG" * 10 if region == "V-REGION" else "TGGACGTTCGGTGGAGGCACCAAGCTGGAAATCAAA"
        return f">A|{prefix}1-1*01|Ovis aries|F|{region}|||||||||| | \n{nt}\n"

    monkeypatch.setattr(vquest, "_download_fasta", download)
    with pytest.warns(GracerWarning, match="'Ovis aries' has no germline files for IGK"):
        vquest.main(species=[{"label": "Ovis aries", "loci": ["IGH", "IGK"]}], output_dir=tmp_path)


def test_a_vquest_species_directory_keeps_only_its_species(monkeypatch, tmp_path):
    """V-QUEST's Mus_musculus directory files Mus spretus records too, which
    a "Mus musculus" entry installed as a species of its own."""
    from gracer.germline_db.sources import vquest

    monkeypatch.setattr(vquest, "resolve_release", lambda v: ("2026-08-17_VQUEST_1", "1"))
    monkeypatch.setattr(vquest, "list_release_files", lambda _r: ("Mus_musculus/IG/IGLV.fasta.gz",))
    monkeypatch.setattr(
        vquest,
        "_download_fasta",
        lambda *_a: (
            ">A|IGLV1*01|Mus musculus|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
            ">B|IGLV1*01|Mus musculus_C57BL/6|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
            ">C|IGLV2*01|Mus spretus|F|V-REGION|||||||||| | \n" + "ATG" * 10 + "\n"
        ),
    )
    _, written = vquest.main(
        species=[{"label": "Mus musculus", "loci": ["IGL"]}], output_dir=tmp_path
    )
    assert written == {"Mus_musculus"}


def test_ogrdb_listing_reports_each_sets_version(monkeypatch):
    """OGRDB versions each germline set on its own, so list-species showed
    no OGRDB version at all; each entry now names its sets' newest versions."""
    from gracer.germline_db.sources import list_available, ogrdb

    sets = [
        {"germline_set_id": "S1", "germline_set_name": "IGH_VDJ", "locus": "IGH"},
        {"germline_set_id": "S2", "germline_set_name": "IGKappa_VJ", "locus": "IGK"},
    ]
    payload = {
        "S1": ("IGH_VDJ", 10.0, [("V", "IGHV1"), ("J", "IGHJ1")]),
        "S2": ("IGKappa_VJ", 5.0, [("V", "IGKV1"), ("J", "IGKJ1")]),
    }

    def get_set(set_id, _version):
        name, version, alleles = payload[set_id]
        descs = [{"sequence_type": t, "label": a} for t, a in alleles]
        return {
            "GermlineSet": [
                {
                    "germline_set_name": name,
                    "release_version": version,
                    "allele_descriptions": descs,
                }
            ]
        }

    monkeypatch.setattr(
        ogrdb, "list_ogrdb_species", lambda: [{"id": "9606", "label": "Homo sapiens"}]
    )
    monkeypatch.setattr(ogrdb, "list_germline_sets", lambda _id: sets)
    monkeypatch.setattr(ogrdb, "get_germline_set", get_set)
    (entry,) = list_available.list_ogrdb_available()
    assert entry["sets"] == {"IGH_VDJ": "10", "IGKappa_VJ": "5"}


class TestTraContext:
    """A build with TRD and no TRA writes the TRA V genes under
    fasta/tra_context/, only to gap the TRD set's TRAVx/DVy genes."""

    _FASTA = "".join(
        f">{i}|{name}|Mus musculus|F|{region}|||||||||| | \n" + "ATG" * 10 + "\n"
        for i, (name, region) in enumerate(
            [
                ("TRAV1*01", "V-REGION"),
                ("TRAV2/DV2*01", "V-REGION"),
                ("TRAJ1*01", "J-REGION"),
                ("TRDV1*01", "V-REGION"),
                ("TRDJ1*01", "J-REGION"),
            ]
        )
    )

    @staticmethod
    def _context(tmp_path):
        from gracer.germline_db._imgt import TRA_CONTEXT_DIR

        path = tmp_path / "fasta" / TRA_CONTEXT_DIR / "Mus_musculus_AV.fasta"
        if not path.is_file():
            return None
        return sorted(
            line.split("|")[1] for line in path.read_text().splitlines() if line[0] == ">"
        )

    @pytest.mark.parametrize(
        ("loci", "context"),
        [
            (["TRD"], ["TRAV1*01", "TRAV2/DV2*01"]),
            (["TRG", "TRD"], ["TRAV1*01", "TRAV2/DV2*01"]),
            (["TRA", "TRD"], None),
            (None, None),
            (["TRB"], None),
        ],
    )
    def test_genedb(self, monkeypatch, tmp_path, loci, context):
        from gracer.germline_db.sources import genedb as fetch_genedb

        monkeypatch.setattr(fetch_genedb, "resolve_release", lambda d: "2026-09-14_stub")
        monkeypatch.setattr(fetch_genedb, "download_nt_fasta", lambda d: self._FASTA)
        entry = {"label": "Mus musculus", "version": "2026-09-14"}
        if loci:
            entry["loci"] = loci
        fetch_genedb.main([entry], output_dir=tmp_path)
        assert self._context(tmp_path) == context
        if context:  # never as a chain of the build
            assert not (tmp_path / "fasta" / "Mus_musculus_AV.fasta").exists()

    @pytest.mark.parametrize(("loci", "context"), [(["TRD"], ["TRAV1*01"]), (["TRA", "TRD"], None)])
    def test_vquest_fetches_trav_only_for_trd_without_tra(
        self, monkeypatch, tmp_path, loci, context
    ):
        from gracer.germline_db.sources import vquest as fetch_vquest

        files = {
            "Mus_musculus/TR/TRAV.fasta.gz": ">a|TRAV1*01|Mus musculus|F|V-REGION|\n" + "ATG" * 10,
            "Mus_musculus/TR/TRAJ.fasta.gz": ">b|TRAJ1*01|Mus musculus|F|J-REGION|\n" + "ATG" * 10,
            "Mus_musculus/TR/TRDV.fasta.gz": ">c|TRDV1*01|Mus musculus|F|V-REGION|\n" + "ATG" * 10,
            "Mus_musculus/TR/TRDJ.fasta.gz": ">d|TRDJ1*01|Mus musculus|F|J-REGION|\n" + "ATG" * 10,
        }
        fetched: list[str] = []

        def download(rel, dir_name, ig_or_tr, gene):
            fetched.append(gene)
            return files.get(f"{dir_name}/{ig_or_tr}/{gene}.fasta.gz")

        monkeypatch.setattr(
            fetch_vquest, "resolve_release", lambda v: ("2026-08-17_VQUEST_202631-1", "202631-1")
        )
        monkeypatch.setattr(fetch_vquest, "list_release_files", lambda d: list(files))
        monkeypatch.setattr(fetch_vquest, "_download_fasta", download)
        fetch_vquest.main([{"label": "Mus musculus", "loci": loci}], output_dir=tmp_path)
        assert self._context(tmp_path) == context
        assert fetched.count("TRAV") == 1
