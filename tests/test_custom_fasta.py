"""Tests for the custom FASTA processing feature."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from gracer.cli import app
from gracer.exceptions import CustomFastaError
from gracer.germline_db.sources.custom_fasta import (
    _infer_chain,
    _is_nt,
    process_custom_fasta,
)
from gracer.germline_db.translate import _translate as _translate_ungapped_nt
from gracer.germline_db.translate import _translate_gapped_nt
from gracer.paths import GERMLINE_JSON

runner = CliRunner()


# ── Sequence helpers ──────────────────────────────────────────────────────────


def _make_aa_v_seq() -> str:
    """108 AA V-gene with Cys at IMGT positions 23 (idx 22) and 104 (idx 103).
    Uses Lys (K) as the background residue — K is outside the NT alphabet so
    the sequence is unambiguously detected as amino acid."""
    seq = ["K"] * 108
    seq[22] = "C"
    seq[103] = "C"
    return "".join(seq)


def _make_nt_v_seq() -> str:
    """324 nt translating to _make_aa_v_seq(). AAG (Lys) background, TGT (Cys) at
    codons 23 and 104."""
    codons = ["AAG"] * 108  # AAG = Lys (K)
    codons[22] = "TGT"  # Cys at IMGT position 23
    codons[103] = "TGT"  # Cys at IMGT position 104
    return "".join(codons)


def _make_aa_j_seq() -> str:
    return "WGQGTLVTVSSATK"


def _make_nt_j_seq() -> str:
    """42 nt translating to WGQGTLVTVSSATK."""
    return "TGGGGTCAGGGTACCCTGGTGACCGTGAGCAGCGCCACCAAG"


def _imgt_header(
    accession: str,
    allele: str,
    species: str,
    region: str,
    functionality: str = "F",
) -> str:
    return "|".join([accession, allele, species, functionality, region, *[""] * 8, " ", " "])


def _write_fasta(
    path: Path,
    species: str,
    chain: str,
    use_nt: bool = False,
) -> None:
    """Write a minimal two-record (V + J) FASTA file for one species/chain."""
    v_header = _imgt_header("X00001", f"IG{chain}V1-1*01", species, "V-REGION")
    j_header = _imgt_header("X00002", f"IG{chain}J1*01", species, "J-REGION")
    v_seq = _make_nt_v_seq() if use_nt else _make_aa_v_seq()
    j_seq = _make_nt_j_seq() if use_nt else _make_aa_j_seq()
    path.write_text(f">{v_header}\n{v_seq}\n>{j_header}\n{j_seq}\n")


# ── _is_nt ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "seq, expected",
    [
        ("ATGCGT", True),
        ("ATGCGTN", True),
        ("ATG...CGT", True),
        ("atgcgt", True),
        ("MKVSCAP", False),
        ("WGQGTLVTVSSATK", False),  # Q (glutamine) is not in the NT alphabet
    ],
)
def test_is_nt(seq, expected):
    assert _is_nt(seq) is expected


# ── _translate_gapped_nt ─────────────────────────────────────────────────────


class TestTranslateGappedNt:
    def test_simple_codon(self):
        assert _translate_gapped_nt("ATG") == "M"

    def test_gap_codon_becomes_dot(self):
        assert _translate_gapped_nt("...") == "."

    def test_mixed_gap_and_real(self):
        assert _translate_gapped_nt("ATG...TTT") == "M.F"

    def test_dash_gap_codon_becomes_dot(self):
        # build-config.md documents '-' as an alternative to '.' in gapped V.
        assert _translate_gapped_nt("CAG---GTGCAG") == "Q.VQ"

    def test_stop_codon_truncates(self):
        assert _translate_gapped_nt("ATGTAATTT") == "M"


# ── _translate_ungapped_nt ───────────────────────────────────────────────────


class TestTranslateUngappedNt:
    def test_basic(self):
        assert _translate_ungapped_nt("ATGTTT") == "MF"

    def test_strips_dots(self):
        assert _translate_ungapped_nt("ATG.TTT") == "MF"

    def test_strips_dashes(self):
        assert _translate_ungapped_nt("ATG-TTT") == "MF"

    def test_stop_truncates(self):
        assert _translate_ungapped_nt("ATGTAATTT") == "M"


# ── _infer_chain ─────────────────────────────────────────────────────────────


class TestInferChain:
    @pytest.mark.parametrize(
        "allele, expected",
        [
            ("IGHV1-1*01", "H"),
            ("IGHJ1*01", "H"),
            ("IGHD3-10*01", "H"),
            ("IGHC*01", "H"),
            ("IGKV1-1*01", "K"),
            ("IGKJ1*01", "K"),
            ("IGLV1-1*01", "L"),
            ("IGLJ1*01", "L"),
            ("TRAV1-1*01", "A"),
            ("TRBV1-1*01", "B"),
            ("TRGV1*01", "G"),
            ("TRDV1*01", "D"),
        ],
    )
    def test_known_alleles(self, allele, expected):
        assert _infer_chain(allele) == expected

    def test_unknown_prefix_returns_none(self):
        assert _infer_chain("UNKNOWN1*01") is None

    def test_case_insensitive(self):
        assert _infer_chain("ighv1-1*01") == "H"


# ── process_custom_fasta ─────────────────────────────────────────────────────


class TestProcessCustomFasta:
    def test_aa_sequences_written(self, tmp_path):
        fasta = tmp_path / "genes.fasta"
        _write_fasta(fasta, "Felis catus", "H", use_nt=False)

        assert process_custom_fasta(fasta, tmp_path) == {"Felis_catus"}

        content = (tmp_path / "fasta" / "Felis_catus_HV.fasta").read_text()
        assert "IGHV1-1*01" in content
        assert _make_aa_v_seq() in content
        assert (tmp_path / "fasta" / "Felis_catus_HJ.fasta").exists()

    def test_trav_dv_gene_goes_to_both_tra_and_trd(self, tmp_path):
        fasta = tmp_path / "genes.fasta"
        header = _imgt_header("X00001", "TRAV14/DV4*01", "Felis catus", "V-REGION")
        fasta.write_text(f">{header}\n{_make_aa_v_seq()}\n")
        process_custom_fasta(fasta, tmp_path)
        for chain in ("A", "D"):
            assert (
                "TRAV14/DV4*01" in (tmp_path / "fasta" / f"Felis_catus_{chain}V.fasta").read_text()
            )

    @pytest.mark.offline
    def test_five_field_header_reaches_the_database(self, tmp_path):
        """The reader accepts a header cut after the region (its own hint
        shows one), and the formatter used to skip the record it wrote as
        malformed, for want of IMGT's partial field."""
        from gracer.germline_db.alignments.formatting import read_alignment

        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">X1|IGHV1-1*01|Felis catus|F|V-REGION\n{_make_aa_v_seq()}\n")
        process_custom_fasta(fasta, tmp_path)

        records = read_alignment(
            tmp_path / "fasta" / "Felis_catus_HV.fasta",
            read_all=True,
            region_name="V-REGION",
            exclude_pseudogenes=True,
            exclude_partial="5prime",
        )
        assert records == {("Felis catus", "IGHV1-1*01"): _make_aa_v_seq()}

    def test_nt_auto_detected_and_translated(self, tmp_path):
        fasta = tmp_path / "genes.fasta"
        _write_fasta(fasta, "Felis catus", "H", use_nt=True)

        process_custom_fasta(fasta, tmp_path)

        v_content = (tmp_path / "fasta" / "Felis_catus_HV.fasta").read_text()
        j_content = (tmp_path / "fasta" / "Felis_catus_HJ.fasta").read_text()
        assert _make_aa_v_seq() in v_content
        assert _make_aa_j_seq() in j_content
        assert _make_nt_v_seq() not in v_content

    def test_is_nt_true_forces_translation(self, tmp_path):
        """A trailing ambiguity code (R, in a partial codon translation drops)
        puts this NT sequence outside the auto-detect alphabet, so only the
        override gets it translated."""
        nt = _make_nt_v_seq() + "R"
        header = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\n{nt}\n")

        with pytest.raises(CustomFastaError, match="V-REGION"):
            process_custom_fasta(fasta, tmp_path / "auto")  # read as AA: no Cys at 23

        process_custom_fasta(fasta, tmp_path, is_nt=True)
        content = (tmp_path / "fasta" / "Felis_catus_HV.fasta").read_text()
        assert _make_aa_v_seq() in content

    def test_is_nt_false_skips_translation(self, tmp_path):
        """An AA V gene written only in A/C looks like NT to auto-detection, so
        only the override keeps it untranslated."""
        aa = _make_aa_v_seq().replace("K", "A")
        header = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\n{aa}\n")

        with pytest.raises(CustomFastaError, match="V-REGION"):
            process_custom_fasta(fasta, tmp_path / "auto")  # translated to 36 AA

        process_custom_fasta(fasta, tmp_path, is_nt=False)
        content = (tmp_path / "fasta" / "Felis_catus_HV.fasta").read_text()
        assert aa in content

    def test_multiple_species_in_one_file(self, tmp_path):
        fasta = tmp_path / "multi.fasta"
        v1 = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        j1 = _imgt_header("X2", "IGHJ1*01", "Felis catus", "J-REGION")
        v2 = _imgt_header("X3", "IGHV1-1*01", "Canis lupus", "V-REGION")
        j2 = _imgt_header("X4", "IGHJ1*01", "Canis lupus", "J-REGION")
        fasta.write_text(
            f">{v1}\n{_make_aa_v_seq()}\n"
            f">{j1}\n{_make_aa_j_seq()}\n"
            f">{v2}\n{_make_aa_v_seq()}\n"
            f">{j2}\n{_make_aa_j_seq()}\n"
        )

        species = process_custom_fasta(fasta, tmp_path)

        assert species == {"Felis_catus", "Canis_lupus"}
        assert (tmp_path / "fasta" / "Felis_catus_HV.fasta").exists()
        assert (tmp_path / "fasta" / "Canis_lupus_HV.fasta").exists()

    def test_appends_to_existing_fasta_file(self, tmp_path):
        fasta1 = tmp_path / "file1.fasta"
        fasta2 = tmp_path / "file2.fasta"
        h1 = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        h2 = _imgt_header("X2", "IGHV1-2*01", "Felis catus", "V-REGION")
        fasta1.write_text(f">{h1}\n{_make_aa_v_seq()}\n")
        fasta2.write_text(f">{h2}\n{_make_aa_v_seq()}\n")

        process_custom_fasta(fasta1, tmp_path)
        process_custom_fasta(fasta2, tmp_path)

        content = (tmp_path / "fasta" / "Felis_catus_HV.fasta").read_text()
        assert "IGHV1-1*01" in content
        assert "IGHV1-2*01" in content

    def test_missing_allele_field_raises(self, tmp_path):
        fasta = tmp_path / "bad.fasta"
        fasta.write_text(">onlyone\nACGT\n")

        with pytest.raises(CustomFastaError, match="No usable sequences"):
            process_custom_fasta(fasta, tmp_path)

    def test_unrecognised_allele_prefix_raises(self, tmp_path):
        fasta = tmp_path / "bad.fasta"
        header = _imgt_header("X1", "UNKNOWNV1*01", "Felis catus", "V-REGION")
        fasta.write_text(f">{header}\n{_make_aa_v_seq()}\n")

        with pytest.raises(CustomFastaError, match="No usable sequences"):
            process_custom_fasta(fasta, tmp_path)

    def test_kappa_and_lambda_chains(self, tmp_path):
        fasta = tmp_path / "light.fasta"
        hk_v = _imgt_header("X1", "IGKV1-1*01", "Felis catus", "V-REGION")
        hk_j = _imgt_header("X2", "IGKJ1*01", "Felis catus", "J-REGION")
        hl_v = _imgt_header("X3", "IGLV1-1*01", "Felis catus", "V-REGION")
        hl_j = _imgt_header("X4", "IGLJ1*01", "Felis catus", "J-REGION")
        fasta.write_text(
            f">{hk_v}\n{_make_aa_v_seq()}\n"
            f">{hk_j}\n{_make_aa_j_seq()}\n"
            f">{hl_v}\n{_make_aa_v_seq()}\n"
            f">{hl_j}\n{_make_aa_j_seq()}\n"
        )

        process_custom_fasta(fasta, tmp_path)

        fasta_dir = tmp_path / "fasta"
        assert (fasta_dir / "Felis_catus_KV.fasta").exists()
        assert (fasta_dir / "Felis_catus_KJ.fasta").exists()
        assert (fasta_dir / "Felis_catus_LV.fasta").exists()
        assert (fasta_dir / "Felis_catus_LJ.fasta").exists()


# ── format_alignments: custom species discovery ───────────────────────────────


def _format_species(tmp_path, *species: str, v_allele: str = "IGHV1-1*01", with_j: bool = True):
    """Write a heavy V (and J) FASTA per species into tmp_path/fasta and run
    alignment formatting over it; returns the alignments."""
    from gracer.germline_db.alignments.formatting import main as fmt_main

    fasta_dir = tmp_path / "fasta"
    fasta_dir.mkdir()
    (tmp_path / "alignments").mkdir()
    for label in species:
        key = label.replace(" ", "_")
        v_hdr = _imgt_header("X1", v_allele, label, "V-REGION")
        (fasta_dir / f"{key}_HV.fasta").write_text(f">{v_hdr}\n{_make_aa_v_seq()}\n")
        if with_j:
            j_hdr = _imgt_header("X2", "IGHJ1*01", label, "J-REGION")
            (fasta_dir / f"{key}_HJ.fasta").write_text(f">{j_hdr}\n{_make_aa_j_seq()}\n")
    return fmt_main(work_dir=tmp_path)


def _formatted_db(tmp_path):
    return json.loads((tmp_path / "alignments" / "database.json").read_text())


class TestFormatAlignmentsCustomSpecies:
    def test_custom_species_reaches_database_and_alignments(self, tmp_path):
        alignments = _format_species(tmp_path, "Felis catus")

        db = _formatted_db(tmp_path)
        assert "Felis catus" in db["V"]["H"]
        assert "Felis catus" in db["J"]["H"]
        assert "Felis_catus_H" in alignments

    def test_known_and_custom_species_coexist(self, tmp_path):
        _format_species(tmp_path, "Homo sapiens", "Felis catus")

        db = _formatted_db(tmp_path)
        assert "Homo sapiens" in db["V"]["H"]
        assert "Felis catus" in db["V"]["H"]

    def test_species_without_01_allele_builds_from_its_lowest_allele(self, tmp_path):
        """A set with no *01 (OGRDB temporary labels have no number at all)
        builds its HMM from one allele per gene rather than getting none."""
        alignments = _format_species(tmp_path, "Felis catus", v_allele="IGHV1-1*02")

        assert list(alignments["Felis_catus_H"]) == ["Felis_catus_IGHV1-1*02_IGHJ1*01"]

    def test_species_without_j_warns_no_hmm(self, tmp_path):
        from gracer.germline_db.builder._common import _reporting

        reported: list[str] = []
        with _reporting(reported.append):
            alignments = _format_species(tmp_path, "Felis catus", with_j=False)

        assert "Felis_catus_H" not in alignments
        out = "\n".join(reported)
        assert "no HMM for 1 species/chain(s)" in out
        assert "Felis catus H (no usable J allele)" in out
        assert "IGHV1-1*01" in _formatted_db(tmp_path)["V"]["H"]["Felis catus"]

    @pytest.mark.parametrize("use_nt", [True, False])
    def test_custom_d_genes_reach_the_d_call_table(self, tmp_path, use_nt):
        """D calls score D alleles named with their frame (_f1.._f3); custom
        D used to go in unnamed, so the build kept them and D calling never
        saw them. Nucleotide D now goes in six-frame as GENE-DB's do; an
        amino-acid D is scored as given, with no frame."""
        from gracer.annotation.germline import _d_table
        from gracer.germline_db.alignments.formatting import main as fmt_main

        d_nt = "GGTATAGCAGCAGCTGGTAC"  # IGHD6-13*01; forward frame 3 is YSSSWY
        fasta = tmp_path / "genes.fasta"
        _write_fasta(fasta, "Felis catus", "H")
        d_hdr = _imgt_header("X3", "IGHD6-13*01", "Felis catus", "D-REGION")
        with open(fasta, "a") as fh:
            fh.write(f">{d_hdr}\n{d_nt if use_nt else 'GYSSSWY'}\n")
        (tmp_path / "alignments").mkdir()
        process_custom_fasta(fasta, tmp_path)
        fmt_main(work_dir=tmp_path)

        d = _formatted_db(tmp_path)["D"]["H"]["Felis catus"]
        (table,) = _d_table(d)
        called = {hit for row in table["alleles"] for hit in row}
        if use_nt:
            assert called == {("IGHD6-13*01", 1), ("IGHD6-13*01", 2), ("IGHD6-13*01", 3)}
            assert d["IGHD6-13*01_f3"] == "YSSSWY"
        else:
            assert called == {("IGHD6-13*01", None)}

    @pytest.mark.parametrize("use_nt", [True, False])
    def test_nucleotide_references_reach_the_igblastn_sections(self, tmp_path, use_nt):
        """igblastn's database is built from database.json's *_nt sections,
        which custom FASTA never filled: its nucleotide germlines were lost."""
        from gracer.germline_db.alignments.formatting import main as fmt_main

        fasta = tmp_path / "genes.fasta"
        _write_fasta(fasta, "Felis catus", "H", use_nt=use_nt)
        d_hdr = _imgt_header("X3", "IGHD6-13*01", "Felis catus", "D-REGION")
        with open(fasta, "a") as fh:
            fh.write(f">{d_hdr}\n{'GGTATAGCAGCAGCTGGTAC' if use_nt else 'GYSSSWY'}\n")
        (tmp_path / "alignments").mkdir()
        process_custom_fasta(fasta, tmp_path)
        fmt_main(work_dir=tmp_path)

        db = _formatted_db(tmp_path)
        if use_nt:
            assert db["V_nt"]["H"]["Felis catus"] == {"IGHV1-1*01": _make_nt_v_seq()}
            assert db["J_nt"]["H"]["Felis catus"] == {"IGHJ1*01": _make_nt_j_seq()}
            assert db["D_nt"]["H"]["Felis catus"] == {"IGHD6-13*01": "GGTATAGCAGCAGCTGGTAC"}
        else:
            assert "V_nt" not in db

    def test_conflicting_duplicate_allele_warns(self, tmp_path):
        from gracer.germline_db.alignments.formatting import read_alignment
        from gracer.germline_db.builder._common import _reporting

        hdr = _imgt_header("X1", "IGHJ1*01", "Felis catus", "J-REGION")
        dup = _imgt_header("X2", "IGHJ2*01", "Felis catus", "J-REGION")
        other = _make_aa_j_seq().replace("Q", "R")
        fasta = tmp_path / "Felis_catus_HJ.fasta"
        fasta.write_text(
            f">{hdr}\n{_make_aa_j_seq()}\n>{hdr}\n{other}\n"
            f">{dup}\n{_make_aa_j_seq()}\n>{dup}\n{_make_aa_j_seq()}\n"
        )

        reported: list[str] = []
        with _reporting(reported.append):
            records = read_alignment(fasta, region_name="J-REGION", read_all=True)

        assert records[("Felis catus", "IGHJ1*01")] == other
        out = "\n".join(reported)
        assert "1 allele(s) appear more than once" in out
        assert "IGHJ1*01 (Felis catus)" in out
        assert "IGHJ2*01" not in out  # identical duplicates are harmless


class TestHmmAlleles:
    @staticmethod
    def _pick(*alleles):
        from gracer.germline_db.alignments.formatting import hmm_alleles

        return [a for _, a in hmm_alleles({("sp", a): a for a in alleles})]

    def test_star01_sets_are_unchanged(self):
        assert self._pick("IGHV1-1*01", "IGHV1-1*02", "IGHV2-1*03") == ["IGHV1-1*01"]

    def test_without_star01_the_lowest_allele_of_each_gene(self):
        assert self._pick("IGHV1-1*03", "IGHV1-1*02", "IGHV2-1*05") == ["IGHV1-1*02", "IGHV2-1*05"]

    def test_ogrdb_temporary_labels_each_name_a_gene(self):
        picked = self._pick("IGKV-YZJK", "IGKV-AAAA", "IGKV-YKPT_C3H-HeJ", "IGKV-YKPT_NZB-BlNJ")
        assert picked == ["IGKV-YZJK", "IGKV-AAAA", "IGKV-YKPT_C3H-HeJ", "IGKV-YKPT_NZB-BlNJ"]


# ── CLI config parsing ────────────────────────────────────────────────────────


@pytest.mark.usefixtures("preserve_test_database")
class TestCliCustomFastaConfig:
    def test_missing_path_exits_with_error(self, tmp_path):
        cfg = {
            "ogrdb": {"species": []},
            "gene_db": {"species": []},
            "custom_fasta": ["/nonexistent/path.fasta"],
        }
        config = tmp_path / "build_config.yml"
        config.write_text(yaml.dump(cfg))

        result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])

        assert result.exit_code != 0
        assert "custom_fasta" in result.output or "not found" in result.output

    def test_no_sources_exits_with_error(self, tmp_path):
        cfg = {
            "ogrdb": {"species": []},
            "gene_db": {"species": []},
        }
        config = tmp_path / "build_config.yml"
        config.write_text(yaml.dump(cfg))

        result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])

        assert result.exit_code != 0
        assert "no species" in result.output

    def test_dict_form_with_sequence_type(self, tmp_path):
        fasta = tmp_path / "genes.fasta"
        _write_fasta(fasta, "Felis catus", "H", use_nt=True)
        cfg = {
            "ogrdb": {"species": []},
            "gene_db": {"species": []},
            "custom_fasta": [{"path": str(fasta), "sequence_type": "nt"}],
        }
        config = tmp_path / "build_config.yml"
        config.write_text(yaml.dump(cfg))

        result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])

        assert result.exit_code == 0, result.output
        germlines = json.loads((GERMLINE_JSON).read_text())
        assert "Felis catus" in germlines["V"]["H"]


# ── Validation: bad sequence content ─────────────────────────────────────────


class TestCustomFastaValidation:
    def test_v_region_missing_cys23_raises(self, tmp_path):
        """V-REGION without conserved Cys at IMGT position 23 is rejected."""
        fasta = tmp_path / "bad_v.fasta"
        # Take a valid V and remove the Cys at position 23 (index 22)
        seq = list(_make_aa_v_seq())
        seq[22] = "K"
        header = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta.write_text(f">{header}\n{''.join(seq)}\n")

        with pytest.raises(CustomFastaError, match="not IMGT-gapped"):
            process_custom_fasta(fasta, tmp_path)

    def test_j_region_too_short_raises(self, tmp_path):
        """J-REGION shorter than the 8-30 AA band is rejected."""
        fasta = tmp_path / "short_j.fasta"
        # Include a valid V so 'written > 0' — otherwise no-usable-sequences
        # fires first and hides the J check we want to exercise.
        v_hdr = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        j_hdr = _imgt_header("X2", "IGHJ1*01", "Felis catus", "J-REGION")
        fasta.write_text(
            f">{v_hdr}\n{_make_aa_v_seq()}\n>{j_hdr}\nWGQ\n"  # 3 AA — below the floor
        )

        with pytest.raises(CustomFastaError, match="J-REGION"):
            process_custom_fasta(fasta, tmp_path)

    def test_j_region_too_long_raises(self, tmp_path):
        fasta = tmp_path / "long_j.fasta"
        v_hdr = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        j_hdr = _imgt_header("X2", "IGHJ1*01", "Felis catus", "J-REGION")
        # Use W (not in NT alphabet) so auto-detect keeps it AA.
        long_j = "WGQGTLVTVSS" * 4  # 44 AA — above the ceiling
        fasta.write_text(f">{v_hdr}\n{_make_aa_v_seq()}\n>{j_hdr}\n{long_j}\n")

        with pytest.raises(CustomFastaError, match="J-REGION"):
            process_custom_fasta(fasta, tmp_path)

    def test_high_header_skip_ratio_raises(self, tmp_path):
        """>25% unusable headers on a non-trivial file is a hard error."""
        fasta = tmp_path / "mixed.fasta"
        good_v = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        good_j = _imgt_header("X2", "IGHJ1*01", "Felis catus", "J-REGION")
        good_v2 = _imgt_header("X3", "IGHV1-2*01", "Felis catus", "V-REGION")
        # 3 good + 2 unknown-prefix = 40% skip
        bad_a = _imgt_header("X4", "UNKNOWNV1*01", "Felis catus", "V-REGION")
        bad_b = _imgt_header("X5", "UNKNOWNV2*01", "Felis catus", "V-REGION")
        fasta.write_text(
            f">{good_v}\n{_make_aa_v_seq()}\n"
            f">{good_j}\n{_make_aa_j_seq()}\n"
            f">{good_v2}\n{_make_aa_v_seq()}\n"
            f">{bad_a}\n{_make_aa_v_seq()}\n"
            f">{bad_b}\n{_make_aa_v_seq()}\n"
        )

        with pytest.raises(CustomFastaError, match="unrecognisable"):
            process_custom_fasta(fasta, tmp_path)

    def test_low_header_skip_ratio_is_warning_not_error(self, tmp_path):
        """A single skipped record among many valid ones is tolerated."""
        fasta = tmp_path / "mostly_good.fasta"
        headers_good = [
            _imgt_header(f"X{i}", f"IGHV1-{i}*01", "Felis catus", "V-REGION") for i in range(1, 10)
        ]
        j_hdr = _imgt_header("XJ", "IGHJ1*01", "Felis catus", "J-REGION")
        bad = _imgt_header("XB", "UNKNOWNV1*01", "Felis catus", "V-REGION")
        # 10 good + 1 bad = 9% skip → below threshold
        body = "".join(f">{h}\n{_make_aa_v_seq()}\n" for h in headers_good)
        body += f">{j_hdr}\n{_make_aa_j_seq()}\n"
        body += f">{bad}\n{_make_aa_v_seq()}\n"
        fasta.write_text(body)

        species = process_custom_fasta(fasta, tmp_path)
        assert "Felis_catus" in species

    def test_ambiguous_nt_codon_raises(self, tmp_path):
        """An N translates to X, which alignment formatting would drop later
        without a word; it is reported here instead."""
        nt = _make_nt_v_seq()
        nt = nt[:30] + "N" + nt[31:]
        header = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\n{nt}\n")

        with pytest.raises(CustomFastaError, match=r"IGHV1-1\*01 \(X\)"):
            process_custom_fasta(fasta, tmp_path)

    @pytest.mark.parametrize("bad", ["B", "*", "Z"])
    def test_non_amino_acid_residue_raises(self, tmp_path, bad):
        aa = _make_aa_j_seq()[:-1] + bad
        header = _imgt_header("X1", "IGHJ1*01", "Felis catus", "J-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\n{aa}\n")

        with pytest.raises(CustomFastaError, match="characters other than the 20 amino acids"):
            process_custom_fasta(fasta, tmp_path)

    def test_dash_gaps_and_lowercase_aa_are_normalised(self, tmp_path):
        """'-' gaps and lower case pass the Cys check but were dropped by
        alignment formatting; they are written as '.' and upper case."""
        aa = _make_aa_v_seq()
        aa = (aa[:5] + "--" + aa[7:]).lower()
        header = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\n{aa}\n")

        process_custom_fasta(fasta, tmp_path)
        content = (tmp_path / "fasta" / "Felis_catus_HV.fasta").read_text()
        assert aa.upper().replace("-", ".") in content.splitlines()

    def test_d_gene_may_carry_x(self, tmp_path):
        header = _imgt_header("X1", "IGHD1-1*01", "Felis catus", "D-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\nGYXSS\n")

        process_custom_fasta(fasta, tmp_path)
        assert "GYXSS" in (tmp_path / "fasta" / "Felis_catus_HD.fasta").read_text()

    @pytest.mark.parametrize("seq", ["GXYXSGYY", "GYXS"])
    def test_d_gene_the_build_would_drop_is_refused(self, seq):
        """Two stops, or one in a D under 5 residues: alignment formatting
        drops it, so custom_fasta reported it written and the D vanished."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "genes.fasta"
            header = _imgt_header("X1", "IGHD1-1*01", "Felis catus", "D-REGION")
            fasta.write_text(f">{header}\n{seq}\n")
            with pytest.raises(CustomFastaError, match="D-REGION sequence"):
                process_custom_fasta(fasta, Path(tmp))


class TestCustomFastaWritesWhatTheBuildKeeps:
    """Every record custom_fasta counts as written survives read_alignment,
    under the key its stripped fields name."""

    @staticmethod
    def _read(path: Path, region: str) -> dict:
        from gracer.germline_db.alignments.formatting import read_alignment

        return read_alignment(
            path,
            read_all=True,
            region_name=region,
            exclude_pseudogenes=True,
            exclude_partial="5prime",
        )

    def test_padded_fields_are_written_stripped(self, tmp_path):
        """A padded region after a clean record raised RuntimeError in the
        formatter, and a padded species became its own database key."""
        clean = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        padded = " X2 | IGHV1-2*01 | Felis catus | F | V-REGION "
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{clean}\n{_make_aa_v_seq()}\n>{padded}\n{_make_aa_v_seq()}\n")
        process_custom_fasta(fasta, tmp_path)

        records = self._read(tmp_path / "fasta" / "Felis_catus_HV.fasta", "V-REGION")
        assert set(records) == {("Felis catus", "IGHV1-1*01"), ("Felis catus", "IGHV1-2*01")}

    def test_padded_tr_region_is_written_stripped(self, tmp_path):
        """TR files accept any one region, so a padded one failed in either order."""
        padded = " X1 | TRBV1-1*01 | Felis catus | F | V-REGION "
        clean = _imgt_header("X2", "TRBV1-2*01", "Felis catus", "V-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{padded}\n{_make_aa_v_seq()}\n>{clean}\n{_make_aa_v_seq()}\n")
        process_custom_fasta(fasta, tmp_path)

        records = self._read(tmp_path / "fasta" / "Felis_catus_BV.fasta", "")
        assert set(records) == {("Felis catus", "TRBV1-1*01"), ("Felis catus", "TRBV1-2*01")}

    def test_accession_none_is_kept(self, tmp_path):
        """The formatter skipped accession 'None', a value only a custom
        header carries, after custom_fasta had counted it written."""
        header = _imgt_header("None", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta = tmp_path / "genes.fasta"
        fasta.write_text(f">{header}\n{_make_aa_v_seq()}\n")
        process_custom_fasta(fasta, tmp_path)

        records = self._read(tmp_path / "fasta" / "Felis_catus_HV.fasta", "V-REGION")
        assert set(records) == {("Felis catus", "IGHV1-1*01")}


# ── CLI --custom-fasta flag ──────────────────────────────────────────────────


@pytest.mark.usefixtures("preserve_test_database")
class TestCliCustomFastaFlag:
    def test_flag_appends_to_build_config(self, tmp_path):
        """--custom-fasta paths are added to the build alongside YAML entries."""
        fasta = tmp_path / "cli_only.fasta"
        _write_fasta(fasta, "Felis catus", "H", use_nt=False)
        cfg = {"ogrdb": {"species": []}, "gene_db": {"species": []}}
        config = tmp_path / "build_config.yml"
        config.write_text(yaml.dump(cfg))

        result = runner.invoke(
            app,
            [
                "db",
                "build",
                "--build-config",
                str(config),
                "--custom-fasta",
                str(fasta),
                "--force",
            ],
        )

        assert result.exit_code == 0, result.output
        germlines = json.loads((GERMLINE_JSON).read_text())
        assert "Felis catus" in germlines["V"]["H"]

    def test_flag_repeatable(self, tmp_path):
        """Repeated --custom-fasta with no --preset/--build-config builds those
        files alone, skipping remote downloads."""
        f1 = tmp_path / "a.fasta"
        f2 = tmp_path / "b.fasta"
        _write_fasta(f1, "Felis catus", "H", use_nt=False)
        _write_fasta(f2, "Canis lupus", "H", use_nt=False)

        result = runner.invoke(
            app,
            [
                "db",
                "build",
                "--custom-fasta",
                str(f1),
                "--custom-fasta",
                str(f2),
                "--force",
            ],
        )

        assert result.exit_code == 0, result.output
        assert "custom FASTA only" in result.output
        germlines = json.loads((GERMLINE_JSON).read_text())
        assert "Felis catus" in germlines["V"]["H"]
        assert "Canis lupus" in germlines["V"]["H"]

    def test_flag_reports_validation_errors(self, tmp_path):
        """CLI surfaces process_custom_fasta errors as exit code 1 with the message."""
        fasta = tmp_path / "bad.fasta"
        # Ungapped V — Cys will not land at IMGT 23 / 104
        header = _imgt_header("X1", "IGHV1-1*01", "Felis catus", "V-REGION")
        fasta.write_text(f">{header}\n{'K' * 100}\n")

        result = runner.invoke(app, ["db", "build", "--custom-fasta", str(fasta), "--force"])

        assert result.exit_code != 0
        assert "V-REGION" in result.output or "not IMGT-gapped" in result.output


# ── Custom FASTA in lockfiles ─────────────────────────────────────────────────


@pytest.mark.usefixtures("preserve_test_database")
class TestCustomFastaLockfile:
    """A lockfile must rebuild a database that used custom FASTA files.

    --custom-fasta paths used to reach the build but not the lockfile, which
    copied the config, so a lockfile from a --custom-fasta build rebuilt a
    database without those germlines.
    """

    def _build_and_export(self, tmp_path):
        fasta = tmp_path / "cat.fasta"
        _write_fasta(fasta, "Felis catus", "H", use_nt=False)
        result = runner.invoke(app, ["db", "build", "--custom-fasta", str(fasta), "--force"])
        assert result.exit_code == 0, result.output
        lock = tmp_path / "gracer-build.lock.yml"
        result = runner.invoke(app, ["db", "export-lock", str(lock)])
        assert result.exit_code == 0, result.output
        return fasta, lock

    def test_cli_flag_is_recorded_and_the_lockfile_reproduces(self, tmp_path):
        fasta, lock = self._build_and_export(tmp_path)

        (entry,) = yaml.safe_load(lock.read_text())["custom_fasta"]
        # Beside the lockfile, so written relative to it.
        assert entry["path"] == "cat.fasta"
        assert len(entry["sha256"]) == 64

        result = runner.invoke(app, ["db", "build", "--build-config", str(lock), "--force"])
        assert result.exit_code == 0, result.output
        assert "Felis catus" in json.loads(GERMLINE_JSON.read_text())["V"]["H"]

    def test_changed_fasta_fails_before_building(self, tmp_path):
        fasta, lock = self._build_and_export(tmp_path)
        _write_fasta(fasta, "Canis lupus", "H", use_nt=False)
        before = GERMLINE_JSON.read_bytes()

        result = runner.invoke(app, ["db", "build", "--build-config", str(lock), "--force"])
        assert result.exit_code == 1
        assert "has changed since the lockfile was written" in " ".join(result.output.split())
        assert GERMLINE_JSON.read_bytes() == before

    def test_relative_config_path_resolves_against_the_config(self, tmp_path):
        """Not against the working directory, so a config runs from anywhere."""
        _write_fasta(tmp_path / "cat.fasta", "Felis catus", "H", use_nt=False)
        (tmp_path / "configs").mkdir()
        config = tmp_path / "configs" / "build_config.yml"
        config.write_text(yaml.dump({"custom_fasta": ["../cat.fasta"]}))

        result = runner.invoke(app, ["db", "build", "--build-config", str(config), "--force"])
        assert result.exit_code == 0, result.output
        assert "Felis catus" in json.loads(GERMLINE_JSON.read_text())["V"]["H"]


# ── Species field must not escape the output directory ────────────────────────


class TestSpeciesKeyPathSafety:
    """The species field becomes a filename, so it must stay one path component.

    Before this was enforced, a header of ``|/tmp/x|`` or ``|../../x|`` wrote a
    FASTA outside output_dir and still reported success.
    """

    @pytest.mark.parametrize(
        "species",
        [
            pytest.param("/tmp/gracer_escape_abs", id="absolute_path"),
            pytest.param("../../gracer_escape_rel", id="relative_traversal"),
            pytest.param("../../../../../../tmp/gracer_escape_deep", id="deep_traversal"),
            pytest.param("Homo/sapiens", id="embedded_slash"),
            pytest.param("Homo\\sapiens", id="embedded_backslash"),
            pytest.param("..", id="dotdot_only"),
            pytest.param(".hidden", id="leading_dot"),
            # A null byte in the species field is caught earlier, by the binary
            # check in _preflight; is_safe_species_key still rejects it (see
            # TestIsSafeSpeciesKey) in case it ever reaches that far.
        ],
    )
    def test_unsafe_species_rejected_and_nothing_escapes(self, tmp_path, species):
        out_dir = tmp_path / "out"
        (out_dir / "fasta").mkdir(parents=True)
        fasta = tmp_path / "in.fasta"
        fasta.write_text(f">X|IGHV1-1*01|{species}|F|V-REGION|x|x\n{_make_aa_v_seq()}\n")

        with pytest.raises(CustomFastaError) as excinfo:
            process_custom_fasta(file_path=str(fasta), output_dir=str(out_dir))
        assert "cannot be used as a filename" in str(excinfo.value)

        escaped = [
            p
            for p in tmp_path.rglob("*")
            if p.is_file() and p != fasta and out_dir not in p.parents
        ]
        assert escaped == [], f"wrote outside the output directory: {escaped}"

    @pytest.mark.parametrize(
        "species",
        ["Homo sapiens", "Mus musculus", "Canis lupus-familiaris", "Bos taurus"],
    )
    def test_legitimate_species_still_accepted(self, tmp_path, species):
        """The guard must not reject real binomial names."""
        out_dir = tmp_path / "out"
        fasta = tmp_path / "in.fasta"
        fasta.write_text(f">X|IGHV1-1*01|{species}|F|V-REGION|x|x\n{_make_aa_v_seq()}\n")

        written = process_custom_fasta(file_path=str(fasta), output_dir=str(out_dir))
        assert written == {species.replace(" ", "_")}
        assert (out_dir / "fasta" / f"{species.replace(' ', '_')}_HV.fasta").is_file()


class TestIsSafeSpeciesKey:
    @pytest.mark.parametrize(
        "key", ["Homo_sapiens", "Mus_musculus", "Vicugna_pacos", "X", "a.b-c_1"]
    )
    def test_accepts_valid_keys(self, key):
        from gracer.germline_db import is_safe_species_key

        assert is_safe_species_key(key)

    @pytest.mark.parametrize(
        "key",
        [
            "",
            "..",
            ".",
            "./x",
            "../x",
            "/abs",
            "a/b",
            "a\\b",
            ".hidden",
            "a\x00b",
            "a\nb",
            "-leading-dash",
            "x" * 129,
        ],
    )
    def test_rejects_unsafe_keys(self, key):
        from gracer.germline_db import is_safe_species_key

        assert not is_safe_species_key(key)


# ── Unreadable / non-text input must not surface a codec traceback ────────────


class TestUnreadableInput:
    """Compressed, binary or non-FASTA input gets an actionable message.

    These previously escaped as bare UnicodeDecodeError from the codec, or as
    Biopython's "contains comments at the beginning of the file".
    """

    def _write(self, tmp_path, payload: bytes) -> Path:
        f = tmp_path / "in.fasta"
        f.write_bytes(payload)
        return f

    def _valid_record(self) -> bytes:
        return (f">X|IGHV1-1*01|Homo sapiens|F|V-REGION|x|x\n{_make_aa_v_seq()}\n").encode()

    @pytest.mark.parametrize(
        "payload, expected",
        [
            pytest.param(b"\x1f\x8b\x08\x00rest", "gzip-compressed", id="gzip"),
            pytest.param(b"BZh91AY&SY", "bzip2-compressed", id="bzip2"),
            pytest.param(b"\xfd7zXZ\x00\x00", "xz-compressed", id="xz"),
            pytest.param(b"PK\x03\x04\x14\x00", "zip-compressed", id="zip"),
            pytest.param(b"\x28\xb5\x2f\xfd\x00\x00", "zstandard-compressed", id="zstd"),
        ],
    )
    def test_compressed_input_names_the_format(self, tmp_path, payload, expected):
        f = self._write(tmp_path, payload)
        with pytest.raises(CustomFastaError) as excinfo:
            process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))
        assert expected in str(excinfo.value)

    def test_real_gzip_file(self, tmp_path):
        """The realistic case: someone passes a germline .fasta.gz unchanged."""
        import gzip

        f = self._write(tmp_path, gzip.compress(self._valid_record()))
        with pytest.raises(CustomFastaError, match="gzip-compressed"):
            process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))

    @pytest.mark.parametrize(
        "payload, expected",
        [
            pytest.param(b"\xff\xfe>\x00X\x00", "UTF-16", id="utf16_le_bom"),
            pytest.param(b"\xfe\xff\x00>\x00X", "UTF-16", id="utf16_be_bom"),
            pytest.param(bytes(range(256)) * 4, "binary file", id="random_binary"),
            pytest.param(b">X|A|B|C|D\n\xe9\xff\xfe\n", "not valid UTF-8", id="latin1"),
            pytest.param(b"", "is empty", id="empty"),
            pytest.param(b"\n\n \t\n", "is empty", id="whitespace_only"),
            pytest.param(
                b"just a text file\nwith lines\n", "does not look like a FASTA", id="plain_text"
            ),
        ],
    )
    def test_non_fasta_input_explains_the_problem(self, tmp_path, payload, expected):
        f = self._write(tmp_path, payload)
        with pytest.raises(CustomFastaError) as excinfo:
            process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))
        assert expected in str(excinfo.value)

    def test_unreadable_file(self, tmp_path):
        import os

        if os.geteuid() == 0:
            pytest.skip("root reads through permission bits")
        f = self._write(tmp_path, self._valid_record())
        os.chmod(f, 0o000)
        try:
            with pytest.raises(CustomFastaError, match="permission denied"):
                process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))
        finally:
            os.chmod(f, 0o644)

    def test_corruption_past_the_preflight_window(self, tmp_path):
        """Preflight only reads the first few KB; the parser must catch the rest."""
        f = self._write(tmp_path, self._valid_record() * 40 + b"\xff\xfe\x00\x00" * 50)
        with pytest.raises(CustomFastaError, match="beyond its first few"):
            process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))

    def test_utf8_bom_is_accepted(self, tmp_path):
        """A UTF-8 BOM (common from Windows tools) must not hide the '>' header."""
        f = self._write(tmp_path, b"\xef\xbb\xbf" + self._valid_record())
        written = process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))
        assert written == {"Homo_sapiens"}

    @pytest.mark.offline
    def test_non_ascii_header_round_trips_as_utf8(self, tmp_path):
        """The input is read as UTF-8, but the per-species FASTA was written
        and read back in the locale's encoding: on Windows (cp1252, cp1250) a
        character the code page lacks failed the build with
        UnicodeEncodeError."""
        from gracer.germline_db.alignments.formatting import read_alignment

        header = "XαÐ1|IGHV1-1*01|Homo sapiens|F|V-REGION|x|x"
        f = self._write(tmp_path, f">{header}\n{_make_aa_v_seq()}\n".encode())
        process_custom_fasta(file_path=str(f), output_dir=str(tmp_path / "out"))

        out = tmp_path / "out" / "fasta" / "Homo_sapiens_HV.fasta"
        assert f">{header}" in out.read_bytes().decode("utf-8")
        assert list(read_alignment(out, read_all=True, region_name="V-REGION")) == [
            ("Homo sapiens", "IGHV1-1*01")
        ]


class TestBuildFiltersApplyFirst:
    """A file downloaded from IMGT carries pseudogenes that are not IMGT-gapped;
    the build's filters drop them, so they must not fail the build first."""

    def _write(self, path, *, pseudo_functionality="P"):
        ok_v = _imgt_header("X1", "IGHV1-1*01", "Homo sapiens", "V-REGION")
        pseudo_v = _imgt_header(
            "X2", "IGHV1-2*01", "Homo sapiens", "V-REGION", functionality=pseudo_functionality
        )
        j = _imgt_header("X3", "IGHJ1*01", "Homo sapiens", "J-REGION")
        path.write_text(
            f">{ok_v}\n{_make_aa_v_seq()}\n>{pseudo_v}\nKKKK\n>{j}\n{_make_aa_j_seq()}\n"
        )

    def test_filtered_pseudogene_is_skipped_not_rejected(self, tmp_path):
        fasta = tmp_path / "in.fa"
        self._write(fasta)
        with pytest.raises(CustomFastaError, match="not IMGT-gapped"):
            process_custom_fasta(fasta, tmp_path / "out")
        process_custom_fasta(fasta, tmp_path / "out2", exclude_pseudogenes=True)
        written = (tmp_path / "out2" / "fasta" / "Homo_sapiens_HV.fasta").read_text()
        assert "IGHV1-1*01" in written and "IGHV1-2*01" not in written

    def test_everything_filtered_says_which_filter(self, tmp_path):
        fasta = tmp_path / "in.fa"
        header = _imgt_header("X1", "IGHV1-1*01", "Homo sapiens", "V-REGION", functionality="P")
        fasta.write_text(f">{header}\n{_make_aa_v_seq()}\n")
        with pytest.raises(CustomFastaError, match="removed by the build filters"):
            process_custom_fasta(fasta, tmp_path / "out", exclude_pseudogenes=True)
