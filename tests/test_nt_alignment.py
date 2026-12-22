"""AIRR nucleotide alignment fields for nucleotide reads on hmmer and nw
(annotation.nt_alignment), in the form Change-O's MakeDb writes them."""

import re

import pytest

from gracer import number, to_dataframe
from gracer.annotation import germline
from gracer.annotation.nt_alignment import _cigar, _extend
from gracer.nucleotide import reverse_complement

HS = "Homo sapiens"
V, D, J = "IGHV3-23*01", "IGHD3-10*01", "IGHJ4*02"


def _germlines() -> tuple[str, str, str, int]:
    germline._ensure_loaded()
    g = germline.all_germlines
    v = g["V_nt"]["H"][HS][V].upper()
    d = g["D_nt"]["H"][HS][D].upper()
    j = g["J_nt"]["H"][HS][J].upper()
    placed = germline._codon_placement(g["J"]["H"][HS][J], j)
    assert placed is not None
    return v, d, j, placed[2] % 3


def _read(n1: str = "CCC", n2: str = "TCC") -> tuple[str, str, str, str]:
    """An unmutated V-D-J read: the whole V, ``n1``, the whole D, ``n2``,
    the whole J, padded so J's codons stay in V's frame."""
    v, d, j, j_frame = _germlines()
    middle = n1 + d + n2
    while (len(v) + len(middle) + j_frame) % 3:
        middle += "T"
    return v + middle + j, v, middle, j


def _row(read: str, **kw) -> dict:
    (res,) = number([read], nucleotide=True, ncpu=1, species=[HS], assign_germline=True, **kw)
    df = to_dataframe([res], annotate_regions=True)
    return df.iloc[0].to_dict()


def test_unmutated_read_aligns_whole():
    read, v, middle, j = _read()
    row = _row(read, assign_d_gene=True)
    assert row["v_call"].split(",")[0] == V and row["j_call"].split(",")[0] == J
    assert re.fullmatch(r"\d+=", row["v_cigar"]) and row["v_identity"] == 1.0
    assert (row["v_sequence_start"], row["v_sequence_end"]) == (1, len(v))
    assert row["v_germline_start"] == 1
    assert (row["j_sequence_start"], row["j_sequence_end"]) == (len(v) + len(middle) + 1, len(read))
    assert (row["j_germline_start"], row["j_germline_end"]) == (1, len(j))
    assert row["j_cigar"] == f"{len(v) + len(middle)}S{len(j)}="
    assert D in row["d_call"].split(",")
    assert (
        row["np1"] + read[row["d_sequence_start"] - 1 : row["d_sequence_end"]] + row["np2"]
        == middle
    )
    assert row["np1_length"] == len(row["np1"])
    # The gapped alignment ungaps to the read from V's start to J's end, and
    # the germline alignment lines up with it.
    aln, germ = row["sequence_alignment"], row["germline_alignment"]
    assert aln.replace(".", "") == read
    assert len(germ) == len(aln)
    assert row["v_germline_end"] == len(aln) - len(middle) - len(j)
    assert germ.endswith(j)


def test_reverse_strand_gives_the_same_alignment():
    read, *_ = _read()
    fwd, rev = _row(read), _row(reverse_complement(read))
    assert rev["rev_comp"] is True
    for key in ("sequence_alignment", "v_cigar", "j_cigar", "v_sequence_end", "j_sequence_start"):
        assert fwd[key] == rev[key]


def test_a_mutation_shows_in_cigar_and_identity():
    read, v, _, _ = _read()
    at = 100  # inside FWR2/CDR2, a base of V
    mutated = read[:at] + ("A" if read[at] != "A" else "C") + read[at + 1 :]
    row = _row(mutated)
    assert row["v_cigar"] == f"{at}=1X{len(v) - at - 1}="
    assert row["v_identity"] == pytest.approx((len(v) - 1) / len(v))


def test_amino_acid_input_has_no_nucleotide_fields():
    read, *_ = _read()
    (nt_res,) = number([read], nucleotide=True, ncpu=1, species=[HS], assign_germline=True)
    (aa_res,) = number([nt_res.translation], ncpu=1, species=[HS], assign_germline=True)
    df = to_dataframe([aa_res])
    assert "sequence_alignment" not in df.columns and "v_cigar" not in df.columns


def test_extend_takes_the_first_peak():
    assert _extend("ACGT", "ACGT", -1) == 4
    assert _extend("ACTT", "ACGT", -1) == 2  # 1+1-1+1: peaks at 2, again at 4
    assert _extend("TTTT", "ACGT", -2) == 0


def test_cigar_run_lengths():
    assert _cigar("==X=III", 5, 0) == "5S2=1X1=3I"
    assert _cigar("=", 0, 3) == "3N1="


def test_d_needs_a_five_base_seed(monkeypatch):
    """A stretch scoring higher without 5 consecutive matches (``====X====``)
    is not a D alignment; the allele sharing a 5-base word with the region
    is, as IgBLAST seeds its D search from such words."""
    from gracer.annotation import nt_alignment

    germline._ensure_loaded()
    monkeypatch.setitem(
        germline.all_germlines["D_nt"]["H"], "Test", {"X": "AAAACAAAA", "Y": "CTTTTTC"}
    )
    for cached in (nt_alignment._d_germlines, nt_alignment._d_seeds):
        cached.cache_clear()
        monkeypatch.setattr(nt_alignment, cached.__name__, cached)
    try:
        found = nt_alignment._best_d("AAAAGAAAAATTTTTA", "H", "Test")
    finally:
        nt_alignment._d_germlines.cache_clear()
        nt_alignment._d_seeds.cache_clear()
    # X scores 6 (====X====) but shares no 5-base word; Y scores 5 on TTTTT.
    assert found == (["Y"], 10, 15, 1, 6)


def test_a_codon_short_of_a_base_is_gapped_as_imgt_gaps_it(monkeypatch):
    """GENE-DB's IGHV5-10-1*02 lost a base ten codons from its 3' end (IMGT
    gaps it ``gc.``); its protein skips that codon. The gapped germline is
    rebuilt as IMGT's, and a read with the base the allele lost aligns whole:
    the germline's two bases against the read codon's first two, the third a
    base the germline lacks."""
    from gracer.annotation import nt_alignment
    from gracer.runner import domains

    allele = "IGHV5-10-1*02"
    germline._ensure_loaded()
    nt = germline.all_germlines["V_nt"]["H"][HS][allele].upper()
    gapped = nt_alignment._gapped_v("H", HS, allele)
    assert gapped is not None and "CTGAAGGC.TCGGAC" in gapped
    assert gapped.replace(".", "") == nt

    # Force the V call onto the allele, whose protein lacks the residue the
    # read has there, so the read alone would be called *01.
    attach = domains._attach_nt_alignment

    def forced(germlines, *args, **kwargs):
        v = germlines["v_gene"]
        germlines["v_gene"] = type(v)(v.species, allele, v.identity, [(v.species, allele)])
        return attach(germlines, *args, **kwargs)

    monkeypatch.setattr(domains, "_attach_nt_alignment", forced)
    at = nt.index("CTGAAGGCTCGG") + 8
    _, d, j, _ = _germlines()
    read = nt[:at] + "C" + nt[at:] + "CCC" + d + "TCCT" + j
    row = _row(read, assign_d_gene=True)
    assert row["v_cigar"] == f"{at}=1D{len(nt) - at}="
    assert D in row["d_call"].split(",")
    aln, germ = row["sequence_alignment"], row["germline_alignment"]
    k = aln.index("CTGAAGGC.TCG")
    assert germ[k : k + 12] == "CTGAAGGC.TCG"


def test_a_codon_the_row_dropped_is_left_out_of_the_gapped_germline():
    """A whole codon between the two runs is a residue the build dropped (an
    insertion, as mouse TRAV13D-3*02's second P after IMGT 8): the gapped
    germline leaves it out, as the row does, rather than giving up."""
    from gracer.annotation.nt_alignment import _gapped_split

    lead, tail = "GAGGTGCAGCTGGTGGAGTCTGGGGGAGGC", "TTGGTCCAGCCTGGGGGGTCCCTGAGACTC"
    row = "EVQLVESGGG" + "LVQPGGSLRL"
    assert _gapped_split(row, lead + "CCC" + tail) == lead + tail
    # The same with a gap column: the codon still has no residue in the row.
    assert _gapped_split("EVQLVESGGG-LVQPGGSLRL", lead + "CCC" + tail) == lead + "..." + tail
    # Bases that are not whole codons and have no column to go in: no gapping.
    assert _gapped_split(row, lead + "CCCC" + tail) is None
