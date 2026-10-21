"""extend_cdr3_to_j_motif on hand-built state vectors, and the numbering of
the CDR3s it completes."""

import pytest

from gracer.numbering import StateVector
from gracer.numbering.cdr3_tail import cdr3_from_short_fwr4 as _from_stub_states
from gracer.numbering.cdr3_tail import extend_cdr3_to_j_motif as _extend_states


def extend_cdr3_to_j_motif(sv, seq, motifs):
    """The extension on a hand-written pair list, back as pairs."""
    out = _extend_states(StateVector.from_pairs(sv), seq, motifs)
    return None if out is None else out.pairs()


# 104 C, then CDR3 A R D aligned to 105-107; the read goes on with G Y F D Y.
_SEQ = "CARDGYFDY"
_SV = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2), ((107, "m"), 3)]
_MOTIFS = frozenset({"FDY"})


def cdr3_from_short_fwr4(sv, seq, motifs):
    out = _from_stub_states(StateVector.from_pairs(sv), seq, motifs)
    return None if out is None else out.pairs()


def _numbered(sv):
    return [(state, _SEQ[si]) for state, si in sv if si is not None]


def test_short_tail_lands_its_motif_on_117_with_gaps_before():
    sv = extend_cdr3_to_j_motif(_SV, _SEQ, _MOTIFS)
    assert sv is not None
    assert _numbered(sv)[-5:] == [
        ((113, "m"), "G"),
        ((114, "m"), "Y"),
        ((115, "m"), "F"),
        ((116, "m"), "D"),
        ((117, "m"), "Y"),
    ]
    assert [s for (s, kind), _ in sv if kind == "d"] == list(range(108, 113))


def test_long_tail_inserts_after_the_last_kept_state():
    seq = "CAR" + "G" * 12 + "FDY"
    sv = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2)]
    out = extend_cdr3_to_j_motif(sv, seq, _MOTIFS)
    assert out is not None
    assert [si for _, si in out] == list(range(len(seq)))
    assert out[-1] == ((117, "m"), len(seq) - 1)
    assert sum(1 for (s, kind), _ in out if kind == "i") == 15 - 11


def test_surplus_takes_the_state_after_the_anchor():
    # Insertions are labelled with the state that follows them, as both
    # aligners do: after a head ending on 106, the surplus sits on 107.
    seq = "CAR" + "G" * 12 + "FDY"
    sv = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2)]
    out = extend_cdr3_to_j_motif(sv, seq, _MOTIFS)
    assert out is not None
    assert {s for (s, kind), _ in out if kind == "i"} == {107}


def test_head_ending_on_an_insertion_keeps_its_label():
    # The aligner already inserted after 106; the surplus joins that run and
    # state 107 is still laid, not skipped.
    seq = "CARG" + "G" * 12 + "FDY"
    sv = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2), ((107, "i"), 3)]
    out = extend_cdr3_to_j_motif(sv, seq, _MOTIFS)
    assert out is not None
    assert {s for (s, kind), _ in out if kind == "i"} == {107}
    assert (107, "m") in [state for state, _ in out]
    assert [si for _, si in out if si is not None] == list(range(len(seq)))
    assert out[-1] == ((117, "m"), len(seq) - 1)


def test_long_tail_after_105_numbers_without_duplicate_labels():
    # Alignment stops on 105, the first CDR3 state, inside smooth_insertions'
    # 103-105 buffer. Surplus labelled 105 was turned into extra 105 matches,
    # and the writer kept one residue of each run of duplicates. Checked on
    # scheme_regions: number_imgt's gap_missing re-codes duplicates, but the
    # runner's number_imgt_compact does not.
    from gracer.numbering.schemes.engine import scheme_regions
    from gracer.numbering.schemes.tables import IMGT

    seq = "Q" * 81 + "A" * 16 + "FDY"
    sv = [((s, "m"), s - 24) for s in range(24, 106)]
    out = extend_cdr3_to_j_motif(sv, seq, _MOTIFS)
    assert out is not None
    regions, _, _ = scheme_regions(StateVector.from_pairs(out), seq, IMGT)
    assert regions is not None
    labels = [pos for region in regions for pos, aa in region if aa != "-"]
    assert len(labels) == len(set(labels)) == len(seq)


def test_j_columns_past_111_are_re_laid():
    # The aligner put Y on 112; it rejoins the tail so FDY still ends on 117.
    sv = _SV + [((108, "m"), 4), ((112, "m"), 5)]
    out = extend_cdr3_to_j_motif(sv, _SEQ, _MOTIFS)
    assert out is not None
    assert ((112, "m"), 5) not in out
    assert out[-1] == ((117, "m"), 8)


def test_residues_after_the_motif_stay_unnumbered():
    seq = _SEQ + "VGPGNPGHRLL"
    out = extend_cdr3_to_j_motif(_SV, seq, _MOTIFS)
    assert out is not None
    assert max(si for _, si in out if si is not None) == len(_SEQ) - 1


def test_no_motif_in_the_tail_is_a_no_op():
    assert extend_cdr3_to_j_motif(_SV, "CARDGYSSG", _MOTIFS) is None


def test_alignment_ending_in_fwr4_is_a_no_op():
    sv = [((116, "m"), 0), ((117, "m"), 1), ((118, "m"), 2)]
    assert extend_cdr3_to_j_motif(sv, "DYWFDY", _MOTIFS) is None


def test_alignment_reaching_the_read_end_is_a_no_op():
    assert extend_cdr3_to_j_motif(_SV, _SEQ[:4], _MOTIFS) is None


def test_motif_must_end_after_the_aligned_residues():
    # FDY sits inside the aligned stretch; the unaligned tail has no motif.
    seq = "CFDYGGG"
    sv = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2), ((107, "m"), 3)]
    assert extend_cdr3_to_j_motif(sv, seq, _MOTIFS) is None


def test_smooth_insertions_keeps_a_trailing_buffered_zone():
    # An insertion in a buffered zone (FW1) forces the slow path; the vector
    # then ends on 117-119, another buffered zone, with nothing after it to
    # flush it. Those residues used to vanish from the numbering.
    from gracer.numbering.schemes._base import smooth_insertions

    sv = [
        ((26, "m"), 0),
        ((27, "m"), 1),
        ((27, "i"), 2),
        ((28, "m"), 3),
        ((116, "m"), 4),
        ((117, "m"), 5),
        ((118, "m"), 6),
        ((119, "m"), 7),
    ]
    out = smooth_insertions(sv)
    assert [si for _, si in out if si is not None] == list(range(8))


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
def test_frameshifted_fr4_numbers_cdr3_like_an_intact_one(backend, scheme):
    # Once the CDR3 ends on 117 (the J-motif tail extension, or a read cut at
    # the CDR3 end), both edges are known and the scheme's own CDR3 labels
    # apply. Raw labels used to differ from the intact read's and, in
    # Chothia/Kabat/Martin, put CDR3 residues on FW3 insertion codes.
    from _data import VH

    from gracer import number

    # Pembrolizumab's 13-residue CDR3 fills 105-117 exactly, where raw and
    # scheme labels coincide; lengthened to 19 it needs insertion codes.
    vh = VH.replace("CARRDYRFDMGFDYW", "CARRDYRGSSYSGFDMGFDYW")
    fr4 = vh.index("WGQG")
    intact = number([vh], backend=backend, scheme=scheme, ncpu=1)[0].domains[0]
    shifted = number([vh[:fr4] + "VGPRDHGHRLL"], backend=backend, scheme=scheme, ncpu=1)[0].domains[
        0
    ]

    def through_cdr3(d):
        return [(pos, aa) for pos, aa in d.numbering if aa != "-"][:fr4]

    assert through_cdr3(shifted) == through_cdr3(intact)
    assert shifted.cdr3_aa == intact.cdr3_aa
    assert shifted.fwr3_aa == intact.fwr3_aa


# A read cut before FWR4 whose CDR3 ends on JH5's NWFDP: the aligner put the
# CDR3 Trp on 118 and stopped.
_STUB_SEQ = "CARNWFDP"
_STUB_SV = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2), ((117, "m"), 3), ((118, "m"), 4)]


def test_cdr3_trp_on_118_is_handed_back_to_cdr3():
    out = cdr3_from_short_fwr4(_STUB_SV, _STUB_SEQ, frozenset({"FDP"}))
    assert out is not None
    assert max(state for (state, _), _ in out) == 117
    assert out[-1] == ((117, "m"), len(_STUB_SEQ) - 1)
    assert [si for _, si in out if si is not None] == list(range(len(_STUB_SEQ)))


def test_stub_without_a_motif_after_it_is_a_no_op():
    seq = "CARNWGQ"
    sv = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2), ((117, "m"), 3)]
    sv += [((118, "m"), 4), ((119, "m"), 5), ((120, "m"), 6)]
    assert cdr3_from_short_fwr4(sv, seq, frozenset({"FDP", "FDY"})) is None


def test_full_fwr4_is_not_a_stub():
    # A J motif inside CDR3 is no reason to touch an FWR4 longer than a stub.
    seq = "CARFDYWGQGTLVTVSS"
    sv = [((104, "m"), 0), ((105, "m"), 1), ((106, "m"), 2)]
    sv += [((s, "m"), i) for i, s in enumerate(range(115, 129), start=3)]
    assert cdr3_from_short_fwr4(sv, seq, frozenset({"FDY"})) is None


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_jh5_cdr3_cut_before_fwr4_keeps_its_trp_in_cdr3(backend):
    # JH5 puts a Trp inside CDR3 (NWFDP). On a read that ends there, the
    # aligners took that Trp for FWR4's 118 and left FDP outside CDR3.
    from _data import VH

    from gracer import number

    vh = VH.replace("CARRDYRFDMGFDYWGQG", "CARRDYRFDMANWFDPWGQG")
    cut = vh[: vh.index("WGQG")]
    d = number([cut], backend=backend, ncpu=1, restrict={"H"}, species=["Homo sapiens"])
    domain = d[0].domains[0]
    assert domain.cdr3_aa.endswith("ANWFDP")
    assert domain.fwr4_aa == ""
    assert domain.truncation_cterm == "fwr4_missing"
