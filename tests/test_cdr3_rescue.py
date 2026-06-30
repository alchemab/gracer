"""Tests for the long-CDR3 rescue heuristics.

Two heuristics patch failure modes the HMM hits on heavy chains with very
long CDR3s. Neither had direct coverage before this file:

  - _fix_heavy_fwr3_cdr3_boundary (runner): rebuilds the state vector when
    the conserved Cys at IMGT 104 gets mis-anchored at an earlier FWR3
    position (e.g. IMGT 91) and CDR3 residues are absorbed into FWR3.

  - check_for_j and its helpers (numbering.hmm): rescues alignments where
    the J/FW4 region falls off because the V-only HMM score beats V+J.
    Helper-level tests pin _rescue_candidate, _build_cdr_region, and
    _find_last_wg; the end-to-end behaviour is pinned by the Alextatug
    integration test, which is a real therapeutic mAb (31-AA HCDR3) that
    is the only sequence in TheraSAbDab where the rescue actually fires.
"""
from __future__ import annotations

from gracer import run_gracer
from gracer.annotation.germline import (
    IMGT_CDR3_INSERTION_STATE,
    IMGT_FW4_START_STATE,
    IMGT_J_COMPLETE_STATE,
)
from gracer.numbering.hmm import (
    _build_cdr_region,
    _find_last_wg,
    _fix_heavy_fwr3_cdr3_boundary,
    _rescue_candidate,
)
from gracer.runner import number_sequences_from_alignment


# Alextatug heavy variable region. A therapeutic mAb (TheraSAbDab) with a
# 31-AA HCDR3 — long enough that the V-only HMM score beats V+J and the
# numbering stops at IMGT 108 without check_for_j's rescue.
_ALEXTATUG_VH = (
    "EVQLVESGGALVKPGGSLRLSCAASGFTFSKAWMSWVRQAPGKGLEWVGRIKSVTDGETTDYAAPVKGRFTISRDDSK"
    "STLYLQMNSLKTEDTAVYYCTSSFCCRGGSCPSHDTSYCGGQYKSYYYMDVWGKGTTVTVSS"
)

# Human B-cell receptor heavy chain from public OAS dataset ERR220445
# (Bashford-Rogers et al., Genome Research 2013). Found by probing 106k
# sequences for cases that trigger _fix_heavy_fwr3_cdr3_boundary: the HMM
# mis-anchors the conserved Cys at IMGT 91 and absorbs 13 CDR3 residues
# into the tail of FWR3. With the fix, CDR3 = "ARIRDYESSPYYFNVELWYFDY"
# (22 AA); without it, CDR3 collapses to "NVELWYFDY" (9 AA).
_OAS_HEAVY_CYS_MISANCHOR = (
    "VASVKVSCKASGYTFTSYDINWVRQATGQGLEWMGWMNPNSGNTGYAQKFQGRVTMTNMDPVDTATYYC"
    "ARIRDYESSPYYFNVELWYFDYWGQGTLVTVSS"
)


# ─────────────────────────────────────────────────────────────────────────────
# _fix_heavy_fwr3_cdr3_boundary — pure state-vector surgery
# ─────────────────────────────────────────────────────────────────────────────


class TestFixHeavyFwr3Cdr3Boundary:
    """One test per branch: four no-op guards plus the full rebuild."""

    def test_returns_unchanged_when_cys_at_imgt_104(self):
        seq = "AAACAA"
        sv = [((103, "m"), 0), ((104, "m"), 3), ((105, "m"), 4)]
        assert _fix_heavy_fwr3_cdr3_boundary(sv, seq) is sv

    def test_returns_unchanged_when_no_cys_in_8503_range(self):
        seq = "AAAAAA"
        sv = [((90, "m"), 0), ((104, "m"), 1), ((105, "m"), 2)]
        assert _fix_heavy_fwr3_cdr3_boundary(sv, seq) is sv

    def test_returns_unchanged_when_fewer_than_three_extras(self):
        # Cys mis-anchored at IMGT 100 but only 2 FWR3 residues between it and 104.
        # 3 is the cut-off — fewer than that is treated as a genuine short tail.
        seq = "CAAXXX"
        sv = [
            ((100, "m"), 0),
            ((101, "m"), 1),
            ((102, "m"), 2),
            ((105, "m"), 3),
            ((106, "m"), 4),
        ]
        assert _fix_heavy_fwr3_cdr3_boundary(sv, seq) is sv

    def test_returns_unchanged_when_no_cdr3_match_present(self):
        seq = "CAAAAA"
        sv = [
            ((100, "m"), 0),
            ((101, "m"), 1),
            ((102, "m"), 2),
            ((103, "m"), 3),
            # No j >= 105 match — alignment truncated before CDR3
        ]
        assert _fix_heavy_fwr3_cdr3_boundary(sv, seq) is sv

    def test_rebuilds_state_vector_when_cys_misanchored_at_91(self):
        # idx 0..5 → pre-Cys FWR3
        # idx 6   → mis-anchored Cys (claimed by HMM to be at IMGT 91)
        # idx 7..9 → "extras" — CDR3 residues absorbed into FWR3 tail
        # idx 10..12 → original CDR3 start onward
        seq = "ABCDEFCGHIJKL"
        sv = [
            ((85, "m"), 0), ((86, "m"), 1), ((87, "m"), 2),
            ((88, "m"), 3), ((89, "m"), 4), ((90, "m"), 5),
            ((91, "m"), 6),
            ((92, "m"), 7), ((93, "m"), 8), ((94, "m"), 9),
            ((105, "m"), 10), ((106, "m"), 11), ((107, "m"), 12),
        ]
        out = _fix_heavy_fwr3_cdr3_boundary(sv, seq)

        # Pre-Cys preserved verbatim
        assert out[:7] == sv[:7]

        # Vacated FWR3 positions 92..104 filled with explicit deletions
        assert out[7:20] == [((j, "d"), None) for j in range(92, 105)]

        # First extra promoted to CDR3 match at IMGT 105
        assert out[20] == ((105, "m"), 7)

        # Remaining extras + the original IMGT-105 match relabelled as CDR3
        # insertions at IMGT 106 — outside every smooth_insertions buffer zone
        assert out[21:24] == [
            ((106, "i"), 8),
            ((106, "i"), 9),
            ((106, "i"), 10),
        ]

        # Rest of the original state vector preserved unchanged
        assert out[24:] == [((106, "m"), 11), ((107, "m"), 12)]

    def test_picks_last_cys_when_multiple_in_range(self):
        # Two Cys candidates in IMGT [85, 103] — at positions 88 and 91. The
        # surgery must use the LAST one (91) since the earlier one is presumed
        # to be a non-conserved Cys further upstream in FWR3.
        seq = "C" + "AB" + "C" + "DEFGHI"
        sv = [
            ((88, "m"), 0),
            ((89, "m"), 1), ((90, "m"), 2),
            ((91, "m"), 3),
            ((92, "m"), 4), ((93, "m"), 5), ((94, "m"), 6),
            ((105, "m"), 7), ((106, "m"), 8), ((107, "m"), 9),
        ]
        out = _fix_heavy_fwr3_cdr3_boundary(sv, seq)
        # Anchor is at the second Cys (IMGT 91, idx 3), not the first
        assert out[:4] == sv[:4]
        # 13 deletions from IMGT 92..104, starting right after the chosen Cys
        assert out[4] == ((92, "d"), None)
        assert out[16] == ((104, "d"), None)


# ─────────────────────────────────────────────────────────────────────────────
# _fix_heavy_fwr3_cdr3_boundary — integration via number_sequences_from_alignment
# ─────────────────────────────────────────────────────────────────────────────


def test_fix_fwr3_cdr3_propagates_into_cdr3_aa():
    """The boundary fix is wired into number_sequences_from_alignment for H chains.

    Verifies the corrected state vector survives IMGT scheme renumbering and
    the absorbed-into-FWR3 residues end up in the domain's cdr3_aa string.
    """
    # idx 0-5: pre-Cys FWR3, 6: mis-anchored Cys, 7-9: absorbed extras,
    # 10-11: original CDR3, 12: FWR4 anchor
    seq = "ABCDEFCDEFGHI"
    state_vector = [
        ((85, "m"), 0), ((86, "m"), 1), ((87, "m"), 2),
        ((88, "m"), 3), ((89, "m"), 4), ((90, "m"), 5),
        ((91, "m"), 6),                                   # mis-anchored Cys
        ((92, "m"), 7), ((93, "m"), 8), ((94, "m"), 9),   # absorbed CDR3 residues
        ((105, "m"), 10), ((106, "m"), 11),               # original CDR3 head
        ((118, "m"), 12),                                  # FWR4 anchor
    ]
    alignments = [(
        None,
        [state_vector],
        [{
            "chain_type": "H",
            "species": "Homo sapiens",
            "evalue": 1e-50,
            "bitscore": 100.0,
        }],
        100.0,
    )]

    results = number_sequences_from_alignment(
        sequences=[("test", seq)],
        alignments=alignments,
        scheme="imgt",
        restrict=frozenset(["H"]),
    )

    assert len(results) == 1
    assert len(results[0].domains) == 1
    cdr3 = results[0].domains[0].cdr3_aa

    # Each of the 3 absorbed-FWR3 residues (seq[7..9] = "DEF") plus the
    # original CDR3 head (seq[10..11] = "GH") must appear in cdr3_aa.
    # Without the fix, "DEF" would land in fwr3 and cdr3 would be just "GH".
    assert cdr3 is not None
    for aa in "DEFGH":
        assert aa in cdr3, f"expected {aa!r} in cdr3_aa={cdr3!r}"


# ─────────────────────────────────────────────────────────────────────────────
# _rescue_candidate — eligibility predicate for check_for_j
# ─────────────────────────────────────────────────────────────────────────────


def _aln(state_vector):
    """Minimal alignment tuple: (hit_table, [domain_state_vectors], details, top_score)."""
    return (None, [state_vector], [{}], 0.0)


def _aln_multi(state_vectors):
    return (None, state_vectors, [{}] * len(state_vectors), 0.0)


class TestRescueCandidate:
    """One test per early-out guard plus the eligible case."""

    def test_returns_none_for_multi_domain_alignment(self):
        seq = "X" * 50
        ali1 = [((104, "m"), 10), ((118, "m"), 11)]
        ali2 = [((104, "m"), 30), ((118, "m"), 31)]
        assert _rescue_candidate(0, "n", seq, _aln_multi([ali1, ali2])) is None

    def test_returns_none_when_j_already_complete(self):
        seq = "X" * 50
        ali = [((104, "m"), 10), ((IMGT_J_COMPLETE_STATE, "m"), 20)]
        assert _rescue_candidate(0, "n", seq, _aln(ali)) is None

    def test_returns_none_when_alignment_ends_exactly_at_fw4_start(self):
        # Excluded specifically: WG-motif rescue inside CDR3 would be a false positive.
        seq = "X" * 50
        ali = [((104, "m"), 10), ((IMGT_FW4_START_STATE, "m"), 20)]
        assert _rescue_candidate(0, "n", seq, _aln(ali)) is None

    def test_returns_none_when_tail_shorter_than_four_residues(self):
        # FW4 needs at least WGXX (4 residues) past last_si to be worth re-scanning.
        seq = "X" * 14  # last_si=12, only 1 residue left → ineligible
        ali = [((104, "m"), 10), ((116, "i"), 12)]
        assert _rescue_candidate(0, "n", seq, _aln(ali)) is None

    def test_returns_none_when_no_conserved_cys_at_104(self):
        seq = "X" * 50
        ali = [((103, "m"), 10), ((116, "i"), 20)]
        assert _rescue_candidate(0, "n", seq, _aln(ali)) is None

    def test_returns_candidate_when_eligible(self):
        seq = "X" * 50
        ali = [((104, "m"), 10), ((116, "i"), 20)]
        cand = _rescue_candidate(7, "ab", seq, _aln(ali))
        assert cand is not None
        assert cand.seq_idx == 7
        assert cand.name == "ab"
        assert cand.seq == seq
        assert cand.cys_si == 10
        assert cand.cys_ai == 0  # position of ((104,"m"),10) in ali
        assert cand.ali == ali


# ─────────────────────────────────────────────────────────────────────────────
# _build_cdr_region — CDR3 state entry builder used after J anchor is fixed
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildCdrRegion:
    def test_empty_when_cys_adjacent_to_fw4(self):
        assert _build_cdr_region(cys_si=10, fw4_start_si=11) == []

    def test_uses_sequential_match_states_for_short_cdr3(self):
        # Three CDR3 residues at seq indices 11, 12, 13 — expect states 105, 106, 107
        assert _build_cdr_region(cys_si=10, fw4_start_si=14) == [
            ((105, "m"), 11),
            ((106, "m"), 12),
            ((107, "m"), 13),
        ]

    def test_overflows_into_imgt_116_insertions_for_long_cdr3(self):
        # 15 CDR3 residues: positions 105..115 get match states (11 residues),
        # then everything else becomes (116, 'i') insertions.
        out = _build_cdr_region(cys_si=0, fw4_start_si=16)
        assert out[:11] == [((105 + k, "m"), 1 + k) for k in range(11)]
        assert out[11:] == [
            ((IMGT_CDR3_INSERTION_STATE, "i"), 12 + k) for k in range(4)
        ]


# ─────────────────────────────────────────────────────────────────────────────
# _find_last_wg — Trp-Gly motif fallback for FWR4 anchor
# ─────────────────────────────────────────────────────────────────────────────


class TestFindLastWg:
    def test_returns_none_when_no_wg(self):
        assert _find_last_wg("AAAAAA", 0) is None

    def test_returns_w_index_when_single_wg_present(self):
        assert _find_last_wg("AAAWGAA", 0) == 3

    def test_returns_last_wg_when_multiple_present(self):
        # WG at indices (3, 4) and (8, 9) — return the later one (idx 8 = W)
        assert _find_last_wg("AAAWGAAAWG", 0) == 8

    def test_respects_start_index(self):
        # WG at (0, 1) and (4, 5); starting at 3 should skip the first
        assert _find_last_wg("WGAAWGAA", 3) == 4


# ─────────────────────────────────────────────────────────────────────────────
# check_for_j — end-to-end integration via Alextatug (31-AA HCDR3)
# ─────────────────────────────────────────────────────────────────────────────


class TestCheckForJIntegration:
    """Integration coverage using a real therapeutic mAb whose HCDR3 (31 AA)
    is long enough that the HMM alignment terminates at IMGT 108 without the
    rescue, dropping all of FWR4.

    Probing TheraSAbDab (1131 heavy sequences) showed Alextatug is the only
    therapeutic where check_for_j actually fires — making it the canonical
    natural-data test case for this code path.
    """

    def test_alextatug_long_hcdr3_fully_numbered(self):
        """With rescue active: full 31-AA CDR3 + 11-AA FW4 recovered."""
        results = run_gracer([_ALEXTATUG_VH], scheme="imgt", ncpu=1)
        assert len(results[0].domains) == 1
        dom = results[0].domains[0]
        assert dom.chain_type == "H"
        assert dom.cdr3_aa == "TSSFCCRGGSCPSHDTSYCGGQYKSYYYMDV"
        assert dom.fwr4_aa == "WGKGTTVTVSS"
        assert dom.end == len(_ALEXTATUG_VH) - 1  # full coverage

    def test_alextatug_hcdr3_truncated_when_rescue_disabled(self, monkeypatch):
        """Without rescue: alignment stops at IMGT 108 — FW4 is empty and CDR3
        is truncated. Proves check_for_j is load-bearing for this sequence.
        """
        from gracer import runner

        monkeypatch.setattr(runner, "check_for_j", lambda seqs, alis: None)

        results = run_gracer([_ALEXTATUG_VH], scheme="imgt", ncpu=1)
        assert len(results[0].domains) == 1
        dom = results[0].domains[0]
        # Truncated alignment: FW4 missing entirely and CDR3 cut short
        assert (dom.fwr4_aa or "") == ""
        assert len(dom.cdr3_aa or "") < 31
        assert dom.end < len(_ALEXTATUG_VH) - 1


# ─────────────────────────────────────────────────────────────────────────────
# _fix_heavy_fwr3_cdr3_boundary — end-to-end integration via OAS heavy
# ─────────────────────────────────────────────────────────────────────────────


class TestFixHeavyFwr3Cdr3BoundaryIntegration:
    """Integration coverage using a real OAS heavy where the HMM places the
    conserved Cys at IMGT 91 instead of 104, absorbing 13 CDR3 residues into
    the tail of FWR3.

    A probe over 106k ERR220445 heavy sequences turned up 5 such firings;
    this is the cleanest (shortest, fully covered, classic mis-anchor pattern).
    """

    def test_oas_misanchored_cys_recovered_into_cdr3(self):
        """With fix active: FWR3 ends at the conserved Cys, CDR3 has all 22 AA."""
        results = run_gracer([_OAS_HEAVY_CYS_MISANCHOR], scheme="imgt", ncpu=1, restrict={"H"})
        assert len(results[0].domains) == 1
        dom = results[0].domains[0]
        assert dom.chain_type == "H"
        assert dom.fwr3_aa == "GYAQKFQGRVTMTNMDPVDTATYYC"
        assert dom.cdr3_aa == "ARIRDYESSPYYFNVELWYFDY"
        assert dom.fwr4_aa == "WGQGTLVTVSS"

    def test_oas_misanchored_cys_truncates_cdr3_when_fix_disabled(self, monkeypatch):
        """Without fix: 13 CDR3 residues stay absorbed in FWR3, CDR3 collapses
        from 22 AA to 9 AA. Proves the surgery is load-bearing for this sequence.
        """
        from gracer import runner

        monkeypatch.setattr(runner, "_fix_heavy_fwr3_cdr3_boundary", lambda sv, seq: sv)

        results = run_gracer([_OAS_HEAVY_CYS_MISANCHOR], scheme="imgt", ncpu=1, restrict={"H"})
        assert len(results[0].domains) == 1
        dom = results[0].domains[0]
        # FWR3 too long — absorbed 13 residues that belong in CDR3
        assert dom.fwr3_aa == "GYAQKFQGRVTMTNMDPVDTATYYCARIRDYESSPYYF"
        assert dom.cdr3_aa == "NVELWYFDY"
        # FW4 stays correct — only the FWR3/CDR3 boundary is affected
        assert dom.fwr4_aa == "WGQGTLVTVSS"
