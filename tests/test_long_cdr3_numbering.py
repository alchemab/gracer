"""Tests that the HMM handles long-CDR3 sequences natively (no post-hoc rescue).

The germline HMMs' `I→I` transition at the V-J boundary (position 108) is
tuned in `_get_hmms` to let hmmscan align through CDR3s up to ~40 AA without
falling back to a V-only local alignment. This replaces earlier post-hoc
rescue heuristics. See `gracer/numbering/hmm.py::_tune_junction_transitions`.

These integration tests pin native HMM output on the sequences that used to
require the deleted rescue paths.
"""
from __future__ import annotations

from gracer import run_gracer


# Alextatug heavy variable region — therapeutic mAb (TheraSAbDab) with a
# 31-AA HCDR3. Pre-tuning the alignment stopped at IMGT 108 and required a
# post-hoc rescue pass to reach a full FW4. With junction tuning, hmmscan
# reaches state 128 in a single domain.
_ALEXTATUG_VH = (
    "EVQLVESGGALVKPGGSLRLSCAASGFTFSKAWMSWVRQAPGKGLEWVGRIKSVTDGETTDYAAPVKGRFTISRDDSK"
    "STLYLQMNSLKTEDTAVYYCTSSFCCRGGSCPSHDTSYCGGQYKSYYYMDVWGKGTTVTVSS"
)

# OAS heavy from ERR220445 (Bashford-Rogers et al., Genome Research 2013)
# that used to require an FWR3/CDR3 boundary correction — the HMM mis-anchored
# the conserved Cys at IMGT 91 and absorbed 13 CDR3 residues into FWR3.
# Junction tuning gives the HMM enough insertion latitude to place the Cys
# correctly at IMGT 104, so the mis-anchor never happens.
_OAS_HEAVY_CYS_MISANCHOR = (
    "VASVKVSCKASGYTFTSYDINWVRQATGQGLEWMGWMNPNSGNTGYAQKFQGRVTMTNMDPVDTATYYC"
    "ARIRDYESSPYYFNVELWYFDYWGQGTLVTVSS"
)

# OAS heavy with an internal WG (WGMDV) inside CDR3 and a non-canonical tail
# ("WAKGHGHRLL"). Used to trigger a WG-motif fallback in the retired rescue
# pass, which picked the internal WG and shortened CDR3. Junction tuning +
# HMM alignment alone handles it correctly: CDR3 keeps the internal WG since
# MDV ends it, FW4 is the short non-canonical residues (which the user can
# filter as low-quality downstream — no false-positive extension into
# artifact tail).
_OAS_HEAVY_INTERNAL_WG = (
    "VRQAPGKGLECVSLTYTGGNTDYADSVKGRFTVSRDTSTNTLFLQMNSLRAEDTAVYYC"
    "AREGQKWGMDVWAKGHGHRLL"
)


def test_alextatug_long_hcdr3_natively_numbered():
    """31-AA HCDR3 antibody is numbered end-to-end with a single-domain hit."""
    results = run_gracer([_ALEXTATUG_VH], scheme="imgt", ncpu=1, backend="hmmer")
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.chain_type == "H"
    assert dom.cdr3_aa == "TSSFCCRGGSCPSHDTSYCGGQYKSYYYMDV"
    assert dom.fwr4_aa == "WGKGTTVTVSS"
    assert dom.end == len(_ALEXTATUG_VH) - 1  # full coverage


def test_oas_heavy_cys_not_misanchored():
    """OAS heavy with a long CDR3 places the conserved Cys correctly at IMGT 104
    (no boundary correction needed): FWR3 ends at Cys and CDR3 is the full 22-AA
    junction, not a 9-AA truncation.
    """
    results = run_gracer([_OAS_HEAVY_CYS_MISANCHOR], scheme="imgt", ncpu=1, restrict={"H"}, backend="hmmer")
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.fwr3_aa == "GYAQKFQGRVTMTNMDPVDTATYYC"
    assert dom.cdr3_aa == "ARIRDYESSPYYFNVELWYFDY"
    assert dom.fwr4_aa == "WGQGTLVTVSS"


def test_oas_heavy_internal_wg_stays_in_cdr3():
    """An OAS heavy with an internal WG (from CDR3 somatic hypermutation) and a
    truncated/artifact tail: CDR3 keeps the internal WG (real MDV motif ends
    it), FW4 stays as the short non-canonical fragment the HMM found. Prevents
    the pre-tuning failure mode where a fallback picked the internal WG as FW4
    anchor and produced shortened CDR3 + spurious FW4.
    """
    results = run_gracer([_OAS_HEAVY_INTERNAL_WG], scheme="imgt", ncpu=1, restrict={"H"}, backend="hmmer")
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.cdr3_aa == "AREGQKWGMDV"
    assert dom.fwr4_aa == "WAKG"
