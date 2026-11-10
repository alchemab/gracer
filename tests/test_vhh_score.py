"""The BLOSUM62 FR2-tetrad VHH ranking score (not a calibrated probability)."""

from __future__ import annotations

import pytest
from _data import corpus_sequence

from gracer import number
from gracer.annotation.vhh_score import compute_vhh_score

_IMGT_TETRAD = (42, 49, 50, 52)
_KABAT_TETRAD = (37, 44, 45, 47)


def _tetrad(residues: str, positions: tuple[int, ...] = _IMGT_TETRAD) -> list:
    """A minimal numbering holding only the four tetrad positions."""
    return [((pos, " "), aa) for pos, aa in zip(positions, residues, strict=True)]


def _score(residues: str, scheme: str = "imgt", chain: str = "H", positions=_IMGT_TETRAD):
    return compute_vhh_score(_tetrad(residues, positions), scheme=scheme, chain_type=chain)


@pytest.mark.parametrize(
    "residues, lo, hi",
    [
        ("FERG", 1.0, 1.0),  # perfect VHH tetrad
        ("VGLW", 0.0, 0.0),  # perfect VH tetrad
        ("FERL", 0.9, 1.0),  # Trp52 -> Leu, a canonical VHH substitution
        ("FERF", 0.9, 1.0),  # Trp52 -> Phe (the Kabat 47F phrasing)
        ("FERW", 0.5, 1.0),  # one strong VH residue does not dominate
        ("YERG", 0.75, 1.0),  # Y at 42 is conservative for F
        ("AAAA", 0.3, 0.7),  # neutral at all four positions
    ],
)
def test_tetrad_scores(residues, lo, hi):
    p = _score(residues)
    assert p is not None
    if lo == hi:
        assert p == pytest.approx(lo)
    else:
        assert lo < p <= hi


def test_kabat_scheme_uses_37_44_45_47():
    assert _score("FERG", scheme="kabat", positions=_KABAT_TETRAD) == pytest.approx(1.0)
    # The same residues at IMGT positions do not score under the Kabat scheme.
    assert _score("FERG", scheme="kabat") is None


@pytest.mark.parametrize(
    "numbering, scheme, chain",
    [
        (_tetrad("FERG"), "imgt", "K"),
        (_tetrad("FERG"), "imgt", "L"),
        (_tetrad("FERG"), "aho", "H"),  # unsupported scheme
        (_tetrad("FER", (42, 49, 50)), "imgt", "H"),  # 52 missing
        (_tetrad("FER-"), "imgt", "H"),  # 52 a gap
    ],
    ids=["kappa", "lambda", "aho", "missing_position", "gap"],
)
def test_unscorable_is_none(numbering, scheme, chain):
    assert compute_vhh_score(numbering, scheme=scheme, chain_type=chain) is None


def test_end_to_end_conventional_vh_scores_low():
    """adalimumab VH (humanized IgG1, conventional VH) should get a VHH score of 0.25 or less."""
    results = number([corpus_sequence("adalimumab", "vh")], scheme="imgt", assign_germline=False)
    dom = results[0].domains[0]
    assert dom.chain_type == "H"
    assert dom.vhh_score is not None
    assert dom.vhh_score <= 0.25


def test_end_to_end_light_chain_returns_none():
    """VL (kappa) should never get a vhh_score."""
    results = number([corpus_sequence("adalimumab", "vl")], scheme="imgt", assign_germline=False)
    dom = results[0].domains[0]
    assert dom.chain_type in ("K", "L")
    assert dom.vhh_score is None
