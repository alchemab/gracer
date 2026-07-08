"""Unit tests for the calibrated BLOSUM62 FR2-tetrad VHH probability score."""
from __future__ import annotations

import pytest

from gracer import run_gracer
from gracer.annotation.vhh_score import compute_vhh_prob


def _numbering_with_tetrad(pos1: int, pos2: int, pos3: int, pos4: int,
                            aa1: str, aa2: str, aa3: str, aa4: str) -> list:
    """Build a minimal numbering list containing only the four tetrad positions."""
    return [
        ((pos1, " "), aa1),
        ((pos2, " "), aa2),
        ((pos3, " "), aa3),
        ((pos4, " "), aa4),
    ]


def test_perfect_vhh_tetrad_scores_one():
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "G")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p == pytest.approx(1.0)


def test_perfect_vh_tetrad_scores_zero():
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "V", "G", "L", "W")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p == pytest.approx(0.0)


def test_position_52_L_scores_strongly_vhh():
    """Trp52 → Leu is a canonical VHH substitution (Muyldermans literature)."""
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "L")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p is not None and p > 0.9


def test_position_52_F_scores_strongly_vhh():
    """Trp52 → Phe is a canonical VHH substitution (Kabat 47F phrasing)."""
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "F")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p is not None and p > 0.9


def test_kabat_scheme_uses_37_44_45_47():
    """Kabat/Chothia/Martin FR2 tetrad lives at 37/44/45/47, not 42/49/50/52."""
    numbering = _numbering_with_tetrad(37, 44, 45, 47, "F", "E", "R", "G")
    p = compute_vhh_prob(numbering, scheme="kabat", chain_type="H")
    assert p == pytest.approx(1.0)
    # The same residues at IMGT positions should not score under kabat scheme
    numbering_imgt = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "G")
    assert compute_vhh_prob(numbering_imgt, scheme="kabat", chain_type="H") is None


def test_returns_none_for_light_chain():
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "G")
    assert compute_vhh_prob(numbering, scheme="imgt", chain_type="K") is None
    assert compute_vhh_prob(numbering, scheme="imgt", chain_type="L") is None


def test_returns_none_for_unsupported_scheme():
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "G")
    assert compute_vhh_prob(numbering, scheme="aho", chain_type="H") is None


def test_returns_none_when_a_position_is_missing():
    numbering = [
        ((42, " "), "F"),
        ((49, " "), "E"),
        ((50, " "), "R"),
        # 52 absent
    ]
    assert compute_vhh_prob(numbering, scheme="imgt", chain_type="H") is None


def test_returns_none_when_a_position_is_a_gap():
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "-")
    assert compute_vhh_prob(numbering, scheme="imgt", chain_type="H") is None


def test_single_weak_position_does_not_dominate():
    """Three strong VHH residues + one strong VH residue should still call VHH."""
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "F", "E", "R", "W")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p is not None and p > 0.5


def test_conservative_substitutions_partial_credit():
    """Y at 42 is conservative for F, still strong VHH."""
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "Y", "E", "R", "G")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p is not None and p > 0.75


def test_symmetric_intermediate():
    """A residue neutral at all four positions should score near 0.5."""
    numbering = _numbering_with_tetrad(42, 49, 50, 52, "A", "A", "A", "A")
    p = compute_vhh_prob(numbering, scheme="imgt", chain_type="H")
    assert p is not None and 0.3 < p < 0.7


def test_end_to_end_conventional_vh_scores_low():
    """adalimumab VH (humanized IgG1, conventional VH) should score p_vhh <= 0.25."""
    from pathlib import Path
    vh_seq = None
    current_header = None
    current_lines: list[str] = []
    for line in (Path(__file__).parent / "test_sequences" / "adalimumab.fasta").read_text().splitlines():
        if line.startswith(">"):
            if current_header == "vh":
                vh_seq = "".join(current_lines)
            current_header = line[1:].strip().lower()
            current_lines = []
        elif line.strip():
            current_lines.append(line.strip())
    if current_header == "vh":
        vh_seq = "".join(current_lines)
    assert vh_seq is not None
    results = run_gracer([vh_seq], scheme="imgt", assign_germline=False)
    dom = results[0].domains[0]
    assert dom.chain_type == "H"
    assert dom.vhh_prob is not None
    assert dom.vhh_prob <= 0.25


def test_end_to_end_light_chain_returns_none():
    """VL (kappa) should never get a vhh_prob."""
    from pathlib import Path
    vl_seq = None
    current_header = None
    current_lines: list[str] = []
    for line in (Path(__file__).parent / "test_sequences" / "adalimumab.fasta").read_text().splitlines():
        if line.startswith(">"):
            if current_header == "vl":
                vl_seq = "".join(current_lines)
            current_header = line[1:].strip().lower()
            current_lines = []
        elif line.strip():
            current_lines.append(line.strip())
    if current_header == "vl":
        vl_seq = "".join(current_lines)
    assert vl_seq is not None
    results = run_gracer([vl_seq], scheme="imgt", assign_germline=False)
    dom = results[0].domains[0]
    assert dom.chain_type in ("K", "L")
    assert dom.vhh_prob is None
