"""Calibrated BLOSUM62 FR2-tetrad score for VHH vs conventional VH discrimination.

The four heavy-chain FR2 hallmark positions (IMGT 42/49/50/52; Kabat/Chothia/
Martin 37/44/45/47) carry residues that consistently differ between camelid
VHHs (canonical F/E/R/{G,L,F}) and conventional VHs (V/G/L/W). Position 52
tolerates the widest set of canonical VHH residues — literature reports
Trp52 → Leu/Gly/Phe (IMGT), with some sources phrasing the same tetrad as
Kabat 37F/44E/45R/47F. We therefore score IMGT 52 against a set of canonical
VHH residues and take the best BLOSUM62 similarity; the other three positions
use a single canonical VHH reference.

Each per-position raw margin (VHH score − VH score) is normalized to [−1, +1]
using its actual extremes over the 20 standard amino acids, then averaged
across the four positions so a single unusual residue can't dominate. Output
is a probability in [0, 1] where values near 1 indicate a VHH tetrad and
values near 0 indicate a classical VH tetrad.

Intended use: filtering VHH sequences out of bulk heavy-chain repertoires
where conventional VH contamination is common.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

_TETRAD_BY_SCHEME: dict[str, tuple[int, int, int, int]] = {
    "imgt": (42, 49, 50, 52),
    "kabat": (37, 44, 45, 47),
    "chothia": (37, 44, 45, 47),
    "martin": (37, 44, 45, 47),
}

# Canonical VHH residues per tetrad position, in IMGT tetrad order.
# Position 52 (Kabat 47) tolerates a set of residues — see module docstring.
_REF_VHH: tuple[tuple[str, ...], ...] = (
    ("F",),
    ("E",),
    ("R",),
    ("G", "L", "F"),
)

# Canonical classical VH residue per tetrad position (single reference).
_REF_VH: tuple[str, ...] = ("V", "G", "L", "W")

_STD_AAS = "ACDEFGHIKLMNPQRSTVWY"


@lru_cache(maxsize=1)
def _blosum62() -> Any:
    from Bio.Align import substitution_matrices
    return substitution_matrices.load("BLOSUM62")


def _vhh_score(m: Any, aa: str, refs: tuple[str, ...]) -> float:
    """Best BLOSUM62 similarity of aa against any canonical VHH residue at this position."""
    return max(float(m[aa, r]) for r in refs)


@lru_cache(maxsize=1)
def _calibration() -> tuple[tuple[float, float], ...]:
    """Per-position (min_margin, max_margin) over the 20 std amino acids."""
    m = _blosum62()
    ranges: list[tuple[float, float]] = []
    for vhh_refs, vh_ref in zip(_REF_VHH, _REF_VH):
        margins = [_vhh_score(m, a, vhh_refs) - float(m[a, vh_ref]) for a in _STD_AAS]
        ranges.append((min(margins), max(margins)))
    return tuple(ranges)


def compute_vhh_prob(numbering: Any, scheme: str, chain_type: str) -> float | None:
    """Calibrated VHH probability from the FR2 tetrad.

    Returns a value in [0, 1] where 1 = perfect VHH tetrad (F/E/R at IMGT
    42/49/50 and any of G/L/F at IMGT 52) and 0 = perfect classical VH
    tetrad (V/G/L/W). Returns None when the tetrad cannot be scored:
      - chain_type is not "H"
      - scheme is not one of imgt / kabat / chothia / martin
      - any of the four hallmark positions is missing or is a gap
    """
    if chain_type != "H":
        return None
    positions = _TETRAD_BY_SCHEME.get(scheme)
    if positions is None:
        return None

    from ..numbering.compact import _CompactNumbering

    targets = set(positions)
    residues: dict[int, str] = {}
    if isinstance(numbering, _CompactNumbering):
        pos_arr = numbering.pos
        aa_bytes = numbering.aa
        for i in range(len(pos_arr)):
            p = int(pos_arr[i])
            if p in targets:
                aa_code = aa_bytes[i]
                if aa_code != 45:  # '-'
                    residues[p] = chr(aa_code)
    else:
        for (pos, _ins), aa in numbering:
            if pos in targets and aa != "-":
                residues[pos] = aa

    if len(residues) != 4:
        return None

    m = _blosum62()
    ranges = _calibration()
    total = 0.0
    for i, pos in enumerate(positions):
        aa = residues[pos]
        try:
            raw = _vhh_score(m, aa, _REF_VHH[i]) - float(m[aa, _REF_VH[i]])
        except (KeyError, IndexError):
            return None
        lo, hi = ranges[i]
        if raw < lo:
            raw = lo
        elif raw > hi:
            raw = hi
        total += 2.0 * (raw - lo) / (hi - lo) - 1.0

    score = total / 4.0
    return (score + 1.0) / 2.0
