"""BLOSUM62 FR2-tetrad score for VHH vs conventional VH discrimination.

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
is a score in [0, 1] where values near 1 indicate a VHH tetrad and values near
0 indicate a classical VH tetrad. It is a ranking score, not a calibrated
probability: on labelled data, scores of 0.5-0.75 are already ~99% VHH
(benchmarks/qualitative/vhh_classifier_eval.py).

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
    "chothia_legacy": (37, 44, 45, 47),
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
def _margin_ranges() -> tuple[tuple[float, float], ...]:
    """Per-position (min_margin, max_margin) over the 20 std amino acids."""
    m = _blosum62()
    ranges: list[tuple[float, float]] = []
    for vhh_refs, vh_ref in zip(_REF_VHH, _REF_VH):
        margins = [_vhh_score(m, a, vhh_refs) - float(m[a, vh_ref]) for a in _STD_AAS]
        ranges.append((min(margins), max(margins)))
    return tuple(ranges)


@lru_cache(maxsize=1)
def _position_tables() -> tuple[dict[str, float], ...]:
    """Per tetrad position: residue → its normalised [-1, +1] contribution,
    precomputed for every residue in the BLOSUM62 alphabet.

    Scoring a domain then costs four dict lookups instead of Biopython
    matrix indexing per reference residue — that indexing was ~70 µs per
    output row, a quarter of the whole AIRR row build. The arithmetic is the
    same expression evaluated once per residue, so results are bit-identical.
    """
    m = _blosum62()
    ranges = _margin_ranges()
    tables: list[dict[str, float]] = []
    for i, (vhh_refs, vh_ref) in enumerate(zip(_REF_VHH, _REF_VH)):
        lo, hi = ranges[i]
        table: dict[str, float] = {}
        for aa in m.alphabet:
            raw = _vhh_score(m, aa, vhh_refs) - float(m[aa, vh_ref])
            if raw < lo:
                raw = lo
            elif raw > hi:
                raw = hi
            table[aa] = 2.0 * (raw - lo) / (hi - lo) - 1.0
        tables.append(table)
    return tuple(tables)


def compute_vhh_score(numbering: Any, scheme: str, chain_type: str) -> float | None:
    """VHH score from the FR2 tetrad.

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
        # Last non-gap occurrence of each hallmark position (dict-overwrite
        # semantics of the list path), located with C-level rfind instead of
        # a per-element scan.
        pos_bytes = numbering.pos.tobytes()
        aa_bytes = numbering.aa
        for p in positions:
            i = pos_bytes.rfind(p)
            while i >= 0 and aa_bytes[i] == 45:  # '-'
                i = pos_bytes.rfind(p, 0, i)
            if i >= 0:
                residues[p] = chr(aa_bytes[i])
    else:
        for (pos, _ins), aa in numbering:
            if pos in targets and aa != "-":
                residues[pos] = aa

    if len(residues) != 4:
        return None

    tables = _position_tables()
    total = 0.0
    for i, pos in enumerate(positions):
        term = tables[i].get(residues[pos])
        if term is None:  # residue outside the BLOSUM62 alphabet
            return None
        total += term

    score = total / 4.0
    return (score + 1.0) / 2.0
