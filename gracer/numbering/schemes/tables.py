"""The numbering schemes as data.

Every scheme is the same two steps over a backend's IMGT state vector:

1. Split the 128 IMGT states into regions and give each aligned residue the
   label ``state + offset`` of its region. A state the scheme has no position
   for (``insertion_states``) turns its residue into an insertion on the
   previous position instead.
2. Relabel some regions from their length alone, by one of the rules below.
   A region with no rule keeps the labels from step 1. A region the alignment
   starts or stops inside is counted as if its unseen states were filled
   (``Scheme.usual_gaps``), and its residues take their share of those labels.

The interpreter is :mod:`gracer.numbering.schemes.engine`. The rules and
positions follow ANARCI's scheme implementations (see LICENSE.ANARCI); the
references for each are cited beside its table.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Anchored:
    """Fixed base positions, gapped in ``gap_order`` as the region gets
    shorter, with residues beyond them inserted on ``insert_at`` (A–Z, AA–ZZ).

    ``max_gaps`` bounds how many positions the rule will gap; a shorter region
    keeps its aligned labels. :data:`ONLY_LONGER` relabels only a region with
    insertions to place, leaving the aligner's indels alone otherwise. ``bounded`` marks a CDR whose labels are only
    meaningful when the alignment saw it whole: one the alignment starts or
    stops inside keeps its aligned labels (see ``engine._bounded``).
    """

    gap_order: tuple[int, ...]
    insert_at: int
    max_gaps: int | None = None
    bounded: bool = False


@dataclass(frozen=True)
class FromStart:
    """An N-terminal region numbered from wherever the alignment starts.

    The base positions run from the region's first aligned label to ``last``;
    ``gap_first`` (if any) is gapped before the rest, which go from the N
    terminus. Otherwise as :class:`Anchored`.
    """

    last: int
    insert_at: int
    gap_first: int | None = None
    max_gaps: int | None = None


@dataclass(frozen=True)
class Symmetric:
    """IMGT CDR numbering, ``first`` to ``last``: residues fill from both ends
    inwards, gaps fall in the middle, and insertions alternate either side of
    the centre. Always bounded."""

    first: int
    last: int


Rule = Anchored | FromStart | Symmetric

#: ``max_gaps`` for a rule that only places insertions.
ONLY_LONGER = -1


@dataclass(frozen=True)
class Region:
    """IMGT states ``first_state`` up to the next region's first state.

    ``offset`` maps a state to its scheme position; left as None it is minus
    the number of ``insertion_states`` before ``first_state``, which is what
    every scheme except AHo uses.
    """

    first_state: int
    rule: Rule | None = None
    offset: int | None = None


@dataclass(frozen=True)
class Scheme:
    """One numbering scheme for one chain class."""

    name: str
    regions: tuple[Region, ...]
    insertion_states: frozenset[int] = frozenset()
    #: One residue past the aligners' last state (AHo's 149, IMGT's 129 on
    #: TRG): when this position's predecessor is the last numbered residue and
    #: the sequence carries on, the next residue takes it, unless it is a stop
    #: (*): a stop after a complete light chain's last J residue is the
    #: translated constant region or a tag, not part of the domain.
    extend_to: int | None = None
    #: The chain's IMGT states that most germline V genes leave empty (see
    #: :data:`USUAL_GAPS`). An :class:`Anchored` region the alignment starts or
    #: stops inside is relabelled at the length it would have with the states
    #: it did not reach filled except these, and its residues keep their share
    #: of those labels: a rule counting a part as the whole gaps or shifts the
    #: residues it saw. None leaves a partly seen region counted as it is.
    usual_gaps: frozenset[int] | None = None

    # Per-state lookups, indexed by IMGT state 1–128 (index 0 unused), as
    # arrays for the batched interpreter. Excluded from comparison and hashing.
    region_of: np.ndarray = field(init=False, repr=False, compare=False)
    is_insertion: np.ndarray = field(init=False, repr=False, compare=False)
    #: Insertion states before each state within its region: the offset
    #: corrections a path starting at that state never passes through.
    insertions_before: np.ndarray = field(init=False, repr=False, compare=False)
    #: Per region: scheme position = IMGT state + offset.
    offsets: np.ndarray = field(init=False, repr=False, compare=False)
    #: Per region: whether a rule relabels it. Insertion codes from the state
    #: map are discarded there, so running past ZZ is not an error.
    relabelled: np.ndarray = field(init=False, repr=False, compare=False)
    #: Usually filled states before each state, indexed 0–129 (see
    #: ``usual_gaps``); None when ``usual_gaps`` is.
    filled_before: np.ndarray | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        starts = [r.first_state for r in self.regions]
        if starts[0] != 1 or starts != sorted(set(starts)):
            raise ValueError(f"{self.name}: region starts must ascend from 1")
        bounds = starts + [_N_STATES + 1]
        region_of = np.zeros(_N_STATES + 1, dtype=np.int32)
        is_insertion = np.zeros(_N_STATES + 1, dtype=bool)
        is_insertion[sorted(self.insertion_states)] = True
        before = np.zeros(_N_STATES + 1, dtype=np.int32)
        for i in range(len(starts)):
            region_of[bounds[i] : bounds[i + 1]] = i
            span = is_insertion[bounds[i] : bounds[i + 1]]
            before[bounds[i] : bounds[i + 1]] = np.cumsum(span) - span
        offsets = np.array(
            [
                r.offset
                if r.offset is not None
                else -sum(1 for s in self.insertion_states if s < r.first_state)
                for r in self.regions
            ],
            dtype=np.int32,
        )
        set_ = object.__setattr__
        set_(self, "region_of", region_of)
        set_(self, "is_insertion", is_insertion)
        set_(self, "insertions_before", before)
        set_(self, "offsets", offsets)
        set_(self, "relabelled", np.array([r.rule is not None for r in self.regions]))
        filled_before = None
        if self.usual_gaps is not None:
            filled = np.ones(_N_STATES + 2, dtype=np.int32)
            filled[0] = 0
            filled[[s for s in self.usual_gaps if s <= _N_STATES]] = 0
            filled_before = np.concatenate([[0], np.cumsum(filled[:-1])]).astype(np.int32)
        set_(self, "filled_before", filled_before)


_N_STATES = 128


def _states(*spans: tuple[int, int]) -> frozenset[int]:
    """The IMGT states in the inclusive ``(first, last)`` spans."""
    return frozenset(s for a, b in spans for s in range(a, b + 1))


def _without(first: int, last: int, gap_first: int) -> tuple[int, ...]:
    """``first..last`` with ``gap_first`` moved to the front of the gap order."""
    return (gap_first,) + tuple(p for p in range(first, last + 1) if p != gap_first)


# ── Usually empty states ──────────────────────────────────────────────────────
# Per chain type, the IMGT V-region states (1–104) that fewer than half of the
# IMGT/GENE-DB germline V alleles fill (release 2026-09-14, functional genes,
# 5'-partial references dropped): IG from human, TCR from human and mouse
# pooled. Human and mouse agree wherever both were checked; TRG and TRD rest on
# 32 and 17 alleles. tests/test_partial_regions.py recomputes the sets for the
# chains in the test database. Only states inside a length-ruled region are
# ever read (Scheme.usual_gaps).
USUAL_GAPS: dict[str, frozenset[int]] = {
    "H": frozenset({10, 31, 32, 33, 34, 60, 61, 73}),
    "K": _states((30, 35), (58, 64)) | {73, 81, 82},
    "L": _states((31, 34), (58, 64)) | {10, 73, 81, 82},
    "A": _states((30, 35), (60, 62), (69, 73)),
    "B": _states((30, 36), (59, 62)) | {73, 82},
    "G": _states((31, 34), (60, 62)),
    "D": _states((31, 35), (58, 64)) | {73},
}


# ── IMGT ──────────────────────────────────────────────────────────────────────
# Lefranc et al. 2003. CDR1 27–38, CDR2 56–65, CDR3 105–117; FW insertions stay
# where the HMM put them, since IMGT accounts for every framework position.

IMGT = Scheme(
    "imgt",
    (
        Region(1),
        Region(27, Symmetric(27, 38)),
        Region(39),
        Region(56, Symmetric(56, 65)),
        Region(66),
        Region(105, Symmetric(105, 117)),
        Region(118),
    ),
)

# FR4-IMGT runs from 118 to at most 129 (12 residues), which the aligners'
# 128 states stop short of. TRG J genes either leave 128 empty (human TRGJ1,
# TRGJ2, TRGJP: FR4 ends at 127, then TRGC) or fill it and carry one residue
# more (human TRGJP1/P2, mouse TRGJ1-4), so on TRG a filled 128 means the
# next residue is 129. Not on TRA: its 11-residue J genes fill 128 too.
IMGT_TRG = replace(IMGT, extend_to=129)


# ── Chothia, Kabat, Martin ────────────────────────────────────────────────────
# Chothia & Lesk 1987 / Al-Lazikani et al. 1997; Kabat et al. 1991; Abhinandan
# & Martin 2008. The three share their CDR2 and CDR3 rules.

_HEAVY_INSERTIONS = _states((10, 10), (31, 34), (58, 58), (60, 61), (73, 73), (92, 94), (113, 115))
_LIGHT_INSERTIONS = _states((30, 35), (58, 64), (73, 73), (81, 82), (110, 113))

_H_CDR1_CHOTHIA = Anchored((31, 30, 29, 28, 27, 26, 25, 24, 23, 32, 33), insert_at=31)
_H_CDR2 = Anchored((52, 51, 50, 53, 54, 55, 56, 57), insert_at=52)
_H_CDR3 = Anchored((100, 99, 98, 97, 96, 95, 101, 102, 94, 93), insert_at=100, bounded=True)
# Four residues fill 51-54 with no indel. A shorter CDR-L2 keeps the aligner's
# gaps; at exactly four, an insertion the aligner paired with a deletion would
# otherwise survive as 51A, which neither scheme defines (ANARCI keeps it).
_L_CDR2 = Anchored((51, 52, 53, 54), insert_at=52, max_gaps=0)
_L_CDR3 = Anchored((95, 94, 93, 92, 91, 96, 97, 90, 89), insert_at=95, bounded=True)

CHOTHIA_HEAVY = Scheme(
    "chothia",
    (
        Region(1, FromStart(last=9, insert_at=6, max_gaps=ONLY_LONGER)),
        Region(11),
        Region(24, _H_CDR1_CHOTHIA),
        Region(39),
        Region(55, _H_CDR2),
        # FW3: 82A–C come from the state map; further insertions stay where the
        # HMM put them (Martin, by contrast, moves them all to 72).
        Region(66),
        Region(105, _H_CDR3),
        Region(118),
    ),
    _HEAVY_INSERTIONS,
)

CHOTHIA_LIGHT = Scheme(
    "chothia",
    (
        Region(1),
        Region(24, Anchored((31, 32, 33, 34, 30, 29, 28, 27, 26, 25, 24), insert_at=30)),
        Region(41),
        Region(57, _L_CDR2),
        # FW3: insertions on 68, and a single deletion there too; shorter FW3s
        # keep the HMM's gaps.
        Region(68, Anchored(_without(55, 88, 68), insert_at=68, max_gaps=1)),
        Region(105, _L_CDR3),
        Region(118),
    ),
    _LIGHT_INSERTIONS,
)

KABAT_HEAVY = Scheme(
    "kabat",
    (
        Region(1, FromStart(last=9, insert_at=6, max_gaps=ONLY_LONGER)),
        Region(11),
        Region(24, Anchored(tuple(range(35, 22, -1)), insert_at=35)),
        Region(41),
        Region(55, _H_CDR2),
        Region(66),
        Region(105, _H_CDR3),
        Region(118),
    ),
    _HEAVY_INSERTIONS,
)

KABAT_LIGHT = Scheme(
    "kabat",
    (
        Region(1),
        Region(24, Anchored((28, 29, 30, 31, 32, 33, 34, 27, 26, 25, 24), insert_at=27)),
        Region(41),
        Region(57, _L_CDR2),
        # FW3: Kabat was defined by sequence alignment alone, so the HMM places
        # its insertions.
        Region(68),
        Region(105, _L_CDR3),
        Region(118),
    ),
    _LIGHT_INSERTIONS,
)

MARTIN_HEAVY = Scheme(
    "martin",
    (
        Region(1, FromStart(last=9, insert_at=8, max_gaps=ONLY_LONGER)),
        Region(11),
        Region(24, _H_CDR1_CHOTHIA),
        Region(39),
        Region(55, _H_CDR2),
        # FW3: every insertion on 72; deletions stay where the HMM put them.
        Region(66, Anchored(tuple(range(58, 93)), insert_at=72, max_gaps=ONLY_LONGER)),
        Region(105, _H_CDR3),
        Region(118),
    ),
    _states((10, 10), (31, 34), (58, 58), (60, 61), (73, 73), (82, 84), (113, 115)),
)

# Martin light is Chothia light: Martin is more explicit about where indels go,
# but for the light chain that adds to the Chothia scheme without changing it.
MARTIN_LIGHT = CHOTHIA_LIGHT


# ── AHo ───────────────────────────────────────────────────────────────────────
# Honegger & Plückthun 2001, and the reference alignments at
# https://www.bioc.uzh.ch/plueckthun/antibody/Numbering/Alignment.html.
# AHo has a position for every residue it saw, so the CDRs are mostly gap
# orders; the rare insertion goes on the region's centre.

# CDR1 (25–42) is two loops, gapped around 28 and 36 in a chain-specific order.
# AHo defines only the lengths it observed; past those the order continues
# with the C-terminal loop, then the N-terminal one, then 31, then the
# framework. The VH image header on the AHo site is offset by one; the gaps
# really are centred on 28 and 36. Alpha chains are inconsistent: the paper's
# "one gap at 28" is followed, removing 28 and 27 before 40.
_AHO_CDR1 = {
    "L": (28, 36, 35, 37, 34, 38, 27, 29, 33, 39, 32, 40, 26, 30, 25, 31, 41, 42),
    "K": (28, 27, 36, 35, 37, 34, 38, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42),
    "H": (28, 36, 35, 37, 34, 38, 27, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42),
    "A": (28, 36, 35, 37, 34, 38, 33, 39, 27, 32, 40, 29, 26, 30, 25, 31, 41, 42),
    "B": (28, 36, 35, 37, 34, 38, 33, 39, 27, 32, 40, 29, 26, 30, 25, 31, 41, 42),
    "D": (28, 36, 35, 37, 34, 38, 27, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42),
    # Only one gamma sequence pattern was available; delta's order is copied.
    "G": (28, 36, 35, 37, 34, 38, 27, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42),
}

# CDR2 (58–77) gaps symmetrically about 63. The paper puts the second VA gap
# on 74 and 75, but every VA reference sequence shows it on 73 and 74, which
# is what is implemented.
_AHO_CDR2 = (63, 62, 64, 61, 65, 60, 66, 59, 67, 58, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77)
_AHO_CDR2_ALPHA = (74, 73, 63, 62, 64, 61, 65, 60, 66, 59, 67, 58, 68, 69, 70, 71, 72, 75, 76, 77)

# FW3 (78–93): gaps on 86 then 85, insertions on 85.
_AHO_FW3 = Anchored((86, 85, 87, 84, 88, 83, 89, 82, 90, 81, 91, 80, 92, 79, 93, 78), insert_at=85)

# CDR3 (107–138): gaps about 123; AHo expects no insertions, but any go on 123.
_AHO_CDR3 = Anchored(
    (
        123,
        124,
        122,
        125,
        121,
        126,
        120,
        127,
        119,
        128,
        118,
        129,
        117,
        130,
        116,
        131,
        115,
        132,
        114,
        133,
        113,
        134,
        112,
        135,
        111,
        136,
        110,
        137,
        109,
        138,
        108,
        107,
    ),
    insert_at=123,
    bounded=True,
)


def _aho(chain: str) -> Scheme:
    return Scheme(
        "aho",
        (
            # 1–10: indels on 8. Numbered from the first aligned residue, so an
            # N-terminal truncation is not mistaken for a deletion at 8.
            Region(1, FromStart(last=10, insert_at=8, gap_first=8)),
            Region(11),
            Region(25, Anchored(_AHO_CDR1[chain], insert_at=36)),
            Region(41, offset=2),
            Region(
                56, Anchored(_AHO_CDR2_ALPHA if chain == "A" else _AHO_CDR2, insert_at=63), offset=2
            ),
            Region(76, _AHO_FW3, offset=2),
            Region(92, offset=2),
            Region(105, _AHO_CDR3, offset=2),
            Region(118, offset=21),
        ),
        extend_to=149,
        usual_gaps=USUAL_GAPS[chain],
    )


# ── Lookup ────────────────────────────────────────────────────────────────────

_ALL_CHAINS = ("H", "K", "L", "A", "B", "G", "D")
_HEAVY_LIGHT = {
    "chothia": (CHOTHIA_HEAVY, CHOTHIA_LIGHT),
    # chothia_legacy numbers as chothia and differs only in its CDR region
    # boundaries (output/regions.py).
    "chothia_legacy": (CHOTHIA_HEAVY, CHOTHIA_LIGHT),
    "kabat": (KABAT_HEAVY, KABAT_LIGHT),
    "martin": (MARTIN_HEAVY, MARTIN_LIGHT),
}

#: scheme name → chain type → table. A missing chain means the scheme does
#: not define positions for it (Chothia, Kabat and Martin cover IG only).
SCHEMES: dict[str, dict[str, Scheme]] = {
    "imgt": {c: IMGT_TRG if c == "G" else IMGT for c in _ALL_CHAINS},
    "aho": {c: _aho(c) for c in _ALL_CHAINS},
    **{
        name: {
            c: replace(heavy if c == "H" else light, usual_gaps=USUAL_GAPS[c])
            for c in ("H", "K", "L")
        }
        for name, (heavy, light) in _HEAVY_LIGHT.items()
    },
}
