"""
Shared infrastructure for all numbering schemes.

Attribution: ``smooth_insertions`` derived from ANARCI. See LICENSE.ANARCI.
"""

import itertools

import numpy as np

from ...exceptions import AlignmentError

alphabet = (
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [c * 2 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + [" "]
)

# Buffer-region lookup for smooth_insertions, indexed by state_id (0–129).
# -2: not buffered; -1: pre-CDR1 fw1; 0–5: CDR junction buffer regions.
_SMOOTH_BUF_REGION = np.full(130, -2, dtype=np.int8)
_SMOOTH_BUF_REGION[1:23] = -1  # state_id < 23
_SMOOTH_BUF_REGION[25:28] = 0  # 25 <= state_id < 28  (cterm fw1)
_SMOOTH_BUF_REGION[38:41] = 1  # 37 < state_id <= 40  (nterm fw2)
_SMOOTH_BUF_REGION[54:57] = 2  # 54 <= state_id < 57  (cterm fw2)
_SMOOTH_BUF_REGION[65:68] = 3  # 64 < state_id <= 67  (nterm fw3)
_SMOOTH_BUF_REGION[103:106] = 4  # 103 <= state_id < 106 (cterm fw3)
_SMOOTH_BUF_REGION[117:120] = 5  # 116 < state_id <= 119 (nterm fw4)
_SMOOTH_BUF_REGION_LIST: list[int] = _SMOOTH_BUF_REGION.tolist()

_MAX_INS_LETTERS = 52  # A–Z + AA–ZZ insertion codes supported per position

# IMGT 117 closes CDR3 in every scheme's region map (Chothia/Kabat H102 and
# L97, AHo's last CDR3 state); 118 opens FR4.
CDR3_LAST_STATE = 117

_SmoothPair = tuple[tuple[int, str], int | None]

# The states a CDR-junction zone's residues take, by zone (_SMOOTH_BUF_REGION
# 0-5): insertions at the C-terminal end of FW1/2/3 or the N-terminal start of
# FW2/3/4 move into the neighbouring CDR, where the scheme renumbers them.
#  '11111111111111111111111111222222222222333333333333333334444444444555555555555555555555555555555555555555666666666666677777777777'
#  '                        mmmi        immm             mmmi      immm                                   mmmi         immm         '
_JUNCTION_PATTERNS = [
    [(25, "m"), (26, "m"), (27, "m"), (28, "i")],
    [(38, "i"), (38, "m"), (39, "m"), (40, "m")],
    [(54, "m"), (55, "m"), (56, "m"), (57, "i")],
    [(65, "i"), (65, "m"), (66, "m"), (67, "m")],
    [(103, "m"), (104, "m"), (105, "m"), (106, "i")],
    [(117, "i"), (117, "m"), (118, "m"), (119, "m")],
]


def smooth_insertions(state_vector: list[_SmoothPair]) -> list[_SmoothPair]:
    """
    Correct the alignment towards the expected IMGT placement; the scheme
    renumbering functions then translate from IMGT to their own scheme.

    Moves insertions the aligner probably put in the wrong place:
        - Insertions at the C terminus of fw1, fw2 and fw3. These occur when a
          'conserved' residue is mutated and the same amino acid appears in the
          following CDR (e.g. the Cys at 104 mutated while CDR3 carries one or
          more cysteines).
        - The same at the N terminus of fw2, fw3 and fw4 (possible, though not
          observed in structure sequences).
        - Heavily mutated, partially recognised N termini (e.g. 3gk8 chain H).
          Insertions are not allowed before the N-terminal deletions have been
          used. Deletions that are not N-terminal (e.g. 10 in IMGT H) are kept
          where the alignment placed them.

    """
    if not any(t == "i" and _SMOOTH_BUF_REGION_LIST[s] != -2 for (s, t), _ in state_vector):
        return state_vector

    # Collect each buffered zone's columns and relabel them once the path
    # leaves the zone.
    smoothed: list[_SmoothPair] = []
    zone: list[_SmoothPair] = []
    for column in state_vector:
        if _SMOOTH_BUF_REGION_LIST[column[0][0]] != -2:
            zone.append(column)
            continue
        if zone:
            smoothed += _smooth_zone(zone)
            zone = []
        smoothed.append(column)
    # An alignment that ends inside a buffered zone (e.g. on 117-119) leaves it
    # unflushed; with no following state to re-anchor on, keep it as aligned
    # rather than dropping its residues.
    return smoothed + zone


def _smooth_zone(zone: list[_SmoothPair]) -> list[_SmoothPair]:
    """One buffered zone's columns, relabelled if it holds an insertion."""
    if not any(t == "i" for (_s, t), _ in zone):
        return zone
    region = _SMOOTH_BUF_REGION_LIST[zone[-1][0][0]]
    if region == -1:
        return _smooth_fw1(zone)

    # A CDR junction: its residues (deletions dropped) take the zone's pattern.
    residues = [c for c in zone if c[0][1] != "d"]
    pattern = _JUNCTION_PATTERNS[region]
    surplus = max(0, len(residues) - 3)
    if region % 2:
        # Start of a framework: surplus residues are insertions before the
        # zone's three matches, so they stay in the CDR.
        states = [pattern[0]] * surplus + pattern[max(4 - len(residues), 1) :]
    else:
        # End of a framework: surplus residues are insertions in the CDR, not
        # repeats of its first match state: a CDR the alignment starts or
        # stops inside keeps these labels (see engine._bounded), and repeats
        # would be duplicates.
        states = pattern[:3] + [pattern[3]] * surplus
    return [(s, si) for s, (_, si) in zip(states, residues)]


def _smooth_fw1(zone: list[_SmoothPair]) -> list[_SmoothPair]:
    """FW1 before CDR1: insertions here are taken for a misaligned N terminus
    when the alignment skipped at least as many leading states as it inserted.
    The residues then take consecutive match states ending at the zone's
    matches, so the insertions become the leading states instead."""
    n_ins = sum(t == "i" for (_s, t), _ in zone)
    leading_dels = zone[0][0][0] - 1  # states before the path's first
    for (_s, t), si in zone:
        if t != "d" and si is not None:
            break
        leading_dels += 1
    matches = [s for s, _ in zone if s[1] == "m"]
    if leading_dels < n_ins or not matches:
        return zone  # the insertions may be wrong, but the alignment places them

    residues = [c for c in zone if c[0][1] != "d"]
    first = matches[0][0]
    lead = [(p, "m") for p in range(first - (len(residues) - len(matches)), first)]
    return [(s, si) for s, (_, si) in zip(lead + matches, residues)]


def _free_insertion_code(pos: int, taken: set[tuple[int, str]]) -> tuple[int, str]:
    """The first ``(pos, code)`` at *pos* not already in *taken*."""
    for code in alphabet:
        if (pos, code) not in taken:
            return pos, code
    raise AlignmentError(
        f"No free insertion code left at position {pos} for numbering scheme to handle"
    )


def gap_missing(
    numbering: list[list[tuple[tuple[int, str], str]]],
) -> list[tuple[tuple[int, str], str]]:
    """
    Place gaps when a number is missing between two numbered residues. All
    supported schemes are continuously numbered, so a position skipped inside
    the stretch the alignment covers is a deletion. Positions before the first
    residue or after the last were not observed, and get no entry.

    Also enforces the invariant every consumer depends on: a numbering never
    carries the same ``(position, insertion_code)`` twice, since any dict-shaped
    consumer (the AIRR writer among them) would silently drop one residue. A
    duplicate gets the first free insertion code at that position instead.

    This is a guard, not the fix: the collisions came from the per-region
    offset correction the table-driven state map replaced (engine._label_batch,
    with ``Scheme.insertions_before``), and the guard stopped firing on OAS
    heavy data. It stays because it is cheap and the failure it prevents is
    silent residue loss. The batched numbering (engine._number_group) routes a
    domain here only when a label repeats or needs a two-letter insertion code.
    """
    labelled = list(itertools.chain.from_iterable(numbering))
    if not labelled:
        return []
    gapped: list[tuple[tuple[int, str], str]] = []
    taken: set[tuple[int, str]] = set()
    last = labelled[0][0][0]  # no gaps before the first label
    for label, aa in labelled:
        pos = label[0]
        for gap in range(last + 1, pos):
            gapped.append(((gap, " "), "-"))
            taken.add((gap, " "))
        if label in taken:
            label = _free_insertion_code(pos, taken)
        taken.add(label)
        gapped.append((label, aa))
        last = pos
    return gapped
