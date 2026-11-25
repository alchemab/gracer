"""
Shared infrastructure for all numbering schemes.
"""

import itertools

from ...exceptions import AlignmentError
from ..compact import NumberingList

alphabet = (
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + [c * 2 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + [" "]
)

_MAX_INS_LETTERS = 52  # A–Z + AA–ZZ insertion codes supported per position

# IMGT 117 closes CDR3 in every scheme's region map (Chothia/Kabat H102 and
# L97, AHo's last CDR3 state); 118 opens FR4.
CDR3_LAST_STATE = 117


def _free_insertion_code(pos: int, taken: set[tuple[int, str]]) -> tuple[int, str]:
    """The first ``(pos, code)`` at *pos* not already in *taken*."""
    for code in alphabet:
        if (pos, code) not in taken:
            return pos, code
    raise AlignmentError(
        f"No free insertion code left at position {pos} for numbering scheme to handle"
    )


def gap_missing(
    numbering: list[NumberingList],
) -> NumberingList:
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
    gapped: NumberingList = []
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
