"""
Shared infrastructure for all numbering schemes.

Attribution: ``smooth_insertions`` and ``gap_missing`` derived from ANARCI. See
LICENSE.ANARCI.
"""


import itertools
import numpy as np

from ...exceptions import AlignmentError

alphabet = (
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + [c * 2 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    + [" "]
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


def smooth_insertions(state_vector: list[tuple[tuple[int, str], int | None]]) -> list[tuple[tuple[int, str], int | None]]:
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
    # Fast path: if no insertion falls in a buffer zone, return input unchanged.
    for (state_id, state_type), _ in state_vector:
        if state_type == 'i' and _SMOOTH_BUF_REGION_LIST[state_id] != -2:
            break
    else:
        return state_vector

    # Enforce insertion patterns as below. The CDRs are renumbered in each case so that insertions are placed according to the scheme
    #  '11111111111111111111111111222222222222333333333333333334444444444555555555555555555555555555555555555555666666666666677777777777'
    #  '                        mmmi                         mmmi                                             mmmi                      '
    #  '                        mmmi        immm             mmmi      immm                                   mmmi         immm         '

    # Enforce any insertions at the end and beginning of framework regions to be moved into the CDR region for renumbering.
    enforced_patterns = [
        [(25, "m"), (26, "m"), (27, "m"), (28, "i")],
        [(38, "i"), (38, "m"), (39, "m"), (40, "m")],
        [(54, "m"), (55, "m"), (56, "m"), (57, "i")],
        [(65, "i"), (65, "m"), (66, "m"), (67, "m")],
        [(103, "m"), (104, "m"), (105, "m"), (106, "i")],
        [(117, "i"), (117, "m"), (118, "m"), (119, "m")],
    ]

    # Insertions in FW1 are only allowed if there are a fewer number of n-terminal deletions made.

    state_buffer = []
    sv = []
    for (state_id, state_type), si in state_vector:
        buf_reg = _SMOOTH_BUF_REGION_LIST[state_id]
        if buf_reg != -2:  # Buffered: pre-CDR1 fw or CDR junction region
            state_buffer.append(((state_id, state_type), si))
            reg = buf_reg
        elif len(state_buffer) != 0:  # Add the buffer and reset
            # Find the number of insertions in the buffer
            nins = sum(1 for s in state_buffer if s[0][1] == "i")

            # If there are insertions, adjust the alignment
            if nins > 0:  # We have insertions
                if (
                    reg == -1
                ):  # FW1, only adjust if there are the same or more N terminal deletions than insertions
                    nt_dels = state_buffer[0][0][0] - 1  # Missing states
                    for (_id, _type), _si in state_buffer:  # Explicit deletion states.
                        if _type == "d" or _si is None:
                            nt_dels += 1
                        else:  # First residue found
                            break
                    if (
                        nt_dels >= nins
                    ):  # More n terminal deletions than insertions found. Likely misalignment.
                        # Preserve the deleted states structure by using the same match annotations
                        new_states = [s for s, _ in state_buffer if s[1] == "m"]
                        if not new_states:
                            sv += state_buffer
                            sv.append(((state_id, state_type), si))
                            state_buffer = []
                            continue
                        _first = new_states[0][0]

                        # Remove the deletions so that only residue positions are included
                        state_buffer = [s for s in state_buffer if s[0][1] != "d"]

                        # Extend N terminal states backwards from the first match states
                        _add = len(state_buffer) - len(new_states)
                        if _add < 0:
                            raise AlignmentError(
                                "Implementation logic error: expected non-negative N-terminal extension count"
                            )
                        new_states = [
                            (_, "m") for _ in range(_first - _add, _first)
                        ] + new_states
                        if len(new_states) != len(state_buffer):
                            raise AlignmentError(
                                "Implementation logic error: state buffer and new_states length mismatch"
                            )

                        # Assign them preserving the order of the sequence.
                        for i in range(len(state_buffer)):
                            sv.append((new_states[i], state_buffer[i][1]))
                    else:
                        sv += state_buffer  # The insertions may be incorrect but unknown what to do. Let the alignment place.
                else:
                    # Remove any deletions in the buffer. Unlikely to happen but do anyway
                    state_buffer = [s for s in state_buffer if s[0][1] != "d"]

                    # Define the new states defined by the enforced pattern and the length of the buffer
                    if reg % 2:  # nterm fw
                        new_states = [enforced_patterns[reg][0]] * max(
                            0, len(state_buffer) - 3
                        ) + enforced_patterns[reg][max(4 - len(state_buffer), 1) :]
                    else:  # cterm fw
                        # Surplus residues become insertions in the CDR, not
                        # repeats of its first match state: a CDR the alignment
                        # starts or stops inside keeps these labels (see
                        # engine._bounded), and repeats would be duplicates.
                        new_states = enforced_patterns[reg][:3] + [
                            enforced_patterns[reg][3]
                        ] * max(0, len(state_buffer) - 3)
                    # Assign them preserving the order of the sequence.
                    for i in range(len(state_buffer)):
                        sv.append((new_states[i], state_buffer[i][1]))

            else:  # Nothing to do - either all match or deletion states.
                sv += state_buffer

            # Add the current state
            sv.append(((state_id, state_type), si))

            # Reset state buffer
            state_buffer = []

        else:  # Simply append
            sv.append(((state_id, state_type), si))

    # An alignment that ends inside a buffered zone (e.g. on 117-119) leaves it
    # unflushed; with no following state to re-anchor on, keep it as aligned
    # rather than dropping its residues.
    sv += state_buffer
    return sv

def _free_insertion_code(pos: int, taken: set[tuple[int, str]]) -> tuple[int, str]:
    """The first ``(pos, code)`` at *pos* not already in *taken*."""
    for code in alphabet:
        if (pos, code) not in taken:
            return pos, code
    raise AlignmentError(
        f"No free insertion code left at position {pos} for numbering scheme to handle"
    )


def gap_missing(numbering: list[list[tuple[tuple[int, str], str]]]) -> list[tuple[tuple[int, str], str]]:
    """
    Place gaps when a number is missing between two numbered residues. All
    supported schemes are continuously numbered, so a position skipped inside
    the stretch the alignment covers is a deletion. Positions before the first
    residue or after the last were not observed, and get no entry.

    Also enforces the invariant every consumer depends on: a numbering never
    carries the same ``(position, insertion_code)`` twice, since any dict-shaped
    consumer (the AIRR writer among them) would silently drop one residue. A
    duplicate gets the first free insertion code at that position instead.

    This is a guard, not the fix: the collisions came from the ``rels_list``
    offset correction in the state map (engine._label_batch), and it no longer fires on OAS
    heavy data. It stays because it is cheap and the failure it prevents is
    silent residue loss; the compact IMGT path routes here only when a label
    repeats. See docs/anarci-to-gracer.md.
    """
    labelled = list(itertools.chain.from_iterable(numbering))
    if not labelled:
        return []
    num = [((labelled[0][0][0] - 1, " "), "-")]
    taken: set[tuple[int, str]] = set()
    for p, a in labelled:
        if p[0] > num[-1][0][0] + 1:
            for _i in range(num[-1][0][0] + 1, p[0]):
                num.append(((_i, " "), "-"))
                taken.add((_i, " "))
        if p in taken:
            p = _free_insertion_code(p[0], taken)
        taken.add(p)
        num.append((p, a))
    return num[1:]
