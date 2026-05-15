# Derived from ANARCI (see ANARCI_LICENSE).
"""
Shared infrastructure for all numbering schemes.
"""


import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...exceptions import AlignmentError, SchemeError
from Bio.Align import substitution_matrices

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

_MAX_INS_LETTERS = 26  # A–Z insertion codes supported per position

blosum62: Any = substitution_matrices.load("BLOSUM62")  # type: ignore[no-untyped-call]

def _make_region_dict(chars: str) -> dict[str, int]:
    """Map each character in chars to its index: e.g. '1234' → {'1':0,'2':1,'3':2,'4':3}."""
    return {c: i for i, c in enumerate(chars)}


@dataclass
class SchemeParams:
    """Static configuration for one numbering-scheme variant."""
    state_string: str
    region_string: str
    region_alphabet: str  # passed to _make_region_dict; determines n_regions and region indices
    rels: dict[int, int]  # copied on every call — _number_regions mutates it in place
    exclude_deletions: list[int]


def _apply_scheme(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
    params: SchemeParams,
) -> tuple[list[list[tuple[tuple[int, str], str]]], int | None, int | None]:
    """Invoke _number_regions with a SchemeParams constant."""
    return _number_regions(
        sequence,
        state_vector,
        params.state_string,
        params.region_string,
        _make_region_dict(params.region_alphabet),
        params.rels.copy(),
        len(params.region_alphabet),
        params.exclude_deletions,
    )

def _renumber_h_fw1(
    region: list[tuple[tuple[int, str], str]],
    insert_at: int,
    tail: list[tuple[int, str]],
) -> list[tuple[tuple[int, str], str]]:
    """Renumber heavy-chain FW1 placing insertions at insert_at; tail is [(pos,' '),...] appended after."""
    insertions = sum(1 for r in region if r[0][1] != " ")
    if not insertions:
        return region
    start = region[0][0][0]
    length = len(region)
    annotations = (
        [(p, " ") for p in range(start, insert_at + 1)]
        + [(insert_at, alphabet[i]) for i in range(insertions)]
        + list(tail)
    )
    return [(annotations[i], region[i][1]) for i in range(length)]


def _renumber_h_cdr1_chothia(region: list[tuple[tuple[int, str], str]]) -> list[tuple[tuple[int, str], str]]:
    """Renumber CDRH1 for Chothia/Martin: insertions placed at 31."""
    length = len(region)
    insertions = max(length - 11, 0)
    if insertions:
        annotations = (
            [(p, " ") for p in range(23, 32)]
            + [(31, alphabet[i]) for i in range(insertions)]
            + [(32, " "), (33, " ")]
        )
    else:
        annotations = [(p, " ") for p in range(23, 32)][: length - 2] + [
            (32, " "),
            (33, " "),
        ][:length]
    return [(annotations[i], region[i][1]) for i in range(length)]


def _renumber_h_cdr2(region: list[tuple[tuple[int, str], str]]) -> list[tuple[tuple[int, str], str]]:
    """Renumber CDRH2 for Chothia/Kabat/Martin heavy: insertions placed at 52."""
    length = len(region)
    insertions = max(length - 8, 0)
    annotations = [(50, " "), (51, " "), (52, " ")][: max(0, length - 5)]
    annotations += [(52, alphabet[i]) for i in range(insertions)]
    annotations += [(53, " "), (54, " "), (55, " "), (56, " "), (57, " ")][
        abs(min(0, length - 5)) :
    ]
    return [(annotations[i], region[i][1]) for i in range(length)]


def _renumber_l_cdr2(region: list[tuple[tuple[int, str], str]]) -> list[tuple[tuple[int, str], str]]:
    """Renumber CDRL2 for Chothia/Kabat/Martin light: insertions placed at 52."""
    length = len(region)
    insertions = max(length - 4, 0)
    if insertions:
        annotations = (
            [(51, " "), (52, " ")]
            + [(52, alphabet[i]) for i in range(insertions)]
            + [(53, " "), (54, " ")]
        )
        return [(annotations[i], region[i][1]) for i in range(length)]
    return region

def smooth_insertions(state_vector: list[tuple[tuple[int, str], int | None]]) -> list[tuple[tuple[int, str], int | None]]:
    """
    The function aims to correct to the expected imgt alignment. Renumbering functions then translate from the imgt scheme to the
    appropriate scheme.

    Handle insertions made by HMMER that we suspect may be in the wrong position.
    Edge cases include:
        - Insertions at the C terminal of fw1, fw3 and fw3 regions. Can occur when 'conserved' residues have been mutated and the
          same amino acid appears in the the following CDR (e.g. mutate cysteine at 104 but the CDR3 has one or more cysteines)
        - Same as above possible (but not observed in structure seqs) for N terminal of fw2, fw3 and fw4... TODO
        - Heavily mutated N terminal regions that are partially recognised (e.g. 3gk8 chain H). Insertions should not be allowed
          before N terminal deletions have been used. Preserve deletion locations that are not N terminal (e.g. 10 in IMGT H) if
          the gap has been placed by the alignment.

    """
    # Small overhead doing these corrections but worth it for reducing edge cases.

    # Enforce insertion patterns as below. The CDRs are renumbered in each case so that insertions are placed accoring to the scheme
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
                        if _type == "d" or _si == None:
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
                        new_states = enforced_patterns[reg][:3] + [
                            enforced_patterns[reg][2]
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

    return sv

def _number_regions(
    sequence: str,
    state_vector: list[tuple[tuple[int, str], int | None]],
    state_string: str,
    region_string: str,
    region_index_dict: dict[str, int],
    rels: dict[int, int],
    n_regions: int,
    exclude_deletions: list[int],
) -> tuple[list[list[tuple[tuple[int, str], str]]], int | None, int | None]:
    """
    General function to number a sequence and divide it into different regions

    @param sequence: The sequence string
    @param state_vector: The list of states from the aligned hmm
    @param state_string: A string of states for the scheme relative to IMGT (this is X for a direct equivalence, I if needs to be treated as insertion)
    @param region_string: A string of characters that indicate which hmm states are in each regions for this scheme (i.e. how should the sequence be divided up)
    @param region_index_dict: A dictionary converting the characters in region string to an index of the regions.
    @param rels: The difference of the numbering integer at the *start* of each region
    @param n_regions: The number of regions
    @param exclude_deletions: A list of region indices for which deletion states should not be included. Typically the CDRs.
                              These will be reannotated in the scheme function. Also allows the reset of insertions.

    @return: A list of lists where each region has been numbered according to the scheme. Some regions will need renumbering. This should be taken care of after the function called.

    """

    state_vector = smooth_insertions(state_vector)

    # Pre-compute per-state-id lookup lists to avoid numpy scalar boxing in the hot loop.
    region_arr = [region_index_dict[c] for c in region_string]
    exclude_set = frozenset(exclude_deletions)
    rels_list = [rels[i] for i in range(n_regions)]

    _regions: list[list[tuple[tuple[int, str], str]]] = [[] for _ in range(n_regions)]

    # Initialise the insertion index (-1 is a blank space) and the previous state.
    insertion = -1
    previous_state_id = 1
    previous_state_type = "d"
    start_index, end_index = None, None

    region = None

    # Iterate over the aligned state vector
    for (state_id, state_type), si in state_vector:
        # Retrieve the region index
        if (
            state_type != "i" or region is None
        ):  # BUG_FIX - JD 9/4/15 - do not allow a new region to start as an insertion.
            region = region_arr[state_id - 1]

        # Check the state_types
        if state_type == "m":  # It is a match
            # Check whether this position is in the scheme as an independent state
            if state_string[state_id - 1] == "I":  # No, it should be treated as an insertion
                if (
                    previous_state_type != "d"
                ):  # Unless there was a deletion beforehand in which case this should be a real pos.
                    insertion += 1  # Increment the insertion annotation index
                rels_list[region] -= 1  # Update the relative numbering from the imgt states
            else:  # Yes
                insertion = -1  # Reset the insertions

            # Add the numbering annotation to the appropriate region list
            _regions[region].append(
                ((state_id + rels_list[region], alphabet[insertion]), sequence[si])  # type: ignore[index]
            )
            previous_state_id = state_id  # Record the previous state ID
            if start_index is None:
                start_index = si
            end_index = si

            previous_state_type = state_type

        elif state_type == "i":  # It is an insertion
            insertion += 1  # Increment the insertion annotation index

            # Add the numbering annotation to the appropriate region list
            _regions[region].append(
                ((previous_state_id + rels_list[region], alphabet[insertion]), sequence[si])  # type: ignore[index]
            )
            if start_index is None:
                start_index = si
            end_index = si

            previous_state_type = state_type

        else:  # It is a deletion
            previous_state_type = state_type

            # Check whether this position is in the scheme as an independent state
            if state_string[state_id - 1] == "I":  # No, therefore irrelevant to the scheme.
                rels_list[region] -= 1  # Update the relative numbering from the imgt states
                continue

            insertion = -1  # Reset the insertions
            previous_state_id = state_id  # Record the previous state ID, should not be needed (no delete to insert state transition)

        # Reset the inssertion index if necessary and allowed. (Means the insertion code is meaningless and will be reannotated)
        if insertion >= 25 and region in exclude_set:
            insertion = 0

        if insertion >= 25:
            raise AlignmentError("Too many insertions for numbering scheme to handle")

    return _regions, start_index, end_index

def gap_missing(numbering: list[list[tuple[tuple[int, str], str]]]) -> list[tuple[tuple[int, str], str]]:
    """
    Place gaps when a number is missing. All except wolfguy are continuously numbered
    """
    num = [((0, " "), "-")]
    for p, a in itertools.chain.from_iterable(numbering):
        if p[0] > num[-1][0][0] + 1:
            for _i in range(num[-1][0][0] + 1, p[0]):
                num.append(((_i, " "), "-"))
        num.append((p, a))
    return num[1:]

_AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ZA = "ZYXWVUTSRQPONMLKJIHGFEDCBA"

def _chothia_kabat_cdr3(
    length: int,
    ordered_deletions: list[tuple[int, str]],
    base_len: int,
    anchor: int,
) -> list[tuple[int, str]]:
    insertions = max(length - base_len, 0)
    if insertions >= 27:
        raise AlignmentError("Too many insertions for numbering scheme to handle")
    return sorted(
        ordered_deletions[max(0, base_len - length) :]
        + [(anchor, a) for a in _AZ[:insertions]]
    )


def get_cdr3_annotations(
    length: int, scheme: str = "imgt", chain_type: str = ""
) -> list[tuple[int, str]]:
    """Return the (position, insertion_code) labels for a CDR3 of the given length."""
    if scheme == "imgt":
        start, end = 105, 118  # start (inclusive) end (exclusive)
        if (length - 13) >= 50:
            raise AlignmentError("Too many insertions for numbering scheme to handle")
        annotations: list[tuple[int, str] | None] = [None] * max(length, 13)
        front = 0
        back = -1
        # Alternate filling from the front (105, 106, …) and back (117, 116, …)
        # until all 13 canonical positions are assigned.
        for i in range(min(length, 13)):
            if i % 2:
                annotations[back] = (end + back, " ")
                back -= 1
            else:
                annotations[front] = (start + front, " ")
                front += 1
        # Extra residues become lettered insertions alternating on 111 and 112.
        for i in range(max(0, length - 13)):
            if i % 2:
                annotations[back] = (112, _ZA[back + 6])
                back -= 1
            else:
                annotations[front] = (111, _AZ[front - 7])
                front += 1
        return annotations  # type: ignore[return-value]

    elif scheme in ("chothia", "kabat") and chain_type == "heavy":
        return _chothia_kabat_cdr3(
            length,
            ordered_deletions=[
                (100, " "),
                (99, " "),
                (98, " "),
                (97, " "),
                (96, " "),
                (95, " "),
                (101, " "),
                (102, " "),
                (94, " "),
                (93, " "),
            ],
            base_len=10,
            anchor=100,
        )

    elif scheme in ("chothia", "kabat") and chain_type == "light":
        return _chothia_kabat_cdr3(
            length,
            ordered_deletions=[
                (95, " "),
                (94, " "),
                (93, " "),
                (92, " "),
                (91, " "),
                (96, " "),
                (97, " "),
                (90, " "),
                (89, " "),
            ],
            base_len=9,
            anchor=95,
        )

    else:
        raise SchemeError(
            f"Unimplemented scheme {scheme!r} for chain_type {chain_type!r}"
        )
