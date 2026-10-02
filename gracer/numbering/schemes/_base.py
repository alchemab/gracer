"""
Shared infrastructure for all numbering schemes.

Attribution: ``_number_regions``, ``smooth_insertions``, ``gap_missing``, and the
``_renumber_h_*`` / ``_renumber_l_cdr2`` helpers derived from ANARCI. See LICENSE.ANARCI.
"""


import itertools
from dataclasses import dataclass, field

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

def _make_region_dict(chars: str) -> dict[str, int]:
    """Map each character in chars to its index: e.g. '1234' → {'1':0,'2':1,'3':2,'4':3}."""
    return {c: i for i, c in enumerate(chars)}


@dataclass
class SchemeParams:
    """Static configuration for one numbering-scheme variant."""
    state_string: str
    region_string: str
    region_alphabet: str
    rels: dict[int, int]
    exclude_deletions: list[int]
    _region_arr: list[int] = field(init=False, repr=False)
    _exclude_set: frozenset[int] = field(init=False, repr=False)
    _n_regions: int = field(init=False, repr=False)
    _rels_base: list[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _rid = _make_region_dict(self.region_alphabet)
        self._region_arr = [_rid[c] for c in self.region_string]
        self._exclude_set = frozenset(self.exclude_deletions)
        self._n_regions = len(self.region_alphabet)
        self._rels_base = [self.rels[i] for i in range(self._n_regions)]


# IMGT 117 closes CDR3 in every scheme's region map (Chothia/Kabat H102 and
# L97, AHo's last CDR3 state); 118 opens FR4.
CDR3_LAST_STATE = 117


def cdr_is_bounded(
    regions: list[list[tuple[tuple[int, str], str]]],
    index: int,
    state_vector: list[tuple[tuple[int, str], int | None]] | None = None,
    last_state: int | None = None,
) -> bool:
    """True when the alignment extends past the CDR at ``index`` on both sides.

    The schemes relabel each CDR from its *length*, gapping or inserting around a
    fixed anchor. That is only meaningful for a CDR the alignment saw in full: an
    alignment that starts or stops inside a CDR knows one edge and not the other,
    and relabelling then asserts an extent that was never observed — the classic
    symptom being a truncated CDR3 whose tail is pushed out to 116/117 with
    invented gaps before it. In that case the state vector's own contiguous
    assignment is what should survive.

    HMMER's aligned span is contiguous in state space, so one aligned state on
    either side of the CDR fixes that edge; the flanking region being non-empty is
    therefore the whole test, and it stays true when the anchor residue itself is a
    deletion.

    A residue matched to the CDR's own last state (``last_state``, an IMGT
    state, read from ``state_vector``) fixes the C-terminal edge as well as one
    after it would. That is how a CDR3 ends when FR4 is lost: the J-motif tail
    extension (:mod:`gracer.numbering.cdr3_tail`) lays the motif's last residue
    on 117, and the aligner does too on a read cut at the CDR3 end. Its CDR3 is
    then complete and takes the scheme's own labels, as it would with FR4.
    """
    if not regions[index - 1]:
        return False
    if regions[index + 1]:
        return True
    return state_vector is not None and any(
        state == (last_state, "m") for state, _ in state_vector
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
                        # cdr_is_bounded), and repeats would be duplicates.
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

def _number_regions(
    sequence: str,
    state_vector: list[tuple[tuple[int, str], int | None]],
    params: SchemeParams,
) -> tuple[list[list[tuple[tuple[int, str], str]]], int | None, int | None]:
    """
    General function to number a sequence and divide it into different regions.
    """
    state_string = params.state_string
    region_arr = params._region_arr
    exclude_set = params._exclude_set
    rels_list = list(params._rels_base)  # mutated below; the scheme constant must not be
    n_regions = params._n_regions

    state_vector = smooth_insertions(state_vector)

    _regions: list[list[tuple[tuple[int, str], str]]] = [[] for _ in range(n_regions)]

    # Initialise the insertion index (-1 is a blank space) and the previous state.
    insertion = -1
    previous_state_id = 1
    previous_state_type = "d"
    start_index, end_index = None, None

    region = None

    # HMMER emits states only from the alignment's first state onward. Each "I"
    # state carries a `rels_list[region] -= 1` correction, applied below whether
    # the state arrives as a match or as a deletion — but a state before the
    # alignment starts arrives as neither, so its correction is silently lost and
    # every position in that region lands one too high. Pre-apply the corrections
    # for "I" states preceding the alignment's first state. Only the region the
    # alignment starts in can be short: HMMER's span is contiguous, so every
    # later region is entered at its own first state and traversed in full.
    if state_vector:
        first_state_id = state_vector[0][0][0]
        first_region = region_arr[first_state_id - 1]
        for _sid in range(1, first_state_id):
            if region_arr[_sid - 1] == first_region and state_string[_sid - 1] == "I":
                rels_list[first_region] -= 1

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

        # Reset the insertion index if necessary and allowed. (Means the insertion code is meaningless and will be reannotated)
        if insertion >= _MAX_INS_LETTERS and region in exclude_set:
            insertion = 0

        if insertion >= _MAX_INS_LETTERS:
            raise AlignmentError("Too many insertions for numbering scheme to handle")

    return _regions, start_index, end_index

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
    Place gaps when a number is missing. All supported schemes are continuously numbered

    Also enforces the invariant every consumer depends on: a numbering never
    carries the same ``(position, insertion_code)`` twice, since any dict-shaped
    consumer (the AIRR writer among them) would silently drop one residue. A
    duplicate gets the first free insertion code at that position instead.

    This is a guard, not the fix: the collisions came from the ``rels_list``
    offset corrected in :func:`_number_regions`, and it no longer fires on OAS
    heavy data. It stays because it is cheap and the failure it prevents is
    silent residue loss; the compact IMGT path routes here only when a label
    repeats. See docs/anarci-to-gracer.md.
    """
    num = [((0, " "), "-")]
    taken: set[tuple[int, str]] = set()
    for p, a in itertools.chain.from_iterable(numbering):
        if p[0] > num[-1][0][0] + 1:
            for _i in range(num[-1][0][0] + 1, p[0]):
                num.append(((_i, " "), "-"))
                taken.add((_i, " "))
        if p in taken:
            p = _free_insertion_code(p[0], taken)
        taken.add(p)
        num.append((p, a))
    return num[1:]

# Chothia/Kabat/Martin CDR3 layout per chain class: the anchor that takes the
# insertion codes (100 heavy, 95 light) and the base positions in the order a
# shorter CDR3 gives them up. The base length is len(positions).
_CDR3_LAYOUT: dict[str, tuple[int, list[tuple[int, str]]]] = {
    "heavy": (100, [
        (100, " "), (99, " "), (98, " "), (97, " "), (96, " "),
        (95, " "), (101, " "), (102, " "), (94, " "), (93, " "),
    ]),
    "light": (95, [
        (95, " "), (94, " "), (93, " "), (92, " "), (91, " "),
        (96, " "), (97, " "), (90, " "), (89, " "),
    ]),
}


def relabel_cdr3(
    regions: list[list[tuple[tuple[int, str], str]]],
    index: int,
    chain_type: str,
    state_vector: list[tuple[tuple[int, str], int | None]],
) -> list[tuple[tuple[int, str], str]] | None:
    """Chothia/Kabat/Martin CDR3 at ``regions[index]``, relabelled from its length.

    Keeps the aligner's labels when the alignment starts or stops inside the
    CDR (see :func:`cdr_is_bounded`). Returns None when the CDR3 needs more
    insertions than the anchor has codes for (``_MAX_INS_LETTERS``), i.e. it
    cannot be numbered.

    Past Z the codes continue AA, BB … ZZ, as IMGT and AHo already do here and
    as AntPack does for Kabat/Martin. ANARCI declines these CDR3s instead: no
    published scheme defines codes beyond the single letters.
    """
    region = regions[index]
    if region and not cdr_is_bounded(regions, index, state_vector, CDR3_LAST_STATE):
        return list(region)
    anchor, ordered = _CDR3_LAYOUT[chain_type]
    length = len(region)
    insertions = max(length - len(ordered), 0)
    if insertions > _MAX_INS_LETTERS:
        return None
    labels = sorted(ordered[max(0, len(ordered) - length):])
    if insertions:
        # Spliced in, not sorted: a string sort would put AA between A and B.
        at = labels.index((anchor, " ")) + 1
        labels[at:at] = [(anchor, a) for a in alphabet[:insertions]]
    return [(labels[i], region[i][1]) for i in range(length)]
