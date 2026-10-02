# Derived from ANARCI. See LICENSE.ANARCI.
import functools

from ..compact import _CompactNumbering
from ._base import CDR3_LAST_STATE, SchemeParams, _number_regions, cdr_is_bounded, gap_missing, alphabet

_IMGT = SchemeParams(
    state_string="XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
    region_string="11111111111111111111111111222222222222333333333333333334444444444555555555555555555555555555555555555555666666666666677777777777",
    region_alphabet="1234567",
    rels={0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0},
    exclude_deletions=[1, 3, 5],
)


_Pair = tuple[tuple[int, str], str]


def number_imgt(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[_Pair], int | None, int | None]:
    """Apply the IMGT numbering scheme; returns the gapped list of
    ((position, insertion_code), amino_acid) pairs. See :func:`_imgt_regions`
    for the rules."""
    regions, startindex, endindex = _imgt_regions(state_vector, sequence)
    if regions is None:
        return [], startindex, endindex
    return gap_missing(regions), startindex, endindex


def number_imgt_compact(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple["_CompactNumbering | list[_Pair]", int | None, int | None]:
    """:func:`number_imgt` producing a :class:`_CompactNumbering` directly.

    Same output as ``_CompactNumbering.from_pairs(number_imgt(...)[0])`` but
    skips materialising the gapped list of tuples, which was ~40 % of the
    per-domain numbering cost on the hot path. The over-long-CDR3 case keeps
    returning an empty list, as number_imgt does.

    A numbering that repeats a ``(position, code)`` goes through
    :func:`gap_missing`, whose re-coding keeps that output identical: the
    writer keys columns by label and would drop all but one residue of each
    repeat. The check costs ~5 µs a domain; no read in 100K OAS repeats one.
    """
    regions, startindex, endindex = _imgt_regions(state_vector, sequence)
    if regions is None:
        return [], startindex, endindex
    if len({pos for region in regions for pos, _ in region}) != sum(map(len, regions)):
        return _CompactNumbering.from_pairs(gap_missing(regions)), startindex, endindex
    return _CompactNumbering.from_regions(regions), startindex, endindex


def _imgt_regions(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[list[_Pair]] | None, int | None, int | None]:
    """
    Apply the IMGT numbering scheme for heavy or light chains; returns the
    seven ungapped region lists (None when CDR3 has too many insertions to
    number), plus the start/end indices of the numbered region.

    Rules should be implemented using two strings - the state string and the region string.

    There are 128 states in the HMMs. Treat X as a direct match in IMGT scheme, I is an insertion. (All X's for IMGT)
    XXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXX XXXXXXXXXXXXXXXXX XXXXXXXXXX XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX XXXXXXXXXXX
    11111111111111111111111111 222222222222 33333333333333333 4444444444 555555555555555555555555555555555555555 6666666666666 77777777777

    Regions - (N.B These do not match up with any particular definition of CDR)
    1. All positions before CDR1
    2. CDR1 positions
    3. Positions between CDR1/2
    4. CDR2 positions
    5. Positions between CDR2/3
    6. CDR positions 105 (inc) to 118 (exc)
    7. Positions after CDR3

    """

    _regions, startindex, endindex = _number_regions(sequence, state_vector, _IMGT)

    ###############
    # Renumbering #
    ###############

    _numbering = [
        _regions[0],  # Fw1
        [],  # CDR1
        _regions[2],  # Fw2
        [],  # CDR2
        _regions[4],  # Fw3
        [],  # CDR3
        _regions[6],  # Fw4
    ]

    # The alignment from HMMER should be correct for CDRs 1 and 2. Testing has shown not always the case and 'manual' renumbering
    # is required as with the other schemes.

    # CDR1 runs 27 (inc.) to 39 (exc.), theoretical maximum length 12; CDR2 56 to
    # 66, length 10; CDR3 105 to 118, with insertions placed on 112 and 111
    # symmetrically. The CDR3 maximum is 117: 13 positions plus 52 insertion
    # codes (A–Z, AA–ZZ) on each of 111 and 112.
    # FW3 is left alone: we allow the HMM to place its insertions, since all
    # insertion points are technically accounted for but insertions do occur and
    # there is no specification of where they should go.
    for idx, maxlength, start, end in ((1, 12, 27, 39), (3, 10, 56, 66), (5, 13, 105, 118)):
        last_state = CDR3_LAST_STATE if idx == 5 else None
        if _regions[idx] and not cdr_is_bounded(_regions, idx, state_vector, last_state):
            # Alignment starts or stops inside this CDR — keep the HMM's own
            # contiguous assignment rather than relabelling from a length we
            # cannot know. See cdr_is_bounded.
            _numbering[idx] = list(_regions[idx])
            continue
        cdrseq = "".join([x[1] for x in _regions[idx] if x[1] != "-"])
        if idx == 5 and len(cdrseq) > 117:
            return None, startindex, endindex  # Too many insertions. Do not apply numbering.
        si = 0
        prev_state = start - 1
        for ann in get_imgt_cdr(len(cdrseq), maxlength, start, end):
            if ann is None:
                _numbering[idx].append(((prev_state + 1, " "), "-"))
                prev_state += 1
            else:
                _numbering[idx].append((ann, cdrseq[si]))
                prev_state = ann[0]
                si += 1

    # Return the region lists and the start and end indices of the numbered region of the sequence
    return _numbering, startindex, endindex


@functools.lru_cache(maxsize=256)
def get_imgt_cdr(length: int, maxlength: int, start: int, end: int) -> list[tuple[int, str] | None]:
    """Symmetric IMGT labels for a CDR of ``length`` residues.

    ``maxlength`` is the CDR's position count before insertions (12 for CDR1,
    10 for CDR2, 13 for CDR3); ``start`` and ``end`` are its first and
    one-past-last positions. Residues fill from both ends inwards, then
    insertions go either side of the centre. A ``None`` entry is a gap.
    """
    annotations: list[tuple[int, str] | None] = [None] * max(length, maxlength)
    if length == 0:
        return annotations
    elif length == 1:
        annotations[0] = (start, " ")
        return annotations

    front, back = 0, -1
    az = alphabet[:-1]
    za = az[::-1]

    for i in range(min(length, maxlength)):
        if i % 2:
            annotations[back] = (end + back, " ")
            back -= 1
        else:
            annotations[front] = (start + front, " ")
            front += 1

    # Add insertions around the centre point
    centrepoint = [i for i, v in enumerate(annotations) if v is None]
    if not centrepoint:
        return annotations

    _ann_left = annotations[min(centrepoint) - 1]
    _ann_right = annotations[max(centrepoint) + 1]
    assert _ann_left is not None and _ann_right is not None
    centre_left = _ann_left[0]  # Get the index right before the first None
    centre_right = _ann_right[0]  # Get the index right after the first None

    # For cases with an even max length
    if not maxlength % 2:
        frontfactor, backfactor = maxlength // 2, maxlength // 2
    # For cases with an odd max length
    else:
        frontfactor, backfactor = (maxlength // 2) + 1, maxlength // 2

    for i in range(max(0, length - maxlength)):
        if not i % 2:
            annotations[back] = (centre_right, za[back + backfactor])
            back -= 1
        else:
            annotations[front] = (centre_left, az[front - frontfactor])
            front += 1

    return annotations
