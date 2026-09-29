# Derived from ANARCI. See LICENSE.ANARCI.
from ._base import (
    SchemeParams, _number_regions, cdr_is_bounded, gap_missing, alphabet,
    _renumber_h_fw1, _renumber_h_cdr2, _renumber_l_cdr2,
    get_cdr3_annotations,
)

_KABAT_HEAVY = SchemeParams(
    state_string="XXXXXXXXXIXXXXXXXXXXXXXXXXXXXXIIIIXXXXXXXXXXXXXXXXXXXXXXXIXIIXXXXXXXXXXXIXXXXXXXXXXXXXXXXXXIIIXXXXXXXXXXXXXXXXXXIIIXXXXXXXXXXXXX",
    region_string="11111111112222222222222333333333333333334444444444444455555555555666666666666666666666666666666666666666777777777777788888888888",
    region_alphabet="12345678",
    rels={0: 0, 1: -1, 2: -1, 3: -5, 4: -5, 5: -8, 6: -12, 7: -15},
    exclude_deletions=[2, 4, 6],
)

_KABAT_LIGHT = SchemeParams(
    state_string="XXXXXXXXXXXXXXXXXXXXXXXXXXXXXIIIIIIXXXXXXXXXXXXXXXXXXXXXXIIIIIIIXXXXXXXXIXXXXXXXIIXXXXXXXXXXXXXXXXXXXXXXXXXXXIIIIXXXXXXXXXXXXXXX",
    region_string="11111111111111111111111222222222222222223333333333333333444444444445555555555555555555555555555555555555666666666666677777777777",
    region_alphabet="1234567",
    rels={0: 0, 1: 0, 2: -6, 3: -6, 4: -13, 5: -16, 6: -20},
    exclude_deletions=[1, 3, 5],
)


def number_kabat_heavy(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the Kabat numbering scheme for heavy chains

    Rules should be implemented using two strings - the state string and the region string.

    There are 128 states in the HMMs. Treat X as a direct match in Kabat scheme, I is an insertion.
    XXXXXXXXXI XXXXXXXXXXXXXXXXXXXX IIIIXXXXXX XXXXXXXXXXXXXXXX XIXII XXXXXXXXXXXIXXXXXXXXXXXXXXXXXXIIIXXXXXXXXXXXX XXXXXXIII XXXXXXXXXXXXX
    1111111111 22222222222222222222 3333333333 4444444444444444 55555 666666666666666666666666666666666666666666666 777777777 8888888888888


    Regions - (N.B These do not match up with any particular definition of CDR)
     1  -  Put the insertions at Chothia position 6
     2  -  Simple mapping (treat "I" states as inserts and not own match states)
     3  -  CDRH1 - 30 (inc) to 36 (exc) put insertions on 35
     4  -  Simple mapping (treat "I" states as inserts and not own match states)
     5  -  CDRH2 - 52 (inc) 58 (exc) put insertions on 52
     6  -  Simple mapping (treat "I" states as inserts and not own match states)
     7  -  CDRH3 93 (inc) to 103 (exc) put insertion on 100
     8  -  Simple mapping (treat "I" states as inserts and not own match states)

    """

    _regions, startindex, endindex = _number_regions(sequence, state_vector, _KABAT_HEAVY)

    ###############
    # Renumbering #
    ###############

    _numbering = [[], _regions[1], [], _regions[3], [], _regions[5], [], _regions[7]]

    # Kabat H region 1 (index 0): insertions at position 6
    _numbering[0] = _renumber_h_fw1(_regions[0], 6, [(7, " "), (8, " "), (9, " ")])

    # CDR1 — Kabat H region 3 (index 2): insertions at 35 (Kabat-specific)
    length = len(_regions[2])
    insertions = max(0, length - 13)
    annotations = [(_, " ") for _ in range(23, 36)][:length]
    annotations += [(35, alphabet[i]) for i in range(insertions)]
    _numbering[2] = [(annotations[i], _regions[2][i][1]) for i in range(length)]

    # CDR2 — Kabat H region 5 (index 4): insertions at 52
    _numbering[4] = _renumber_h_cdr2(_regions[4])

    # FW3 - insertions are annotated on 82. The first three are normal positions and annotated automatically.
    # Additional insertions do not occur with the kabat or the chothia numbering scheme.
    # It does not make sense to place more than A, B, C on 82 as Martin and AHo work show that this is not a place that accepts
    # additional insertions.
    # The decision here is to allow the alignment to place additional insertions. This is in contrast to Martin where the region
    # is renumbered to place insertions on 72.

    # CDR3
    # Chothia H region 7 (index 6)
    # put insertions onto 100
    if _regions[6] and not cdr_is_bounded(_regions, 6):
        _numbering[6] = list(_regions[6])
    else:
        length = len(_regions[6])
        if length > 36:
            return [], startindex, endindex  # Too many insertions. Do not apply numbering.
        annotations = get_cdr3_annotations(
            length, scheme="kabat", chain_type="heavy"
        )  #  Chothia and Kabat the same here
        _numbering[6] = [(annotations[i], _regions[6][i][1]) for i in range(length)]

    # Return the full vector and the start and end indices of the numbered region of the sequence
    return gap_missing(_numbering), startindex, endindex


# Light chains
def number_kabat_light(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the Kabat numbering scheme for light chains

    Rules should be implemented using two strings - the state string and the region string.

    There are 128 states in the HMMs. Treat X as a direct match in Kabat scheme, I is an insertion.
    XXXXXXXXXXXXXXXXXXXXXXXXXXXXX IIIIIIX XXXXXXXXXXXXXXXXXXXX XIIIIIIIXXX XXXXXIXXXXXXXIIXXXXXXXXXXXXXXXXXXXXXX XXXXXIIIIXX XXXXXXXXXXXXX
    11111111111111111111111111111 2222222 33333333333333333333 44444444444 5555555555555555555555555555555555555 66666666666 7777777777777


    Regions - (N.B These do not match up with any particular definition of CDR)
     1  -  Simple mapping (treat "I" states as inserts and not own match states)
     2  -  CDRL1 - 24 (inc) to 35 (exc) put insertions on 27
     3  -  Simple mapping (treat "I" states as inserts and not own match states)
     4  -  CDRL2 - 51 (inc) 55 (exc) put insertions on 52
     5  -  Simple mapping (treat "I" states as inserts and not own match states)
     6  -  CDRL3 89 (inc) to 96 (exc) put insertion on 95
     7  -  Simple mapping (treat "I" states as inserts and not own match states)

    """

    _regions, startindex, endindex = _number_regions(sequence, state_vector, _KABAT_LIGHT)

    _numbering = [_regions[0], [], _regions[2], [], _regions[4], [], _regions[6]]

    ###############
    # Renumbering #
    ###############

    # CDR1 — Kabat L region 2 (index 1): insertions at 27 (Kabat-specific)
    length = len(_regions[1])
    insertions = max(length - 11, 0)
    annotations = [(24, " "), (25, " "), (26, " "), (27, " ")][: max(0, length)]
    annotations += [(27, alphabet[i]) for i in range(insertions)]
    annotations += [
        (28, " "), (29, " "), (30, " "), (31, " "), (32, " "), (33, " "), (34, " "),
    ][abs(min(0, length - 11)) :]
    _numbering[1] = [(annotations[i], _regions[1][i][1]) for i in range(length)]

    # CDR2 — Kabat L region 4 (index 3): insertions at 52
    _numbering[3] = _renumber_l_cdr2(_regions[3])

    # FW3
    # All insertions are placed by alignment. This is in contrast to Martin (and Chothia) where they are placed on 68.
    # The kabat scheme was defined using a sequence alignment alone. In keeping with this, insertions in FW3 are also only placed
    # with respect to the sequence alignment (the HMM).

    # CDR3
    # Chothia L region 6 (index 5)
    # put insertions onto 95
    if _regions[5] and not cdr_is_bounded(_regions, 5):
        _numbering[5] = list(_regions[5])
    else:
        length = len(_regions[5])

        if length > 35:
            return [], startindex, endindex  # Too many insertions. Do not apply numbering.
        annotations = get_cdr3_annotations(length, scheme="kabat", chain_type="light")
        _numbering[5] = [(annotations[i], _regions[5][i][1]) for i in range(length)]

    return gap_missing(_numbering), startindex, endindex
