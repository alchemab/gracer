# Derived from ANARCI. See LICENSE.ANARCI.
from ._base import (
    SchemeParams, _apply_scheme, cdr_is_bounded, gap_missing, alphabet,
    _renumber_h_fw1, _renumber_h_cdr1_chothia, _renumber_h_cdr2,
    get_cdr3_annotations,
)
from .chothia import number_chothia_light

_MARTIN_HEAVY = SchemeParams(
    state_string="XXXXXXXXXIXXXXXXXXXXXXXXXXXXXXIIIIXXXXXXXXXXXXXXXXXXXXXXXIXIIXXXXXXXXXXXIXXXXXXXXIIIXXXXXXXXXXXXXXXXXXXXXXXXXXXXIIIXXXXXXXXXXXXX",
    region_string="11111111112222222222222333333333333333444444444444444455555555555666666666666666666666666666666666666666777777777777788888888888",
    region_alphabet="12345678",
    rels={0: 0, 1: -1, 2: -1, 3: -5, 4: -5, 5: -8, 6: -12, 7: -15},
    exclude_deletions=[2, 4, 5, 6],
)


def number_martin_heavy(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the Martin (extended Chothia) numbering scheme for heavy chains

    Rules should be implemented using two strings - the state string and the region string.

    There are 128 states in the HMMs. Treat X as a direct match in Martin scheme, I is an insertion.
    XXXXXXXXXI XXXXXXXXXXXXXXXXXXXX IIIIXX XXXXXXXXXXXXXXXXXXXX XIXII XXXXXXXXXXXIXXXXXXXXIIIXXXXXXXXXXXXXXXXXXXXXX XXXXXXIII XXXXXXXXXXXXX
    1111111111 22222222222222222222 333333 44444444444444444444 55555 666666666666666666666666666666666666666666666 777777777 8888888888888


    Regions - (N.B These do not match up with any particular definition of CDR)
     1  -  Put the insertions at Chothia position 8
     2  -  Simple mapping (treat "I" states as inserts and not own match states)
     3  -  CDRH1 - 30 (inc) to 34 (exc) put insertions on 31
     4  -  Simple mapping (treat "I" states as inserts and not own match states)
     5  -  CDRH2 - 52 (inc) 58 (exc) put insertions on 52
     6  -  Simple mapping (treat "I" states as inserts and not own match states)
     7  -  CDRH3 93 (inc) to 103 (exc) put insertion on 100
     8  -  Simple mapping (treat "I" states as inserts and not own match states)


    Regions 1,3,5 and 7 are renumbered

    """

    # Set up the numbering

    _regions, startindex, endindex = _apply_scheme(state_vector, sequence, _MARTIN_HEAVY)

    ###############
    # Renumbering #
    ###############

    _numbering = [[], _regions[1], [], _regions[3], [], _regions[5], [], _regions[7]]

    # Martin H region 1 (index 0): insertions at position 8
    _numbering[0] = _renumber_h_fw1(_regions[0], 8, [(9, " ")])

    # CDR1 — Martin H region 3 (index 2): insertions at 31
    _numbering[2] = _renumber_h_cdr1_chothia(_regions[2])

    # CDR2 — Martin H region 5 (index 4): insertions at 52
    _numbering[4] = _renumber_h_cdr2(_regions[4])

    # FW3
    # Place all insertions on 72 explicitly.
    # This is in contrast to Chothia implementation where 3 insertions are on 82 and then further insertions are placed by the
    # alignment
    # Gaps are placed according to the alignment.
    length = len(_regions[5])
    insertions = max(length - 35, 0)
    if insertions > 0:  # Insertions on 72
        annotations = (
            [(i, " ") for i in range(58, 73)]
            + [(72, alphabet[i]) for i in range(insertions)]
            + [(i, " ") for i in range(73, 93)]
        )
        _numbering[5] = [(annotations[i], _regions[5][i][1]) for i in range(length)]
    else:  # Deletions - all alignment to place them.
        # Diverges from ANARCI 1.3 deliberately. Upstream writes
        # `_numbering[4] = _regions[4]` here, which is CDR2 — discarding the
        # _renumber_h_cdr2 result assigned above — where index 5 (FW3) was
        # evidently meant; _numbering[5] is already _regions[5] from the
        # initialisation, so the intended statement was the no-op below.
        #
        # Evidence for treating it as an upstream bug rather than a
        # convention, measured on 19,920 numbered OAS heavy domains (the
        # branch changes 12 of them, 0.06%, all in CDR2 insertion placement):
        #   * This module's own docstring says "CDRH2 - 52 (inc) 58 (exc) put
        #     insertions on 52". Upstream's line puts them on 53.
        #   * chothia.py and kabat.py keep their _renumber_h_cdr2 result;
        #     only Martin throws it away, and only on this branch.
        #   * anarcii, from the same authors as ANARCI, writes this branch as
        #     `regions[4] = regions[4]` — a self-assignment. It mutates a
        #     single `regions` list, so that is a genuine no-op and its CDR2
        #     renumbering survives. ANARCI keeps `_numbering` and `_regions`
        #     apart, which turns the identical-looking line into an overwrite.
        #     The upstream lineage therefore documents a no-op as the intent,
        #     which is what the line below is.
        #   * Three independent implementations, none of them matching upstream
        #     on a single sequence of the 12:
        #         tool      as-written  corrected  neither
        #         antpack            0          8        4
        #         immunum            0          8        4
        #         anarcii            0         10        2
        #         anarci            12          0        0
        #     "neither" is a whole-alignment disagreement where the tool numbers
        #     different residues entirely, so those bear on neither placement.
        #     immunum needs >=1.3.1, which added Martin.
        #   * ANARCI matches upstream 12 of 12 — but it contains the identical
        #     line, so that is the same bug agreeing with itself, not
        #     independent corroboration.
        _numbering[5] = _regions[5]

    # CDR3
    # Chothia H region 7 (index 6)
    # put insertions onto 100
    if _regions[6] and not cdr_is_bounded(_regions, 6):
        _numbering[6] = list(_regions[6])
    else:
        length = len(_regions[6])
        if length > 36:
            return [], startindex, endindex  # Too many insertions. Do not apply numbering.
        annotations = get_cdr3_annotations(length, scheme="chothia", chain_type="heavy")
        _numbering[6] = [(annotations[i], _regions[6][i][1]) for i in range(length)]

    # Return the full vector and the start and end indices of the numbered region of the sequence
    return gap_missing(_numbering), startindex, endindex


# Light chains
def number_martin_light(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the Martin numbering scheme for light chains

    Rules should be implemented using two strings - the state string and the region string.

    There are 128 states in the HMMs. Treat X as a direct match in Martin scheme, I is an insertion.
    XXXXXXXXXXXXXXXXXXXXXXXXXXXXX IIIIIIX XXXXXXXXXXXXXXXXXXXX XIIIIIIIXXX XXXXXIXXXXXXXIIXXXXXXXXXXXXXXXXXXXXXX XXXXXIIIIXX XXXXXXXXXXXXX
    11111111111111111111111111111 2222222 33333333333333333333 44444444444 5555555555555555555555555555555555555 66666666666 7777777777777


    Regions - (N.B These do not match up with any particular definition of CDR)
     1  -  Simple mapping (treat "I" states as inserts and not own match states)
     2  -  CDRL1 - 30 (inc) to 31 (exc) put insertions on 30
     3  -  Simple mapping (treat "I" states as inserts and not own match states)
     4  -  CDRL2 - 51 (inc) 55 (exc) put insertions on 52
     5  -  Simple mapping (treat "I" states as inserts and not own match states)
     6  -  CDRL3 89 (inc) to 96 (exc) put insertion on 95
     7  -  Simple mapping (treat "I" states as inserts and not own match states)

    Region 2, 3 and 5 are renumbered

    """

    # The Martin and Chothia specification for light chains are very similar. Martin is more explicit in the location of indels
    # but unlike the heavy chain these are additional instead of changes to the Chothia scheme. Thus, Chothia light is implemented
    # as martin light.
    return number_chothia_light(state_vector, sequence)
