# Derived from ANARCI. See LICENSE.ANARCI.
from collections.abc import Sequence

from ._base import SchemeParams, _apply_scheme, gap_missing, alphabet, _MAX_INS_LETTERS

_AHO = SchemeParams(
    state_string="XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
    region_string="BBBBBBBBBBCCCCCCCCCCCCCCDDDDDDDDDDDDDDDDEEEEEEEEEEEEEEEFFFFFFFFFFFFFFFFFFFFHHHHHHHHHHHHHHHHIIIIIIIIIIIIIJJJJJJJJJJJJJKKKKKKKKKKK",
    region_alphabet="ABCDEFGHIJK",
    rels={0: 0, 1: 0, 2: 0, 3: 0, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 21},
    exclude_deletions=[1, 3, 4, 5, 7, 9],
)


def _annotate_aho_region(
    residues: list[tuple[tuple[int, str], str]],
    ordered_deletions: Sequence[int],
    max_len: int,
    insert_pos: int,
) -> list[tuple[tuple[int, str], str]] | None:
    """
    Annotate an Aho CDR/FW region: gap ordered_deletions and place insertions at insert_pos.
    Returns annotated list, or None when insertions exceed _MAX_INS_LETTERS.
    """
    length = len(residues)
    annotations = [
        (i, " ") for i in sorted(ordered_deletions[max(max_len - length, 0) :])
    ]
    insertions = max(length - max_len, 0)
    if insertions > _MAX_INS_LETTERS:
        return None
    if insertions > 0:
        insertat = annotations.index((insert_pos, " ")) + 1
        annotations = (
            annotations[:insertat]
            + [(insert_pos, alphabet[a]) for a in range(insertions)]
            + annotations[insertat:]
        )
    return [(annotations[i], residues[i][1]) for i in range(length)]


def number_aho(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
    chain_type: str | None,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the Aho numbering scheme

    Rules should be implemented using two strings - the state string and the region string.

    There are 128 states in the HMMs. Treat X as a direct match in IMGT scheme, I is an insertion. (All X's for IMGT)

    XXXXXXX XXX XXXXXXXXXXXXXX XXXXXXXXXXXXXXXX XXXXXXXXXXXXXXX XXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXXXXX XXXXXXXXXXXXX XXXXXXXXXXXXX XXXXXXXXXXX
    AAAAAAA BBB CCCCCCCCCCCCCC DDDDDDDDDDDDDDDD EEEEEEEEEEEEEEE FFFFFFFFFFFFFFFFFFFF HHHHHHHHHHHHHHHH IIIIIIIIIIIII JJJJJJJJJJJJJ KKKKKKKKKKK


    Regions - (N.B These do not match up with any particular definition of CDR)
    A. EMPTY (now included in B)
    B. 1-10 inclusive. Indel occurs at 8
    C. 11-24 inclusive.
    D. 25-42 inclusive (deletion surround 28) 32-42 inclusive (deletions surround 36)
    E. 43-57 inclusive
    F. 58-77 inclusive (deletions surround 63). Alpha chains have deletions at 74,75
    G. EMPTY (now included in H)
    H. 78-93 inclusive  gaps on 86 then 85, insertions on 85 linearly
    I. 94-106 inclusive
    J. 107-138 inclusive gaps on 123 symetrically.
    K. 139-149 inclusive.

    """

    if chain_type is None:
        raise ValueError("chain_type is required for AHo numbering")

    _regions, startindex, endindex = _apply_scheme(state_vector, sequence, _AHO)

    ###############
    # Renumbering #
    ###############

    _numbering = [
        _regions[0],
        _regions[1],
        _regions[2],
        [],
        _regions[4],
        [],
        _regions[6],
        [],
        _regions[8],
        _regions[9],
        _regions[10],
    ]

    ##################################
    # Move the indel in fw 1 onto 8  #
    ##################################

    # Place indels on 8
    # Find the first recognised residue and change the expected length of the stretch given the starting point.
    # This prevents n terminal deletions being placed at 8 incorrectly.
    length = len(_regions[1])
    if length > 0:
        start = _regions[1][0][0][0]
        stretch_len = 10 - (start - 1)
        if length > stretch_len:  # Insertions are present. Place on 8
            annotations = (
                [(_, " ") for _ in range(start, 9)]
                + [(8, alphabet[_]) for _ in range(length - stretch_len)]
                + [(9, " "), (10, " ")]
            )
        else:
            _fw1_gaps: list[tuple[int, str]] = [(8, " ")] + [
                (_, " ") for _ in range(start, 11) if _ != 8
            ]
            annotations = sorted(_fw1_gaps[max(stretch_len - length, 0) :])
        _numbering[1] = [(annotations[i], _regions[1][i][1]) for i in range(length)]

    #########
    # CDR 1 # - divided in two parts in the Aho scheme.
    ######### - gaps at 28 depending on the chain type.

    # "VH domains, as well as the majority of the VA domains, have a one-residue gap in position 28, VK and VB domains a two-residue
    # gap in position 27 and 28."

    # We use the link below as the reference for the scheme.
    # https://www.bioc.uzh.ch/plueckthun/antibody/Numbering/Alignment.html

    # Some of the header lines in these images are offset by one (VH)! The gaps really are centered at 28 and 36
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VK.html
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VL.html
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VH.html
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VA.html
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VB.html
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VG.html
    # https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VD.html

    # We gap the CDR1 in a heuristic way using the gaps.
    # This means that CDR1 gapping will not always be correct. For example if one grafts a Kappa CDR1 loop onto a Lambda framework
    # the gapping patter might now be incorrect.
    # Not a fan of being so prescriptive.

    # The CDR1 region included here ranges from AHo 25 to AHo 42 inclusive

    # The order in which the two loops are gapped is dependent on the chain type (see alignments in URLs above).
    # Not all lengths are defined as not all lengths were crystallised in 2001 (or today). Where no example of the length was
    # available the rule followed is to continue gapping the C terminal 'loop', then the N terminal 'loop', then 31 then the fw.
    # In all cases I have commented where the gapping is undefined. Note that for alpha chains the gapping rules are inconsistent.

    _L = 28, 36, 35, 37, 34, 38, 27, 29, 33, 39, 32, 40, 26, 30, 25, 31, 41, 42
    #                           |-> undefined by AHo. Gapping C terminal loop then N terminal then 31, then fw.
    _K = 28, 27, 36, 35, 37, 34, 38, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42
    #                                 |-> undefined by AHo. Gapping C terminal loop then N terminal then fw.
    _H = 28, 36, 35, 37, 34, 38, 27, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42
    #                        |-> undefined by AHo. Gapping C terminal loop then N terminal then fw.
    #                            N.B. The header on the alignment image for PDB_VH is offset by 1!
    _A = 28, 36, 35, 37, 34, 38, 33, 39, 27, 32, 40, 29, 26, 30, 25, 31, 41, 42
    #                              |-> undefined by AHo. Gapping C terminal loop then N terminal then fw.
    #                            N.B The gapping is inconsistent for alpha chains. I follow the paper's statement that most VA have
    #                                one gap at 28 and remove 28 and 27 before removing 40.
    _B = 28, 36, 35, 37, 34, 38, 33, 39, 27, 32, 40, 29, 26, 30, 25, 31, 41, 42
    #                              |-> undefined by AHo. Gapping C terminal loop then N terminal then 31, then fw.
    _D = 28, 36, 35, 37, 34, 38, 27, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42
    #                         |-> undefined by AHo. Gapping C terminal loop then N terminal then 31, then fw.
    #                         N.B only two sequence patterns available.
    _G = 28, 36, 35, 37, 34, 38, 27, 33, 39, 32, 40, 29, 26, 30, 25, 31, 41, 42
    #                         |-> undefined by AHo. Gapping C terminal loop then N terminal then 31, then fw.
    #                         N.B only one sequence patterns available. Delta copied.

    _cdr1_gap_dict = {"L": _L, "K": _K, "H": _H, "A": _A, "B": _B, "D": _D, "G": _G}

    _cdr1 = _annotate_aho_region(_regions[3], _cdr1_gap_dict[chain_type], 18, 36)
    if _cdr1 is None:
        return [], startindex, endindex
    _numbering[3] = _cdr1

    #########
    # CDR 2 #
    #########
    # Gaps are placed symetically at 63.
    # For VA a second gap is placed at 74 and 75 according to the text in the paper. However, all the reference sequences show a
    # gap at 73 and 74 see:
    #      https://www.bioc.uzh.ch/plueckthun/antibody/Sequences/Rearranged/PDB_VA.html
    # and
    #      https://www.bioc.uzh.ch/plueckthun/antibody/Numbering/Alignment.html
    # Either I am mis-interpreting the text in the paper or there is something a little inconsistent here...
    # Given that *all* the numbered examples show the VA gap at 73 and 74 on the AAAAA website I have decided to implement this.
    #

    # This region describes 58 to 77 inclusive

    if chain_type == "A":
        ordered_deletions = [
            74,
            73,
            63,
            62,
            64,
            61,
            65,
            60,
            66,
            59,
            67,
            58,
            68,
            69,
            70,
            71,
            72,
            75,
            76,
            77,
        ]
    else:
        ordered_deletions = [
            63,
            62,
            64,
            61,
            65,
            60,
            66,
            59,
            67,
            58,
            68,
            69,
            70,
            71,
            72,
            73,
            74,
            75,
            76,
            77,
        ]

    _cdr2 = _annotate_aho_region(_regions[5], ordered_deletions, 20, 63)
    if _cdr2 is None:
        return [], startindex, endindex
    _numbering[5] = _cdr2

    #########
    # FW3   ############################################
    # Move deletions onto 86 then 85. Insertions on 85 #
    ####################################################
    ordered_deletions = [86, 85, 87, 84, 88, 83, 89, 82, 90, 81, 91, 80, 92, 79, 93, 78]
    _fw3 = _annotate_aho_region(_regions[7], ordered_deletions, 16, 85)
    if _fw3 is None:
        return [], startindex, endindex
    _numbering[7] = _fw3

    #########
    # CDR 3 #
    #########
    # Deletions on 123.
    # Point of the Aho scheme is that they have accounted for all possible positions.
    # Assumption is that no more insertions will occur....
    # We'll put insertions on 123 linearly.(i.e.ABCDEF...) if they ever do.

    ordered_deletions = [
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
    ]
    _cdr3 = _annotate_aho_region(_regions[9], ordered_deletions, 32, 123)
    if _cdr3 is None:
        return [], startindex, endindex
    _numbering[9] = _cdr3

    # AHo includes one extra position than IMGT in what it considers the variable domain for light chains.
    # If the last state is 148 and there is at least one more residue left, then add the residue to the numbering.
    numbering = gap_missing(_numbering)
    if len(numbering) > 0:
        if (
            endindex is not None
            and numbering[-1][0] == (148, " ")
            and numbering[-1][1] != "-"
            and endindex + 1 < len(sequence)
        ):
            numbering.append(((149, " "), sequence[endindex + 1]))
            endindex += 1

    return numbering, startindex, endindex
