from typing import Any, cast

from ._base import SchemeParams, _apply_scheme, alphabet, blosum62

_WOLFGUY_HEAVY = SchemeParams(
    state_string="XXXXXXXXXIXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXIXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
    region_string="11111111111111111111111111222222222222223333333333333344444444444444444444555555555555555555555555555555666666666666677777777777",
    region_alphabet="1234567",
    rels={0: 100, 1: 124, 2: 160, 3: 196, 4: 226, 5: 244, 6: 283},
    exclude_deletions=[1, 3, 5],
)

_WOLFGUY_LIGHT = SchemeParams(
    state_string="XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXIXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
    region_string="1111111AAABBBBBBBBBBBBB222222222222222223333333333333334444444444444455555555555666677777777777777777777888888888888899999999999",
    region_alphabet="1AB23456789",
    rels={0: 500, 1: 500, 2: 500, 3: 527, 4: 560, 5: 595, 6: 631, 7: 630, 8: 630, 9: 646, 10: 683},
    exclude_deletions=[1, 3, 5, 7, 9],
)


def number_wolfguy_heavy(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the wolfguy numbering scheme for heavy chains

    The scheme numbers the sequence using different segments so that the numbering tells you
    where in the antibody the sequence is describing.

    XXXXXXXXXIXXXXXXXXXXXXXXXX XXXXXXXXXXXXXX XXXXXXXXXXXXXX XXXXXXXXXXXXXXXXXXIX XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX XXXXXXXXXXX
    11111111111111111111111111 22222222222222 33333333333333 44444444444444444444 555555555555555555555555555555 6666666666666 77777777777'

    Regions - (N.B These do not match up with any particular definition of CDR)
     1  -  Simple mapping (treat "I" states as inserts and not own match states)
     2  -  CDRH1 - 155-199 (inc). Gap symmetrically about 175-176.
     3  -  Simple mapping (treat "I" states as inserts and not own match states)
     4  -  CDRH2 - 251-299 (inc). Gap symmetrically about 271-272, then gap back from 294.
     5  -  Simple mapping (treat "I" states as inserts and not own match states)
     6  -  CDRH3 331,332 and 351-399 (inc). Gap according to the
     7  -  Simple mapping (treat "I" states as inserts and not own match states)

     Start gaps on rhs each time.
    """
    _regions, startindex, endindex = _apply_scheme(state_vector, sequence, _WOLFGUY_HEAVY)

    ###############
    # Renumbering #
    ###############

    _numbering = [_regions[0], [], _regions[2], [], _regions[4], [], _regions[6]]

    # CDRH1
    # Delete symmetrically about 177. Delete right first.
    # May have to change this to reflect where the point of symmetry is
    ordered_deletions = [151]
    for p1, p2 in zip(list(range(152, 176)), list(range(199, 175, -1))):
        ordered_deletions += [p1, p2]
    length = len(_regions[1])
    annotations = sorted(ordered_deletions[:length])
    _numbering[1] = [((annotations[i], " "), _regions[1][i][1]) for i in range(length)]

    # CDRH2
    # Delete symmetrically about 271. Delete right first.
    # Then delete right from 288
    ordered_deletions = [251]
    for p1, p2 in zip(list(range(252, 271)), list(range(290, 271, -1))):
        ordered_deletions += [p1, p2]
    ordered_deletions.append(271)
    ordered_deletions = list(range(299, 290, -1)) + ordered_deletions
    length = len(_regions[3])
    annotations = sorted(ordered_deletions[:length])
    _numbering[3] = [((annotations[i], " "), _regions[3][i][1]) for i in range(length)]

    # CDRH3
    # Delete symmetrically about 374. Delete right first.
    # Scheme changes at length 8
    # Scheme changes at length 12
    ordered_deletions = []
    for p1, p2 in zip(list(range(356, 374)), list(range(391, 373, -1))):
        ordered_deletions += [p1, p2]
    ordered_deletions = [354, 394, 355, 393, 392] + ordered_deletions
    ordered_deletions = (
        [331, 332] + [399, 398, 351, 352, 397, 353, 396, 395] + ordered_deletions
    )
    length = len(_regions[5])

    if length > len(ordered_deletions):
        return [], startindex, endindex  # Too many insertions. Do not apply numbering.
    annotations = sorted(ordered_deletions[:length])
    _numbering[5] = [((annotations[i], " "), _regions[5][i][1]) for i in range(length)]

    # Return the full vector and the start and end indices of the numbered region of the sequence
    return sum(_numbering, []), startindex, endindex


def number_wolfguy_light(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
) -> tuple[list[tuple[tuple[int, str], str]], int | None, int | None]:
    """
    Apply the wolfguy numbering scheme for light chains

    The scheme numbers the sequence using different segments so that the numbering tells you
    where in the antibody the sequence is describing.

    XXXXXXX XXX XXXXXXXXXXXXX XXXXXXXXXXXXXXXXX XXXXXXXXXXXXXXX XXXXXXXXXXXXXX XXXIXXXXXXX XXXX XXXXXXXXXXXXXXXXXXXX XXXXXXXXXXXXX XXXXXXXXXXX
    1111111 AAA BBBBBBBBBBBBB 22222222222222222 333333333333333 44444444444444 55555555555 6666 77777777777777777777 8888888888888 99999999999

    Regions - (N.B These do not match up with any particular definition of CDR)
     1  -  Simple mapping (treat "I" states as inserts and not own match states)
     A  -  Move indels onto 508
     B  -  Simple mapping (treat "I" states as inserts and not own match states)
     2  -  CDRL1 - 551-599 (inc). Assign via the matching consensus sequence and length.
     3  -  Simple mapping (treat "I" states as inserts and not own match states)
     4  -  CDRL2 - 651-699 (inc). Gap about 673 then right from 694
     5  -  Simple mapping (treat "I" states as inserts and not own match states)
     6  -  Move indels onto 713 and 714
     7  -  Simple mapping (treat "I" states as inserts and not own match states)
     8  -  CDRL3 751-799 (inc). Gap symmetrically about 374-375
     9  -  Simple mapping (treat "I" states as inserts and not own match states)

    """
    _regions, startindex, endindex = _apply_scheme(state_vector, sequence, _WOLFGUY_LIGHT)

    ###############
    # Renumbering #
    ###############

    _numbering = [
        _regions[0],
        [],
        _regions[2],
        [],
        _regions[4],
        [],
        _regions[6],
        [],
        _regions[8],
        [],
        _regions[10],
    ]

    # Gaps in the first section go 508 instead of the imgt 510 equivalent
    length = len(_regions[1])
    _sect1_ann: list[tuple[int, str]] = sorted(
        [(510, " "), (509, " "), (508, " ")][:length]
        + [(508, a) for a in alphabet[: max(0, length - 3)]]
    )
    _numbering[1] = [(_sect1_ann[i], _regions[1][i][1]) for i in range(length)]

    # CDRL1
    # Number by predicting the canonical
    length = len(_regions[3])
    _l1_ann: list[int] = _get_wolfguy_L1(_regions[3], length)
    _numbering[3] = [((_l1_ann[i], " "), _regions[3][i][1]) for i in range(length)]

    # CDRL2
    # Delete about 673. Finally delete right from 694. Maintain 651 as the last deletion
    ordered_deletions = []
    for p1, p2 in zip(list(range(652, 673)), list(range(694, 672, -1))):
        ordered_deletions += [p2, p1]
    ordered_deletions = [651] + list(range(699, 694, -1)) + ordered_deletions + [673]

    length = len(_regions[5])
    _l2_ann: list[int] = sorted(ordered_deletions[:length])
    _numbering[5] = [((_l2_ann[i], " "), _regions[5][i][1]) for i in range(length)]

    # The placement of the indel in wolfguy is different to that in imgt
    length = len(_regions[7])
    insertions = max(0, length - 4)
    _fw3b_ann: list[tuple[int, str]] = [(711, " "), (712, " "), (713, " "), (714, " ")][:length] + [
        (714, a) for a in alphabet[:insertions]
    ]
    _numbering[7] = [(_fw3b_ann[i], _regions[7][i][1]) for i in range(length)]

    # CDRL3
    # Delete symmetrically about 775. Delete right first. Finally delete 798 and 799
    ordered_deletions = []
    for p1, p2 in zip(list(range(751, 775)), list(range(799, 775, -1))):
        ordered_deletions += [p1, p2]
    ordered_deletions.append(775)

    length = len(_regions[9])
    if length > len(ordered_deletions):
        return [], startindex, endindex  # Too many insertions. Do not apply numbering.
    _l3_ann: list[int] = sorted(ordered_deletions[:length])
    _numbering[9] = [((_l3_ann[i], " "), _regions[9][i][1]) for i in range(length)]

    # Return the full vector and the start and end indices of the numbered region of the sequence
    return sum(_numbering, []), startindex, endindex


def _get_wolfguy_L1(seq: list[tuple[tuple[int, str], str]], length: int) -> list[int]:
    """
    Wolfguy's L1 annotation is based on recognising the length and the sequence pattern defined
    by a set of rules. If the length has not been characterised, we number symmetrically about the
    middle of the loop.
    """

    # These are the annotations for different lengths of L1 according to the wolfguy definitions.
    L1_sequences: dict[int, list[list[Any]]] = {
        9: [["9", "XXXXXXXXX", [551, 552, 554, 556, 563, 572, 597, 598, 599]]],
        10: [["10", "XXXXXXXXXX", [551, 552, 553, 556, 561, 562, 571, 597, 598, 599]]],
        11: [
            [
                "11a",
                "RASQDISSYLA",
                [551, 552, 553, 556, 561, 562, 571, 596, 597, 598, 599],
            ],
            [
                "11b",
                "GGNNIGSKSVH",
                [551, 552, 554, 556, 561, 562, 571, 572, 597, 598, 599],
            ],
            [
                "11b.2",
                "SGDQLPKKYAY",
                [551, 552, 554, 556, 561, 562, 571, 572, 597, 598, 599],
            ],
        ],
        12: [
            [
                "12a",
                "TLSSQHSTYTIE",
                [551, 552, 553, 554, 555, 556, 561, 563, 572, 597, 598, 599],
            ],
            [
                "12b",
                "TASSSVSSSYLH",
                [551, 552, 553, 556, 561, 562, 571, 595, 596, 597, 598, 599],
            ],
            [
                "12c",
                "RASQSVxNNYLA",
                [551, 552, 553, 556, 561, 562, 571, 581, 596, 597, 598, 599],
            ],
            [
                "12d",
                "rSShSIrSrrVh",
                [551, 552, 553, 556, 561, 562, 571, 581, 596, 597, 598, 599],
            ],
        ],
        13: [
            [
                "13a",
                "SGSSSNIGNNYVS",
                [551, 552, 554, 555, 556, 557, 561, 562, 571, 572, 597, 598, 599],
            ],
            [
                "13b",
                "TRSSGSLANYYVQ",
                [551, 552, 553, 554, 556, 561, 562, 563, 571, 572, 597, 598, 599],
            ],
        ],
        14: [
            [
                "14a",
                "RSSTGAVTTSNYAN",
                [551, 552, 553, 554, 555, 561, 562, 563, 564, 571, 572, 597, 598, 599],
            ],
            [
                "14b",
                "TGTSSDVGGYNYVS",
                [551, 552, 554, 555, 556, 557, 561, 562, 571, 572, 596, 597, 598, 599],
            ],
        ],
        15: [
            [
                "15",
                "XXXXXXXXXXXXXXX",
                [
                    551,
                    552,
                    553,
                    556,
                    561,
                    562,
                    563,
                    581,
                    582,
                    594,
                    595,
                    596,
                    597,
                    598,
                    599,
                ],
            ]
        ],
        16: [
            [
                "16",
                "XXXXXXXXXXXXXXXX",
                [
                    551,
                    552,
                    553,
                    556,
                    561,
                    562,
                    563,
                    581,
                    582,
                    583,
                    594,
                    595,
                    596,
                    597,
                    598,
                    599,
                ],
            ]
        ],
        17: [
            [
                "17",
                "XXXXXXXXXXXXXXXXX",
                [
                    551,
                    552,
                    553,
                    556,
                    561,
                    562,
                    563,
                    581,
                    582,
                    583,
                    584,
                    594,
                    595,
                    596,
                    597,
                    598,
                    599,
                ],
            ]
        ],
    }

    if length in L1_sequences:  # Use the pre-defined motif
        # Find the maximum scoring canonical form for this length.
        best_canonical: list[Any] | None = None
        best_score = -10000
        for canonical in L1_sequences[length]:
            sub_score = 0
            for i in range(length):
                try:
                    sub_score += blosum62[(seq[i][1].upper(), canonical[1][i].upper())]
                except KeyError:
                    sub_score += blosum62[(canonical[1][i].upper(), seq[i][1].upper())]
            if sub_score > best_score:
                best_canonical = canonical
                best_score = sub_score

        # return the annotations
        assert best_canonical is not None
        return cast(list[int], best_canonical[2])
    else:  # Use a symmetric numbering about the anchors.
        ordered_deletions = []
        for p1, p2 in zip(list(range(551, 575)), list(range(599, 575, -1))):
            ordered_deletions += [p2, p1]
        ordered_deletions.append(575)
        return sorted(ordered_deletions[:length])
