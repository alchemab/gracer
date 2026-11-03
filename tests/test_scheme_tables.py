"""The scheme tables checked as data, against the schemes' published anchors.

Behaviour on real sequences is pinned elsewhere (the ANARCI snapshots in
test_other_schemes.py, test_scheme_edge_cases.py); these catch a typo in a
table before it reaches a numbering.
"""

import pytest

from gracer.numbering import StateVector
from gracer.numbering.schemes import SCHEMES, number
from gracer.numbering.schemes.tables import Anchored, FromStart, last_position

# Neither the network nor the test database (see conftest.build_database).
pytestmark = pytest.mark.offline

# Conserved residues by IMGT state, and where each scheme puts them: the
# first Cys, the Trp of FR2, the second Cys, and the F/W opening the FR4
# [FW]G.G motif. (Chothia, Kabat and Martin agree outside the CDRs.)
_ANCHORS = (23, 41, 104, 118)
_EXPECTED = {
    ("imgt", "H"): (23, 41, 104, 118),
    ("chothia", "H"): (22, 36, 92, 103),
    ("chothia", "K"): (23, 35, 88, 98),
    ("kabat", "H"): (22, 36, 92, 103),
    ("kabat", "L"): (23, 35, 88, 98),
    ("martin", "H"): (22, 36, 92, 103),
    ("martin", "K"): (23, 35, 88, 98),
    ("aho", "H"): (23, 43, 106, 139),
    ("aho", "B"): (23, 43, 106, 139),
}


def _full_length(insertion_states: frozenset[int]):
    """Every IMGT state matched except the scheme's insertion-only ones, so
    no residue takes an insertion code."""
    sv, seq = [], []
    for state in range(1, 129):
        if state in insertion_states:
            sv.append(((state, "d"), None))
            continue
        sv.append(((state, "m"), len(seq)))
        seq.append("C" if state in (23, 104) else "W" if state in (41, 118) else "A")
    return StateVector.from_pairs(sv), "".join(seq)


@pytest.mark.parametrize("scheme,chain", sorted(_EXPECTED))
def test_conserved_residues_land_on_the_scheme_positions(scheme, chain):
    table = SCHEMES[scheme][chain]
    sv, seq = _full_length(table.insertion_states)
    numbering, _start, _end = number(sv, seq, table)
    residues = dict(numbering)
    for state, pos in zip(_ANCHORS, _EXPECTED[(scheme, chain)]):
        assert residues[(pos, " ")] == ("C" if state in (23, 104) else "W"), (state, pos)


_TABLES = [(chain, t) for by_chain in SCHEMES.values() for chain, t in by_chain.items()]
_IDS = [f"{name}-{chain}" for name, by_chain in SCHEMES.items() for chain in by_chain]


@pytest.mark.parametrize("chain,table", _TABLES, ids=_IDS)
def test_every_rule_spans_a_contiguous_block_holding_its_anchor(chain, table):
    for region in table.regions:
        rule = region.rule
        if isinstance(rule, Anchored):
            positions = sorted(rule.gap_order)
            assert positions == list(range(positions[0], positions[-1] + 1))
            assert rule.insert_at in positions
        elif isinstance(rule, FromStart):
            assert rule.insert_at <= rule.last
            assert rule.gap_first is None or rule.gap_first <= rule.last


@pytest.mark.parametrize("chain,table", _TABLES, ids=_IDS)
def test_rules_cover_the_positions_their_region_maps_to(chain, table):
    """Each relabelled region's base positions include every position the
    state map gives that region, and (AHo aside, where CDRs are wider than
    their states) are exactly those positions."""
    bounds = [r.first_state for r in table.regions] + [129]
    for i, region in enumerate(table.regions):
        if not isinstance(region.rule, Anchored):
            continue
        offset, mapped = table.offsets[i], set()
        for state in range(bounds[i], bounds[i + 1]):
            if table.is_insertion[state]:
                offset -= 1
            else:
                mapped.add(state + offset)
        if table.name == "aho":
            assert mapped <= set(region.rule.gap_order)
        else:
            assert mapped == set(region.rule.gap_order)


def test_derived_offsets_match_the_insertion_states():
    # Chothia heavy: 10 and 31-34 are insertion-only, so FR2 (from IMGT 39)
    # is 5 behind IMGT, as ANARCI's hand-written rels had it.
    assert SCHEMES["chothia"]["H"].offsets.tolist() == [0, -1, -1, -5, -5, -8, -12, -15]
    assert SCHEMES["chothia"]["K"].offsets.tolist() == [0, 0, -6, -6, -13, -16, -20]


@pytest.mark.parametrize(
    "scheme,ends",
    [
        ("imgt", {"H": 128, "A": 128, "G": 128, "D": 128, "K": 127, "L": 127, "B": 127}),
        ("aho", {"H": 149, "A": 149, "G": 149, "D": 149, "K": 148, "L": 148, "B": 148}),
        ("chothia", {"H": 113, "K": 107, "L": 107}),
        ("chothia_legacy", {"H": 113, "K": 107, "L": 107}),
        ("kabat", {"H": 113, "K": 107, "L": 107}),
        ("martin", {"H": 113, "K": 107, "L": 107}),
    ],
)
def test_last_position_is_the_label_of_the_chains_last_state(scheme, ends):
    # Human IGK, IGL and TRB J genes end at IMGT 127, IGH, TRA and TRD at 128.
    state = {"H": 128, "A": 128, "G": 128, "D": 128, "K": 127, "L": 127, "B": 127}
    assert {c: last_position(scheme, c, state[c]) for c in SCHEMES[scheme]} == ends
    assert last_position("kabat", "B", 127) is None
