"""The per-scheme FWR/CDR region boundaries are a published interface.

`_REGION_DEFS` decides every `*_aa` region string GRACER emits, and §S3 of the
manuscript tabulates it. Nothing else in the suite pins it, so a boundary could
be edited — or silently moved by the `martin`/`chothia` aliasing — without a
single test failing while every region string in the AIRR output shifted.

These tests are deliberately literal. A failure here is not necessarily a bug:
it means a documented boundary changed, and §S3, the Table 2 footnote and
Supplementary Table S3 need changing with it.
"""
from __future__ import annotations

import pytest

from gracer.annotation.output import (
    _POS_TO_LABEL_ID,
    _POS_TO_REGION,
    _REGION_DEFS,
    REGION_LABELS,
    extract_regions,
)

# Transcribed from Supplementary Table S3. Provenance is in §S3: `chothia` is
# the bioinf.org.uk consensus published since its 2021-06-28 revision,
# `chothia_legacy` the wider interpretation that revision superseded, and `martin`
# the AbM definitions.
EXPECTED: dict[str, dict[str, tuple[int, int]]] = {
    "imgt": {
        "fwr1": (1, 26), "cdr1": (27, 38), "fwr2": (39, 55), "cdr2": (56, 65),
        "fwr3": (66, 104), "cdr3": (105, 117), "fwr4": (118, 128),
    },
    "chothia_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51), "cdr2": (52, 56),
        "fwr3": (57, 95), "cdr3": (96, 101), "fwr4": (102, 113),
    },
    "chothia_L": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 49), "cdr2": (50, 52),
        "fwr3": (53, 90), "cdr3": (91, 96), "fwr4": (97, 109),
    },
    "chothia_legacy_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51), "cdr2": (52, 56),
        "fwr3": (57, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "chothia_legacy_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49), "cdr2": (50, 56),
        "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 109),
    },
    "kabat_H": {
        "fwr1": (1, 30), "cdr1": (31, 35), "fwr2": (36, 49), "cdr2": (50, 65),
        "fwr3": (66, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "kabat_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49), "cdr2": (50, 56),
        "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 107),
    },
    "martin_H": {
        "fwr1": (1, 25), "cdr1": (26, 35), "fwr2": (36, 49), "cdr2": (50, 58),
        "fwr3": (59, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "martin_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49), "cdr2": (50, 56),
        "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 109),
    },
    "aho": {
        "fwr1": (1, 25), "cdr1": (26, 42), "fwr2": (43, 57), "cdr2": (58, 77),
        "fwr3": (78, 106), "cdr3": (107, 138), "fwr4": (139, 149),
    },
}

# bioinf.org.uk/abs/info.html, "CDR definitions" table. The AbM column is what
# `martin` implements; the Chothia column is what `chothia` implements; the set
# that page's 2021-06-28 changelog records as superseded is `chothia_legacy`.
BIOINF_CHOTHIA = {"H": {"cdr1": (26, 32), "cdr2": (52, 56), "cdr3": (96, 101)},
                  "L": {"cdr1": (26, 32), "cdr2": (50, 52), "cdr3": (91, 96)}}
BIOINF_ABM     = {"H": {"cdr1": (26, 35), "cdr2": (50, 58), "cdr3": (95, 102)},
                  "L": {"cdr1": (24, 34), "cdr2": (50, 56), "cdr3": (89, 97)}}
BIOINF_PRE2021 = {"H": {"cdr1": (26, 32), "cdr2": (52, 56), "cdr3": (95, 102)},
                  "L": {"cdr1": (24, 34), "cdr2": (50, 56), "cdr3": (89, 97)}}


class TestBoundariesArePinned:
    def test_every_documented_scheme_key_is_present(self):
        assert set(_REGION_DEFS) == set(EXPECTED)

    @pytest.mark.parametrize("key", sorted(EXPECTED))
    def test_boundaries_match_supplementary_table_s3(self, key):
        assert _REGION_DEFS[key] == EXPECTED[key]


class TestTableIsStructurallySound:
    @pytest.mark.parametrize("key", sorted(EXPECTED))
    def test_exactly_the_seven_airr_regions(self, key):
        assert set(_REGION_DEFS[key]) == set(REGION_LABELS)

    @pytest.mark.parametrize("key", sorted(EXPECTED))
    def test_regions_are_contiguous_and_ordered(self, key):
        """No gap and no overlap: region n ends where region n+1 begins, minus one.

        A gap would silently drop residues from every region string; an overlap
        would assign one residue to two regions, and which one won would depend
        on dict order in the _POS_TO_REGION precompute.
        """
        spans = [_REGION_DEFS[key][label] for label in REGION_LABELS]
        for (start, end) in spans:
            assert start <= end, f"{key}: inverted span {(start, end)}"
        for (_, end), (next_start, _) in zip(spans, spans[1:]):
            assert next_start == end + 1, f"{key}: {end} -> {next_start} is not contiguous"

    @pytest.mark.parametrize("key", sorted(EXPECTED))
    def test_numbering_starts_at_one(self, key):
        assert _REGION_DEFS[key]["fwr1"][0] == 1


class TestDerivedLookupsAgreeWithTheTable:
    """The two precomputed lookups are caches of _REGION_DEFS, built at import.

    They are what `extract_regions` actually reads, so a table edit that failed
    to propagate would leave the tests above green and the output wrong.
    """

    @pytest.mark.parametrize("key", sorted(EXPECTED))
    def test_pos_to_region_covers_exactly_the_defined_positions(self, key):
        expected = {
            pos: label
            for label, (start, end) in _REGION_DEFS[key].items()
            for pos in range(start, end + 1)
        }
        assert _POS_TO_REGION[key] == expected

    @pytest.mark.parametrize("key", sorted(EXPECTED))
    def test_label_id_byte_table_agrees(self, key):
        table = _POS_TO_LABEL_ID[key]
        assert len(table) == 256
        for pos, label in _POS_TO_REGION[key].items():
            if pos < 256:
                assert table[pos] == REGION_LABELS.index(label)
        # Positions past the scheme's last region must be "no region" (0xff),
        # otherwise a stray high position would be folded into fwr1 (id 0).
        last = max(_POS_TO_REGION[key])
        for pos in range(last + 1, 256):
            assert table[pos] == 0xFF, f"{key}: position {pos} maps to {table[pos]}"


class TestPairingsMatchTheirPublishedSource:
    """Each non-IMGT key implements a *named* definition from bioinf.org.uk.

    `martin` used to alias `chothia`, which silently produced Chothia spans on
    the heavy chain and AbM spans on the light — a hybrid nobody chose. The
    keys are now independent dicts, so this checks each against its source.
    """

    @pytest.mark.parametrize("chain", ["H", "L"])
    def test_chothia_is_the_current_bioinf_consensus(self, chain):
        got = {r: _REGION_DEFS[f"chothia_{chain}"][r] for r in ("cdr1", "cdr2", "cdr3")}
        assert got == BIOINF_CHOTHIA[chain]

    @pytest.mark.parametrize("chain", ["H", "L"])
    def test_chothia_legacy_is_the_superseded_interpretation(self, chain):
        got = {r: _REGION_DEFS[f"chothia_legacy_{chain}"][r] for r in ("cdr1", "cdr2", "cdr3")}
        assert got == BIOINF_PRE2021[chain]

    @pytest.mark.parametrize("chain", ["H", "L"])
    def test_martin_is_abm(self, chain):
        got = {r: _REGION_DEFS[f"martin_{chain}"][r] for r in ("cdr1", "cdr2", "cdr3")}
        assert got == BIOINF_ABM[chain]

    @pytest.mark.parametrize("chain", ["H", "L"])
    def test_no_key_shares_a_dict_with_another(self, chain):
        """Independent objects: editing one definition must not move another."""
        keys = [f"chothia_{chain}", f"chothia_legacy_{chain}",
                f"martin_{chain}", f"kabat_{chain}"]
        ids = [id(_REGION_DEFS[k]) for k in keys]
        assert len(set(ids)) == len(ids), "two scheme keys share one dict"

    def test_chothia_and_chothia_legacy_actually_differ(self):
        """If these ever coincide, one of them is pointless — fail loudly."""
        for chain in ("H", "L"):
            assert _REGION_DEFS[f"chothia_{chain}"] != _REGION_DEFS[f"chothia_legacy_{chain}"]


class TestExtractRegionsHonoursTheBoundaries:
    """End-to-end: the key-selection rule plus the table produce the right split."""

    @pytest.mark.parametrize(
        "scheme,chain_type,key",
        [
            ("imgt", "H", "imgt"), ("imgt", "K", "imgt"),
            ("aho", "H", "aho"),
            ("chothia", "H", "chothia_H"), ("chothia", "K", "chothia_L"),
            ("chothia", "L", "chothia_L"),
            ("kabat", "H", "kabat_H"), ("kabat", "L", "kabat_L"),
            ("martin", "H", "martin_H"), ("martin", "K", "martin_L"),
            ("chothia_legacy", "H", "chothia_legacy_H"),
            ("chothia_legacy", "K", "chothia_legacy_L"),
            ("chothia_legacy", "L", "chothia_legacy_L"),
        ],
    )
    def test_each_residue_lands_in_the_region_its_position_defines(
        self, scheme, chain_type, key
    ):
        # One residue at every defined position, so each region must come back
        # with exactly as many residues as its span is wide.
        numbering = [((pos, " "), "A") for pos in sorted(_POS_TO_REGION[key])]
        regions = extract_regions(numbering, scheme, chain_type)
        for label, (start, end) in _REGION_DEFS[key].items():
            assert len(regions[label]) == end - start + 1, label

    def test_gaps_are_excluded_but_do_not_shift_the_split(self):
        key = "imgt"
        numbering = [
            ((pos, " "), "-" if pos % 2 else "A") for pos in sorted(_POS_TO_REGION[key])
        ]
        regions = extract_regions(numbering, "imgt", "H")
        for label, (start, end) in _REGION_DEFS[key].items():
            expected = sum(1 for pos in range(start, end + 1) if pos % 2 == 0)
            assert len(regions[label]) == expected, label

    def test_an_unknown_scheme_yields_no_regions(self):
        numbering = [((1, " "), "A")]
        assert extract_regions(numbering, "wolfguy", "H") == {}
