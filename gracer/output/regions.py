"""CDR/FWR region boundaries per numbering scheme, and extraction of the
region strings from a numbered domain."""

from __future__ import annotations

from typing import Any

from ..numbering.compact import _CompactNumbering

# CDR/FWR position boundaries (inclusive) per scheme and chain class.
# Insertion positions (e.g. (31, 'A')) belong to whichever region their
# base integer falls in.
_REGION_DEFS: dict[str, dict[str, tuple[int, int]]] = {
    "imgt": {
        "fwr1": (1, 26),
        "cdr1": (27, 38),
        "fwr2": (39, 55),
        "cdr2": (56, 65),
        "fwr3": (66, 104),
        "cdr3": (105, 117),
        "fwr4": (118, 128),
    },
    # Chothia CDRs as bioinf.org.uk/abs/info.html publishes them since its
    # 2021-06-28 revision, which replaced a wider interpretation with a
    # consensus across the Chothia papers. The superseded set is kept below as
    # `chothia_legacy`, because it is what most other tooling still emits.
    "chothia_H": {
        "fwr1": (1, 25),
        "cdr1": (26, 32),
        "fwr2": (33, 51),
        "cdr2": (52, 56),
        "fwr3": (57, 95),
        "cdr3": (96, 101),
        "fwr4": (102, 113),
    },
    "chothia_L": {
        "fwr1": (1, 25),
        "cdr1": (26, 32),
        "fwr2": (33, 49),
        "cdr2": (50, 52),
        "fwr3": (53, 90),
        "cdr3": (91, 96),
        "fwr4": (97, 109),
    },
    # The pre-2021-06-28 bioinf.org.uk interpretation: Al-Lazikani's structural
    # loops for CDR-H1/H2, and the Kabat-coincident spans for CDR-H3 and the
    # whole light chain. Numbering is identical to `chothia` — only the region
    # boundaries differ — so this is a CDR-definition variant, not a new scheme.
    "chothia_legacy_H": {
        "fwr1": (1, 25),
        "cdr1": (26, 32),
        "fwr2": (33, 51),
        "cdr2": (52, 56),
        "fwr3": (57, 94),
        "cdr3": (95, 102),
        "fwr4": (103, 113),
    },
    "chothia_legacy_L": {
        "fwr1": (1, 23),
        "cdr1": (24, 34),
        "fwr2": (35, 49),
        "cdr2": (50, 56),
        "fwr3": (57, 88),
        "cdr3": (89, 97),
        "fwr4": (98, 109),
    },
    "kabat_H": {
        "fwr1": (1, 30),
        "cdr1": (31, 35),
        "fwr2": (36, 49),
        "cdr2": (50, 65),
        "fwr3": (66, 94),
        "cdr3": (95, 102),
        "fwr4": (103, 113),
    },
    "kabat_L": {
        "fwr1": (1, 23),
        "cdr1": (24, 34),
        "fwr2": (35, 49),
        "cdr2": (50, 56),
        "fwr3": (57, 88),
        "cdr3": (89, 97),
        "fwr4": (98, 107),
    },
    # Martin numbering paired with the AbM CDR definitions, which are Martin's
    # own (AbM was Oxford Molecular's antibody-modelling package).
    # bioinf.org.uk lists no "Martin" CDR definition — Martin is a numbering
    # convention and any definition may be paired with it — so AbM is the
    # pairing its author's own tooling implies.
    "martin_H": {
        "fwr1": (1, 25),
        "cdr1": (26, 35),
        "fwr2": (36, 49),
        "cdr2": (50, 58),
        "fwr3": (59, 94),
        "cdr3": (95, 102),
        "fwr4": (103, 113),
    },
    "martin_L": {
        "fwr1": (1, 23),
        "cdr1": (24, 34),
        "fwr2": (35, 49),
        "cdr2": (50, 56),
        "fwr3": (57, 88),
        "cdr3": (89, 97),
        "fwr4": (98, 109),
    },
    "aho": {
        "fwr1": (1, 25),
        "cdr1": (26, 42),
        "fwr2": (43, 57),
        "cdr2": (58, 77),
        "fwr3": (78, 106),
        "cdr3": (107, 138),
        "fwr4": (139, 149),
    },
}

REGION_LABELS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")


# Pre-built pos→label lookup per scheme key — avoids an O(7) scan per position at call time.
_POS_TO_REGION: dict[str, dict[int, str]] = {}
for _key, _rdef in _REGION_DEFS.items():
    _lookup: dict[int, str] = {}
    for _label, (_start, _end) in _rdef.items():
        for _p in range(_start, _end + 1):
            _lookup[_p] = _label
    _POS_TO_REGION[_key] = _lookup

# 256-byte translation table per scheme: index = IMGT position (uint8),
# value = region id 0-6 (index into REGION_LABELS) or 0xff for "no region".
# Used by extract_regions to convert a pos-byte array into a label-id byte
# array via bytes.translate — one C call replaces per-position dict lookups.
_LABEL_ID_BY_LABEL: dict[str, int] = {label: i for i, label in enumerate(REGION_LABELS)}
_POS_TO_LABEL_ID: dict[str, bytes] = {}
for _key, _pos_to_region in _POS_TO_REGION.items():
    _tbl = bytearray(b"\xff" * 256)
    for _pos, _label in _pos_to_region.items():
        _tbl[_pos] = _LABEL_ID_BY_LABEL[_label]
    _POS_TO_LABEL_ID[_key] = bytes(_tbl)


def _region_key(scheme: str, chain_type: str) -> str:
    """The _REGION_DEFS key: IMGT and AHo are chain-agnostic, the other
    schemes split heavy from light (any non-H chain uses the light set)."""
    if scheme in ("imgt", "aho"):
        return scheme
    return f"{scheme}_{'H' if chain_type == 'H' else 'L'}"


def extract_regions(numbering: Any, scheme: str, chain_type: str) -> dict[str, str]:
    """
    Extract FWR/CDR sequences from a numbered domain.

    Returns dict with keys fwr1, cdr1, fwr2, cdr2, fwr3, cdr3, fwr4.
    Gap characters ('-') are excluded. Returns empty dict if no region
    definitions are available for the given scheme/chain_type combination.

    Accepts either the historical list-of-tuples numbering or a
    `_CompactNumbering` view; the compact fast-path skips reification.
    """
    key = _region_key(scheme, chain_type)

    if isinstance(numbering, _CompactNumbering):
        label_tbl = _POS_TO_LABEL_ID.get(key)
        if label_tbl is None:
            return {}
        # One C-level bytes.translate replaces per-position dict lookups.
        label_ids = numbering.pos.tobytes().translate(label_tbl)
        aa_bytes = numbering.aa
        buckets = [bytearray() for _ in REGION_LABELS]
        for lid, aa in zip(label_ids, aa_bytes):
            if aa == 45 or lid == 0xFF:  # gap or no region
                continue
            buckets[lid].append(aa)
        return {label: buckets[i].decode("ascii") for i, label in enumerate(REGION_LABELS)}

    pos_to_region = _POS_TO_REGION.get(key)
    if pos_to_region is None:
        return {}
    buckets_l: dict[str, list[str]] = {label: [] for label in REGION_LABELS}
    for (pos, _ins), aa in numbering:
        if aa == "-":
            continue
        label = pos_to_region.get(pos)
        if label is not None:
            buckets_l[label].append(aa)
    return {label: "".join(aas) for label, aas in buckets_l.items()}
