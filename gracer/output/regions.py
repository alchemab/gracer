"""CDR/FWR region boundaries per numbering scheme, and extraction of the
region strings from a numbered domain."""

from __future__ import annotations

from typing import Any

from ..numbering.compact import GAP_BYTE, _CompactNumbering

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
    # TRG J genes with a 12-residue FR4 reach IMGT 129 (tables.IMGT_TRG).
    "imgt_G": {
        "fwr1": (1, 26),
        "cdr1": (27, 38),
        "fwr2": (39, 55),
        "cdr2": (56, 65),
        "fwr3": (66, 104),
        "cdr3": (105, 117),
        "fwr4": (118, 129),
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
        "fwr4": (97, 108),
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
        "fwr4": (98, 108),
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
        "fwr4": (98, 108),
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
    # Contact (MacCallum, Martin & Thornton 1996), as bioinf.org.uk/abs/info.html
    # tabulates it, in Chothia numbering. A definition only: no scheme numbers
    # with it. Chothia rather than Kabat numbering because Kabat places long
    # CDR-L1 insertions at 27A-F, outside the published L30-L36, where Chothia
    # places them at 30A-F, inside it. CDR-H1 is H30-H35 here, H30-H35B in
    # Kabat numbering: the same residues.
    "contact_H": {
        "fwr1": (1, 29),
        "cdr1": (30, 35),
        "fwr2": (36, 46),
        "cdr2": (47, 58),
        "fwr3": (59, 92),
        "cdr3": (93, 101),
        "fwr4": (102, 113),
    },
    "contact_L": {
        "fwr1": (1, 29),
        "cdr1": (30, 36),
        "fwr2": (37, 45),
        "cdr2": (46, 55),
        "fwr3": (56, 88),
        "cdr3": (89, 96),
        "fwr4": (97, 108),
    },
    # North, Lehmann & Dunbrack (2011), in IMGT numbering. A definition only.
    # Every boundary is a framework anchor (Methods, "Defining CDRs"): CDR1 and
    # CDR3 start after the disulfide Cys and end before the conserved Trp of
    # W[VIF][RK][QK] / W[YFLV][QL][QEH] and the W/F of WGXG / FG[X]G; CDR2
    # starts opposite the end of CDR1, H2 ends before the conserved Tyr, and L2
    # runs three residues longer (Kabat H23-H35B, H50-H58, H93-H102 and L24-L34,
    # L49-L56, L89-L97). IMGT places insertions only inside its CDRs, which these
    # spans contain, so the anchors are fixed IMGT positions at any loop length.
    "north_H": {
        "fwr1": (1, 23),
        "cdr1": (24, 40),
        "fwr2": (41, 54),
        "cdr2": (55, 66),
        "fwr3": (67, 104),
        "cdr3": (105, 117),
        "fwr4": (118, 128),
    },
    "north_L": {
        "fwr1": (1, 23),
        "cdr1": (24, 40),
        "fwr2": (41, 54),
        "cdr2": (55, 69),
        "fwr3": (70, 104),
        "cdr3": (105, 117),
        "fwr4": (118, 128),
    },
}

REGION_LABELS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")

# The CDR definitions a run can choose independently of its numbering scheme
# (``cdr_definition``): each one's native numbering scheme, the one its
# boundaries are published in, and its _REGION_DEFS key prefix. Boundaries in
# Kabat or Chothia positions are not fixed IMGT ranges, since each scheme puts
# a longer loop's insertions somewhere else (Kabat CDR-H1 grows at 35A/B,
# Chothia's at 31A/B). So a domain is numbered a second time, under the native
# scheme, and its regions are read from that numbering: same residues,
# different labels.
CDR_DEFINITIONS: dict[str, tuple[str, str]] = {
    "imgt": ("imgt", "imgt"),
    "kabat": ("kabat", "kabat"),
    "chothia": ("chothia", "chothia"),
    "chothia_legacy": ("chothia", "chothia_legacy"),
    "abm": ("martin", "martin"),
    "contact": ("chothia", "contact"),
    "north": ("imgt", "north"),
}

# The definition each scheme's own regions follow. AHo's has no name.
SCHEME_CDR_DEFINITION: dict[str, str] = {
    "imgt": "imgt",
    "kabat": "kabat",
    "chothia": "chothia",
    "chothia_legacy": "chothia_legacy",
    "martin": "abm",
}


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
    """The _REGION_DEFS key: IMGT and AHo are chain-agnostic but for IMGT's
    TRG, whose FWR4 can reach 129; the other schemes (and the Contact and
    North definitions) split heavy from light (any non-H chain uses the light
    set)."""
    if scheme == "imgt" and chain_type == "G":
        return "imgt_G"
    if scheme in ("imgt", "aho"):
        return scheme
    return f"{scheme}_{'H' if chain_type == 'H' else 'L'}"


def region_bounds(scheme: str, chain_type: str) -> dict[str, tuple[int, int]] | None:
    """Each region's (first, last) position in *scheme* for *chain_type*, or
    None when gracer has no boundaries for that pair."""
    return _REGION_DEFS.get(_region_key(scheme, chain_type))


# The position IMGT 128, the last FWR4 state, takes in each scheme. No scheme
# has an FWR4 insertion, so IMGT 128 - k is this position - k. Kabat's light
# FR4 region still ends at 107: L108 is where the constant region begins.
_IMGT_128_AT = {"imgt": 128, "aho": 149, "H": 113, "L": 108}

# The IMGT position of a J germline's last residue, for a domain with neither
# a J call nor its species' usual J end (germline.usual_j_end; an IgBLAST
# domain, say): IGK, IGL and TRB J genes end at 127, IGH, TRA and TRD at 128.
_J_END_BY_CHAIN = {"K": 127, "L": 127, "B": 127}


# The junction's anchors in each scheme: the second conserved Cys (IMGT 104)
# and the J motif's Trp/Phe (IMGT 118). No scheme inserts at either, so they
# are fixed positions, and the junction they bound is the same residues under
# every scheme and CDR definition, as AIRR defines it.
_JUNCTION_ANCHORS = {"imgt": (104, 118), "aho": (106, 139), "H": (92, 103), "L": (88, 98)}
_SCHEMES_WITH_ANCHORS = frozenset({"imgt", "aho", "kabat", "chothia", "chothia_legacy", "martin"})


def junction_anchors(scheme: str, chain_type: str) -> tuple[int, int] | None:
    """The positions, in *scheme*, of the junction's Cys and Trp/Phe anchors;
    None for a scheme without them."""
    key = scheme if scheme in ("imgt", "aho") else ("H" if chain_type == "H" else "L")
    return _JUNCTION_ANCHORS.get(key) if scheme in _SCHEMES_WITH_ANCHORS else None


def fwr4_last_position(scheme: str, chain_type: str, j_imgt_end: int | None = None) -> int:
    """The position, in *scheme*, of a complete domain's last FWR4 residue: its
    J germline's last residue (*j_imgt_end*, an IMGT position, or the locus's
    usual one when None)."""
    if j_imgt_end is None:
        j_imgt_end = _J_END_BY_CHAIN.get(chain_type, 128)
    key = scheme if scheme in ("imgt", "aho") else ("H" if chain_type == "H" else "L")
    return _IMGT_128_AT[key] - (128 - j_imgt_end)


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
        gap = GAP_BYTE  # a local: this loop runs per residue
        for lid, aa in zip(label_ids, aa_bytes):
            if aa == gap or lid == 0xFF:  # gap or no region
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
