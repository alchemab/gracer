"""
Output formatters: AIRR TSV writer and pandas DataFrame converter.
"""
from __future__ import annotations

import contextlib
import gzip
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

import numpy as np

if TYPE_CHECKING:
    from ..models import SequenceResult

from ..loci import CHAIN_TYPE_TO_LOCUS
from ..numbering.compact import _CompactNumbering
from .germline import GermlineHit

# CDR/FWR position boundaries (inclusive) per scheme and chain class.
# Insertion positions (e.g. (31, 'A')) belong to whichever region their
# base integer falls in.
_REGION_DEFS: dict[str, dict[str, tuple[int, int]]] = {
    "imgt": {
        "fwr1": (1, 26), "cdr1": (27, 38), "fwr2": (39, 55),
        "cdr2": (56, 65), "fwr3": (66, 104), "cdr3": (105, 117), "fwr4": (118, 128),
    },
    # Chothia CDRs as bioinf.org.uk/abs/info.html publishes them since its
    # 2021-06-28 revision, which replaced a wider interpretation with a
    # consensus across the Chothia papers. The superseded set is kept below as
    # `chothia_legacy`, because it is what most other tooling still emits.
    "chothia_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51),
        "cdr2": (52, 56), "fwr3": (57, 95), "cdr3": (96, 101), "fwr4": (102, 113),
    },
    "chothia_L": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 49),
        "cdr2": (50, 52), "fwr3": (53, 90), "cdr3": (91, 96), "fwr4": (97, 109),
    },
    # The pre-2021-06-28 bioinf.org.uk interpretation: Al-Lazikani's structural
    # loops for CDR-H1/H2, and the Kabat-coincident spans for CDR-H3 and the
    # whole light chain. Numbering is identical to `chothia` — only the region
    # boundaries differ — so this is a CDR-definition variant, not a new scheme.
    "chothia_legacy_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51),
        "cdr2": (52, 56), "fwr3": (57, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "chothia_legacy_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49),
        "cdr2": (50, 56), "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 109),
    },
    "kabat_H": {
        "fwr1": (1, 30), "cdr1": (31, 35), "fwr2": (36, 49),
        "cdr2": (50, 65), "fwr3": (66, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "kabat_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49),
        "cdr2": (50, 56), "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 107),
    },
    # Martin numbering paired with the AbM CDR definitions, which are Martin's
    # own (AbM was Oxford Molecular's antibody-modelling package).
    # bioinf.org.uk lists no "Martin" CDR definition — Martin is a numbering
    # convention and any definition may be paired with it — so AbM is the
    # pairing its author's own tooling implies.
    "martin_H": {
        "fwr1": (1, 25), "cdr1": (26, 35), "fwr2": (36, 49),
        "cdr2": (50, 58), "fwr3": (59, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "martin_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49),
        "cdr2": (50, 56), "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 109),
    },
    "aho": {
        "fwr1": (1, 25), "cdr1": (26, 42), "fwr2": (43, 57),
        "cdr2": (58, 77), "fwr3": (78, 106), "cdr3": (107, 138), "fwr4": (139, 149),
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
            if aa == 45 or lid == 0xff:  # gap or no region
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


# Meta fields output in non-strict mode (preserves all GRACER extensions).
_META_FIELDS = [
    "sequence_id",
    "sequence_aa",
    "annotated",
    "domain_idx",
    "productive",
    "stop_codon",
    "contains_x",
    "complete_vdj",
    "truncation_nterm",
    "truncation_cterm",
    "vhh_score",
    "locus",
    "hmm_species",
    "top_score",
    "evalue",
    "bitscore",
    "sequence_start",
    "sequence_end",
    "v_call",
    "v_call_species",
    "v_identity",
    "v_aa_identity",
    "v_aa_mismatch",
    "v_germline_start",
    "v_germline_end",
    "v_numbering_start",
    "v_numbering_end",
    "domain_aa_filled",
    "fwr1_fill_aa",
    "fwr1_fill_ambiguous",
    "fwr1_unfilled",
    "d_call",
    "d_call_species",
    "d_identity",
    "d_aa_identity",
    "d_aa_mismatch",
    "d_frame",
    "d2_call",
    "d2_call_species",
    "d2_identity",
    "d2_aa_identity",
    "d2_aa_mismatch",
    "d2_frame",
    "j_call",
    "j_call_species",
    "j_identity",
    "j_aa_identity",
    "j_aa_mismatch",
    "j_germline_start",
    "j_germline_end",
    "j_numbering_start",
    "j_numbering_end",
    "c_call",
    "c_call_species",
    "c_identity",
    "c_aa_identity",
    "c_aa_mismatch",
]

# junction_aa / junction_aa_length are region-derived and only emitted when
# annotate_regions=True — they are added alongside the fwrN_aa / cdrN_aa columns.
_REGION_META_FIELDS = ["junction_aa", "junction_aa_length"] + [f"{label}_aa" for label in REGION_LABELS]

_TSV_BOOL_FIELDS = frozenset({"annotated", "productive", "stop_codon", "contains_x", "complete_vdj"})

# Position-column keys ("1", "111A", ...) memoised by (pos << 8 | ins_byte) so
# the compact fast paths below build no strings per row; ~200 distinct keys
# in practice. _BYTE_CHR maps a byte to its one-character str.
_POS_KEY_CACHE: dict[int, str] = {}
_BYTE_CHR = [chr(i) for i in range(256)]


# aa byte → 'x' for every residue, '-' kept: the gap pattern of a domain,
# part of the layout key (see _layout_key) both writers cache on.
_GAP_MASK = bytes(45 if i == 45 else 120 for i in range(256))


def _compact_items(numbering: Any) -> "Iterable[tuple[int, int, int]] | None":
    """(pos, ins_byte, aa_byte) triples straight from a single-byte-mode
    compact numbering, or None when the caller must fall back to the
    list-of-tuples protocol (list numbering, or two-char insertion codes)."""
    if isinstance(numbering, _CompactNumbering) and len(numbering.ins) == len(numbering.pos):
        return zip(numbering.pos.tolist(), numbering.ins, numbering.aa)
    return None


# Rows built for annotate() carry a domain's numbering under this key as its
# compact (positions, insertion codes, residues) bytes instead of one dict key
# per position. It cannot collide with a column name. See _build_result_rows.
_NUMBERING_KEY = "\x00numbering"


def _position_keys(pos_b: bytes, ins_b: bytes) -> list[str]:
    """Column names, in numbering order, for a single-byte compact layout."""
    cache = _POS_KEY_CACHE
    codes = ((np.frombuffer(pos_b, dtype=np.uint8).astype(np.int32) << 8)
             | np.frombuffer(ins_b, dtype=np.uint8)).tolist()
    return [cache.get(ck) or _pos_key(ck) for ck in codes]


def _expand_positions(rows: list[dict[str, Any]]) -> None:
    """Turn compact numbering entries back into one key per position, in
    place, appended after the metadata keys exactly as the writer used to
    build them."""
    for r in rows:
        comp = r.pop(_NUMBERING_KEY, None)
        if comp is not None:
            pos_b, ins_b, aa_b = comp
            r.update(zip(_position_keys(pos_b, ins_b), aa_b.decode("latin-1")))


def _pos_key(ck: int) -> str:
    """Column name for a (position << 8 | insertion byte) code, cached."""
    pos, ins_b = ck >> 8, ck & 0xFF
    key = str(pos) if ins_b == 32 else f"{pos}{_BYTE_CHR[ins_b]}"
    _POS_KEY_CACHE[ck] = key
    return key


def _domain_meta_row(
    result: "SequenceResult",
    seq_id: Any,
    domain: Any,
    domain_idx: int,
    top_score: float | None,
    annotate_regions: bool,
) -> dict[str, Any]:
    """Build the AIRR metadata columns for one domain — every column except
    the numbered positions.

    Shared by the writer (`_build_result_rows`, which folds the position keys
    into the same dict) and `to_dataframe` (which keeps positions in a second
    frame). These were two verbatim copies of the same 44-field literal;
    `tests/test_run_gracer.py` carries a column-parity test precisely because
    they could drift apart.
    """
    gl = domain.germlines or {}
    v: GermlineHit | None = gl.get("v_gene")
    dg: GermlineHit | None = gl.get("d_gene")
    d2g: GermlineHit | None = gl.get("d2_gene")
    jg: GermlineHit | None = gl.get("j_gene")
    cg: GermlineHit | None = gl.get("c_gene")
    # Only igblastn identities are nucleotide, as AIRR's v_identity etc. mean;
    # every other backend's are amino-acid and go out as v_aa_identity etc.
    nt = bool(gl.get("_igblast_nucleotide"))
    row: dict[str, Any] = {
        "sequence_id": seq_id,
        "sequence_aa": result.sequence,
        "annotated": True,
        "domain_idx": domain_idx,
        "productive": domain.productive,
        "stop_codon": domain.stop_codon,
        "contains_x": domain.contains_x,
        "complete_vdj": domain.complete_vdj,
        "truncation_nterm": domain.truncation_nterm,
        "truncation_cterm": domain.truncation_cterm,
        "vhh_score": domain.vhh_score,
        "locus": CHAIN_TYPE_TO_LOCUS.get(domain.chain_type, domain.chain_type),
        "hmm_species": domain.species,
        "top_score": top_score,
        "evalue": domain.evalue,
        "bitscore": domain.bitscore,
        "sequence_start": (domain.start + 1) if domain.start is not None else None,
        "sequence_end": (domain.end + 1) if domain.end is not None else None,
        "v_call": v.call if v else None,
        "v_call_species": v.species if v else None,
        "v_identity": v.identity if v and nt else None,
        "v_aa_identity": v.identity if v and not nt else None,
        "v_aa_mismatch": gl.get("v_aa_mismatch"),
        "v_germline_start": domain.v_germline_start,
        "v_germline_end": domain.v_germline_end,
        "v_numbering_start": domain.v_numbering_start,
        "v_numbering_end": domain.v_numbering_end,
        "domain_aa_filled": gl.get("domain_aa_filled"),
        "fwr1_fill_aa": gl.get("fwr1_fill_aa"),
        "fwr1_fill_ambiguous": gl.get("fwr1_fill_ambiguous"),
        "fwr1_unfilled": gl.get("fwr1_unfilled"),
        "d_call": dg.call if dg else None,
        "d_call_species": dg.species if dg else None,
        "d_identity": dg.identity if dg and nt else None,
        "d_aa_identity": dg.identity if dg and not nt else None,
        "d_aa_mismatch": gl.get("d_aa_mismatch"),
        "d_frame": gl.get("d_frame"),
        "d2_call": d2g.call if d2g else None,
        "d2_call_species": d2g.species if d2g else None,
        "d2_identity": d2g.identity if d2g and nt else None,
        "d2_aa_identity": d2g.identity if d2g and not nt else None,
        "d2_aa_mismatch": gl.get("d2_aa_mismatch"),
        "d2_frame": gl.get("d2_frame"),
        "j_call": jg.call if jg else None,
        "j_call_species": jg.species if jg else None,
        "j_identity": jg.identity if jg and nt else None,
        "j_aa_identity": jg.identity if jg and not nt else None,
        "j_aa_mismatch": gl.get("j_aa_mismatch"),
        "j_germline_start": domain.j_germline_start,
        "j_germline_end": domain.j_germline_end,
        "j_numbering_start": domain.j_numbering_start,
        "j_numbering_end": domain.j_numbering_end,
        "c_call": cg.call if cg else None,
        "c_call_species": cg.species if cg else None,
        "c_identity": cg.identity if cg and nt else None,
        "c_aa_identity": cg.identity if cg and not nt else None,
        "c_aa_mismatch": gl.get("c_aa_mismatch"),
    }
    if annotate_regions:
        # -r gates both the region columns and junction_aa (which is a
        # region-derived value: last-fwr3 + cdr3 + first-fwr4).
        regions = domain._regions()
        for label in REGION_LABELS:
            row[f"{label}_aa"] = regions.get(label) or None
        junc = domain.junction_aa
        row["junction_aa"] = junc
        row["junction_aa_length"] = len(junc) if junc is not None else None
    return row


def _unannotated_row(result: "SequenceResult", seq_id: Any) -> dict[str, Any]:
    """The single row a sequence without domains gets; top_score still shows
    the best score found, useful for diagnosing near misses."""
    return {
        "sequence_id": seq_id,
        "sequence_aa": result.sequence,
        "annotated": False,
        "top_score": result.top_score or None,
    }


def _build_result_rows(
    result: SequenceResult,
    seq_id: str,
    annotate_regions: bool,
    compact_positions: bool = False,
) -> list[tuple[dict[str, Any], Any]]:
    """
    Convert one SequenceResult into (row_dict, numbering) pairs — one per
    domain, or a single "not annotated" row (numbering None) when
    result.domains is empty.

    row_dict values are native Python types (or None). Position keys are
    strings like "1" or "111A". The domain's numbering object is handed back
    so the writer can derive column order / pruning from it (see
    _positions_in_order).

    With ``compact_positions`` a single-byte compact numbering is stored as
    its bytes under :data:`_NUMBERING_KEY` instead of as position keys. The
    annotate() writer does this: positions are ~130 of a row's ~180 keys,
    and carrying them as keys cost a dict insert, a pickle round trip and a
    lookup per position. Its formatter reads the bytes directly, and the
    Parquet path expands them first (:func:`_expand_positions`).
    """
    if not result.domains:
        return [(_unannotated_row(result, seq_id), None)]
    top_score = result.top_score or None

    rows: list[tuple[dict[str, Any], Any]] = []
    for j, domain in enumerate(result.domains):
        row = _domain_meta_row(result, seq_id, domain, j, top_score, annotate_regions)
        numbering = domain.numbering
        if isinstance(numbering, _CompactNumbering) and len(numbering.ins) == len(numbering.pos):
            if compact_positions:
                row[_NUMBERING_KEY] = (numbering.pos.tobytes(), numbering.ins, numbering.aa)
            else:
                row.update(zip(_position_keys(numbering.pos.tobytes(), numbering.ins),
                               numbering.aa.decode("latin-1")))
        else:
            for (pos, ins), aa in domain.numbering:
                key = str(pos) if ins == " " else f"{pos}{ins}"
                row[key] = aa
        rows.append((row, domain.numbering))
    return rows


def _positions_in_order(numbering: Any) -> list[tuple[int, str, bool]]:
    """(pos, ins, is_real) per numbered position, in order; is_real is False
    for scheme-emitted gaps (aa == '-')."""
    items = _compact_items(numbering)
    if items is not None:
        chars = _BYTE_CHR
        return [(pos, chars[ins_b], aa_b != 45) for pos, ins_b, aa_b in items]
    return [(pos, ins, aa != "-") for (pos, ins), aa in numbering]


def _layout_key(numbering: Any) -> tuple[bytes, bytes, bytes]:
    """Hashable (positions, insertion codes, gap pattern) signature of a
    numbering. Two domains with the same signature contribute identical
    column-order and column-pruning information, so the walk over their
    positions only has to run for the first of them.

    Content-based for both the compact and the list form (the latter occurs
    only with two-char insertion codes), so the key is safe to compare across
    processes.
    """
    if isinstance(numbering, _CompactNumbering):
        return numbering.pos.tobytes(), numbering.ins, numbering.aa.translate(_GAP_MASK)
    pos = bytes(p & 0xFF for (p, _), _ in numbering)
    ins = "".join(c for (_, c), _ in numbering).encode()
    gap = bytes(45 if a == "-" else 120 for _, a in numbering)
    return pos, ins, gap


def _record_layout(
    positions: Iterable[tuple[int, str, bool]],
    pos_ranks: dict[tuple[int, str], int],
    all_pos: set[tuple[int, str]],
) -> None:
    """Fold one numbering layout into the writer's column bookkeeping.

    ``pos_ranks`` keeps, per (position, insertion code), the highest rank it
    has been seen at among the codes sharing its position, which is what
    orders the insertion columns. ``all_pos`` collects the positions that
    carried a residue in some domain; gap-only positions get no column.
    """
    prev = -1
    r = 0
    for pos, ins, is_real in positions:
        if pos != prev:
            prev = pos
            r = 0
        else:
            r += 1
        key = (pos, ins)
        if r > pos_ranks.get(key, -1):
            pos_ranks[key] = r
        if is_real:
            all_pos.add(key)


def _final_columns(
    pos_ranks: dict[tuple[int, str], int],
    all_pos: set[tuple[int, str]],
    used_meta_cols: set[str],
    annotate_regions: bool,
) -> tuple[list[str], frozenset[str]]:
    """Output column order (meta columns that carried a value, then numbered
    positions by (position, insertion rank)) and the set of position columns.

    Ranks tie when domains disagree on the order of codes within a position;
    the code itself (``AA`` after ``Z``) breaks the tie, since ``all_pos`` is a
    set and its iteration order varies with ``PYTHONHASHSEED``."""
    sorted_positions = sorted(
        all_pos, key=lambda p: (p[0], pos_ranks[p], len(p[1].strip()), p[1]),
    )
    pos_col_names = [f"{p[0]}{p[1]}".strip() for p in sorted_positions]
    keep_cols = [c for c in _meta_candidates(annotate_regions) if c in used_meta_cols]
    return keep_cols + pos_col_names, frozenset(pos_col_names)


def _open_output(outfile: str, binary: bool) -> Any:
    """Context manager for a delimited output: stdout for ``"-"``, gzip for a
    ``.gz`` path (level 6, gzip(1)'s default), else a buffered file."""
    if outfile == "-":
        return contextlib.nullcontext(sys.stdout.buffer if binary else sys.stdout)
    if outfile.lower().endswith(".gz"):
        return gzip.open(outfile, "wb" if binary else "wt", compresslevel=6)
    return open(outfile, "wb" if binary else "w", buffering=1 << 20)


def _stream_write(
    labelled_results: Iterable[tuple[str, "SequenceResult"]],
    outfile: str,
    fmt: str,
    annotate_regions: bool,
    chunk_size: int,
) -> None:
    """
    Stream (id, result) pairs into parquet chunk files in a stdlib tempdir, then
    merge to the final output — either concatenated parquet, or per-chunk
    formatting through ``csv.writer`` for TSV/CSV. Peak memory is bounded by
    chunk_size (in rows).
    Types are inferred from the data by pyarrow, never hardcoded.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmpdir = Path(tempfile.mkdtemp(prefix="gracer_out_"))
    chunk_paths: list[Path] = []
    pos_ranks: dict[tuple[int, str], int] = {}
    all_pos: set[tuple[int, str]] = set()
    used_meta_cols: set[str] = set()
    chunk_buf: list[dict[str, Any]] = []
    # Only these can ever reach keep_cols, so "which meta columns carry a
    # value" is decided per chunk with one vectorised notna() per candidate
    # column rather than a Python loop over every key of every row. None
    # and NaN both count as absent, matching pandas dropna(how='all').
    candidate_meta = _meta_candidates(annotate_regions)

    def _flush_chunk() -> None:
        if not chunk_buf:
            return
        # Use pandas as intermediate: pa.Table.from_pylist infers the schema
        # from row 0 only and silently drops keys that appear only in later
        # rows. Different domains emit different insertion positions (e.g. a
        # short CDR3 has no 112E), so row 0 rarely carries every key.
        import pandas as pd
        # Nullable dtypes, as in _format_part_job: keeps an integer column
        # Int64 when some row lacks a value instead of widening it to float64.
        df = pd.DataFrame(chunk_buf).convert_dtypes()
        for col in candidate_meta:
            if col not in used_meta_cols and col in df.columns and df[col].notna().any():
                used_meta_cols.add(col)
        p = tmpdir / f"chunk_{len(chunk_paths):06d}.parquet"
        pq.write_table(_part_table(df), p)
        chunk_paths.append(p)
        chunk_buf.clear()

    # Column order and pruning depend only on a domain's layout (positions,
    # insertion codes, gap pattern), and repertoires reuse a few thousand
    # layouts across hundreds of thousands of rows, so the per-position walk
    # below runs once per distinct layout rather than once per row.
    layouts_seen: set[tuple[bytes, bytes, bytes]] = set()

    try:
        for seq_id, result in labelled_results:
            for row, numbering in _build_result_rows(result, seq_id, annotate_regions):
                chunk_buf.append(row)
                if numbering is None:
                    continue
                layout = _layout_key(numbering)
                if layout in layouts_seen:
                    continue
                layouts_seen.add(layout)
                _record_layout(_positions_in_order(numbering), pos_ranks, all_pos)

            if len(chunk_buf) >= chunk_size:
                _flush_chunk()
        _flush_chunk()

        keep_cols, pos_col_set = _final_columns(
            pos_ranks, all_pos, used_meta_cols, annotate_regions,
        )

        if fmt == "tsv":
            _merge_chunks_to_delimited(chunk_paths, keep_cols, pos_col_set, outfile, sep="\t")
        elif fmt == "csv":
            _merge_chunks_to_delimited(chunk_paths, keep_cols, pos_col_set, outfile, sep=",")
        elif fmt == "parquet":
            _merge_chunks_to_parquet(chunk_paths, keep_cols, outfile)
        else:
            raise ValueError(f"Unknown output format: {fmt!r}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _part_table(df: Any) -> Any:
    """Arrow table for one spilled part, minus its all-missing columns.

    Every part is typed on its own by ``convert_dtypes()``. A column that is
    all-missing in a part holding an unannotated row (which lacks the key,
    so pandas fills NaN beside the other rows' None) comes out ``Int64``. A
    rarely populated string column (d2_call under ``-d``, c_call under
    ``-c``) is all-missing in most parts, and ``int64`` against
    ``large_string`` cannot be unified, even permissively. Left out of the
    part, the column takes its type from the parts that hold a value and is
    null-filled in the others by :func:`_merge_chunks_to_parquet`; the
    delimited merge reindexes it back to blanks, as before.
    """
    import pyarrow as pa

    table = pa.Table.from_pandas(df, preserve_index=False)
    empty = [name for name, col in zip(table.column_names, table.columns)
             if col.null_count == table.num_rows]
    return table.drop_columns(empty) if empty else table


def _build_final_schema(chunk_paths: list[Path], keep_cols: list[str]) -> Any:
    """
    Unify per-chunk parquet schemas into one schema whose columns are ordered
    by keep_cols. Position columns (and anything never observed in a chunk)
    default to pa.string() — position values are always AA characters.

    Unification is permissive because a float column whose values in one
    part are all integral (every v_aa_identity 1.0) is typed ``Int64`` there by
    ``convert_dtypes()``; int64 and double promote to double.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    chunk_schemas = [pq.read_schema(p) for p in chunk_paths]
    unified = (
        pa.unify_schemas(chunk_schemas, promote_options="permissive")
        if chunk_schemas else pa.schema([])
    )
    fields = []
    for col in keep_cols:
        if col in unified.names:
            fields.append(pa.field(col, unified.field(col).type, nullable=True))
        else:
            fields.append(pa.field(col, pa.string(), nullable=True))
    return pa.schema(fields)


def _merge_chunks_to_delimited(
    chunk_paths: list[Path],
    keep_cols: list[str],
    pos_col_set: frozenset[str],
    outfile: str,
    sep: str,
) -> None:
    """
    Read each parquet temp chunk as a pandas DataFrame, apply per-column
    formatting to match legacy TSV semantics (bool → T/F, missing position → '-',
    missing meta → '', top_score → %.2f), then write the rows with
    ``csv.writer`` — TSV when ``sep='\\t'``, CSV when ``sep=','``.

    ``csv.writer`` (QUOTE_MINIMAL, ``"`` quote char) is what pandas
    ``to_csv`` uses underneath, and every cell has already been turned into a
    str here, so the bytes are the same as ``to_csv`` produced — minus the
    per-column native-type formatting pass that cost ~80 µs per row.
    """
    import csv

    import pyarrow.parquet as pq

    with _open_output(outfile, binary=False) as out:
        out.write(sep.join(keep_cols) + "\n")
        writer = csv.writer(out, delimiter=sep, lineterminator="\n")
        for path in chunk_paths:
            df = pq.read_table(path).to_pandas().reindex(columns=keep_cols)
            writer.writerows(_format_frame_cells(df, keep_cols, pos_col_set))


def _format_frame_cells(df: Any, keep_cols: list[str], pos_col_set: frozenset[str]) -> list[list[Any]]:
    """Turn a DataFrame already reindexed to ``keep_cols`` into rows of str
    cells with the legacy TSV semantics: missing position → '-', bool →
    T/F, top_score → %.2f, missing meta → '', everything else ``str()``."""
    import numpy as np

    pos_cols = [c for c in keep_cols if c in pos_col_set]
    meta_cols = [c for c in keep_cols if c not in pos_col_set]
    if pos_cols:
        # One fill for every position column instead of ~200 where() calls.
        df[pos_cols] = df[pos_cols].fillna("-")
    for col in meta_cols:
        s = df[col]
        if col in _TSV_BOOL_FIELDS:
            df[col] = s.astype(object).map({True: "T", False: "F"}).fillna("")
        elif col == "top_score":
            # Vectorized %.2f via numpy's C-level printf; empty for nulls.
            arr = s.to_numpy(dtype="float64", na_value=np.nan)
            mask = ~np.isnan(arr)
            formatted = np.full(len(arr), "", dtype=object)
            if mask.any():
                formatted[mask] = np.char.mod("%.2f", arr[mask])
            df[col] = formatted
        else:
            # astype(object) first: a masked column (Int64/Float64/boolean from
            # convert_dtypes) rejects "" as a value of its own dtype.
            o = s.astype(object)
            df[col] = o.where(o.notna(), "").astype(str)
    cells: list[list[Any]] = df.to_numpy(dtype=object).tolist()
    return cells


def _merge_chunks_to_parquet(
    chunk_paths: list[Path],
    keep_cols: list[str],
    outfile: str,
    groups: list[int] | None = None,
) -> None:
    """
    Unify per-chunk parquet schemas, then stream each chunk through a single
    ParquetWriter with the unified schema. Missing columns become nulls.

    ``groups[i]`` optionally labels which output row group ``chunk_paths[i]``
    belongs to; consecutive paths sharing a label are concatenated into one
    ``write_table`` call. The row-batch writer uses this to keep row groups at
    ``chunk_size`` rows even though it formats much smaller parts in parallel.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    final_schema = _build_final_schema(chunk_paths, keep_cols)

    if not chunk_paths:
        pq.write_table(pa.Table.from_pylist([], schema=final_schema), outfile)
        return

    if groups is None:
        batched: list[list[Path]] = [[p] for p in chunk_paths]
    else:
        batched = []
        prev: int | None = None
        for path, g in zip(chunk_paths, groups):
            if g != prev:
                batched.append([])
                prev = g
            batched[-1].append(path)

    with pq.ParquetWriter(outfile, final_schema) as writer:
        for paths in batched:
            tables = [pq.read_table(p) for p in paths]
            table = tables[0] if len(tables) == 1 else pa.concat_tables(tables, promote_options="permissive")
            arrays = []
            for field in final_schema:
                if field.name in table.column_names:
                    col = table.column(field.name)
                    if col.type != field.type:
                        col = col.cast(field.type, safe=False)
                    arrays.append(col)
                else:
                    arrays.append(pa.nulls(table.num_rows, type=field.type))
            writer.write_table(pa.Table.from_arrays(arrays, schema=final_schema))


# ── Row-batch writer (rows built in the pool workers) ─────────────────────────
#
# annotate() on the hmmer/nw backends does not stream SequenceResults through
# airr_*_output; the pool workers build the AIRR row dicts themselves (see
# runner._rows_from_results) and the main process only merges bookkeeping,
# spills rows as pickles, and — once the column set is known — formats the
# spilled parts back in the pool. Output is byte-identical to the
# SequenceResult path: the parts are formatted by the same pandas-based code
# on the same 50k-row dtype decisions (see _RowBatch / _format_part_job).
# Why the work moved off the main process: docs/parallel_writer_plan.md.

_SUB_CHUNKS_PER_CHUNK = 25


class _RowBatch:
    """What the pool tasks (or the serial path) hand the writer for a batch
    of input sequences, in input order.

    The AIRR rows themselves stay where the producer put them: ``blobs`` are
    zlib-compressed pickles of per-unique-sequence row lists, blob ``j``
    holding unique sequences from ``offsets[j]`` on. The main process never
    unpickles a row. It passes blobs through to the spilled parts, and the
    part reader expands them (:func:`_read_part`).

    order       – ``(sequence_id, unique_index)`` per input sequence.
    row_counts  – rows (domains) each input sequence contributes.
    layouts     – (layout_key, positions_in_order) for numbering layouts the
                  producer had not seen before; drives column order/pruning.
    present     – meta columns that carried a non-null value in the rows.
    ``nw_truncation_msg`` carries the NW single-domain warning, if any, for
    the main process to print once. ``n_sequences`` is how many *input*
    sequences the batch covers — not the row count, which counts domains — so
    a progress display can report input progress. ``unnumbered`` says whether
    the scheme left any domain unnumbered, for the main process to report once.
    """
    __slots__ = ("blobs", "offsets", "order", "row_counts", "layouts", "present",
                 "nw_truncation_msg", "n_sequences", "unnumbered")

    def __init__(
        self,
        blobs: list[bytes],
        offsets: list[int],
        order: list[tuple[str, int]],
        row_counts: list[int],
        layouts: list[tuple[tuple[bytes, bytes, bytes], list[tuple[int, str, bool]]]],
        present: set[str],
        nw_truncation_msg: str | None = None,
        n_sequences: int = 0,
        unnumbered: bool = False,
    ) -> None:
        self.blobs = blobs
        self.offsets = offsets
        self.order = order
        self.row_counts = row_counts
        self.layouts = layouts
        self.present = present
        self.nw_truncation_msg = nw_truncation_msg
        self.n_sequences = n_sequences
        self.unnumbered = unnumbered


def _meta_candidates(annotate_regions: bool) -> list[str]:
    return list(_META_FIELDS) + (_REGION_META_FIELDS if annotate_regions else [])


def _scan_meta(rows: list[dict[str, Any]], candidates: list[str]) -> set[str]:
    """Candidate meta columns that carry a non-null value in ``rows``.

    The set only grows, so the loop shrinks to nothing once every column has
    been seen populated.
    """
    present: set[str] = set()
    todo = set(candidates)
    for row in rows:
        if not todo:
            break
        for k in list(todo):
            v = row.get(k)
            if v is not None and not (isinstance(v, float) and v != v):
                present.add(k)
                todo.discard(k)
    return present


# One spilled part is a list of segments, each a row range of one batch:
# (blobs it needs, keyed by blob index; that batch's blob offsets; the
# (sequence_id, unique_index) of the inputs the range touches; and the range
# start/end within those inputs' rows).
_Segment = tuple[dict[int, bytes], list[int], list[tuple[str, int]], int, int]


def _segment_rows(segment: _Segment) -> list[dict[str, Any]]:
    """Expand one segment to its AIRR rows, in input order: the rows each
    unique sequence produced, with the input's sequence_id set, and a fresh
    copy for every repeat of a sequence."""
    import bisect
    import pickle
    import zlib

    blobs, offsets, order, start, end = segment
    unpacked: dict[int, list[list[dict[str, Any]]]] = {}
    used: set[int] = set()
    rows: list[dict[str, Any]] = []
    for seq_id, u in order:
        j = bisect.bisect_right(offsets, u) - 1
        if j not in unpacked:
            unpacked[j] = pickle.loads(zlib.decompress(blobs[j]))
        rows_u = unpacked[j][u - offsets[j]]
        if u in used:
            rows_u = [dict(r) for r in rows_u]
        else:
            used.add(u)
        for r in rows_u:
            r["sequence_id"] = seq_id
        rows.extend(rows_u)
    return rows[start:end]


def _read_part(part_path: str) -> list[dict[str, Any]]:
    """Load a spilled part, expand it to rows, and delete it — parts are
    consumed exactly once, and dropping each as it is read keeps peak
    temp-disk at the spill size rather than the spill plus everything produced
    from it."""
    import pickle

    with open(part_path, "rb") as fh:
        data = fh.read()
    try:
        os.unlink(part_path)
    except OSError:
        pass
    segments: list[_Segment] = pickle.loads(data)
    rows: list[dict[str, Any]] = []
    for seg in segments:
        rows.extend(_segment_rows(seg))
    return rows


def _format_part_job(args: tuple[Any, ...]) -> Any:
    """Pool task: format one spilled part (a pickled list of row dicts).

    Delimited formats return the text as bytes for the parent to append —
    writing it to a file first would put a second full copy of the output on
    disk. Parquet returns a path, since the merge has to re-read the table.
    Delimited parts are formatted without pandas whenever
    :func:`_format_delimited_rows` can (every real run so far), so a TSV/CSV
    run never pays its ~0.3 s import.

    An optional seventh argument, ``"gzip"``, returns the delimited text as
    one gzip member for a ``.gz`` output: the parent concatenates the members,
    which is a valid gzip file, so compression runs in the pool rather than
    in the parent.
    """
    part_path, out_path, fmt, sep, keep_cols, pos_col_set, *rest = args
    compress = rest[0] if rest else None
    rows = _read_part(str(part_path))
    if fmt == "parquet":
        _expand_positions(rows)
    else:
        fast = _format_delimited_rows(rows, keep_cols, pos_col_set)
        if fast is not None:
            import csv
            import io
            buf = io.StringIO()
            csv.writer(buf, delimiter=sep, lineterminator="\n").writerows(fast)
            return _encode_part(buf.getvalue(), compress)
        _expand_positions(rows)
    # convert_dtypes() gives pandas' nullable extension dtypes, so an integer
    # column holding a missing value stays Int64 instead of being widened to
    # float64. Without it a single unannotated row anywhere in a chunk made
    # every sequence_start in that chunk print as "1.0"; it also kept the
    # dtype dependent on which rows happened to share a chunk, which the part
    # formatter then had to reproduce explicitly.
    import pandas as pd

    df = pd.DataFrame(rows).convert_dtypes()
    if fmt == "parquet":
        import pyarrow.parquet as pq
        pq.write_table(_part_table(df), str(out_path))
        return str(out_path)
    import csv
    import io
    df = df.reindex(columns=keep_cols)
    cells = _format_frame_cells(df, keep_cols, pos_col_set)
    buf = io.StringIO()
    csv.writer(buf, delimiter=sep, lineterminator="\n").writerows(cells)
    return _encode_part(buf.getvalue(), compress)


def _encode_part(text: str, compress: str | None) -> bytes:
    """A formatted part as bytes: raw, or one gzip member."""
    data = text.encode()
    if compress == "gzip":
        # mtime=0 keeps the output byte-reproducible across runs.
        return gzip.compress(data, compresslevel=6, mtime=0)
    return data


_INT64_MAX = 2 ** 63


def _meta_column_cells(values: list[Any], col: str) -> list[str] | None:
    """Cells for one metadata column of one part, as the pandas frame path
    prints them, or None when the values are of a mix this does not model.

    The frame path runs ``convert_dtypes()`` over the part, which types each
    column from its non-missing values: all bool gives ``boolean``, all
    numbers give ``Int64`` when every value is integral and ``Float64``
    otherwise (so a part whose identities are all 1.0 prints "1"), all str
    gives ``string``. :func:`_format_frame_cells` then prints booleans in
    _TSV_BOOL_FIELDS as T/F, top_score as %.2f, missing as "", and every
    other value with ``str()``. None and NaN are both missing.
    """
    kinds: set[str] = set()
    missing = [v is None or (isinstance(v, (float, np.floating)) and v != v) for v in values]
    for v, m in zip(values, missing):
        if m:
            continue
        if isinstance(v, (bool, np.bool_)):
            kinds.add("bool")
        elif isinstance(v, (int, np.integer)):
            kinds.add("int")
        elif isinstance(v, (float, np.floating)):
            f = float(v)
            kinds.add("float" if not f.is_integer() or abs(f) >= _INT64_MAX else "intfloat")
        elif isinstance(v, str):
            kinds.add("str")
        else:
            return None
        if len(kinds) > 1 and not kinds <= {"int", "float", "intfloat"}:
            return None
    if col == "top_score":
        if not kinds <= {"int", "float", "intfloat"}:
            return None
        return ["" if m else "%.2f" % float(v) for v, m in zip(values, missing)]
    if col in _TSV_BOOL_FIELDS:
        if kinds - {"bool"}:
            return None
        return ["" if m else ("T" if v else "F") for v, m in zip(values, missing)]
    if kinds <= {"int", "intfloat"}:
        return ["" if m else str(int(v)) for v, m in zip(values, missing)]
    if kinds <= {"int", "float", "intfloat"}:
        return ["" if m else str(float(v)) for v, m in zip(values, missing)]
    if kinds == {"bool"}:
        return ["" if m else str(bool(v)) for v, m in zip(values, missing)]
    return ["" if m else str(v) for v, m in zip(values, missing)]


def _format_meta_cells(rows: list[dict[str, Any]], meta_cols: list[str]) -> list[list[str]] | None:
    """Metadata cells for a part without pandas (see _meta_column_cells), or
    None if any column holds a mix of types the frame path must decide."""
    columns = []
    for col in meta_cols:
        cells = _meta_column_cells([r.get(col) for r in rows], col)
        if cells is None:
            return None
        columns.append(cells)
    return [list(row) for row in zip(*columns)] if columns else [[] for _ in rows]


def _format_delimited_rows(
    rows: list[dict[str, Any]], keep_cols: list[str], pos_col_set: frozenset[str],
) -> list[list[Any]] | None:
    """Cells for ``rows`` with pandas used only for the metadata columns.

    Position columns hold one residue character each (gaps included, as
    "-"), so their cells need no type inference: a missing key is exactly
    what the frame path fills with "-". They are ~190 of ~230 columns, and
    building and formatting them through pandas was most of the part
    formatter's time. Metadata columns keep the frame path, whose
    convert_dtypes() inference decides how each value prints. Returns None
    when the columns are not metadata-then-positions, for the caller to fall
    back on the frame path.
    """
    meta_cols = [c for c in keep_cols if c not in pos_col_set]
    pos_cols = keep_cols[len(meta_cols):]
    if any(c not in pos_col_set for c in pos_cols):
        return None
    meta_cells = _format_meta_cells(rows, meta_cols)
    if meta_cells is None:
        import pandas as pd

        meta = pd.DataFrame.from_records(rows, columns=meta_cols).convert_dtypes()
        meta_cells = _format_frame_cells(meta, meta_cols, frozenset())
    dashes = ["-"] * len(pos_cols)
    col_of = {c: i for i, c in enumerate(pos_cols)}
    # Per layout: (column index, residue offset) for each numbered position
    # that has a column. Positions that are gaps in every domain have none.
    targets: dict[tuple[bytes, bytes], list[tuple[int, int]]] = {}
    out: list[list[Any]] = []
    for m, r in zip(meta_cells, rows):
        comp = r.get(_NUMBERING_KEY)
        if comp is None:
            out.append(m + list(map(r.get, pos_cols, dashes)))
            continue
        pos_b, ins_b, aa_b = comp
        tgt = targets.get((pos_b, ins_b))
        if tgt is None:
            tgt = [(col_of[k], i) for i, k in enumerate(_position_keys(pos_b, ins_b)) if k in col_of]
            targets[(pos_b, ins_b)] = tgt
        cells = dashes.copy()
        aa = aa_b.decode("latin-1")
        for ci, i in tgt:
            cells[ci] = aa[i]
        out.append(m + cells)
    return out


def _windowed_imap(pool: Any, fn: Any, jobs: list[Any]) -> Iterator[Any]:
    """``pool.imap`` over ``jobs``, in order, with a bounded backlog.

    A single ``imap`` queues every job at once, and when the workers format
    parts faster than the parent writes them the finished parts pile up in
    the parent — measured at ~0.25 MB per 1,000 input sequences. Submitting
    windows of one pool width, the next queued before the current one is
    drained, keeps every worker busy while capping the backlog at two
    windows (each part ~2.4 MB of text) regardless of input size.
    """
    width = getattr(pool, "width", None) or getattr(pool, "_processes", None) or 4
    window = max(2, int(width))
    chunks = [jobs[i:i + window] for i in range(0, len(jobs), window)]
    current = iter(pool.imap(fn, chunks[0], chunksize=1))
    for following in chunks[1:]:
        queued = iter(pool.imap(fn, following, chunksize=1))
        yield from current
        current = queued
    yield from current


def write_row_batches(
    batches: Iterable[_RowBatch],
    outfile: str,
    fmt: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
    pool_holder: dict[str, Any] | None = None,
) -> None:
    """Write AIRR output from :class:`_RowBatch` objects (rows built by the
    pool workers). ``fmt`` is ``'tsv'`` / ``'csv'`` / ``'parquet'`` (see
    ``io._infer_output_format``). ``pool_holder`` is the dict the producer
    stores its ``multiprocessing.Pool`` in (under ``"pool"``) once it has
    spawned one — looked up only after the batches are exhausted, so parts
    are formatted in parallel whenever the alignment ran in a pool and
    serially otherwise.

    Peak memory is O(``chunk_size``) rows; parts of ``chunk_size /
    _SUB_CHUNKS_PER_CHUNK`` rows are spilled so the final formatting can be
    split finely across the pool. A part holds the producers' compressed row
    blobs plus where each input's rows sit in them, never re-pickled rows;
    part boundaries fall on exactly the same rows as when rows were spilled
    one by one, because the formatter's dtype inference sees one part at a
    time.
    """
    import bisect
    import pickle

    if fmt not in ("tsv", "csv", "parquet"):
        raise ValueError(f"Unknown output format: {fmt!r}")
    sep = "," if fmt == "csv" else "\t"
    part_rows = max(1, chunk_size // _SUB_CHUNKS_PER_CHUNK)

    tmpdir = Path(tempfile.mkdtemp(prefix="gracer_out_"))
    pos_ranks: dict[tuple[int, str], int] = {}
    all_pos: set[tuple[int, str]] = set()
    used_meta_cols: set[str] = set()
    layouts_seen: set[tuple[bytes, bytes, bytes]] = set()
    # part_paths[i] belongs to output chunk part_chunk[i]; the chunk is the
    # parquet row-group unit, so parts are re-joined by it at merge time.
    part_paths: list[Path] = []
    part_chunk: list[int] = []
    n_chunks = 0
    # Pending row ranges, each (batch, row prefix sums per input, start, end)
    # over that batch's rows in input order.
    buf: list[tuple[_RowBatch, list[int], int, int]] = []
    buf_rows = 0
    rows_in_chunk = 0

    def _segment(batch: _RowBatch, cum: list[int], start: int, end: int) -> _Segment:
        # The inputs whose rows overlap [start, end), and only the blobs
        # holding those inputs' unique sequences.
        i0 = bisect.bisect_right(cum, start) - 1
        i1 = bisect.bisect_left(cum, end)
        order = batch.order[i0:i1]
        needed = {bisect.bisect_right(batch.offsets, u) - 1 for _, u in order}
        return ({j: batch.blobs[j] for j in needed}, batch.offsets, order,
                start - cum[i0], end - cum[i0])

    def _take(n: int) -> list[_Segment]:
        """Remove the first ``n`` pending rows from ``buf`` as segments."""
        nonlocal buf_rows
        out: list[_Segment] = []
        while n > 0:
            batch, cum, start, end = buf[0]
            k = min(n, end - start)
            out.append(_segment(batch, cum, start, start + k))
            if start + k == end:
                buf.pop(0)
            else:
                buf[0] = (batch, cum, start + k, end)
            n -= k
            buf_rows -= k
        return out

    def _spill(segments: list[_Segment], chunk_idx: int) -> None:
        # The blobs are already zlib-compressed by their producers (~164
        # B/row), so the part is written as a plain pickle. The spill has to
        # survive until the column set is known, so its size is what bounds
        # temp-disk for the whole run.
        p = tmpdir / f"part_{len(part_paths):06d}.pkl"
        with open(p, "wb") as fh:
            fh.write(pickle.dumps(segments, protocol=pickle.HIGHEST_PROTOCOL))
        part_paths.append(p)
        part_chunk.append(chunk_idx)

    try:
        for batch in batches:
            for key, positions in batch.layouts:
                if key in layouts_seen:
                    continue
                layouts_seen.add(key)
                _record_layout(positions, pos_ranks, all_pos)
            used_meta_cols |= batch.present

            cum = [0]
            for c in batch.row_counts:
                cum.append(cum[-1] + c)
            n_rows = cum[-1]
            start = 0
            while start < n_rows:
                if n_chunks == 0 or rows_in_chunk == chunk_size:
                    n_chunks += 1
                    rows_in_chunk = 0
                take = min(chunk_size - rows_in_chunk, n_rows - start)
                buf.append((batch, cum, start, start + take))
                buf_rows += take
                rows_in_chunk += take
                start += take
                while buf_rows >= part_rows:
                    _spill(_take(part_rows), n_chunks - 1)
                if rows_in_chunk == chunk_size and buf_rows:
                    _spill(_take(buf_rows), n_chunks - 1)
        if buf_rows:
            _spill(_take(buf_rows), max(n_chunks - 1, 0))

        keep_cols, pos_col_set = _final_columns(
            pos_ranks, all_pos, used_meta_cols, annotate_regions,
        )

        pool = pool_holder.get("pool") if pool_holder else None
        pooled = pool is not None and len(part_paths) > 1
        # In the pool, parts for a .gz output come back as gzip members written
        # straight into the file, so compression runs across the pool: it cut
        # the formatting phase of a 2M-sequence run from ~50 s to ~20 s.
        gz_out = outfile != "-" and outfile.lower().endswith(".gz")
        compress = "gzip" if (pooled and gz_out and fmt != "parquet") else None
        jobs = [
            (str(p), str(tmpdir / f"out_{i:06d}.parquet"), fmt, sep, keep_cols, pos_col_set, compress)
            for i, p in enumerate(part_paths)
        ]
        format_pool = None
        if pooled and pool is not None:
            # Numbering is finished, so its workers are released before
            # formatting starts and a fresh pool of the same width formats the
            # parts. Formatting in the numbering workers ran on top of the heap
            # numbering had churned, which the allocator does not return: on a
            # 2M-sequence nw run this lowered the peak from ~4.25 to ~3.4 GB.
            width = getattr(pool, "width", None) or getattr(pool, "_processes", None) or 4
            pool.terminate()
            pool.join()
            if pool_holder is not None:
                pool_holder["pool"] = None
            from ..runner import _POOL_CTX
            format_pool = _POOL_CTX.Pool(int(width))
            formatted: Iterable[Any] = _windowed_imap(format_pool, _format_part_job, jobs)
        else:
            formatted = (_format_part_job(j) for j in jobs)

        try:
            if fmt == "parquet":
                # Row groups stay at chunk_size rows: parts are formatted finely
                # for parallelism, then re-joined by their parent chunk.
                _merge_chunks_to_parquet(
                    [Path(p) for p in formatted], keep_cols, outfile, groups=part_chunk,
                )
            elif compress == "gzip":
                with open(outfile, "wb", buffering=1 << 20) as raw:
                    raw.write(_encode_part(sep.join(keep_cols) + "\n", "gzip"))
                    for blob in formatted:
                        raw.write(blob)
            else:
                with _open_output(outfile, binary=True) as out:
                    out.write((sep.join(keep_cols) + "\n").encode())
                    for blob in formatted:
                        out.write(blob)
        finally:
            if format_pool is not None:
                format_pool.terminate()
                format_pool.join()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _labelled(results: Iterable["SequenceResult"]) -> Iterator[tuple[str, "SequenceResult"]]:
    """``(sequence_id, result)`` pairs for the writer; a result without an ID
    is labelled with its 0-based index, as :func:`to_dataframe` does."""
    for i, res in enumerate(results):
        yield (res.sequence_id if res.sequence_id is not None else str(i)), res


def airr_tsv_output(
    results: Iterable["SequenceResult"],
    outfile: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream SequenceResults into an AIRR-format TSV file.
    Peak memory is bounded by ``chunk_size`` rows (default 50k) — the full
    result set is never held in RAM.

    Parameters
    ----------
    results          : iterable of SequenceResults, typically from
                       :func:`gracer.stream`. Each row's ``sequence_id`` is the
                       result's own, or its 0-based index when it has none.
    outfile          : destination path, or ``"-"`` for stdout.
    annotate_regions : when True, append fwr1_aa … fwr4_aa columns.
    chunk_size       : rows buffered per intermediate spill (memory/IO tradeoff).

    Every input sequence yields at least one row. Sequences that did not reach
    the HMM bitscore threshold appear with empty domain columns; their
    top_score column shows the best bitscore found.
    """
    _stream_write(
        _labelled(results),
        outfile,
        fmt="tsv",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def airr_csv_output(
    results: Iterable["SequenceResult"],
    outfile: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """Stream SequenceResults into an AIRR-format CSV file (comma-delimited).

    Semantics identical to :func:`airr_tsv_output` except columns are separated
    by ``,`` instead of ``\\t``. ``outfile`` may be a path, ``"-"`` for stdout,
    or a ``.gz`` path for gzip-compressed output.
    """
    _stream_write(
        _labelled(results),
        outfile,
        fmt="csv",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def airr_parquet_output(
    results: Iterable["SequenceResult"],
    outfile: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream SequenceResults into a Parquet file with the
    same column set as :func:`airr_tsv_output`. Position columns are sorted
    deterministically by (integer_position, insertion_rank). Absent/gap
    positions and empty meta fields are stored as native nulls rather than
    sentinel strings.

    Peak memory is bounded by ``chunk_size`` rows.
    """
    if outfile == "-":
        raise ValueError(
            "Parquet output does not support stdout ('-'); use --outfile with a file path."
        )
    if outfile.lower().endswith(".gz"):
        raise ValueError(
            "Parquet files have built-in columnar compression; do not add a '.gz' suffix."
        )
    _stream_write(
        _labelled(results),
        outfile,
        fmt="parquet",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def _numbering_to_dict(numbering: Any) -> dict[str, str]:
    """Convert [((pos, ins), aa), ...] (or a _CompactNumbering) to
    {"1": "E", "2A": "Q", ...}.

    Gap positions (aa == '-') are skipped so all-gap columns never enter the
    DataFrame — matches the TSV writer's position-column pruning.
    """
    out: dict[str, str] = {}
    items = _compact_items(numbering)
    if items is not None:
        cache = _POS_KEY_CACHE
        chars = _BYTE_CHR
        for pos, ins_b, aa_b in items:
            if aa_b == 45:  # '-'
                continue
            ck = (pos << 8) | ins_b
            key = cache.get(ck)
            if key is None:
                key = str(pos) if ins_b == 32 else f"{pos}{chars[ins_b]}"
                cache[ck] = key
            out[key] = chars[aa_b]
        return out
    for (pos, ins), aa in numbering:
        if aa == "-":
            continue
        key = str(pos) if ins == " " else f"{pos}{ins}"
        out[key] = aa
    return out


def to_dataframe(
    results: list[SequenceResult],
    # Sequence (not list) so covariance accepts a plain list[str] of IDs;
    # only len() and indexing are used below.
    seq_ids: Sequence[str | int] | None = None,
    annotate_regions: bool = False,
) -> Any:
    """
    Flatten a list of SequenceResult objects into a pandas DataFrame.

    One row per domain; a sequence with no hits gets a single
    ``annotated=False`` row (see below). Numbered positions are expanded into individual columns (e.g. ``"1"``,
    ``"2"``, ``"111A"``); positions absent in a given domain are ``NaN``.

    Parameters
    ----------
    results :
        A list of SequenceResult objects, typically from :func:`gracer.number`.
    seq_ids :
        Optional list of identifiers (strings or ints) aligned with *results*.
        Defaults to each result's ``sequence_id``, or its 0-based index for a
        result that has none.
    annotate_regions :
        When True, include fwr1_aa/cdr1_aa/fwr2_aa/cdr2_aa/fwr3_aa/cdr3_aa/fwr4_aa columns.

    Returns
    -------
    pandas.DataFrame with the same column set as :func:`airr_tsv_output`
    (values kept as native types — None instead of empty string), plus
    numbered position columns and optional region columns:

        sequence_id, sequence_aa, annotated, domain_idx,
        productive, stop_codon, contains_x, complete_vdj,
        truncation_nterm, truncation_cterm, vhh_score,
        locus, hmm_species, top_score, evalue, bitscore,
        sequence_start, sequence_end,
        v_call, v_call_species, v_identity | v_aa_identity, v_aa_mismatch,
        v_germline_start, v_germline_end | v_numbering_start, v_numbering_end,
        [domain_aa_filled, fwr1_fill_aa, fwr1_fill_ambiguous, fwr1_unfilled,]  (if fill_fwr1)
        d_call, d_call_species, d_identity | d_aa_identity, d_aa_mismatch, d_frame,
        d2_call, d2_call_species, d2_identity | d2_aa_identity, d2_aa_mismatch, d2_frame,
        j_call, j_call_species, j_identity | j_aa_identity, j_aa_mismatch,
        j_germline_start, j_germline_end | j_numbering_start, j_numbering_end,
        c_call, c_call_species, c_identity | c_aa_identity, c_aa_mismatch,
        (``a | b``: igblastn writes the AIRR name ``a``, the other backends
        ``b``; the germline_* pair comes from either IgBLAST backend)
        junction_aa, junction_aa_length,
        [fwr1_aa, cdr1_aa, fwr2_aa, cdr2_aa, fwr3_aa, cdr3_aa, fwr4_aa,]  (if annotate_regions)
        <position columns …>

    Sequences that did not reach the bitscore threshold produce one row with
    ``annotated=False`` and NaN for all domain-specific columns.  Their
    ``top_score`` shows the best score found (useful for diagnosing
    near-miss sequences).
    """
    import pandas as pd

    if seq_ids is not None and len(seq_ids) != len(results):
        raise ValueError("seq_ids length must match results length")

    meta_rows: list[dict[str, Any]] = []
    numbering_rows: list[dict[str, Any]] = []
    for i, res in enumerate(results):
        sid: str | int
        if seq_ids is not None:
            sid = seq_ids[i]
        else:
            sid = res.sequence_id if res.sequence_id is not None else i
        if not res.domains:
            meta_rows.append(_unannotated_row(res, sid))
            numbering_rows.append({})
            continue
        for d_idx, dom in enumerate(res.domains):
            row = _domain_meta_row(
                res, sid, dom, d_idx, res.top_score or None, annotate_regions,
            )
            meta_rows.append(row)
            numbering_rows.append(_numbering_to_dict(dom.numbering))

    # convert_dtypes() for the same reason as the file writers: an integer
    # column stays Int64 when some row has no value, rather than silently
    # becoming float64 and rendering sequence_start as 1.0.
    meta_df = pd.DataFrame(meta_rows).dropna(axis=1, how="all").convert_dtypes()
    numbering_df = pd.DataFrame(numbering_rows)
    return pd.concat([meta_df, numbering_df], axis=1)
