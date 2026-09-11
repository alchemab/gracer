"""
Output formatters: AIRR TSV writer and pandas DataFrame converter.
"""
from __future__ import annotations

import contextlib
import gzip
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:
    from ..models import SequenceResult

from ..numbering.compact import _CompactNumbering
from .germline import GermlineHit  # noqa: F401 — re-exported for type-checking consumers

# CDR/FWR position boundaries (inclusive) per scheme and chain class.
# Insertion positions (e.g. (31, 'A')) belong to whichever region their
# base integer falls in.
_REGION_DEFS: dict[str, dict[str, tuple[int, int]]] = {
    "imgt": {
        "fwr1": (1, 26), "cdr1": (27, 38), "fwr2": (39, 55),
        "cdr2": (56, 65), "fwr3": (66, 104), "cdr3": (105, 117), "fwr4": (118, 128),
    },
    "chothia_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51),
        "cdr2": (52, 56), "fwr3": (57, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "chothia_L": {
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
    "martin_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51),
        "cdr2": (52, 56), "fwr3": (57, 94), "cdr3": (95, 102), "fwr4": (103, 113),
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


def extract_regions(numbering: Any, scheme: str, chain_type: str) -> dict[str, str]:
    """
    Extract FWR/CDR sequences from a numbered domain.

    Returns dict with keys fwr1, cdr1, fwr2, cdr2, fwr3, cdr3, fwr4.
    Gap characters ('-') are excluded. Returns empty dict if no region
    definitions are available for the given scheme/chain_type combination.

    Accepts either the historical list-of-tuples numbering or a
    `_CompactNumbering` view; the compact fast-path skips reification.
    """
    if scheme in ("imgt", "aho"):
        key = scheme
    else:
        chain_class = "H" if chain_type == "H" else "L"
        key = f"{scheme}_{chain_class}"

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


_CHAIN_TYPE_TO_LOCUS = {
    "H": "IGH",
    "K": "IGK",
    "L": "IGL",
    "A": "TRA",
    "B": "TRB",
    "G": "TRG",
    "D": "TRD",
}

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
    "vhh_prob",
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
    "v_aa_mismatch",
    "v_germline_start",
    "v_germline_end",
    "d_call",
    "d_call_species",
    "d_identity",
    "d_aa_mismatch",
    "d_frame",
    "d2_call",
    "d2_call_species",
    "d2_identity",
    "d2_aa_mismatch",
    "d2_frame",
    "j_call",
    "j_call_species",
    "j_identity",
    "j_aa_mismatch",
    "j_germline_start",
    "j_germline_end",
    "c_call",
    "c_call_species",
    "c_identity",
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
# used to key the per-layout bookkeeping cache in _stream_write.
_GAP_MASK = bytes(45 if i == 45 else 120 for i in range(256))


def _compact_items(numbering: Any) -> "Iterable[tuple[int, int, int]] | None":
    """(pos, ins_byte, aa_byte) triples straight from a single-byte-mode
    compact numbering, or None when the caller must fall back to the
    list-of-tuples protocol (list numbering, or two-char insertion codes)."""
    if isinstance(numbering, _CompactNumbering) and len(numbering.ins) == len(numbering.pos):
        return zip(numbering.pos.tolist(), numbering.ins, numbering.aa)
    return None


def _build_result_rows(
    result: SequenceResult,
    seq_id: str,
    annotate_regions: bool,
) -> list[tuple[dict[str, Any], Any]]:
    """
    Convert one SequenceResult into (row_dict, numbering) pairs — one per
    domain, or a single "not annotated" row (numbering None) when
    result.domains is empty.

    row_dict values are native Python types (or None). Position keys are
    strings like "1" or "111A". The domain's numbering object is handed back
    so the writer can derive column order / pruning from it (see
    _positions_in_order).
    """
    top_score = result.top_score if result.top_score else None
    if not result.domains:
        return [({
            "sequence_id": seq_id,
            "sequence_aa": result.sequence,
            "annotated": False,
            "top_score": top_score,
        }, None)]

    rows: list[tuple[dict[str, Any], Any]] = []
    for j, domain in enumerate(result.domains):
        gl = domain.germlines or {}
        v: GermlineHit | None = gl.get("v_gene")
        dg: GermlineHit | None = gl.get("d_gene")
        d2g: GermlineHit | None = gl.get("d2_gene")
        jg: GermlineHit | None = gl.get("j_gene")
        cg: GermlineHit | None = gl.get("c_gene")
        row: dict[str, Any] = {
            "sequence_id": seq_id,
            "sequence_aa": result.sequence,
            "annotated": True,
            "domain_idx": j,
            "productive": domain.productive,
            "stop_codon": domain.stop_codon,
            "contains_x": domain.contains_x,
            "complete_vdj": domain.complete_vdj,
            "truncation_nterm": domain.truncation_nterm,
            "truncation_cterm": domain.truncation_cterm,
            "vhh_prob": domain.vhh_prob,
            "locus": _CHAIN_TYPE_TO_LOCUS.get(domain.chain_type, domain.chain_type),
            "hmm_species": domain.species,
            "top_score": top_score,
            "evalue": domain.evalue,
            "bitscore": domain.bitscore,
            "sequence_start": (domain.start + 1) if domain.start is not None else None,
            "sequence_end": (domain.end + 1) if domain.end is not None else None,
            "v_call": v.call if v else None,
            "v_call_species": v.species if v else None,
            "v_identity": v.identity if v else None,
            "v_aa_mismatch": gl.get("v_aa_mismatch"),
            "v_germline_start": domain.v_germline_start,
            "v_germline_end": domain.v_germline_end,
            "d_call": dg.call if dg else None,
            "d_call_species": dg.species if dg else None,
            "d_identity": dg.identity if dg else None,
            "d_aa_mismatch": gl.get("d_aa_mismatch"),
            "d_frame": gl.get("d_frame"),
            "d2_call": d2g.call if d2g else None,
            "d2_call_species": d2g.species if d2g else None,
            "d2_identity": d2g.identity if d2g else None,
            "d2_aa_mismatch": gl.get("d2_aa_mismatch"),
            "d2_frame": gl.get("d2_frame"),
            "j_call": jg.call if jg else None,
            "j_call_species": jg.species if jg else None,
            "j_identity": jg.identity if jg else None,
            "j_aa_mismatch": gl.get("j_aa_mismatch"),
            "j_germline_start": domain.j_germline_start,
            "j_germline_end": domain.j_germline_end,
            "c_call": cg.call if cg else None,
            "c_call_species": cg.species if cg else None,
            "c_identity": cg.identity if cg else None,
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

        items = _compact_items(domain.numbering)
        if items is not None:
            cache = _POS_KEY_CACHE
            chars = _BYTE_CHR
            for pos, ins_b, aa_b in items:
                ck = (pos << 8) | ins_b
                key = cache.get(ck)
                if key is None:
                    key = str(pos) if ins_b == 32 else f"{pos}{chars[ins_b]}"
                    cache[ck] = key
                row[key] = chars[aa_b]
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


def _layout_key(numbering: Any) -> tuple[bytes, bytes, bytes] | None:
    """Hashable (positions, insertion codes, gap pattern) signature of a
    compact numbering; None for the list form. Two domains with the same
    signature contribute identical column-order / pruning information."""
    if isinstance(numbering, _CompactNumbering):
        return numbering.pos.tobytes(), numbering.ins, numbering.aa.translate(_GAP_MASK)
    return None


def _stream_write(
    labelled_results: Iterable[tuple[str, "SequenceResult"]],
    outfile: str,
    fmt: str,
    annotate_regions: bool,
    chunk_size: int,
) -> None:
    """
    Stream (id, result) pairs into parquet chunk files in a stdlib tempdir, then
    merge to the final output — either concatenated parquet, or per-chunk pandas
    → to_csv('\\t') for TSV. Peak memory is bounded by chunk_size (in rows).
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
    candidate_meta = list(_META_FIELDS) + (_REGION_META_FIELDS if annotate_regions else [])

    def _flush_chunk() -> None:
        if not chunk_buf:
            return
        # Use pandas as intermediate: pa.Table.from_pylist infers the schema
        # from row 0 only and silently drops keys that appear only in later
        # rows. Different domains emit different insertion positions (e.g. a
        # short CDR3 has no 112E), so row 0 rarely carries every key.
        import pandas as pd
        df = pd.DataFrame(chunk_buf)
        for col in candidate_meta:
            if col not in used_meta_cols and col in df.columns and df[col].notna().any():
                used_meta_cols.add(col)
        p = tmpdir / f"chunk_{len(chunk_paths):06d}.parquet"
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p)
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
                if layout is not None:
                    if layout in layouts_seen:
                        continue
                    layouts_seen.add(layout)
                prev = -1
                r = 0
                for pos, ins, is_real in _positions_in_order(numbering):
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

            if len(chunk_buf) >= chunk_size:
                _flush_chunk()
        _flush_chunk()

        sorted_positions = sorted(all_pos, key=lambda p: (p[0], pos_ranks[p]))
        pos_col_names = [f"{p[0]}{p[1]}".strip() for p in sorted_positions]
        keep_cols = [c for c in _META_FIELDS if c in used_meta_cols]
        if annotate_regions:
            keep_cols += [c for c in _REGION_META_FIELDS if c in used_meta_cols]
        keep_cols += pos_col_names

        pos_col_set = frozenset(pos_col_names)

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


def _build_final_schema(chunk_paths: list[Path], keep_cols: list[str]) -> Any:
    """
    Unify per-chunk parquet schemas into one schema whose columns are ordered
    by keep_cols. Position columns (and anything never observed in a chunk)
    default to pa.string() — position values are always AA characters.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    chunk_schemas = [pq.read_schema(p) for p in chunk_paths]
    unified = pa.unify_schemas(chunk_schemas) if chunk_schemas else pa.schema([])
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

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    if outfile == "-":
        _out_ctx: Any = contextlib.nullcontext(sys.stdout)
    elif outfile.lower().endswith(".gz"):
        # gzip.open with mode "wt" gives a text stream; compresslevel=6 matches
        # gzip(1)'s default — a reasonable throughput/size trade-off.
        _out_ctx = gzip.open(outfile, "wt", compresslevel=6)
    else:
        _out_ctx = open(outfile, "w", buffering=1 << 20)
    pos_cols = [c for c in keep_cols if c in pos_col_set]
    meta_cols = [c for c in keep_cols if c not in pos_col_set]
    with _out_ctx as out:
        out.write(sep.join(keep_cols) + "\n")
        writer = csv.writer(out, delimiter=sep, lineterminator="\n")
        for path in chunk_paths:
            df = pq.read_table(path).to_pandas().reindex(columns=keep_cols)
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
                    df[col] = s.where(s.notna(), "").astype(str)
            writer.writerows(df.to_numpy(dtype=object).tolist())


def _merge_chunks_to_parquet(
    chunk_paths: list[Path],
    keep_cols: list[str],
    outfile: str,
) -> None:
    """
    Unify per-chunk parquet schemas, then stream each chunk through a single
    ParquetWriter with the unified schema. Missing columns become nulls.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    final_schema = _build_final_schema(chunk_paths, keep_cols)

    if not chunk_paths:
        pq.write_table(pa.Table.from_pylist([], schema=final_schema), outfile)
        return

    with pq.ParquetWriter(outfile, final_schema) as writer:
        for path in chunk_paths:
            table = pq.read_table(path)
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


def airr_tsv_output(
    labelled_results: Iterable[tuple[str, "SequenceResult"]],
    outfile: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream ``(sequence_id, SequenceResult)`` pairs into an AIRR-format TSV file.
    Peak memory is bounded by ``chunk_size`` rows (default 50k) — the full
    result set is never held in RAM.

    Parameters
    ----------
    labelled_results : iterable of ``(sequence_id, SequenceResult)`` pairs.
                       Typically produced by :func:`stream_gracer_labelled` or
                       by zipping a caller-supplied ID stream onto
                       :func:`stream_gracer` output.
    outfile          : destination path, or ``"-"`` for stdout.
    annotate_regions : when True, append fwr1_aa … fwr4_aa columns.
    chunk_size       : rows buffered per intermediate spill (memory/IO tradeoff).

    Every input sequence yields at least one row. Sequences that did not reach
    the HMM bitscore threshold appear with empty domain columns; their
    top_score column shows the best bitscore found.
    """
    _stream_write(
        labelled_results,
        outfile,
        fmt="tsv",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def airr_csv_output(
    labelled_results: Iterable[tuple[str, "SequenceResult"]],
    outfile: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """Stream ``(sequence_id, SequenceResult)`` pairs into an AIRR-format CSV
    file (comma-delimited).

    Semantics identical to :func:`airr_tsv_output` except columns are separated
    by ``,`` instead of ``\\t``. ``outfile`` may be a path, ``"-"`` for stdout,
    or a ``.gz`` path for gzip-compressed output.
    """
    _stream_write(
        labelled_results,
        outfile,
        fmt="csv",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def airr_parquet_output(
    labelled_results: Iterable[tuple[str, "SequenceResult"]],
    outfile: str,
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream ``(sequence_id, SequenceResult)`` pairs into a Parquet file with the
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
        labelled_results,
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

    One row per domain.  Sequences with no hits produce no rows.
    Numbered positions are expanded into individual columns (e.g. ``"1"``,
    ``"2"``, ``"111A"``); positions absent in a given domain are ``NaN``.

    Parameters
    ----------
    results :
        A list of SequenceResult objects, typically from :func:`gracer.number`.
    seq_ids :
        Optional list of identifiers (strings or ints) aligned with *results*.
        Defaults to 0-based integer indices.
    annotate_regions :
        When True, include fwr1_aa/cdr1_aa/fwr2_aa/cdr2_aa/fwr3_aa/cdr3_aa/fwr4_aa columns.

    Returns
    -------
    pandas.DataFrame with the same column set as :func:`airr_tsv_output`
    (values kept as native types — None instead of empty string), plus
    numbered position columns and optional region columns:

        sequence_id, sequence_aa, annotated, domain_idx,
        productive, stop_codon, contains_x, complete_vdj,
        truncation_nterm, truncation_cterm, vhh_prob,
        locus, hmm_species, top_score, evalue, bitscore,
        sequence_start, sequence_end,
        v_call, v_call_species, v_identity, v_aa_mismatch, v_germline_start, v_germline_end,
        d_call, d_call_species, d_identity, d_aa_mismatch, d_frame,
        d2_call, d2_call_species, d2_identity, d2_aa_mismatch, d2_frame,
        j_call, j_call_species, j_identity, j_aa_mismatch, j_germline_start, j_germline_end,
        c_call, c_call_species, c_identity, c_aa_mismatch,
        junction_aa, junction_aa_length,
        [fwr1_aa, cdr1_aa, fwr2_aa, cdr2_aa, fwr3_aa, cdr3_aa, fwr4_aa,]  (if annotate_regions)
        <position columns …>

    Sequences that did not reach the bitscore threshold produce one row with
    ``annotated=False`` and NaN for all domain-specific columns.  Their
    ``top_score`` shows the best score found (useful for diagnosing
    near-miss sequences).
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required: pip install pandas")

    if seq_ids is not None and len(seq_ids) != len(results):
        raise ValueError("seq_ids length must match results length")

    meta_rows: list[dict[str, Any]] = []
    numbering_rows: list[dict[str, Any]] = []
    for i, res in enumerate(results):
        sid = seq_ids[i] if seq_ids is not None else i
        if not res.domains:
            meta_rows.append({
                "sequence_id": sid,
                "sequence_aa": res.sequence,
                "annotated": False,
                "top_score": res.top_score if res.top_score else None,
            })
            numbering_rows.append({})
            continue
        for d_idx, dom in enumerate(res.domains):
            g = dom.germlines
            v: GermlineHit | None = g.get("v_gene")
            d: GermlineHit | None = g.get("d_gene")
            d2: GermlineHit | None = g.get("d2_gene")
            j: GermlineHit | None = g.get("j_gene")
            c: GermlineHit | None = g.get("c_gene")
            row = {
                "sequence_id": sid,
                "sequence_aa": res.sequence,
                "annotated": True,
                "domain_idx": d_idx,
                "productive": dom.productive,
                "stop_codon": dom.stop_codon,
                "contains_x": dom.contains_x,
                "complete_vdj": dom.complete_vdj,
                "truncation_nterm": dom.truncation_nterm,
                "truncation_cterm": dom.truncation_cterm,
                "vhh_prob": dom.vhh_prob,
                "locus": _CHAIN_TYPE_TO_LOCUS.get(dom.chain_type, dom.chain_type),
                "hmm_species": dom.species,
                "top_score": res.top_score if res.top_score else None,
                "evalue": dom.evalue,
                "bitscore": dom.bitscore,
                "sequence_start": (dom.start + 1) if dom.start is not None else None,
                "sequence_end": (dom.end + 1) if dom.end is not None else None,
                "v_call": v.call if v else None,
                "v_call_species": v.species if v else None,
                "v_identity": v.identity if v else None,
                "v_aa_mismatch": g.get("v_aa_mismatch"),
                "v_germline_start": dom.v_germline_start,
                "v_germline_end": dom.v_germline_end,
                "d_call": d.call if d else None,
                "d_call_species": d.species if d else None,
                "d_identity": d.identity if d else None,
                "d_aa_mismatch": g.get("d_aa_mismatch"),
                "d_frame": g.get("d_frame"),
                "d2_call": d2.call if d2 else None,
                "d2_call_species": d2.species if d2 else None,
                "d2_identity": d2.identity if d2 else None,
                "d2_aa_mismatch": g.get("d2_aa_mismatch"),
                "d2_frame": g.get("d2_frame"),
                "j_call": j.call if j else None,
                "j_call_species": j.species if j else None,
                "j_identity": j.identity if j else None,
                "j_aa_mismatch": g.get("j_aa_mismatch"),
                "j_germline_start": dom.j_germline_start,
                "j_germline_end": dom.j_germline_end,
                "c_call": c.call if c else None,
                "c_call_species": c.species if c else None,
                "c_identity": c.identity if c else None,
                "c_aa_mismatch": g.get("c_aa_mismatch"),
            }
            if annotate_regions:
                # -r gates both region columns and junction_aa.
                regions = dom._regions()
                for label in REGION_LABELS:
                    row[f"{label}_aa"] = regions.get(label) or None
                junc = dom.junction_aa
                row["junction_aa"] = junc
                row["junction_aa_length"] = len(junc) if junc is not None else None
            meta_rows.append(row)
            numbering_rows.append(_numbering_to_dict(dom.numbering))

    meta_df = pd.DataFrame(meta_rows).dropna(axis=1, how="all")
    numbering_df = pd.DataFrame(numbering_rows)
    return pd.concat([meta_df, numbering_df], axis=1)
