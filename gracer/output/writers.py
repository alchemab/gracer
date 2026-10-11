"""
Output formatters: the AIRR TSV/CSV/Parquet writers for SequenceResults and
the pandas DataFrame converter. annotate() on hmmer/nw writes through
parallel_writer instead, which shares the formatting helpers here.
"""
from __future__ import annotations

import contextlib
import gzip
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

if TYPE_CHECKING:
    from ..models import SequenceResult

from .rows import (
    _BYTE_CHR,
    _POS_KEY_CACHE,
    _TSV_BOOL_FIELDS,
    _build_result_rows,
    _compact_items,
    _domain_meta_row,
    _final_columns,
    _layout_key,
    _meta_candidates,
    _positions_in_order,
    _record_layout,
    _unannotated_row,
)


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
        [fwr1_fill_aa, fwr1_fill_ambiguous, fwr1_unfilled,]  (if fill_fwr1)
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
