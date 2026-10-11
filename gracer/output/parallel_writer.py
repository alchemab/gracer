"""The row-batch writer behind annotate(): rows are built in the pool
workers, and this module spills them, settles the column set, and formats
the spilled parts back in a pool."""
from __future__ import annotations

import gzip
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from .writers import (
    _format_frame_cells,
    _merge_chunks_to_parquet,
    _open_output,
    _part_table,
)
from .rows import (
    _NUMBERING_KEY,
    _TSV_BOOL_FIELDS,
    _expand_positions,
    _final_columns,
    _position_keys,
    _record_layout,
)

# ── Row-batch writer (rows built in the pool workers) ─────────────────────────
#
# annotate() on the hmmer/nw backends does not stream SequenceResults through
# output.airr_*_output; the pool workers build the AIRR row dicts themselves (see
# workers._rows_from_results) and the main process only merges bookkeeping,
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
            from ..runner.pool import _POOL_CTX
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
