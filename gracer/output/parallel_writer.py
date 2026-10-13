"""The one AIRR writer: column batches (columns.py) are spilled as they
arrive, the column set is settled once every batch is in, and the spilled
parts are formatted back, in a pool when the run had one."""
from __future__ import annotations

import contextlib
import gzip
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

from .columns import (
    Columns,
    concat,
    delimited_text,
    parquet_schema,
    parquet_table,
    take,
)
from .columns import Layout, record_layouts
from .rows import _final_columns

# ── Row-batch writer ──────────────────────────────────────────────────────────
#
# On the hmmer/nw backends annotate()'s pool workers build the column batches
# themselves (workers._columns_output) and the main process only merges
# bookkeeping, spills the batches as they came, and — once the column set is
# known — formats the spilled parts back in the pool. Every other writer
# (igblast, airr_*_output, to_dataframe) builds the same batches from
# SequenceResults. Why the work moved off the main process:
# docs/parallel_writer_plan.md.

_SUB_CHUNKS_PER_CHUNK = 25


class _RowBatch:
    """What the pool tasks (or the serial path) hand the writer for a batch
    of input sequences, in input order.

    The AIRR rows themselves stay where the producer put them: ``blobs`` are
    zlib-compressed pickles of ``(Columns, rows per unique sequence)``, blob
    ``j`` holding unique sequences from ``offsets[j]`` on. The main process
    never unpickles a row. It passes blobs through to the spilled parts, and the
    part reader expands them (:func:`_read_part`).

    order       – ``(sequence_id, unique_index)`` per input sequence.
    row_counts  – rows (domains) each input sequence contributes.
    layouts     – the numbering layouts in the batch (columns.Layout);
                  drives column order/pruning.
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
        layouts: "set[Layout]",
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


def _segment_columns(segment: _Segment) -> Columns:
    """Expand one segment to its AIRR rows, in input order: the rows each
    unique sequence produced, labelled with the input's sequence_id, repeated
    for every repeat of a sequence."""
    import bisect
    import pickle
    import zlib

    blobs, offsets, order, start, end = segment
    # Each blob holds (Columns, rows per unique sequence) for the unique
    # sequences from offsets[j] on. Decode the needed blobs into one batch
    # and pick rows out of it by index.
    decoded: list[Columns] = []
    first_row: dict[int, list[int]] = {}
    base = 0
    for j in sorted(blobs):
        cols, counts = pickle.loads(zlib.decompress(blobs[j]))
        starts = [base]
        for c in counts:
            starts.append(starts[-1] + c)
        first_row[j] = starts
        decoded.append(cols)
        base += len(cols)
    batch = concat(decoded)
    rows: list[int] = []
    ids: list[str] = []
    for seq_id, u in order:
        j = bisect.bisect_right(offsets, u) - 1
        starts = first_row[j]
        k = u - offsets[j]
        rows.extend(range(starts[k], starts[k + 1]))
        ids.extend([seq_id] * (starts[k + 1] - starts[k]))
    rows, ids = rows[start:end], ids[start:end]
    out = take(batch, rows)
    out.meta["sequence_id"] = ids
    return out


def _read_part(part_path: str) -> Columns:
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
    return concat([_segment_columns(seg) for seg in segments])


def _format_part_job(args: tuple[Any, ...]) -> Any:
    """Pool task: format one spilled part.

    Delimited formats return the text as bytes for the parent to append —
    writing it to a file first would put a second full copy of the output on
    disk. Parquet returns a path, since the merge re-reads the table. Every
    column has one type for the whole run (columns.META_SCHEMA), so a part
    prints the same whichever rows it holds.

    An optional seventh argument, ``"gzip"``, returns the delimited text as
    one gzip member for a ``.gz`` output: the parent concatenates the members,
    which is a valid gzip file, so compression runs in the pool rather than
    in the parent.
    """
    part_path, out_path, fmt, sep, meta_cols, pos_cols, *rest = args
    compress = rest[0] if rest else None
    cols = _read_part(str(part_path))
    if fmt == "parquet":
        import pyarrow.parquet as pq
        pq.write_table(parquet_table(cols, meta_cols, pos_cols), str(out_path))
        return str(out_path)
    return _encode_part(delimited_text(cols, meta_cols, pos_cols, sep), compress)


def _encode_part(text: str, compress: str | None) -> bytes:
    """A formatted part as bytes: raw, or one gzip member."""
    data = text.encode()
    if compress == "gzip":
        # mtime=0 keeps the output byte-reproducible across runs.
        return gzip.compress(data, compresslevel=6, mtime=0)
    return data


def _open_output(outfile: str, binary: bool) -> Any:
    """Context manager for a delimited output: stdout for ``"-"``, gzip for a
    ``.gz`` path (level 6, gzip(1)'s default), else a buffered file."""
    if outfile == "-":
        return contextlib.nullcontext(sys.stdout.buffer if binary else sys.stdout)
    if outfile.lower().endswith(".gz"):
        return gzip.open(outfile, "wb" if binary else "wt", compresslevel=6)
    return open(outfile, "wb" if binary else "w", buffering=1 << 20)


def _merge_parquet_parts(
    paths: list[Path], schema: Any, outfile: str, groups: list[int],
) -> None:
    """Concatenate formatted parquet parts into ``outfile``. ``groups[i]`` is
    the output chunk ``paths[i]`` belongs to; a chunk's parts become one row
    group, so row groups stay at ``chunk_size`` rows although the parts are
    formatted finely in parallel."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pq.ParquetWriter(outfile, schema) as writer:
        if not paths:
            writer.write_table(schema.empty_table())
            return
        batch: list[Any] = []
        prev = groups[0]
        for path, g in zip(paths, groups):
            if g != prev and batch:
                writer.write_table(pa.concat_tables(batch))
                batch = []
            prev = g
            batch.append(pq.read_table(path, schema=schema))
        if batch:
            writer.write_table(pa.concat_tables(batch))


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
    """Write AIRR output from :class:`_RowBatch` objects: columns built by the
    pool workers on the hmmer/nw path, or from SequenceResults on the main
    process for every other caller (see writers.py). ``fmt`` is ``'tsv'`` / ``'csv'`` / ``'parquet'`` (see
    ``io._infer_output_format``). ``pool_holder`` is the dict the producer
    stores its ``multiprocessing.Pool`` in (under ``"pool"``) once it has
    spawned one — looked up only after the batches are exhausted, so parts
    are formatted in parallel whenever the alignment ran in a pool and
    serially otherwise.

    Peak memory is O(``chunk_size``) rows; parts of ``chunk_size /
    _SUB_CHUNKS_PER_CHUNK`` rows are spilled so the final formatting can be
    split finely across the pool. A part holds the producers' compressed
    column blobs plus where each input's rows sit in them; the main process
    never decodes a row.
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
            record_layouts(batch.layouts, layouts_seen, pos_ranks, all_pos)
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
        meta_cols = [c for c in keep_cols if c not in pos_col_set]
        pos_cols = keep_cols[len(meta_cols):]

        pool = pool_holder.get("pool") if pool_holder else None
        pooled = pool is not None and len(part_paths) > 1
        # In the pool, parts for a .gz output come back as gzip members written
        # straight into the file, so compression runs across the pool: it cut
        # the formatting phase of a 2M-sequence run from ~50 s to ~20 s.
        gz_out = outfile != "-" and outfile.lower().endswith(".gz")
        compress = "gzip" if (pooled and gz_out and fmt != "parquet") else None
        jobs = [
            (str(p), str(tmpdir / f"out_{i:06d}.parquet"), fmt, sep, meta_cols, pos_cols, compress)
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
                _merge_parquet_parts(
                    [Path(p) for p in formatted], parquet_schema(meta_cols, pos_cols),
                    outfile, part_chunk,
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
