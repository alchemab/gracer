"""The one AIRR writer: column batches (columns.py) are spilled as they
arrive, the column set is settled once every batch is in, and the spilled
parts are formatted back, in a pool when the run had one."""

from __future__ import annotations

import bisect
import contextlib
import gzip
import os
import pickle
import shutil
import sys
import tempfile
import zlib
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, NamedTuple

from .columns import (
    Columns,
    Layout,
    concat,
    delimited_text,
    parquet_schema,
    parquet_table,
    present_meta,
    record_layouts,
    take,
)
from .columns import from_results as columns_from_results
from .columns import layouts as column_layouts
from .rows import _final_columns

if TYPE_CHECKING:
    from ..models import SequenceResult

# ── Row-batch writer ──────────────────────────────────────────────────────────
#
# On the hmmer/nw backends annotate()'s pool workers build the column batches
# themselves (_rows_from_results, _row_batch) and the main process
# only merges bookkeeping, spills the batches as they came, and — once the
# column set is known — formats the spilled parts back in the pool. Every other writer
# (igblast, airr_*_output, to_dataframe) builds the same batches from
# SequenceResults. The work runs off the main process because, done there
# serially, building and formatting rows was ~70% of the CLI's wall time.

_SUB_CHUNKS_PER_CHUNK = 25


@dataclass(slots=True)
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
    """

    blobs: list[bytes]
    offsets: list[int]
    order: list[tuple[int, int]]
    row_counts: list[int]
    layouts: set[Layout]
    present: set[str]


# ── AIRR columns for a batch of results ──────────────────────────────────────
# Built in annotate()'s pool workers on the hmmer/nw path, and on the main
# process for every other writer (see write_row_batches).


class _RowOutput(NamedTuple):
    """One producer's AIRR columns for its unique sequences, plus the writer's
    column bookkeeping; the per-unique-sequence half of _RowBatch.

    Each blob is one producer's ``(Columns, rows per unique sequence)``,
    pickled and zlib-compressed in the producer, so the main process never
    unpickles or re-pickles a row: it only records where each input's rows
    live.
    """

    blobs: list[bytes]
    offsets: list[int]  # first unique index held by each blob
    row_counts: list[int]  # rows per unique sequence
    layouts: set[Layout]  # the numbering layouts in these rows
    present: set[str]  # meta columns that carried a value
    unnumbered: bool  # whether the scheme left any domain unnumbered


def _rows_from_results(
    results: list[SequenceResult],
    annotate_regions: bool,
) -> _RowOutput:
    """Build AIRR columns for ``results`` (sequence_id left empty; the main
    process fills it in input order) plus the column bookkeeping the writer
    needs: the numbering layouts and which meta columns carry a value.
    ``unnumbered`` says whether the scheme left any domain unnumbered, for the
    main process to report once."""
    cols, counts = columns_from_results(results, [""] * len(results), annotate_regions)
    unnumbered = any(r.unnumbered_domains for r in results)
    blob = zlib.compress(pickle.dumps((cols, counts), protocol=pickle.HIGHEST_PROTOCOL), 1)
    return _RowOutput([blob], [0], counts, column_layouts(cols), present_meta(cols), unnumbered)


def _combine_row_outputs(outputs: list[_RowOutput]) -> _RowOutput:
    combined = _RowOutput(
        [],
        [],
        [],
        set(),
        set(),
        any(o.unnumbered for o in outputs),
    )
    for out in outputs:
        combined.blobs.extend(out.blobs)
        combined.offsets.extend(len(combined.row_counts) + x for x in out.offsets)
        combined.row_counts.extend(out.row_counts)
        combined.layouts.update(out.layouts)
        combined.present.update(out.present)
    return combined


def _row_batch(
    out: _RowOutput,
    ids: list[int],
    batch_to_unique: list[int],
) -> _RowBatch:
    """Map each input sequence, in input order, to its ID and its unique
    sequence's rows. The rows stay in their blobs; the part reader assigns
    IDs and copies duplicates (see _read_part)."""
    return _RowBatch(
        out.blobs,
        out.offsets,
        list(zip(ids, batch_to_unique)),
        [out.row_counts[u] for u in batch_to_unique],
        out.layouts,
        out.present,
    )


# One spilled part is a list of segments, each a row range of one batch:
# (blobs it needs, keyed by blob index; that batch's blob offsets; the
# (sequence_id, unique_index) of the inputs the range touches; and the range
# start/end within those inputs' rows).
_Segment = tuple[dict[int, bytes], list[int], list[tuple[int, int]], int, int]


def _segment_columns(segment: _Segment) -> Columns:
    """Expand one segment to its AIRR rows, in input order: the rows each
    unique sequence produced, labelled with the input's sequence_id, repeated
    for every repeat of a sequence."""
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
        first_row[j] = list(accumulate(counts, initial=base))
        decoded.append(cols)
        base += len(cols)
    batch = concat(decoded)
    rows: list[int] = []
    ids: list[int] = []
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
    part_path, out_path, fmt, sep, meta_cols, pos_cols, compress = args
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


def _open_output(outfile: str) -> Any:
    """Binary context manager for a delimited output: stdout for ``"-"``, gzip
    for a ``.gz`` path (level 6, gzip(1)'s default), else a buffered file."""
    if outfile == "-":
        return contextlib.nullcontext(sys.stdout.buffer)
    if outfile.lower().endswith(".gz"):
        return gzip.open(outfile, "wb", compresslevel=6)
    return open(outfile, "wb", buffering=1 << 20)


def _merge_parquet_parts(
    paths: list[Path],
    schema: Any,
    outfile: str,
    groups: list[int],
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


def _windowed_imap(pool: Any, fn: Any, jobs: list[Any], window: int) -> Iterator[Any]:
    """``pool.imap`` over ``jobs``, in order, with a bounded backlog.

    A single ``imap`` queues every job at once, and when the workers format
    parts faster than the parent writes them the finished parts pile up in
    the parent — measured at ~0.25 MB per 1,000 input sequences. Submitting
    windows of ``window`` jobs (the pool's width), the next queued before the current one is
    drained, keeps every worker busy while capping the backlog at two
    windows (each part ~2.4 MB of text) regardless of input size. A worker
    that dies raises WorkerError rather than stalling the output (see
    runner.pool._WatchedPool).
    """
    window = max(2, window)
    chunks = [jobs[i : i + window] for i in range(0, len(jobs), window)]
    current = pool.imap_collect(fn, chunks[0])
    for following in chunks[1:]:
        queued = pool.imap_collect(fn, following)
        yield from current
        current = queued
    yield from current


def _segment(batch: _RowBatch, cum: list[int], start: int, end: int) -> _Segment:
    """Rows ``start:end`` of ``batch`` as a segment: the inputs whose rows
    overlap them, and only the blobs holding those inputs' unique sequences.
    ``cum`` is the batch's row prefix sums per input."""
    i0 = bisect.bisect_right(cum, start) - 1
    i1 = bisect.bisect_left(cum, end)
    order = batch.order[i0:i1]
    needed = {bisect.bisect_right(batch.offsets, u) - 1 for _, u in order}
    return (
        {j: batch.blobs[j] for j in needed},
        batch.offsets,
        order,
        start - cum[i0],
        end - cum[i0],
    )


class _Spiller:
    """Cuts the incoming rows into parts of ``part_rows`` rows and pickles each
    part to ``tmpdir`` as it fills.

    Rows are also counted into output chunks of ``chunk_size`` rows (a chunk is
    a Parquet row group), and a part never spans two chunks. ``paths[i]`` is
    the part file, ``chunks[i]`` the chunk it belongs to.
    """

    def __init__(self, tmpdir: Path, chunk_size: int, part_rows: int) -> None:
        self.tmpdir = tmpdir
        self.chunk_size = chunk_size
        self.part_rows = part_rows
        self.paths: list[Path] = []
        self.chunks: list[int] = []
        # Row ranges not yet spilled: (batch, its row prefix sums, start, end).
        self._pending: list[tuple[_RowBatch, list[int], int, int]] = []
        self._pending_rows = 0
        self._chunk = -1
        self._chunk_rows = chunk_size  # "full", so the first row opens chunk 0

    def add(self, batch: _RowBatch) -> None:
        cum = list(accumulate(batch.row_counts, initial=0))
        start, n_rows = 0, cum[-1]
        while start < n_rows:
            if self._chunk_rows == self.chunk_size:
                self._chunk += 1
                self._chunk_rows = 0
            take = min(self.chunk_size - self._chunk_rows, n_rows - start)
            self._pending.append((batch, cum, start, start + take))
            self._pending_rows += take
            self._chunk_rows += take
            start += take
            while self._pending_rows >= self.part_rows:
                self._spill(self.part_rows)
            if self._chunk_rows == self.chunk_size and self._pending_rows:
                self._spill(self._pending_rows)  # close the part with its chunk

    def finish(self) -> None:
        if self._pending_rows:
            self._spill(self._pending_rows)

    def _spill(self, n: int) -> None:
        """Write the first ``n`` pending rows as one part.

        The blobs are already zlib-compressed by their producers (~164
        B/row), so the part is written as a plain pickle. The spill has to
        survive until the column set is known, so its size is what bounds
        temp-disk for the whole run.
        """
        import pickle

        segments: list[_Segment] = []
        while n > 0:
            batch, cum, start, end = self._pending[0]
            k = min(n, end - start)
            segments.append(_segment(batch, cum, start, start + k))
            if start + k == end:
                self._pending.pop(0)
            else:
                self._pending[0] = (batch, cum, start + k, end)
            n -= k
            self._pending_rows -= k
        path = self.tmpdir / f"part_{len(self.paths):06d}.pkl"
        with open(path, "wb") as fh:
            fh.write(pickle.dumps(segments, protocol=pickle.HIGHEST_PROTOCOL))
        self.paths.append(path)
        self.chunks.append(self._chunk)


def _formatting_pool(pool: Any, pool_holder: dict[str, Any] | None) -> tuple[Any, int]:
    """A fresh pool, as wide as the numbering ``pool`` (a _GrowingPool), which
    it releases; and that width.

    Formatting in the numbering workers ran on top of the heap numbering had
    churned, which the allocator does not return: on a 2M-sequence nw run a
    fresh pool lowered the peak from ~4.25 to ~3.4 GB.
    """
    from ..runner.pool import _POOL_CTX

    width: int = pool.width
    pool.terminate()
    pool.join()
    if pool_holder is not None:
        pool_holder["pool"] = None
    return _POOL_CTX.Pool(width), width


def _write_formatted(
    formatted: Iterable[Any],
    outfile: str,
    fmt: str,
    header: str,
    compress: str | None,
    schema: Any,
    chunks: list[int],
) -> None:
    """Write the formatted parts, in order, to ``outfile`` under ``header``."""
    if fmt == "parquet":
        # Row groups stay at chunk_size rows: parts are formatted finely for
        # parallelism, then re-joined by their chunk.
        _merge_parquet_parts([Path(p) for p in formatted], schema, outfile, chunks)
        return
    # Parts compressed in the pool are gzip members already, so the file
    # takes them as they are.
    sink = open(outfile, "wb", buffering=1 << 20) if compress else _open_output(outfile)
    with sink as out:
        out.write(_encode_part(header + "\n", compress))
        for blob in formatted:
            out.write(blob)


def write_row_batches(
    batches: Iterable[_RowBatch],
    outfile: str,
    fmt: str,
    chunk_size: int = 50_000,
    pool_holder: dict[str, Any] | None = None,
    parquet_metadata: dict[str, str] | None = None,
    keep_meta: Iterable[str] = (),
) -> None:
    """Write AIRR output from :class:`_RowBatch` objects: columns built by the
    pool workers on the hmmer/nw path, or from SequenceResults on the main
    process for every other caller (see writers.py). ``fmt`` is ``'tsv'`` / ``'csv'`` / ``'parquet'`` (see
    ``io._infer_output_format``). ``pool_holder`` is the dict the producer
    stores its ``multiprocessing.Pool`` in (under ``"pool"``) once it has
    spawned one — looked up only after the batches are exhausted, so parts
    are formatted in parallel whenever the alignment ran in a pool and
    serially otherwise. ``parquet_metadata`` is stored as the Parquet file's
    key-value metadata, which readers that do not ask for it ignore.
    ``keep_meta`` names metadata columns to write even when no row fills
    them (the call columns a run asked for).

    Peak memory is O(``chunk_size``) rows; parts of ``chunk_size /
    _SUB_CHUNKS_PER_CHUNK`` rows are spilled so the final formatting can be
    split finely across the pool. A part holds the producers' compressed
    column blobs plus where each input's rows sit in them; the main process
    never decodes a row.
    """
    if fmt not in ("tsv", "csv", "parquet"):
        raise ValueError(f"Unknown output format: {fmt!r}")
    # The spiller advances chunk_size rows at a time, so it would never finish
    # below 1: at 0 it spins, below 0 it writes empty parts until the disk fills.
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, not {chunk_size!r}")
    # Before the first batch: the producers are lazy, so a missing directory
    # otherwise surfaced only when the file was opened, after every sequence
    # had been numbered.
    if outfile != "-" and not Path(outfile).parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {str(Path(outfile).parent)!r}")
    sep = "," if fmt == "csv" else "\t"
    tmpdir = Path(tempfile.mkdtemp(prefix="gracer_out_"))
    try:
        # Spill every batch, recording the layouts and meta columns it holds.
        spiller = _Spiller(tmpdir, chunk_size, max(1, chunk_size // _SUB_CHUNKS_PER_CHUNK))
        pos_ranks: dict[tuple[int, str], int] = {}
        all_pos: set[tuple[int, str]] = set()
        used_meta_cols: set[str] = set(keep_meta)
        layouts_seen: set[Layout] = set()
        for batch in batches:
            record_layouts(batch.layouts, layouts_seen, pos_ranks, all_pos)
            used_meta_cols |= batch.present
            spiller.add(batch)
        spiller.finish()

        # The column set is settled; format the parts against it.
        meta_cols, pos_cols = _final_columns(pos_ranks, all_pos, used_meta_cols)
        pool = pool_holder.get("pool") if pool_holder else None
        format_pool, width = (
            _formatting_pool(pool, pool_holder)
            if pool is not None and len(spiller.paths) > 1
            else (None, 0)
        )
        try:
            # In the pool, parts for a .gz output come back as gzip members, so
            # compression runs across the pool: it cut the formatting phase of
            # a 2M-sequence run from ~50 s to ~20 s.
            gz_out = outfile != "-" and outfile.lower().endswith(".gz")
            compress = "gzip" if format_pool is not None and gz_out and fmt != "parquet" else None
            jobs = [
                (
                    str(p),
                    str(tmpdir / f"out_{i:06d}.parquet"),
                    fmt,
                    sep,
                    meta_cols,
                    pos_cols,
                    compress,
                )
                for i, p in enumerate(spiller.paths)
            ]
            formatted: Iterable[Any] = (
                _windowed_imap(format_pool, _format_part_job, jobs, width)
                if format_pool is not None
                else (_format_part_job(j) for j in jobs)
            )
            try:
                _write_formatted(
                    formatted,
                    outfile,
                    fmt,
                    sep.join(meta_cols + pos_cols),
                    compress,
                    parquet_schema(meta_cols, pos_cols).with_metadata(parquet_metadata or {})
                    if fmt == "parquet"
                    else None,
                    spiller.chunks,
                )
            except BaseException:
                # A part-written file would pass for a finished run.
                if outfile != "-":
                    Path(outfile).unlink(missing_ok=True)
                raise
        finally:
            if format_pool is not None:
                format_pool.terminate()
                format_pool.join()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
