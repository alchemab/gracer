"""Entry points that produce AIRR tables: :func:`number_dataframe` returns a
DataFrame and :func:`annotate` writes a file. Both are layered on runner's
streaming path.
"""

import os
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from ..exceptions import GracerWarning
from ..io import _check_not_input, _infer_output_format, _iter_id_seq_pairs
from ..models import SequenceResult
from ..output.parallel_writer import _RowBatch, write_row_batches
from ..output.writers import (
    airr_csv_output,
    airr_parquet_output,
    airr_tsv_output,
    to_dataframe,
)
from .core import _stream_iter, _validate_call, _validate_top_germlines, stream
from .pool import _count_input_sequences


def number_dataframe(
    df: Any,
    sequence_column: str = "sequence_aa",
    annotate_regions: bool = False,
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_germlines: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
) -> Any:
    """Number a pandas DataFrame and return a new DataFrame with the
    original columns joined to gracer's AIRR-style output columns.

    ``df`` must contain a column named ``sequence_column`` (default
    ``sequence_aa``) with amino-acid sequence strings. Rows are duplicated
    when a sequence yields multiple domains (relevant to the ``hmmer``
    backend); sequences with no domain hits produce one row with
    ``annotated=False``.

    Column name collisions between the input DataFrame and gracer's output
    are resolved by keeping the input value and dropping the duplicate, with
    a warning naming them (the sequence column aside): numbering gracer's own
    output again would otherwise keep its old calls and positions beside the
    new run's columns. Drop them first to replace them.

    A ``cdr_definition`` implies ``annotate_regions``: the definition only
    changes the region columns.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    annotate_regions = annotate_regions or cdr_definition is not None
    if sequence_column not in df.columns:
        raise ValueError(f"DataFrame must have a {sequence_column!r} column.")

    # Joined back on position: gracer's sequence_id is the row's position
    # here, so no key column is added that could collide with the caller's.
    input_df = df.reset_index(drop=True)

    results = list(
        stream(
            input_df[sequence_column].tolist(),
            ncpu=ncpu,
            scheme=scheme,
            restrict=restrict,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            fill_fwr1=fill_fwr1,
            cdr_definition=cdr_definition,
            mutations=mutations,
            top_germlines=top_germlines,
            species=species,
            score_threshold=score_threshold,
            batch_size=batch_size,
            backend=backend,
        )
    )
    if input_df.empty:
        # No rows, so no column carries a value to be kept, and nothing to
        # join on: the input comes back as it was (arguments still validated).
        return input_df.copy()
    annotated = to_dataframe(
        results,
        seq_ids=list(range(len(input_df))),
        annotate_regions=annotate_regions,
    )
    annotated = annotated.set_index("sequence_id")
    collided = [c for c in annotated.columns if c in input_df.columns]
    kept = [c for c in collided if c != sequence_column]
    if kept:
        shown = ", ".join(kept[:10]) + (f" and {len(kept) - 10} more" if len(kept) > 10 else "")
        warnings.warn(
            f"number_dataframe kept the input's values for {len(kept)} column(s) "
            f"its output also has, not this run's: {shown}. Drop them from the "
            "input to get this run's values.",
            GracerWarning,
            stacklevel=2,
        )
    annotated = annotated.drop(columns=collided)
    merged = input_df.merge(annotated, left_index=True, right_index=True, how="left")
    return merged.reset_index(drop=True)


# Ticks per batch: the hmmer/nw path hands the writer whole _RowBatch objects,
# so batch_size (default 2_000) is the natural granularity.
def _tick_batches(
    batches: "Iterator[_RowBatch]",
    progress: "Callable[[int], None]",
) -> "Iterator[_RowBatch]":
    for batch in batches:
        yield batch
        # Input sequences, not rows: a sequence's rows are its domains.
        progress(len(batch.order))


# Ticks in fixed chunks so the callback overhead stays negligible on the
# per-result igblast path.
_PROGRESS_TICK = 500


def _tick_results(
    results: "Iterator[SequenceResult]",
    progress: "Callable[[int], None]",
) -> "Iterator[SequenceResult]":
    pending = 0
    for res in results:
        yield res
        pending += 1
        if pending >= _PROGRESS_TICK:
            progress(pending)
            pending = 0
    if pending:
        progress(pending)


def annotate(
    input: "Iterable[str] | str | Path",
    outfile: "str | os.PathLike[str]",
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_germlines: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    annotate_regions: bool = False,
    progress: "Callable[[int], None] | None" = None,
) -> None:
    """End-to-end file-in-file-out: reads ``input`` (FASTA/CSV/TSV/Parquet
    path, or an iterable of sequences), streams through gracer, and writes
    AIRR-format ``outfile``. Each row's ``sequence_id`` is its input record's
    0-based position.

    Output format is inferred from ``outfile``'s suffix:
    ``.tsv[.gz]`` → TSV, ``.csv[.gz]`` → CSV, ``.parquet`` → Parquet.
    Pass ``"-"`` to write TSV to stdout.

    Peak memory is O(``batch_size``) both for input reading and for gracer's
    compute; the writer's spilled row parts add O(50k) rows.

    ``progress``, if given, is called with the number of input sequences
    finished since the last call — once per batch on the hmmer/nw path, in
    fixed ticks on the igblast path. This is what lets the CLI show a progress
    display without rebuilding the pipeline.

    A ``cdr_definition`` implies ``annotate_regions``: the definition only
    changes the region columns.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    annotate_regions = annotate_regions or cdr_definition is not None
    outfile = os.fspath(outfile)
    fmt = _infer_output_format(outfile)
    _check_not_input(input, outfile)
    _validate_top_germlines(top_germlines)
    call = _validate_call(
        input, backend, scheme, restrict, cdr_definition, species, batch_size, ncpu, score_threshold
    )

    if backend in ("hmmer", "nw"):
        # Rows are built inside the pool workers and only bookkeeping, a
        # pickle spill and the final (pooled) formatting run on the main
        # process; see parallel_writer.write_row_batches. Output is byte-identical to
        # the SequenceResult path below, which igblast still uses.
        pool_holder: dict[str, Any] = {}
        batches = _stream_iter(
            _iter_id_seq_pairs(input, sequence_column),
            call,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            fill_fwr1=fill_fwr1,
            mutations=mutations,
            top_germlines=top_germlines,
            batch_size=batch_size,
            _emit_rows=annotate_regions,
            _total_hint=_count_input_sequences(input),
            _pool_holder=pool_holder,
        )
        if progress is not None:
            batches = _tick_batches(batches, progress)
        try:
            write_row_batches(
                batches,
                outfile,
                fmt,
                pool_holder=pool_holder,
            )
        finally:
            pool = pool_holder.get("pool")
            if pool is not None:
                pool.terminate()
                pool.join()
        return

    writer = {
        "tsv": airr_tsv_output,
        "csv": airr_csv_output,
        "parquet": airr_parquet_output,
    }[fmt]

    # igblast reads none of the numbering options.
    results = _stream_iter(_iter_id_seq_pairs(input, sequence_column), call, batch_size=batch_size)
    if progress is not None:
        results = _tick_results(results, progress)
    writer(results, outfile, annotate_regions=annotate_regions)
