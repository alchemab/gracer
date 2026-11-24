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
from ..output.parallel_writer import _RowBatch, write_row_batches
from ..output.rows import AIRR_REQUIRED
from ..output.writers import _row_batches, _to_dataframe
from .core import (
    _sequence_column,
    _stream_iter,
    _validate_call,
    _validate_top_germlines,
    stream,
)
from .domains import germline_requested
from .pool import _count_input_sequences
from .provenance import PARQUET_KEY, render, run_record, sidecar_path


def number_dataframe(
    df: Any,
    sequence_column: str | None = None,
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
    nucleotide: bool = False,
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
    sequence_column = _sequence_column(sequence_column, backend, nucleotide)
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
            nucleotide=nucleotide,
        )
    )
    if input_df.empty:
        # No rows, so no column carries a value to be kept, and nothing to
        # join on: the input comes back as it was (arguments still validated).
        return input_df.copy()
    annotated = _to_dataframe(
        results,
        list(range(len(input_df))),
        annotate_regions,
        keep_meta=_kept_columns(
            backend,
            assign_germline,
            assign_d_gene,
            assign_c_gene,
            fill_fwr1,
            mutations,
            top_germlines,
        ),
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


def _kept_columns(
    backend: str,
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    fill_fwr1: bool,
    mutations: bool,
    top_germlines: int,
) -> tuple[str, ...]:
    """Call columns written even when every row leaves them empty, for each
    call the run asked for, so a run in which nothing got a call says so
    rather than dropping the column. igblast reads none of these options."""
    if backend not in ("hmmer", "nw"):
        return ()
    vj = germline_requested(
        assign_germline, assign_d_gene, assign_c_gene, fill_fwr1, mutations, top_germlines
    )
    return (
        (("v_call", "j_call") if vj else ())
        + (("d_call",) if assign_d_gene else ())
        + (("c_call",) if assign_c_gene else ())
    )


# Ticks per batch, in input sequences: a sequence's rows are its domains.
def _tick_batches(
    batches: "Iterator[_RowBatch]",
    progress: "Callable[[int], None]",
) -> "Iterator[_RowBatch]":
    for batch in batches:
        yield batch
        progress(len(batch.order))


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
    sequence_column: str | None = None,
    annotate_regions: bool = False,
    nucleotide: bool = False,
    airr_strict: bool = False,
    progress: "Callable[[int], None] | None" = None,
) -> None:
    """End-to-end file-in-file-out: reads ``input`` (FASTA/CSV/TSV/Parquet
    path, or an iterable of sequences), streams through gracer, and writes
    AIRR-format ``outfile``. Each row's ``sequence_id`` is its input record's
    0-based position.

    Output format is inferred from ``outfile``'s suffix:
    ``.tsv[.gz]`` → TSV, ``.csv[.gz]`` → CSV, ``.parquet`` → Parquet.
    Pass ``"-"`` to write TSV to stdout.

    Beside a file output it writes ``<outfile>.gracer.yml``: the gracer
    version, the run's options and the installed database's lockfile, so
    ``gracer db build --build-config <outfile>.gracer.yml`` rebuilds the
    database that produced it. A Parquet output also carries that record in
    its key-value metadata under ``"gracer"``. See
    :mod:`gracer.runner.provenance`.

    Peak memory is O(``batch_size``) both for input reading and for gracer's
    compute; the writer's spilled row parts add O(50k) rows.

    ``progress``, if given, is called with the number of input sequences
    finished since the last call, once per batch. This is what lets the CLI
    show a progress display without rebuilding the pipeline.

    A ``cdr_definition`` implies ``annotate_regions``: the definition only
    changes the region columns.

    ``airr_strict`` writes every column the AIRR Rearrangement schema
    requires (``rows.AIRR_REQUIRED``), empty where gracer has no value for
    it, so the file passes ``airr.validate_rearrangement``. It implies
    ``annotate_regions``, which fills ``junction_aa``.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    annotate_regions = annotate_regions or cdr_definition is not None or airr_strict
    outfile = os.fspath(outfile)
    fmt = _infer_output_format(outfile)
    _check_not_input(input, outfile)
    _validate_top_germlines(top_germlines)
    call = _validate_call(
        input,
        backend,
        scheme,
        restrict,
        cdr_definition,
        species,
        batch_size,
        ncpu,
        score_threshold,
        nucleotide,
    )
    sequence_column = _sequence_column(sequence_column, backend, nucleotide)
    record = None
    if outfile != "-":
        options: dict[str, Any] = {"regions": annotate_regions, "airr_strict": airr_strict}
        if backend in ("hmmer", "nw"):
            options.update(
                assign_germline=assign_germline,
                assign_d_gene=assign_d_gene,
                assign_c_gene=assign_c_gene,
                fill_fwr1=fill_fwr1,
                mutations=mutations,
                top_germlines=top_germlines,
            )
        record = render(
            run_record(call, input, options, sequence_column), Path(outfile).resolve().parent
        )
        # A record left from an earlier run must not outlive the file it
        # describes, should this run fail before writing its own.
        sidecar_path(outfile).unlink(missing_ok=True)

    pairs = _iter_id_seq_pairs(input, sequence_column)
    pool_holder: dict[str, Any] = {}
    batches: Iterator[_RowBatch]
    if backend in ("hmmer", "nw"):
        # Rows are built inside the pool workers and only bookkeeping, a
        # pickle spill and the final (pooled) formatting run on the main
        # process; see parallel_writer.write_row_batches.
        batches = _stream_iter(
            pairs,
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
    else:
        # igblast reads none of the numbering options; its results become the
        # same batches on the main process.
        batches = _row_batches(_stream_iter(pairs, call, batch_size=batch_size), annotate_regions)
    if progress is not None:
        batches = _tick_batches(batches, progress)
    try:
        write_row_batches(
            batches,
            outfile,
            fmt,
            pool_holder=pool_holder,
            parquet_metadata={PARQUET_KEY: record} if record else None,
            keep_meta=_kept_columns(
                backend,
                assign_germline,
                assign_d_gene,
                assign_c_gene,
                fill_fwr1,
                mutations,
                top_germlines,
            )
            + (AIRR_REQUIRED if airr_strict else ()),
        )
        if record is not None:
            sidecar_path(outfile).write_text(record, encoding="utf-8")
    finally:
        pool = pool_holder.get("pool")
        if pool is not None:
            pool.terminate()
            pool.join()
