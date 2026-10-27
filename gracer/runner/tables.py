"""Entry points that produce AIRR tables: :func:`number_dataframe` returns a
DataFrame and :func:`annotate` writes a file. Both are layered on runner's
streaming path.
"""

from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from ..io import _check_not_input, _infer_output_format, _iter_id_seq_pairs
from ..models import SequenceResult
from ..output.parallel_writer import _RowBatch, write_row_batches
from ..output.writers import (
    airr_csv_output,
    airr_parquet_output,
    airr_tsv_output,
    to_dataframe,
)
from .core import _stream_iter, _validate_call, _validate_top_counts, stream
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
    top_v_alleles: int = 0,
    top_j_alleles: int = 0,
    top_v_genes: int = 0,
    top_j_genes: int = 0,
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
    are resolved by keeping the input value and dropping the duplicate.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    if sequence_column not in df.columns:
        raise ValueError(f"DataFrame must have a {sequence_column!r} column.")

    input_df = df.reset_index(drop=True).copy()
    _row_key = "__gracer_row_idx__"
    input_df[_row_key] = range(len(input_df))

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
            top_v_alleles=top_v_alleles,
            top_j_alleles=top_j_alleles,
            top_v_genes=top_v_genes,
            top_j_genes=top_j_genes,
            species=species,
            score_threshold=score_threshold,
            batch_size=batch_size,
            backend=backend,
        )
    )
    if input_df.empty:
        # No rows, so no column carries a value to be kept, and nothing to
        # join on: the input comes back as it was (arguments still validated).
        return input_df.drop(columns=[_row_key])
    annotated = to_dataframe(
        results,
        seq_ids=list(range(len(input_df))),
        annotate_regions=annotate_regions,
    )
    annotated = annotated.rename(columns={"sequence_id": _row_key})

    input_cols = set(input_df.columns)
    dupes = [c for c in annotated.columns if c in input_cols and c != _row_key]
    if dupes:
        annotated = annotated.drop(columns=dupes)

    merged = input_df.merge(annotated, on=_row_key, how="left")
    return merged.drop(columns=[_row_key])


# Ticks per batch: the hmmer/nw path hands the writer whole _RowBatch objects,
# so batch_size (default 2_000) is the natural granularity.
def _tick_batches(
    batches: "Iterator[_RowBatch]",
    progress: "Callable[[int], None]",
) -> "Iterator[_RowBatch]":
    for batch in batches:
        yield batch
        progress(batch.n_sequences)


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
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    outfile: str,
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_v_alleles: int = 0,
    top_j_alleles: int = 0,
    top_v_genes: int = 0,
    top_j_genes: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
    annotate_regions: bool = False,
    progress: "Callable[[int], None] | None" = None,
) -> None:
    """End-to-end file-in-file-out: reads ``input`` (FASTA/CSV/TSV/Parquet
    path, iterable of sequences, or iterable of ``(id, seq)`` tuples), streams
    through gracer, and writes AIRR-format ``outfile``.

    Output format is inferred from ``outfile``'s suffix:
    ``.tsv[.gz]`` → TSV, ``.csv[.gz]`` → CSV, ``.parquet`` → Parquet.
    Pass ``"-"`` to write TSV to stdout.

    Peak memory is O(``batch_size``) both for input reading and for gracer's
    compute; the writer's spilled row parts add O(50k) rows.

    ``progress``, if given, is called with the number of input sequences
    finished since the last call — once per batch on the hmmer/nw path, in
    fixed ticks on the igblast path. This is what lets the CLI show a progress
    display without rebuilding the pipeline.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    fmt = _infer_output_format(outfile)
    _check_not_input(input, outfile)
    species = _validate_call(backend, scheme, restrict, cdr_definition, species, batch_size)
    _validate_top_counts(top_v_alleles, top_j_alleles, top_v_genes, top_j_genes)

    if backend in ("hmmer", "nw"):
        # Rows are built inside the pool workers and only bookkeeping, a
        # pickle spill and the final (pooled) formatting run on the main
        # process; see parallel_writer.write_row_batches. Output is byte-identical to
        # the SequenceResult path below, which igblast still uses.
        pool_holder: dict[str, Any] = {}
        batches = _stream_iter(
            _iter_id_seq_pairs(input, sequence_column, id_column),
            ncpu=ncpu,
            scheme=scheme,
            restrict=restrict,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            fill_fwr1=fill_fwr1,
            cdr_definition=cdr_definition,
            mutations=mutations,
            top_v_alleles=top_v_alleles,
            top_j_alleles=top_j_alleles,
            top_v_genes=top_v_genes,
            top_j_genes=top_j_genes,
            species=species,
            score_threshold=score_threshold,
            batch_size=batch_size,
            backend=backend,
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
                annotate_regions=annotate_regions,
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

    results = stream(
        input,
        ncpu=ncpu,
        scheme=scheme,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        fill_fwr1=fill_fwr1,
        cdr_definition=cdr_definition,
        mutations=mutations,
        top_v_alleles=top_v_alleles,
        top_j_alleles=top_j_alleles,
        top_v_genes=top_v_genes,
        top_j_genes=top_j_genes,
        species=species,
        score_threshold=score_threshold,
        batch_size=batch_size,
        backend=backend,
        sequence_column=sequence_column,
        id_column=id_column,
    )
    if progress is not None:
        results = _tick_results(results, progress)
    writer(results, outfile, annotate_regions=annotate_regions)
