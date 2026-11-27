"""
The public AIRR writers for SequenceResults and the pandas DataFrame
converter. All of them build the same column batches (columns.py); the file
writers serialise them through the one writer
(parallel_writer.write_row_batches), and to_dataframe converts them directly.
"""

from __future__ import annotations

import os
import re
from itertools import batched
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Sequence

if TYPE_CHECKING:
    import pandas as pd

    from ..models import SequenceResult

from .columns import dataframe, from_results, layouts, present_meta, record_layouts
from .rows import _final_columns

_BATCH = 2_000

# Control characters (C0, DEL, NEL), the Unicode line and paragraph
# separators, and lone surrogates. Each breaks a TSV/CSV line for some reader
# (pandas stops at NUL; str.splitlines() splits on NEL and U+2028/9), and a
# surrogate cannot be encoded at all, which used to abort the write after the
# whole run had been computed.
_BAD_ID_CHARS = re.compile("[\x00-\x1f\x7f\x85\u2028\u2029\ud800-\udfff]")


def _check_id(sequence_id: Any, record: int) -> Any:
    """``sequence_id``, or ValueError naming the record when its text holds
    a character :data:`_BAD_ID_CHARS` matches. gracer's own IDs are input
    positions; only an ID the caller set or passed can hold one."""
    if not isinstance(sequence_id, int):
        bad = _BAD_ID_CHARS.search(str(sequence_id))
        if bad is not None:
            raise ValueError(
                f"sequence_id {sequence_id!r} of record {record} contains "
                f"{bad.group()!r}; IDs may not hold control characters, line "
                "separators or lone surrogates."
            )
    return sequence_id


def _labelled(results: Iterable["SequenceResult"]) -> Iterator[tuple[int, "SequenceResult"]]:
    """``(sequence_id, result)`` pairs for the writer; a result without an ID
    is labelled with its 0-based index, as :func:`to_dataframe` does."""
    for i, res in enumerate(results):
        yield (_check_id(res.sequence_id, i) if res.sequence_id is not None else i), res


def _row_batches(
    results: Iterable["SequenceResult"],
    annotate_regions: bool,
) -> Iterator[Any]:
    """The writer's batches for ``results``, built on the main process."""
    from .parallel_writer import _row_batch, _rows_from_results

    for chunk in batched(_labelled(results), _BATCH):
        out = _rows_from_results([r for _, r in chunk], annotate_regions)
        yield _row_batch(out, [sid for sid, _ in chunk], list(range(len(chunk))))


def _stream_write(
    results: Iterable["SequenceResult"],
    outfile: str | os.PathLike[str],
    fmt: str,
    annotate_regions: bool,
    chunk_size: int,
) -> None:
    from .parallel_writer import write_row_batches

    write_row_batches(
        _row_batches(results, annotate_regions),
        os.fspath(outfile),
        fmt,
        chunk_size=chunk_size,
    )


def airr_tsv_output(
    results: Iterable["SequenceResult"],
    outfile: str | os.PathLike[str],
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
    annotate_regions : when True, append junction_aa, junction_aa_length and
                       fwr1_aa … fwr4_aa columns.
    chunk_size       : rows buffered per intermediate spill (a positive integer;
                       memory/IO tradeoff).

    Every input sequence yields at least one row. Sequences that did not reach
    the HMM bitscore threshold appear with empty domain columns; their
    top_score column shows the best bitscore found.
    """
    _stream_write(
        results,
        outfile,
        fmt="tsv",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def airr_csv_output(
    results: Iterable["SequenceResult"],
    outfile: str | os.PathLike[str],
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """Stream SequenceResults into an AIRR-format CSV file (comma-delimited).

    Semantics identical to :func:`airr_tsv_output` except columns are separated
    by ``,`` instead of ``\\t``. ``outfile`` may be a path, ``"-"`` for stdout,
    or a ``.gz`` path for gzip-compressed output.
    """
    _stream_write(
        results,
        outfile,
        fmt="csv",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def airr_parquet_output(
    results: Iterable["SequenceResult"],
    outfile: str | os.PathLike[str],
    annotate_regions: bool = False,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream SequenceResults into a Parquet file with the
    same column set as :func:`airr_tsv_output`. Position columns are sorted
    deterministically by (integer_position, insertion_rank). A position cell
    holds the residue, '-' for a gap inside the stretch the domain's
    alignment covers, or null outside it (not observed); empty meta fields are
    null.

    Peak memory is bounded by ``chunk_size`` rows.
    """
    outfile = os.fspath(outfile)
    if outfile == "-":
        raise ValueError("Parquet output needs a file path; it cannot be written to stdout ('-').")
    if outfile.lower().endswith(".gz"):
        raise ValueError(
            "Parquet files have built-in columnar compression; do not add a '.gz' suffix."
        )
    _stream_write(
        results,
        outfile,
        fmt="parquet",
        annotate_regions=annotate_regions,
        chunk_size=chunk_size,
    )


def to_dataframe(
    results: list[SequenceResult],
    # Sequence (not list) so covariance accepts a plain list[str] of IDs;
    # only len() and indexing are used below.
    seq_ids: Sequence[str | int] | None = None,
    annotate_regions: bool = False,
) -> "pd.DataFrame":
    """
    Flatten a list of SequenceResult objects into a pandas DataFrame.

    One row per domain; a sequence with no hits gets a single
    ``annotated=False`` row (see below). Numbered positions are expanded into individual columns (e.g. ``"1"``,
    ``"2"``, ``"111A"``): the residue, ``"-"`` for a gap inside the stretch
    the domain's alignment covers, ``NaN`` outside it (not observed).

    Parameters
    ----------
    results :
        A list of SequenceResult objects, typically from :func:`gracer.number`.
    seq_ids :
        Optional list of identifiers (strings or ints) aligned with *results*.
        Defaults to each result's ``sequence_id``, or its 0-based index for a
        result that has none.
    annotate_regions :
        When True, include junction_aa/junction_aa_length and
        fwr1_aa/cdr1_aa/fwr2_aa/cdr2_aa/fwr3_aa/cdr3_aa/fwr4_aa columns.

    Returns
    -------
    pandas.DataFrame with the same column set as :func:`airr_tsv_output`
    (values kept as native types — None instead of empty string), plus
    numbered position columns and optional region columns:

        sequence_id, [sequence,] sequence_aa, [rev_comp,]  (nucleotide input)
        [sequence_alignment, germline_alignment,]  (igblastn)
        annotated, domain_idx,
        productive, stop_codon, contains_x, complete_vdj,
        truncation_nterm, truncation_cterm, vhh_score,
        locus, hmm_species, top_score, evalue, bitscore,
        sequence_aa_start, sequence_aa_end,
        v_call, v_call_species, v_identity | v_aa_identity, v_aa_mismatch, [v_cigar,]
        [v_call_top, v_call_top_species, v_call_top_identities,]  (if top_germlines)
        [v_mutations_aa, v_mutations_ambiguous,]  (if mutations)
        v_germline_start, v_germline_end | v_numbering_start, v_numbering_end,
        [fwr1_fill_aa, fwr1_fill_ambiguous, fwr1_unfilled,]  (if fill_fwr1)
        d_call, d_call_species, d_identity | d_aa_identity, d_aa_mismatch, [d_cigar,] d_frame,
        d2_call, d2_call_species, d2_identity | d2_aa_identity, d2_aa_mismatch, d2_frame,
        j_call, j_call_species, j_identity | j_aa_identity, j_aa_mismatch, [j_cigar,]
        [j_call_top, j_call_top_species, j_call_top_identities,]  (if top_germlines)
        [j_mutations_aa, j_mutations_ambiguous,]  (if mutations)
        j_germline_start, j_germline_end | j_numbering_start, j_numbering_end,
        c_call, c_call_species, c_identity | c_aa_identity, c_aa_mismatch,
        (``a | b``: igblastn writes the AIRR name ``a``, the other backends
        ``b``; the germline_* pair comes from either IgBLAST backend)
        [[junction, junction_length,] (nucleotide input) junction_aa, junction_aa_length,
         fwr1_aa, cdr1_aa, fwr2_aa, cdr2_aa, fwr3_aa, cdr3_aa, fwr4_aa,]  (if annotate_regions)
        <position columns …>

    Sequences that did not reach the bitscore threshold produce one row with
    ``annotated=False`` and NaN for all domain-specific columns.  Their
    ``top_score`` shows the best score found (useful for diagnosing
    near-miss sequences).
    """
    return _to_dataframe(results, seq_ids, annotate_regions)


def _to_dataframe(
    results: list[SequenceResult],
    seq_ids: Sequence[str | int] | None,
    annotate_regions: bool,
    keep_meta: Iterable[str] = (),
) -> "pd.DataFrame":
    """:func:`to_dataframe`, also writing the ``keep_meta`` columns when no
    row fills them (see ``write_row_batches``)."""
    if seq_ids is not None and len(seq_ids) != len(results):
        raise ValueError("seq_ids length must match results length")
    ids: list[Any] = [
        _check_id(sid, i)
        for i, sid in enumerate(
            seq_ids
            if seq_ids is not None
            else [r.sequence_id if r.sequence_id is not None else i for i, r in enumerate(results)]
        )
    ]
    cols, _counts = from_results(results, ids, annotate_regions)
    pos_ranks: dict[tuple[int, str], int] = {}
    all_pos: set[tuple[int, str]] = set()
    record_layouts(layouts(cols), set(), pos_ranks, all_pos)
    meta_cols, pos_cols = _final_columns(pos_ranks, all_pos, present_meta(cols) | set(keep_meta))
    return dataframe(cols, meta_cols, pos_cols)
