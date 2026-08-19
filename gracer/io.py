"""Input and output helpers: FASTA / CSV / TSV / Parquet reading, id/seq
streaming, and output-format inference. Kept separate from
:mod:`gracer.runner` so the orchestration logic doesn't have to carry file
I/O in its module.
"""
import gzip
from pathlib import Path
from typing import IO, Any, Generator, Iterable, Iterator, Union

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


_FASTA_SUFFIXES = frozenset({".fa", ".fasta", ".faa"})
# Rows read per pandas / pyarrow chunk when streaming tabular inputs. Decoupled
# from stream_gracer's compute batch_size — this is pure I/O and can be larger.
_TABULAR_READ_CHUNK = 10_000


def read_fasta(filename: str) -> Generator[tuple[str, str], None, None]:
    """
    Read a fasta file (plain or gzipped) and yield (description, sequence) tuples.
    Streams records one at a time to avoid loading millions of sequences into memory.
    """
    opener = (
        gzip.open(filename, "rt") if filename.endswith(".gz") else open(filename, "r")
    )
    with opener as fh:
        for r in SeqIO.parse(fh, "fasta"):
            yield (r.description, str(r.seq))


def write_fasta(sequences: list[tuple[str, str]], f: IO[str]) -> None:
    """
    Write a list of (name, sequence) tuples to an open file handle.
    """
    records = [SeqRecord(Seq(seq), id=name, description="") for name, seq in sequences]
    SeqIO.write(records, f, "fasta")


def _classify_suffix(path: Path) -> tuple[str, str, bool]:
    """Return (suffix, base_suffix, is_gz) where base_suffix strips a trailing .gz."""
    suffix = path.suffix.lower()
    is_gz = suffix == ".gz"
    base_suffix = Path(path.stem).suffix.lower() if is_gz else suffix
    return suffix, base_suffix, is_gz


def _stream_sequences_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
    chunk_size: int = _TABULAR_READ_CHUNK,
) -> Iterator[str]:
    """Yield sequences one-by-one from FASTA, CSV/TSV, or Parquet at
    ``filepath``. Peak memory is O(``chunk_size``) rows for tabular inputs
    (pandas ``chunksize`` for CSV/TSV, pyarrow ``iter_batches`` for Parquet);
    FASTA streams record-by-record via ``read_fasta``. Path used by
    ``stream_gracer`` when a path is passed instead of an iterable.

    Raises ``FileNotFoundError`` if the path doesn't exist and ``ValueError``
    if a tabular input lacks ``sequence_column``.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {str(filepath)!r}")

    suffix, base_suffix, _ = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        for _desc, seq in read_fasta(str(path)):
            yield seq
        return

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        if sequence_column not in pf.schema_arrow.names:
            raise ValueError(
                f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
            )
        for batch in pf.iter_batches(batch_size=chunk_size, columns=[sequence_column]):
            yield from batch.column(sequence_column).to_pylist()
        return

    import pandas as pd

    delimiter = "\t" if base_suffix == ".tsv" else ","
    # Cheap header peek so the missing-column error fires before any body read
    # and before pandas' own KeyError (which would surface as an opaque
    # 'usecols' complaint from inside chunksize).
    header = pd.read_csv(path, delimiter=delimiter, nrows=0)
    if sequence_column not in header.columns:
        raise ValueError(
            f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
        )
    reader = pd.read_csv(
        path,
        delimiter=delimiter,
        usecols=[sequence_column],
        chunksize=chunk_size,
    )
    for chunk in reader:
        yield from chunk[sequence_column].tolist()


def _stream_id_seq_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
    chunk_size: int = _TABULAR_READ_CHUNK,
) -> Iterator[tuple[str, str]]:
    """Yield ``(sequence_id, sequence)`` pairs from FASTA / CSV / TSV / Parquet.

    ID sources:
    - FASTA: first whitespace-separated token of the record description.
    - Tabular: ``id_column`` value if that column exists in the file, else a
      stringified 0-based row index.

    Same chunk-size semantics as :func:`_stream_sequences_from_file`.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {str(filepath)!r}")

    suffix, base_suffix, _ = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        for i, (desc, seq) in enumerate(read_fasta(str(path))):
            yield ((desc.split()[0] if desc else str(i)), seq)
        return

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        if sequence_column not in names:
            raise ValueError(
                f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
            )
        has_id = id_column in names
        columns = [sequence_column, id_column] if has_id else [sequence_column]
        row_idx = 0
        for batch in pf.iter_batches(batch_size=chunk_size, columns=columns):
            seqs = batch.column(sequence_column).to_pylist()
            if has_id:
                ids = batch.column(id_column).to_pylist()
                for id_, seq in zip(ids, seqs):
                    yield ((str(id_) if id_ is not None else str(row_idx)), seq)
                    row_idx += 1
            else:
                for seq in seqs:
                    yield (str(row_idx), seq)
                    row_idx += 1
        return

    import pandas as pd

    delimiter = "\t" if base_suffix == ".tsv" else ","
    header = pd.read_csv(path, delimiter=delimiter, nrows=0)
    if sequence_column not in header.columns:
        raise ValueError(
            f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
        )
    has_id = id_column in header.columns
    usecols = [sequence_column, id_column] if has_id else [sequence_column]
    reader = pd.read_csv(
        path,
        delimiter=delimiter,
        usecols=usecols,
        chunksize=chunk_size,
    )
    row_idx = 0
    for chunk in reader:
        seqs = chunk[sequence_column].tolist()
        if has_id:
            ids = chunk[id_column].tolist()
            for id_, seq in zip(ids, seqs):
                yield ((str(id_) if id_ is not None else str(row_idx)), seq)
                row_idx += 1
        else:
            for seq in seqs:
                yield (str(row_idx), seq)
                row_idx += 1


def _read_sequences_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
) -> tuple[list[str] | None, list[str]]:
    """Read sequences from FASTA, AIRR TSV, CSV, or Parquet at ``filepath``.

    Returns ``(sequence_ids, sequences)``. ``sequence_ids`` is a list of
    per-sequence IDs (first whitespace-separated token of the FASTA description)
    for FASTA inputs, and ``None`` for tabular inputs.

    Materialises the full input into memory — for streaming, use
    ``_stream_sequences_from_file``. Used by the CLI, which needs the id list
    for FASTA inputs.

    Raises ``FileNotFoundError`` if the path doesn't exist and ``ValueError``
    if a tabular input lacks the expected sequence column.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {str(filepath)!r}")

    _, base_suffix, _ = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        ids: list[str] = []
        seqs: list[str] = []
        for desc, seq in read_fasta(str(path)):
            ids.append(desc.split()[0] if desc else "")
            seqs.append(seq)
        return ids, seqs

    return None, list(_stream_sequences_from_file(path, sequence_column=sequence_column))


def _iter_id_seq_pairs(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    sequence_column: str,
    id_column: str,
) -> Iterator[tuple[str, str]]:
    """Normalise the four accepted input shapes into a stream of ``(id, seq)``:

    - ``str``/``Path``: dispatch to :func:`_stream_id_seq_from_file`.
    - ``Iterable[tuple[str, str]]``: passed through unchanged.
    - ``Iterable[str]``: paired with a stringified 0-based index.

    Auto-detection of `(str, str)` vs `str` is done on the first element via
    ``next()``; the peeked item is re-emitted so no data is lost.
    """
    if isinstance(input, (str, Path)):
        yield from _stream_id_seq_from_file(input, sequence_column=sequence_column, id_column=id_column)
        return

    it: Iterator[Any] = iter(input)
    try:
        first = next(it)
    except StopIteration:
        return

    if isinstance(first, tuple) and len(first) == 2:
        yield (str(first[0]), str(first[1]))
        for item in it:
            yield (str(item[0]), str(item[1]))
        return

    # Bare string sequences — synthesise row-index ids.
    yield ("0", str(first))
    for i, seq in enumerate(it, start=1):
        yield (str(i), str(seq))


def _infer_output_format(outfile: str) -> str:
    """Return ``'tsv'`` / ``'csv'`` / ``'parquet'`` from the ``outfile`` suffix.

    Accepts ``.gz`` for TSV/CSV; Parquet compression is baked in.
    Returns ``'tsv'`` for ``'-'`` (stdout) and for any unknown suffix.
    """
    if outfile == "-":
        return "tsv"
    suffix = Path(outfile).suffix.lower()
    is_gz = suffix == ".gz"
    base = Path(Path(outfile).stem).suffix.lower() if is_gz else suffix
    if base == ".parquet":
        return "parquet"
    if base == ".csv":
        return "csv"
    return "tsv"
