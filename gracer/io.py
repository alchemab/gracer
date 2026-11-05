"""Input and output helpers: FASTA / CSV / TSV / Parquet reading, id/seq
streaming, and output-format inference. Kept separate from
:mod:`gracer.runner.core` so the orchestration logic doesn't have to carry file
I/O in its module.
"""

import csv
import gzip
import string
import sys
import zlib
from collections.abc import Mapping
from itertools import chain
from pathlib import Path
from typing import Any, Generator, Iterable, Iterator, Union

_FASTA_SUFFIXES = frozenset({".fa", ".fasta", ".faa", ".fna"})
# Rows read per pandas / pyarrow chunk when streaming tabular inputs. Decoupled
# from stream()'s compute batch_size — this is pure I/O and can be larger.
_TABULAR_READ_CHUNK = 10_000
# Bytes per pyarrow block when streaming CSV/TSV, which pyarrow batches by size
# rather than by rows: ~30k rows of a two-column file, ~2k of a wide AIRR one.
_CSV_BLOCK_BYTES = 1 << 22


_SEQ_WHITESPACE = str.maketrans("", "", " \t\r\n")


def parse_fasta(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """``(title, sequence)`` per FASTA record in *lines*: the header without
    its ``>`` and trailing whitespace, and the sequence lines joined with all
    whitespace removed, as Biopython's ``fasta`` parser reads them. Blank
    lines before the first record are skipped; other text there raises
    ValueError.

    Not Biopython itself: importing ``Bio.SeqIO`` loads every format module it
    has, ~80 ms of a one-sequence CLI run.
    """
    title: str | None = None
    chunks: list[str] = []
    for line in lines:
        if line.startswith(">"):
            if title is not None:
                yield title, "".join(chunks).translate(_SEQ_WHITESPACE)
            title = line[1:].rstrip()
            chunks = []
        elif title is not None:
            chunks.append(line)
        elif line.strip():
            raise ValueError(
                f"FASTA input must start with a '>' header line, found {line[:40].rstrip()!r}"
            )
    if title is not None:
        yield title, "".join(chunks).translate(_SEQ_WHITESPACE)


def read_fasta(filename: str) -> Generator[tuple[str, str], None, None]:
    """
    Read a fasta file (plain or gzipped) and yield (description, sequence) tuples.
    Streams records one at a time to avoid loading millions of sequences into memory.
    The file is read as UTF-8, like tabular input; a byte-order mark is dropped.
    """
    opener = gzip.open if filename.lower().endswith(".gz") else open
    with opener(filename, "rt", encoding="utf-8-sig") as fh:
        yield from parse_fasta(fh)


def _classify_suffix(path: Path) -> tuple[str, str, bool]:
    """Return (suffix, base_suffix, is_gz) where base_suffix strips a trailing .gz."""
    suffix = path.suffix.lower()
    is_gz = suffix == ".gz"
    base_suffix = Path(path.stem).suffix.lower() if is_gz else suffix
    return suffix, base_suffix, is_gz


_ASCII_UPPER = str.maketrans(string.ascii_lowercase, string.ascii_uppercase)


def _upper(seq: str) -> str:
    """*seq* with ASCII letters upper-cased. Anything else is left as given, so
    a sequence with characters no backend aligns is reported as it was read."""
    return seq.upper() if seq.isascii() else seq.translate(_ASCII_UPPER)


def _missing_input(filepath: "str | Path") -> FileNotFoundError:
    """The error for an input path that is not a file. A bare string of
    letters is far more likely one sequence than a file name, so say how to
    pass it."""
    text = str(filepath)
    hint = ""
    if isinstance(filepath, str) and len(text) >= 10 and text.isalpha():
        hint = (
            ". It looks like a single sequence: pass a list of sequences, "
            "e.g. number([seq]), not the bare string"
        )
    return FileNotFoundError(f"Input file not found: {text!r}{hint}")


def _is_missing(value: Any) -> bool:
    """None, NaN or pandas NA."""
    if value is None:
        return True
    if isinstance(value, float) and value != value:
        return True
    # pandas.NA can only turn up if pandas is already loaded; checking for it
    # must not import pandas into a FASTA or list run.
    pd = sys.modules.get("pandas")
    return pd is not None and value is pd.NA


def _cell_text(value: Any) -> str:
    """A sequence or ID cell as text: missing (None, NaN, pandas NA) is ""."""
    return "" if _is_missing(value) else str(value)


def _sequence_cell(value: Any, index: int) -> str:
    """An in-memory sequence, upper-cased; a missing one is "" (an unannotated
    row). TypeError for anything else, such as bytes, which would otherwise be
    read as the text ``"b'QVQ...'"``."""
    if isinstance(value, str):
        return _upper(value)
    if _is_missing(value):
        return ""
    raise TypeError(
        f"sequence {index} is {type(value).__name__} {value!r:.60}; pass sequences as "
        "str, or (id, sequence) pairs"
    )


def _stream_id_seq_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
    id_column: str | None = "sequence_id",
    chunk_size: int = _TABULAR_READ_CHUNK,
) -> Iterator[tuple[str, str]]:
    """Yield ``(sequence_id, sequence)`` pairs from FASTA / CSV / TSV / Parquet.

    ID sources:
    - FASTA: first whitespace-separated token of the record description.
    - Tabular: ``id_column`` value if that column exists in the file, else a
      stringified 0-based row index. ``id_column=None`` skips reading it.

    Peak memory is bounded for tabular inputs: CSV/TSV is read in
    ``_CSV_BLOCK_BYTES`` blocks (pyarrow; pandas in ``chunk_size`` rows for a
    file with ragged rows), Parquet in ``chunk_size``-row batches; FASTA
    streams record-by-record via ``read_fasta``.

    Raises ``FileNotFoundError`` if the path doesn't exist and ``ValueError``
    if a tabular input lacks ``sequence_column``.
    """
    path = Path(filepath)
    if not path.is_file():
        raise _missing_input(filepath)

    _, base_suffix, is_gz = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        for i, (desc, seq) in enumerate(read_fasta(str(path))):
            yield ((desc.split()[0] if desc else str(i)), seq)
        return

    def _columns(available: Iterable[str]) -> list[str]:
        """Columns to read, failing early if the sequence column is absent.
        The ID column may be the sequence column, which is then read once."""
        names = set(available)
        if sequence_column not in names:
            raise ValueError(
                f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
            )
        if id_column is not None and id_column in names and id_column != sequence_column:
            return [sequence_column, id_column]
        return [sequence_column]

    row_idx = 0

    def _pairs(seqs: list[Any], ids: list[Any] | None) -> Iterator[tuple[str, str]]:
        # A missing sequence is read as "" and comes out as an unannotated
        # row; a missing ID falls back to the row index.
        nonlocal row_idx
        for k, seq in enumerate(seqs):
            id_ = _cell_text(ids[k]) if ids is not None else ""
            yield (id_ or str(row_idx)), _cell_text(seq)
            row_idx += 1

    if base_suffix == ".parquet":
        if is_gz:
            raise ValueError(
                f"{path}: gzipped Parquet is not supported; Parquet is already compressed."
            )
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        columns = _columns(pf.schema_arrow.names)
        for batch in pf.iter_batches(batch_size=chunk_size, columns=columns):
            ids = batch.column(id_column).to_pylist() if id_column in columns else None
            yield from _pairs(batch.column(sequence_column).to_pylist(), ids)
        return

    if base_suffix not in (".tsv", ".csv"):
        raise ValueError(
            f"Cannot infer the format of input {str(filepath)!r}: use a FASTA "
            f"({', '.join(sorted(_FASTA_SUFFIXES))}), .tsv, .csv (each optionally .gz) "
            "or .parquet suffix."
        )
    delimiter = "\t" if base_suffix == ".tsv" else ","
    # Header peek so the missing-column error fires before any body read.
    columns = _columns(_csv_header(path, delimiter, is_gz))

    # pyarrow's streaming reader, ~3x faster than pandas on a wide AIRR file
    # (100k rows, 98 columns: 0.37 vs 1.16 s), since pandas tokenises every
    # column even under usecols. Cells are read as text: an ID like "007"
    # keeps its zeros, and an empty cell is "".
    import pyarrow as pa
    import pyarrow.csv as pacsv

    try:
        reader = pacsv.open_csv(
            path,
            read_options=pacsv.ReadOptions(block_size=_CSV_BLOCK_BYTES),
            parse_options=pacsv.ParseOptions(delimiter=delimiter),
            convert_options=pacsv.ConvertOptions(
                include_columns=columns,
                column_types={c: pa.string() for c in columns},
                strings_can_be_null=False,
            ),
        )
        while True:
            try:
                batch = reader.read_next_batch()
            except StopIteration:
                return
            ids = batch.column(id_column).to_pylist() if id_column in columns else None
            yield from _pairs(batch.column(sequence_column).to_pylist(), ids)
    except pa.ArrowInvalid:
        # A row with too few or too many fields, which pyarrow rejects and
        # pandas reads (padding or dropping the cells). pandas finishes the
        # file from the first row not yet yielded; it re-reads the rows before
        # it rather than seeking by line, since a quoted cell may span lines.
        pass

    import pandas as pd

    to_skip = row_idx
    for chunk in pd.read_csv(
        path,
        delimiter=delimiter,
        usecols=columns,
        chunksize=chunk_size,
        dtype=str,
        keep_default_na=False,
    ):
        if to_skip >= len(chunk):
            to_skip -= len(chunk)
            continue
        chunk = chunk.iloc[to_skip:]
        to_skip = 0
        ids = chunk[id_column].tolist() if id_column in columns else None
        yield from _pairs(chunk[sequence_column].tolist(), ids)


def _csv_header(path: Path, delimiter: str, is_gz: bool) -> list[str]:
    """A CSV/TSV file's column names (none for an empty file), read without
    pandas; a UTF-8 byte-order mark is dropped, as pandas drops it."""
    opener = gzip.open if is_gz else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as fh:
        return next(csv.reader(fh, delimiter=delimiter), [])


def _iter_id_seq_pairs(
    input: "Mapping[str, str] | Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    sequence_column: str,
    id_column: str,
) -> Iterator[tuple[str, str]]:
    """Normalise the five accepted input shapes into a stream of ``(id, seq)``:

    - ``str``/``Path``: dispatch to :func:`_stream_id_seq_from_file`.
    - ``Mapping[str, str]``: its ``(id, seq)`` items, in the mapping's order.
    - ``Iterable[tuple[str, str]]`` (or two-item lists, as
      ``df.values.tolist()`` gives): passed through, a missing ID replaced by
      the row index as for tabular input.
    - ``Iterable[str]``: paired with a stringified 0-based index.

    Sequences come out upper-cased: every downstream step (``contains_x``,
    VHH scoring, the ML encoding, deduplication) reads residues as capitals.

    Auto-detection of `(str, str)` vs `str` is done on the first element via
    ``next()``; the peeked item is re-emitted so no data is lost.
    """
    if isinstance(input, (str, Path)):
        try:
            for id_, seq in _stream_id_seq_from_file(
                input, sequence_column=sequence_column, id_column=id_column
            ):
                yield id_, _upper(seq)
        except (zlib.error, csv.Error) as e:
            # A corrupt gzip stream or an unparseable CSV header is bad input
            # like any other, but neither is the ValueError or OSError the
            # rest of reading raises for it.
            raise ValueError(f"Cannot read input {str(input)!r}: {e}") from e
        return
    if isinstance(input, Mapping):
        # Iterating a dict gives its keys, which would be numbered as
        # sequences without a word; read it as id -> sequence instead.
        input = input.items()

    it: Iterator[Any] = iter(input)
    try:
        first = next(it)
    except StopIteration:
        return

    if isinstance(first, (tuple, list)):
        for i, item in enumerate(chain([first], it)):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise TypeError(
                    f"input item {i} is {item!r:.60}; (id, sequence) input needs a "
                    "pair for every item"
                )
            yield (_cell_text(item[0]) or str(i), _sequence_cell(item[1], i))
        return

    # Bare string sequences — synthesise row-index ids. A missing one (None,
    # NaN from a pandas column) is "" and comes out as an unannotated row.
    for i, seq in enumerate(chain([first], it)):
        yield (str(i), _sequence_cell(seq, i))


def _infer_output_format(outfile: str) -> str:
    """Return ``'tsv'`` / ``'csv'`` / ``'parquet'`` from the ``outfile`` suffix.

    Accepts ``.gz`` for TSV/CSV; Parquet compression is baked in.
    Returns ``'tsv'`` for ``'-'`` (stdout). Any other suffix is a ValueError
    rather than TSV under a misleading name (``out.xlsx``, or the input's own
    ``.fasta``).
    """
    if outfile == "-":
        return "tsv"
    _, base, is_gz = _classify_suffix(Path(outfile))
    if base == ".parquet":
        if is_gz:
            raise ValueError(
                "Parquet files have built-in columnar compression; do not add a '.gz' suffix."
            )
        return "parquet"
    if base == ".csv":
        return "csv"
    if base == ".tsv":
        return "tsv"
    raise ValueError(
        f"Cannot infer the output format of {outfile!r}: use a .tsv, .tsv.gz, .csv, "
        ".csv.gz or .parquet suffix, or '-' for TSV on stdout."
    )


def _check_not_input(input: Any, outfile: str) -> None:
    """ValueError when ``outfile`` is the input file itself, which writing
    would destroy before (or while) it is read."""
    if outfile == "-" or not isinstance(input, (str, Path)):
        return
    try:
        same = Path(input).resolve() == Path(outfile).resolve()
    except OSError:
        return
    if same:
        raise ValueError(f"The output file {outfile!r} is the input file; choose another path.")
