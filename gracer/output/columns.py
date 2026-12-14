"""AIRR output as columns with one fixed schema.

Every output path builds a :class:`Columns` batch: one list per metadata
column, typed by :data:`META_SCHEMA` for the whole run, plus each row's
numbering as its compact ``(positions, insertion codes, residues)`` bytes.
TSV, CSV, Parquet and DataFrame output are serialisations of these batches,
so a value prints the same way whichever rows it shares a file chunk with.

Pool workers build batches without pyarrow (its import alone is ~11 MB of
footprint per worker); Arrow appears only where Parquet or pandas types need
it, in :func:`parquet_table` and :func:`dataframe`.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from ..numbering.compact import GAP_BYTE, _CompactNumbering, insertion_codes
from .rows import (
    _GAP_MASK,
    _META_FIELDS,
    _REGION_META_FIELDS,
    _TSV_BOOL_FIELDS,
    _domain_meta_row,
    _meta_candidates,
    _record_layout,
    _unannotated_row,
)

if TYPE_CHECKING:
    import pandas as pd

    from ..models import SequenceResult

_BOOL, _INT, _FLOAT, _STR = "bool", "int", "float", "str"

#: Column name -> value kind, in output order. One kind for the whole run:
#: ``v_aa_identity`` is a float even in a chunk where every value is 1.0.
META_SCHEMA: dict[str, str] = {
    name: (
        _BOOL
        if name in _TSV_BOOL_FIELDS
        else _FLOAT
        if name in {"vhh_score", "top_score", "evalue", "bitscore"} or name.endswith("_identity")
        else _INT
        if name
        in {
            "domain_idx",
            "fwr1_unfilled",
            "d_frame",
            "d2_frame",
            "np1_length",
            "np2_length",
            "junction_length",
            "junction_aa_length",
        }
        or name.endswith(("_start", "_end", "_mismatch"))
        else _STR
    )
    for name in _META_FIELDS + _REGION_META_FIELDS
}
# The input position. AIRR types it as a string; an integer joins back to the
# input without a cast.
META_SCHEMA["sequence_id"] = _INT


class Columns(NamedTuple):
    """A batch of AIRR rows, column by column."""

    meta: dict[str, list[Any]]
    pos: list[bytes | None]  # per row; None for an unannotated row
    ins: list[bytes | None]  # one byte per position, or two (see _CompactNumbering)
    aa: list[bytes | None]

    def __len__(self) -> int:
        return len(self.pos)


def _typed(values: list[Any], kind: str) -> list[Any]:
    """``values`` as plain Python values of ``kind``, None for missing (NaN
    included, which nw writes for its e-value). Germline scoring hands back
    numpy scalars; strings pass through."""
    if kind == _FLOAT:
        return [None if v is None or v != v else float(v) for v in values]
    if kind == _INT:
        return [None if v is None else int(v) for v in values]
    if kind == _BOOL:
        return [None if v is None else bool(v) for v in values]
    return values


def from_results(
    results: Iterable["SequenceResult"],
    ids: Iterable[Any],
    annotate_regions: bool,
) -> tuple[Columns, list[int]]:
    """Columns for ``results`` (one row per domain, one for a result without
    domains) and the number of rows each result contributed. ``sequence_id``
    passes through as given: input positions, or to_dataframe()'s
    ``seq_ids``, which may be strings."""
    rows: list[dict[str, Any]] = []
    pos: list[bytes | None] = []
    ins: list[bytes | None] = []
    aa: list[bytes | None] = []
    counts: list[int] = []
    for res, sid in zip(results, ids):
        if not res.domains:
            rows.append(_unannotated_row(res, sid))
            pos.append(None)
            ins.append(None)
            aa.append(None)
            counts.append(1)
            continue
        top_score = res.top_score or None
        for j, domain in enumerate(res.domains):
            rows.append(_domain_meta_row(res, sid, domain, j, top_score, annotate_regions))
            num = domain.numbering
            if not isinstance(num, _CompactNumbering):
                num = _CompactNumbering.from_pairs(list(num))
            pos.append(num.pos.tobytes())
            ins.append(num.ins)
            aa.append(num.aa)
        counts.append(len(res.domains))
    meta = {
        n: [r.get(n) for r in rows]
        if n == "sequence_id"
        else _typed([r.get(n) for r in rows], META_SCHEMA[n])
        for n in _meta_candidates(annotate_regions)
    }
    return Columns(meta, pos, ins, aa), counts


def take(cols: Columns, rows: Sequence[int]) -> Columns:
    """The rows at ``rows``, in that order."""
    return Columns(
        {n: [v[i] for i in rows] for n, v in cols.meta.items()},
        [cols.pos[i] for i in rows],
        [cols.ins[i] for i in rows],
        [cols.aa[i] for i in rows],
    )


def concat(parts: Sequence[Columns]) -> Columns:
    if len(parts) == 1:
        return parts[0]
    names = list(parts[0].meta)
    return Columns(
        {n: [v for p in parts for v in p.meta[n]] for n in names},
        [v for p in parts for v in p.pos],
        [v for p in parts for v in p.ins],
        [v for p in parts for v in p.aa],
    )


def present_meta(cols: Columns) -> set[str]:
    """Metadata columns that carry a value in some row."""
    return {n for n, v in cols.meta.items() if v.count(None) != len(v)}


#: A numbering layout: (positions, insertion codes, gap pattern), the gap
#: pattern being the residues with each one but '-' masked to 'x'.
Layout = tuple[bytes, bytes, bytes]


def _positions(pos_b: bytes, ins_b: bytes, aa_b: bytes) -> list[tuple[int, str, bool]]:
    """(position, insertion code, carries a residue) per numbered position.
    ``aa_b`` may be the residues or a layout's gap pattern."""
    codes = insertion_codes(ins_b, len(pos_b))
    return [(p, c, a != GAP_BYTE) for p, c, a in zip(pos_b, codes, aa_b)]


def layouts(cols: Columns) -> set[Layout]:
    """The distinct numbering layouts in ``cols``. Column order and pruning
    depend on nothing else, and repertoires repeat a few thousand of them."""
    return {
        (p, i, a.translate(_GAP_MASK))
        for p, i, a in zip(cols.pos, cols.ins, cols.aa)
        if p is not None and i is not None and a is not None
    }


def record_layouts(
    found: Iterable[Layout],
    seen: set[Layout],
    pos_ranks: dict[tuple[int, str], int],
    all_pos: set[tuple[int, str]],
) -> None:
    """Fold the layouts not yet in ``seen`` into the writer's column
    bookkeeping (see _record_layout), each walked once per run."""
    for key in found:
        if key not in seen:
            seen.add(key)
            _record_layout(_positions(*key), pos_ranks, all_pos)


# ── Serialisation ────────────────────────────────────────────────────────────


def _split_name(name: str) -> tuple[int, str]:
    """Position column name -> (position, insertion code); "111A" -> (111, "A")."""
    digits = len(name) - len(name.lstrip("0123456789"))
    return int(name[:digits]), name[digits:] or " "


#: Byte for a position a row's alignment did not reach (before its first
#: residue or after its last): blank in TSV/CSV, null in Parquet, NaN in pandas.
_UNOBSERVED = 0


def _residue_matrix(cols: Columns, pos_cols: list[str]) -> np.ndarray:
    """``uint8`` matrix, one row per row of ``cols`` and one column per
    position column: the residue; ``-`` for a position inside the row's
    covered stretch that holds none (a gap, or an insertion code the row does
    not use); ``_UNOBSERVED`` outside that stretch.

    The stretch runs from the first to the last column holding one of the
    row's labels, in output column order, so a read that starts on an
    insertion code is bounded exactly."""
    n, width = len(cols), len(pos_cols)
    out = np.full((n, width), _UNOBSERVED, dtype=np.uint8)
    if not width or not n:
        return out
    first = np.full(n, width, dtype=np.int64)
    last = np.full(n, -1, dtype=np.int64)
    index = {_split_name(c): j for j, c in enumerate(pos_cols)}
    lut = np.full(1 << 16, -1, dtype=np.int32)
    for (position, code), j in index.items():
        if len(code) == 1 and position < 256:
            lut[(position << 8) | ord(code)] = j
    # Rows with one-byte insertion codes (all but CDRs past Z) are placed in
    # one vectorised scatter; the rest are walked.
    single: list[int] = []
    walk: list[int] = []
    for r, (p_b, i_b) in enumerate(zip(cols.pos, cols.ins)):
        if p_b is not None and i_b is not None:
            (single if len(i_b) == len(p_b) else walk).append(r)
    if single:
        pos_b = b"".join(cols.pos[r] or b"" for r in single)
        ins_b = b"".join(cols.ins[r] or b"" for r in single)
        aa_b = b"".join(cols.aa[r] or b"" for r in single)
        lens = [len(cols.pos[r] or b"") for r in single]
        res = np.frombuffer(aa_b, dtype=np.uint8)
        row = np.repeat(np.array(single, dtype=np.int64), lens)
        col = lut[
            (np.frombuffer(pos_b, dtype=np.uint8).astype(np.int32) << 8)
            | np.frombuffer(ins_b, dtype=np.uint8)
        ]
        ok = col >= 0
        row, col = row[ok], col[ok]
        out[row, col] = res[ok]
        if len(row):
            # Rows come in order, so each one's labels are a contiguous run.
            starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
            first[row[starts]] = np.minimum.reduceat(col, starts)
            last[row[starts]] = np.maximum.reduceat(col, starts)
    for r in walk:
        p_b, i_b, a_b = cols.pos[r] or b"", cols.ins[r] or b"", cols.aa[r] or b""
        for (position, code, _real), residue in zip(_positions(p_b, i_b, a_b), a_b):
            target = index.get((position, code))
            if target is not None:
                out[r, target] = residue
                first[r] = min(first[r], target)
                last[r] = max(last[r], target)
    column = np.arange(width)
    inside = (column >= first[:, None]) & (column <= last[:, None])
    out[inside & (out == _UNOBSERVED)] = GAP_BYTE
    return out


def _meta_cells(values: list[Any], name: str) -> list[str]:
    """TSV/CSV cells for one metadata column: T/F for flags, two decimals for
    top_score, ``str()`` otherwise, blank for missing."""
    kind = META_SCHEMA.get(name, _STR)
    if name == "top_score":
        return ["" if v is None else "%.2f" % v for v in values]
    if kind == _BOOL:
        return ["" if v is None else ("T" if v else "F") for v in values]
    return ["" if v is None else str(v) for v in values]


class _Lines(list[str]):
    """File-like sink that keeps each ``csv.writer`` record as one item."""

    write = list.append


def delimited_text(cols: Columns, meta_cols: list[str], pos_cols: list[str], sep: str) -> str:
    """``cols`` as TSV/CSV body lines.

    Metadata cells go through ``csv.writer`` (QUOTE_MINIMAL, as pandas'
    ``to_csv``). Position cells are one residue, '-' (a gap inside the
    stretch the row's alignment covers) or empty (outside it), and never need
    quoting, so each row's run of them is cut from one byte matrix."""
    sink = _Lines()
    # Python 3.12.0-3.12.2 quote a field holding \r or \n only when the line
    # terminator contains it, so give it both and cut it off each record.
    writer = csv.writer(sink, delimiter=sep, lineterminator="\r\n")
    writer.writerows(zip(*(_meta_cells(cols.meta[c], c) for c in meta_cols)))
    sink[:] = [line[:-2] for line in sink]
    if not pos_cols:
        return "".join(line + "\n" for line in sink)
    if len(meta_cols) == 1:
        # csv.writer quotes an empty field that is its record's only field;
        # here the record goes on with the position cells, so it is not.
        sink[:] = ["" if line == '""' else line for line in sink]
    matrix = _residue_matrix(cols, pos_cols)
    framed = np.empty((len(cols), 2 * len(pos_cols) + 1), dtype=np.uint8)
    framed[:, 0:-1:2] = ord(sep)
    framed[:, 1:-1:2] = matrix
    framed[:, -1] = 10
    text = framed.tobytes().decode("latin-1")
    w = framed.shape[1]
    # An unobserved cell is empty: drop its placeholder byte, in the rows
    # that have one.
    partial = (matrix == _UNOBSERVED).any(axis=1).tolist()
    return "".join(
        line
        + (
            text[i * w : (i + 1) * w].replace("\x00", "")
            if partial[i]
            else text[i * w : (i + 1) * w]
        )
        for i, line in enumerate(sink)
    )


def _arrow_type(kind: str) -> Any:
    import pyarrow as pa

    return {_BOOL: pa.bool_(), _INT: pa.int64(), _FLOAT: pa.float64(), _STR: pa.string()}[kind]


def parquet_schema(meta_cols: list[str], pos_cols: list[str]) -> Any:
    """The output schema: fixed metadata types, then one string column per
    position."""
    import pyarrow as pa

    return pa.schema(
        [pa.field(c, _arrow_type(META_SCHEMA.get(c, _STR))) for c in meta_cols]
        + [pa.field(c, pa.string()) for c in pos_cols]
    )


def _char_column(chars: np.ndarray) -> Any:
    """One-character strings from a ``uint8`` column, null where 0."""
    import pyarrow as pa

    valid = chars != 0
    offsets = np.zeros(len(chars) + 1, dtype=np.int32)
    np.cumsum(valid, out=offsets[1:])
    bitmap = pa.array(valid).buffers()[1] if not valid.all() else None
    return pa.StringArray.from_buffers(
        len(chars),
        pa.py_buffer(offsets),
        pa.py_buffer(chars[valid].tobytes()),
        bitmap,
    )


def parquet_table(cols: Columns, meta_cols: list[str], pos_cols: list[str]) -> Any:
    """``cols`` as an Arrow table with :func:`parquet_schema`. A position
    cell holds the residue, '-' for a gap inside the stretch the row's
    alignment covers, or null outside it (not observed)."""
    import pyarrow as pa

    schema = parquet_schema(meta_cols, pos_cols)
    arrays = [pa.array(cols.meta[c], type=schema.field(c).type) for c in meta_cols]
    matrix = _residue_matrix(cols, pos_cols)
    arrays += [_char_column(np.ascontiguousarray(matrix[:, j])) for j in range(len(pos_cols))]
    return pa.Table.from_arrays(arrays, schema=schema)


_PANDAS_DTYPE: dict[str, Literal["boolean", "Int64", "Float64", "string"]] = {
    _BOOL: "boolean",
    _INT: "Int64",
    _FLOAT: "Float64",
    _STR: "string",
}


def dataframe(cols: Columns, meta_cols: list[str], pos_cols: list[str]) -> "pd.DataFrame":
    """``cols`` as a pandas DataFrame: nullable metadata dtypes, and one
    object column per position holding the residue, '-' for a gap inside the
    stretch the row's alignment covers, or NaN outside it (not observed)."""
    import pandas as pd

    data: dict[str, Any] = {}
    for c in meta_cols:
        values = cols.meta[c]
        if c == "sequence_id":
            # Input positions, or to_dataframe()'s seq_ids, which may be strings.
            ints = all(isinstance(v, (int, np.integer)) for v in values)
            data[c] = pd.array(values, dtype="Int64" if ints else "string")
        else:
            data[c] = pd.array(values, dtype=_PANDAS_DTYPE[META_SCHEMA.get(c, _STR)])
    matrix = _residue_matrix(cols, pos_cols)
    for j, c in enumerate(pos_cols):
        column = matrix[:, j]
        residues = np.array([chr(x) for x in column.tolist()], dtype=object)
        residues[column == _UNOBSERVED] = np.nan
        data[c] = residues
    return pd.DataFrame(data)
