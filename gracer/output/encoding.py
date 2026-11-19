"""
Fixed-width numeric encodings of numbered domains, for machine learning.

The position columns of gracer's tabular output already align every domain
to one coordinate system, so encoding a repertoire is a lookup per cell. The
one subtlety is the column set: gracer writes no column for a position that
only ever holds a gap, so two datasets numbered separately can carry different
columns. Encoding against a fixed ``positions`` list (the one returned for a
training set) treats a missing column inside a row's covered stretch as a gap,
which is what the writer would have printed had the column existed.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np

ENCODINGS = ("onehot", "blosum62", "index")

#: Encoding alphabet: index ``i`` of an encoded cell means ``ALPHABET[i]``.
ALPHABET = "ACDEFGHIKLMNPQRSTVWY-"
GAP = ALPHABET.index("-")
#: Index for a residue outside the 20 standard amino acids (``X``, ``*``, ...).
OTHER = len(ALPHABET)
#: Index for a position the row's alignment did not reach (before its first
#: numbered residue or after its last), and for every position of an
#: unannotated row.
UNOBSERVED = OTHER + 1

_LUT = np.full(256, OTHER, dtype=np.uint8)
for _i, _c in enumerate(ALPHABET):
    _LUT[ord(_c)] = _i
_LUT[0] = UNOBSERVED


def _is_position(name: Any) -> bool:
    return isinstance(name, str) and name[:1].isdigit()


def encode_positions(
    df: Any,
    positions: Sequence[str] | None = None,
    encoding: str = "onehot",
) -> tuple[np.ndarray, list[str]]:
    """
    Encode the numbered position columns of a gracer DataFrame as a numeric
    array, one row per DataFrame row.

    Parameters
    ----------
    df :
        A pandas DataFrame from :func:`gracer.to_dataframe`,
        :func:`gracer.number_dataframe`, ``GracerResults.to_pandas()``, or a
        TSV/CSV/Parquet file written by ``gracer annotate`` and read back with
        pandas. Position columns are those whose name starts with a digit
        (``"1"``, ``"111A"``); every other column is ignored.
    positions :
        The position columns to encode, in order. Defaults to the position
        columns of ``df`` in their order there, which is the numbering
        scheme's order for a frame gracer wrote. To encode a second dataset
        (a test set) on the same axis as a first, pass the ``positions``
        returned for the first. A listed position that ``df`` has no column
        for is encoded as a gap inside a row's covered stretch (its first to
        last numbered position in ``df``, whichever positions are listed) and
        as not observed outside it; an insertion position on either end's
        number counts as outside, since the row may not reach it. A column of ``df`` not listed is dropped, with a
        warning when it holds a residue.
    encoding :
        ``"onehot"`` (the default) returns a ``bool`` array of shape
        ``(rows, len(positions), 21)``: one channel per letter of
        :data:`ALPHABET` (the 20 standard amino acids, then ``-`` for a gap).

        ``"blosum62"`` returns an ``int8`` array of the same shape: for a
        residue, its BLOSUM62 row (unscaled scores, -4 to 11) against the 20
        standard amino acids in :data:`ALPHABET` order, with the gap channel 0;
        for a gap, 0 everywhere but 1 in the gap channel.

        ``"index"`` returns the ``uint8`` indices, shape
        ``(rows, len(positions))``: ``0``–``20`` index :data:`ALPHABET`,
        :data:`OTHER` (21) is a non-standard residue and :data:`UNOBSERVED`
        (22) a position the row did not reach. It is 21 times smaller than the
        others and suits an embedding layer.

        In ``"onehot"`` and ``"blosum62"``, a non-standard residue (``X``, an
        unreadable one) and a position the row did not reach are all zeros:
        neither says which amino acid is there.

    Returns
    -------
    ``(array, positions)``: the encoding and the position names its second
    axis follows. Rows align with ``df``'s, so an unannotated row (no numbered
    domain) is encoded as not observed throughout.

    Examples
    --------
    >>> train = gracer.number(train_seqs, scheme="imgt").to_pandas()
    >>> X_train, positions = gracer.encode_positions(train)
    >>> test = gracer.number(test_seqs, scheme="imgt").to_pandas()
    >>> X_test, _ = gracer.encode_positions(test, positions=positions)
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding must be one of {', '.join(ENCODINGS)}; got {encoding!r}")
    present = [c for c in df.columns if _is_position(c)]
    target = _target_positions(present, positions)
    full = _LUT[_read_letters(df, present)]
    listed = set(target)
    dropped = [
        name
        for j, name in enumerate(present)
        if name not in listed and ((full[:, j] != UNOBSERVED) & (full[:, j] != GAP)).any()
    ]
    if dropped:
        warnings.warn(
            f"encode_positions dropped {len(dropped)} position column(s) holding "
            f"residues that are not in `positions`: {', '.join(dropped)}",
            stacklevel=2,
        )
    codes = _project(full, present, target)

    if encoding == "index":
        return codes, target
    return _channel_table(encoding)[codes], target


def _target_positions(present: list[str], positions: Sequence[str] | None) -> list[str]:
    """The position axis: ``positions`` validated, else the frame's own columns."""
    if positions is None:
        if not present:
            raise ValueError("df has no numbered position columns to encode")
        return list(present)
    target = [str(p) for p in positions]
    if not target:
        raise ValueError("positions is empty")
    if len(set(target)) != len(target):
        raise ValueError("positions contains duplicates")
    return target


def _read_letters(df: Any, present: list[str]) -> np.ndarray:
    """``(rows, len(present))`` ``uint8`` array of the cells' ASCII codes, 0
    for an empty cell."""
    letters = np.zeros((len(df), len(present)), dtype=np.uint8)
    for j, name in enumerate(present):
        cells = df[name].to_numpy(dtype=object, na_value="").astype("S1")
        letters[:, j] = cells.view(np.uint8)
    return letters


def _base_number(name: str) -> int:
    """A position name's number without its insertion code: 111 for "111A";
    -1 for a name that does not start with one."""
    digits = len(name) - len(name.lstrip("0123456789"))
    return int(name[:digits]) if digits else -1


def _project(full: np.ndarray, present: list[str], target: list[str]) -> np.ndarray:
    """Index codes on the ``target`` axis from codes on the frame's own
    columns, with a cell the frame leaves empty filled in as a gap inside a
    row's covered stretch.

    The stretch is read off every column of the frame, by position number,
    before the projection: one read off ``target`` alone loses its ends
    whenever ``target`` leaves out the columns a row was observed at, and a
    column the frame lacks (a position only ever gapped) then counted as not
    observed. A plain position is inside when its number lies within the
    stretch's; an insertion position only when strictly within, since
    insertion codes run either way round their number (IMGT 112A comes
    before 112), so a row starting or ending on that number may not reach it.
    """
    index = {name: j for j, name in enumerate(present)}
    codes = np.full((len(full), len(target)), UNOBSERVED, dtype=np.uint8)
    for j, name in enumerate(target):
        if name in index:
            codes[:, j] = full[:, index[name]]
    if not present:
        return codes
    observed = full != UNOBSERVED
    has_any = observed.any(axis=1)
    numbers = np.array([_base_number(name) for name in present])
    # By number, not column order: a pd.concat appends the columns one frame
    # lacks at the end.
    first = np.where(observed, numbers, np.iinfo(np.int64).max).min(axis=1)
    last = np.where(observed, numbers, -1).max(axis=1)
    for j, name in enumerate(target):
        n = _base_number(name)
        if n < 0:
            continue
        if name.isdigit():
            inside = has_any & (first <= n) & (n <= last)
        else:
            inside = has_any & (first < n) & (n < last)
        codes[inside & (codes[:, j] == UNOBSERVED), j] = GAP
    return codes


def align_embeddings(
    df: Any,
    embeddings: Sequence[Any],
    positions: Sequence[str] | None = None,
    offset: int | Sequence[int] = 0,
    dtype: Any = "float32",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Place per-residue embeddings (from a protein language model) on the
    numbered positions of a gracer DataFrame, one row per DataFrame row.

    Parameters
    ----------
    df :
        A pandas DataFrame of gracer output, as for :func:`encode_positions`.
        Besides the position columns it needs ``sequence_aa``,
        ``sequence_aa_start`` and ``sequence_aa_end``. Its position columns must be
        in the order gracer wrote them: a ``pd.concat`` of separately numbered
        frames appends columns at the end, which this detects and rejects.
        Concatenate the inputs and number them in one call instead.
    embeddings :
        One array per DataFrame row, shape ``(L, D)``, computed on that row's
        ``sequence_aa``: ``embeddings[i][offset + j]`` is the vector of
        residue ``j`` (0-based) of the input sequence. ``D`` must be the same
        for every row. Anything :func:`numpy.asarray` accepts will do (convert
        a torch tensor with ``.detach().cpu().numpy()``). A row with no
        numbered domain may be ``None``. The rows of a multi-domain sequence
        (an scFv) share a ``sequence_aa``, so they can share one array.
    positions :
        The position columns to fill, in order, as for
        :func:`encode_positions`. A subset (CDR-H3 only, say) keeps the array
        small; unlike :func:`encode_positions`, columns left out are dropped
        without a warning.
    offset :
        Leading tokens to skip in each array: 1 for a model that prepends a
        start token (ESM-2's ``<cls>``), 0 (the default) when the special
        tokens are already stripped. One value per row for inputs whose
        prefix varies, such as a paired model's light chain after the heavy
        chain and a separator.
    dtype :
        The output's dtype. ``"float16"`` halves its size.

    Returns
    -------
    ``(array, codes, positions)``. ``array`` has shape
    ``(rows, len(positions), D)``: a cell holding a residue gets its vector,
    and a gap or a position the row did not reach is all zeros. ``codes`` is
    the ``"index"`` encoding of :func:`encode_positions` on the same axis,
    which says which: a cell has a vector exactly where ``codes`` is neither
    :data:`GAP` nor :data:`UNOBSERVED`. A non-standard residue (:data:`OTHER`,
    ``X``) has a vector too. ``positions`` names the second axis.

    Raises
    ------
    ValueError
        If a row's numbered residues, read in column order, are not
        ``sequence_aa[sequence_aa_start - 1:sequence_aa_end]`` (columns out of
        order, or missing from the frame), or an array is too short for its
        row's domain (usually a tokenizer offset or an input mix-up). Also on
        ``igblastn`` output, which has no numbered positions.

    Examples
    --------
    >>> df = gracer.number(seqs, scheme="imgt").to_pandas()
    >>> embs = [model_embed(s) for s in df["sequence_aa"]]  # (L + 2, D) each
    >>> arr, codes, positions = gracer.align_embeddings(df, embs, offset=1)
    """
    import pandas as pd

    present = [c for c in df.columns if _is_position(c)]
    target = _target_positions(present, positions)
    n = len(df)
    if len(embeddings) != n:
        raise ValueError(f"embeddings has {len(embeddings)} entries for {n} DataFrame rows")
    offsets = np.asarray(offset, dtype=np.int64)
    if offsets.ndim == 0:
        offsets = np.full(n, int(offsets), dtype=np.int64)
    elif offsets.shape != (n,):
        raise ValueError(
            f"offset must be one integer or one per row ({n}); got shape {offsets.shape}"
        )
    if (offsets < 0).any():
        raise ValueError("offset must not be negative")
    missing = [
        c for c in ("sequence_aa", "sequence_aa_start", "sequence_aa_end") if c not in df.columns
    ]
    if missing:
        raise ValueError(f"df lacks the column(s) {', '.join(missing)}")
    if "sequence" in df.columns and (df["sequence"].fillna("").astype(str) != "").any():
        raise ValueError(
            "align_embeddings does not take igblastn output: it has no numbered positions"
        )

    letters = _read_letters(df, present)
    full = _LUT[letters]
    is_residue = (full != GAP) & (full != UNOBSERVED)
    count = is_residue.sum(axis=1)
    # Position of each residue cell within its domain, counted over every
    # column of the frame (counting over `positions` would shift a subset).
    rank = np.cumsum(is_residue, axis=1, dtype=np.int32) - 1
    # na_value: pandas before 2.2 refuses to turn a nullable Int64 NA into NaN.
    start = pd.to_numeric(df["sequence_aa_start"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    end = pd.to_numeric(df["sequence_aa_end"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    sequences = df["sequence_aa"].to_numpy(dtype=object, na_value="")
    numbered = count > 0
    if (numbered & (np.isnan(start) | np.isnan(end))).any():
        raise ValueError("a row with numbered residues has no sequence_aa_start/sequence_aa_end")
    start0 = np.where(numbered, start - 1, 0).astype(np.int64)
    end1 = np.where(numbered, end, 0).astype(np.int64)

    # Every row's residues, in column order, must spell its input slice.
    lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=n)
    bad = numbered & ((end1 - start0 != count) | (start0 < 0) | (end1 > lengths))
    rows, cols = np.nonzero(is_residue & ~bad[:, None])
    if len(rows):
        buffer = np.frombuffer("".join(sequences).encode("ascii", "replace"), dtype=np.uint8)
        base = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        expected = buffer[base[rows] + start0[rows] + rank[rows, cols]]
        bad[rows[expected != letters[rows, cols]]] = True
    if bad.any():
        ids = df["sequence_id"].to_numpy() if "sequence_id" in df.columns else np.arange(n)
        shown = ", ".join(str(i) for i in ids[bad][:5])
        raise ValueError(
            f"{int(bad.sum())} row(s) have numbered residues that do not read as "
            f"sequence_aa[sequence_aa_start - 1:sequence_aa_end] in column order ({shown}). "
            "Position columns out of gracer's order (e.g. after pd.concat of "
            "separately numbered frames) or missing from df cause this."
        )

    codes = _project(full, present, target)
    index = {name: j for j, name in enumerate(present)}
    target_cols = np.array([j for j, name in enumerate(target) if name in index], dtype=np.intp)
    source_cols = np.array([index[target[j]] for j in target_cols], dtype=np.intp)

    width = next((np.asarray(e).shape[-1] for e in embeddings if e is not None), None)
    if width is None:
        raise ValueError("every entry of embeddings is None")
    out = np.zeros((n, len(target), width), dtype=dtype)
    for i in np.flatnonzero(numbered).tolist():
        if embeddings[i] is None:
            raise ValueError(f"row {i} has a numbered domain but its embedding is None")
        emb = np.asarray(embeddings[i])
        if emb.ndim != 2 or emb.shape[1] != width:
            raise ValueError(f"embedding of row {i} has shape {emb.shape}; expected (L, {width})")
        if emb.shape[0] < offsets[i] + end1[i]:
            raise ValueError(
                f"embedding of row {i} has {emb.shape[0]} vectors, too few for offset "
                f"{offsets[i]} plus residues up to {end1[i]} of its sequence_aa; "
                "check the tokenizer's special tokens and that it embedded sequence_aa"
            )
        keep = is_residue[i, source_cols]
        out[i, target_cols[keep]] = emb[offsets[i] + start0[i] + rank[i, source_cols[keep]]]
    return out, codes, target


def _channel_table(encoding: str) -> np.ndarray:
    """``(UNOBSERVED + 1, 21)`` table mapping each index code to its channel
    vector; the rows for OTHER and UNOBSERVED are zeros."""
    width = len(ALPHABET)
    if encoding == "onehot":
        return np.eye(UNOBSERVED + 1, width, dtype=bool)
    from Bio.Align import substitution_matrices

    blosum = substitution_matrices.load("BLOSUM62")
    table = np.zeros((UNOBSERVED + 1, width), dtype=np.int8)
    for i, a in enumerate(ALPHABET[:GAP]):
        table[i, :GAP] = [blosum[a][b] for b in ALPHABET[:GAP]]
    table[GAP, GAP] = 1
    return table
