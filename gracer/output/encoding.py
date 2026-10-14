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
        for is encoded as a gap inside a row's covered stretch and as not
        observed outside it. A column of ``df`` not listed is dropped, with a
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
    if positions is None:
        if not present:
            raise ValueError("df has no numbered position columns to encode")
        target = list(present)
    else:
        target = [str(p) for p in positions]
        if not target:
            raise ValueError("positions is empty")
        if len(set(target)) != len(target):
            raise ValueError("positions contains duplicates")
    index = {name: j for j, name in enumerate(target)}

    n = len(df)
    codes = np.full((n, len(target)), UNOBSERVED, dtype=np.uint8)
    if n:
        dropped = []
        for name in present:
            cells = df[name].to_numpy(dtype=object, na_value="").astype("S1")
            column = _LUT[cells.view(np.uint8)]
            j = index.get(name)
            if j is not None:
                codes[:, j] = column
            elif ((column != UNOBSERVED) & (column != GAP)).any():
                dropped.append(name)
        if dropped:
            warnings.warn(
                f"encode_positions dropped {len(dropped)} position column(s) holding "
                f"residues that are not in `positions`: {', '.join(dropped)}",
                stacklevel=2,
            )
        # A row's covered stretch runs from its first observed position to its
        # last; inside it, a cell still unobserved is a column df lacks, so a
        # gap (columns df has are already '-' there).
        observed = codes != UNOBSERVED
        has_any = observed.any(axis=1)
        first = observed.argmax(axis=1)
        last = len(target) - 1 - observed[:, ::-1].argmax(axis=1)
        column_idx = np.arange(len(target))
        inside = has_any[:, None] & (column_idx >= first[:, None]) & (column_idx <= last[:, None])
        codes[inside & ~observed] = GAP

    if encoding == "index":
        return codes, target
    return _channel_table(encoding)[codes], target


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
