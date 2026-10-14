"""Compact backing store for numbering results.

`_CompactNumbering` holds a numbered domain as three parallel arrays —
`pos` (uint8 IMGT positions), `ins` (single-byte insertion codes), and
`aa` (single-byte amino acids). Pickling this instead of the historical
`list[tuple[tuple[int, str], str]]` cuts IPC payload from ~1.6 KiB per
domain to ~400 B, and matters most on the profile-NW pool path where
worker → main pickle round-trips dominate wall time.

The wrapper implements the list-of-tuples protocol lazily so external
callers, tests, and downstream consumers keep working without changes.
Callers that walk the compact arrays directly (see `extract_regions`
fast-path) skip the reify step entirely.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator

import numpy as np

NumberingPair = tuple[tuple[int, str], str]
NumberingList = list[NumberingPair]


def insertion_codes(ins: bytes, n: int) -> Iterable[str]:
    """The insertion code of each of ``n`` positions, from ``ins`` in either
    of :class:`_CompactNumbering`'s layouts."""
    codes = ins.decode("latin-1")
    if len(codes) == n:
        return codes
    # Two-byte mode: a NUL second byte means a one-letter code.
    return [codes[k : k + 2].rstrip("\0") for k in range(0, len(codes), 2)]


class _CompactNumbering:
    """List-of-tuples-shaped view backed by compact arrays.

    Behaves as `list[tuple[tuple[int, str], str]]` for iteration, indexing,
    equality, `list(...)`, `dict(...)`, and `len(...)`. Reifies to a real
    list on first non-fast-path access; subsequent accesses hit the cache.
    """

    __slots__ = ("pos", "ins", "aa", "_reified")

    # `ins` layout depends on whether any position carries a two-char
    # insertion code (AA..ZZ, emitted by every scheme only for >26 insertions
    # at a single anchor — see numbering/schemes/_base.py::alphabet):
    #   single-byte mode: len(ins) == len(pos); each byte = ord(code).
    #   two-byte mode:    len(ins) == 2*len(pos); even = first char,
    #                     odd = second char or 0x00.
    # Real repertoires almost never trip the two-byte mode, so pack + reify
    # keep the old 1-byte fast path on the common input.
    def __init__(self, pos: np.ndarray, ins: bytes, aa: bytes) -> None:
        self.pos = pos
        self.ins = ins
        self.aa = aa
        self._reified: NumberingList | None = None

    @classmethod
    def from_pairs(cls, numbering: NumberingList) -> "_CompactNumbering":
        """Build a compact view from the historical list-of-tuples form."""
        n = len(numbering)
        pos_buf = bytearray(n)
        aa_buf = bytearray(n)
        has_multi = any(len(c) > 1 for (_p, c), _a in numbering)
        # Writing into a bytearray is ~10× faster than numpy uint8 scalar
        # assignment; np.frombuffer wraps the bytes without copying.
        if not has_multi:
            ins_buf = bytearray(n)
            for i, ((p, c), a) in enumerate(numbering):
                pos_buf[i] = p
                ins_buf[i] = ord(c)
                aa_buf[i] = ord(a)
        else:
            ins_buf = bytearray(2 * n)
            for i, ((p, c), a) in enumerate(numbering):
                pos_buf[i] = p
                ins_buf[2 * i] = ord(c[0])
                if len(c) > 1:
                    ins_buf[2 * i + 1] = ord(c[1])
                aa_buf[i] = ord(a)
        return cls(
            np.frombuffer(bytes(pos_buf), dtype=np.uint8),
            bytes(ins_buf),
            bytes(aa_buf),
        )

    def _reify(self) -> NumberingList:
        if self._reified is None:
            self._reified = list(
                zip(
                    zip(self.pos.tolist(), insertion_codes(self.ins, len(self.pos))),
                    self.aa.decode("latin-1"),
                )
            )
        return self._reified

    def __iter__(self) -> Iterator[NumberingPair]:
        return iter(self._reify())

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, i: int) -> NumberingPair:
        return self._reify()[i]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _CompactNumbering):
            return bool(
                self.pos.tobytes() == other.pos.tobytes()
                and self.ins == other.ins
                and self.aa == other.aa
            )
        return self._reify() == other

    def __bool__(self) -> bool:
        return len(self.pos) > 0

    def __repr__(self) -> str:
        return repr(self._reify())

    def __reduce__(self) -> tuple[Any, ...]:
        return (_CompactNumbering, (self.pos, self.ins, self.aa))
