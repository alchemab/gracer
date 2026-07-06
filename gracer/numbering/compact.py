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

from typing import Iterator

import numpy as np


class _CompactNumbering:
    """List-of-tuples-shaped view backed by compact arrays.

    Behaves as `list[tuple[tuple[int, str], str]]` for iteration, indexing,
    equality, `list(...)`, `dict(...)`, and `len(...)`. Reifies to a real
    list on first non-fast-path access; subsequent accesses hit the cache.
    """
    __slots__ = ("pos", "ins", "aa", "_reified")

    def __init__(self, pos: np.ndarray, ins: bytes, aa: bytes) -> None:
        self.pos = pos
        self.ins = ins
        self.aa = aa
        self._reified: list | None = None

    @classmethod
    def from_pairs(cls, numbering: list) -> "_CompactNumbering":
        """Build a compact view from the historical list-of-tuples form."""
        n = len(numbering)
        # Writing into a bytearray is ~10× faster than numpy uint8 scalar
        # assignment; np.frombuffer wraps the bytes without copying.
        pos_buf = bytearray(n)
        ins_buf = bytearray(n)
        aa_buf = bytearray(n)
        for i, ((p, c), a) in enumerate(numbering):
            pos_buf[i] = p
            ins_buf[i] = ord(c)
            aa_buf[i] = ord(a)
        pos_bytes = bytes(pos_buf)
        return cls(
            np.frombuffer(pos_bytes, dtype=np.uint8),
            bytes(ins_buf),
            bytes(aa_buf),
        )

    def _reify(self) -> list:
        r = self._reified
        if r is None:
            pos, ins, aa = self.pos, self.ins, self.aa
            r = [
                ((int(pos[i]), chr(ins[i])), chr(aa[i]))
                for i in range(len(pos))
            ]
            self._reified = r
        return r

    def __iter__(self) -> Iterator:
        return iter(self._reify())

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, i):
        return self._reify()[i]

    def __eq__(self, other) -> bool:
        if isinstance(other, _CompactNumbering):
            return (
                self.pos.tobytes() == other.pos.tobytes()
                and self.ins == other.ins
                and self.aa == other.aa
            )
        return self._reify() == other

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def __bool__(self) -> bool:
        return len(self.pos) > 0

    def __repr__(self) -> str:
        return repr(self._reify())

    def __reduce__(self):
        return (_CompactNumbering, (self.pos, self.ins, self.aa))
