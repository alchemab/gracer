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

from typing import Any, Iterator

import numpy as np

NumberingPair = tuple[tuple[int, str], str]
NumberingList = list[NumberingPair]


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
        has_multi = False
        for (_p, c), _a in numbering:
            if len(c) > 1:
                has_multi = True
                break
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

    @classmethod
    def from_regions(cls, regions: list[NumberingList]) -> "_CompactNumbering":
        """Build a compact view straight from a scheme's per-region lists.

        Equivalent to ``from_pairs(gap_missing(regions))`` — gaps ``'-'`` are
        inserted for every position missing between two numbered residues —
        but writes the byte buffers in a single pass instead of
        first materialising the gapped list of tuples.
        """
        pos_buf = bytearray()
        ins_buf = bytearray()
        aa_buf = bytearray()
        has_multi = False
        for region in regions:
            for (_p, c), _a in region:
                if len(c) > 1:
                    has_multi = True
                    break
            if has_multi:
                break
        first = next((p for region in regions for (p, _c), _a in region), 1)
        last = first - 1
        if not has_multi:
            for region in regions:
                for (p, c), a in region:
                    if p > last + 1:
                        for g in range(last + 1, p):
                            pos_buf.append(g)
                            ins_buf.append(32)   # ' '
                            aa_buf.append(45)    # '-'
                    pos_buf.append(p)
                    ins_buf.append(ord(c))
                    aa_buf.append(ord(a))
                    last = p
        else:
            for region in regions:
                for (p, c), a in region:
                    if p > last + 1:
                        for g in range(last + 1, p):
                            pos_buf.append(g)
                            # Space + NUL: the odd byte is the second char
                            # slot, and _reify treats non-zero there as real.
                            ins_buf += b" \x00"
                            aa_buf.append(45)
                    pos_buf.append(p)
                    ins_buf.append(ord(c[0]))
                    ins_buf.append(ord(c[1]) if len(c) > 1 else 0)
                    aa_buf.append(ord(a))
                    last = p
        return cls(
            np.frombuffer(bytes(pos_buf), dtype=np.uint8),
            bytes(ins_buf),
            bytes(aa_buf),
        )

    def _reify(self) -> NumberingList:
        r = self._reified
        if r is None:
            pos, ins, aa = self.pos, self.ins, self.aa
            n = len(pos)
            if len(ins) == n:
                r = [((int(pos[i]), chr(ins[i])), chr(aa[i])) for i in range(n)]
            else:
                r = []
                for i in range(n):
                    c2 = ins[2 * i + 1]
                    ins_str = chr(ins[2 * i]) if c2 == 0 else chr(ins[2 * i]) + chr(c2)
                    r.append(((int(pos[i]), ins_str), chr(aa[i])))
            self._reified = r
        return r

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
