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

import re
from typing import Any, Iterable, Iterator, overload

import numpy as np

NumberingPair = tuple[tuple[int, str], str]
NumberingList = list[NumberingPair]

#: The byte a gap ('-') takes in a compact numbering's residues.
GAP_BYTE = ord("-")

_LABEL = re.compile(r"\s*(\d+)\s*([A-Za-z]{0,2})\s*")


def _label_key(label: str | tuple[int, str]) -> tuple[int, str]:
    """``"111B"`` / ``"111"`` / ``(111, "B")`` / ``(111, " ")`` as the
    ``(position, insertion code)`` key a numbering stores (a space for no
    insertion). Raises KeyError for a label of neither form."""
    if isinstance(label, str):
        m = _LABEL.fullmatch(label)
        if m is None:
            raise KeyError(label)
        return int(m.group(1)), m.group(2).upper() or " "
    if (
        isinstance(label, tuple)
        and len(label) == 2
        and isinstance(label[0], int)
        and isinstance(label[1], str)
    ):
        return label[0], label[1].strip().upper() or " "
    raise KeyError(label)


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

    Also looks a residue up by its scheme position: ``numbering["111B"]``,
    ``numbering[(111, "B")]``, ``"111B" in numbering`` and
    ``numbering.get("111B")``. A position the numbering lists as a gap gives
    ``"-"``; one it does not list raises KeyError (``get`` returns its
    default). Slicing by labels, ``numbering["105":"117"]``, returns the
    pairs from one to the other in numbering order, both ends included (so
    IMGT CDR3 insertions come in their symmetric order); a plain position
    past either end of the domain clamps to it, an absent insertion code
    raises KeyError. An int or an int slice still indexes the list.
    """

    __slots__ = ("pos", "ins", "aa", "_reified", "_by_label")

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
        self._by_label: dict[tuple[int, str], int] | None = None

    @classmethod
    def from_pairs(cls, numbering: NumberingList) -> "_CompactNumbering":
        """Build a compact view from the historical list-of-tuples form.

        Raises TypeError for a numbering the layout cannot hold: an empty or
        3+-letter insertion code, or a residue that is not one character."""
        n = len(numbering)
        codes = [c for (_p, c), _a in numbering]
        two_byte = any(len(c) > 1 for c in codes)
        pos = bytes(p for (p, _c), _a in numbering)
        ins = "".join(c.ljust(2, "\0") if two_byte else c for c in codes).encode("latin-1")
        aa = "".join(a for _pc, a in numbering).encode("latin-1")
        if not all(codes) or len(ins) != (2 * n if two_byte else n) or len(aa) != n:
            raise TypeError("malformed numbering")
        return cls(np.frombuffer(pos, dtype=np.uint8), ins, aa)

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

    def _labels(self) -> dict[tuple[int, str], int]:
        """Each listed ``(position, insertion code)`` -> its index."""
        if self._by_label is None:
            self._by_label = {pc: k for k, (pc, _aa) in enumerate(self._reify())}
        return self._by_label

    def _bound(self, label: str | tuple[int, str], stop: bool) -> int:
        """Where a label slice starts (or, with ``stop``, ends, exclusive)."""
        key = _label_key(label)
        k = self._labels().get(key)
        if k is not None:
            return k + 1 if stop else k
        if key[1] != " ":
            raise KeyError(label)
        # Every plain position from the domain's first residue to its last is
        # listed (gaps included), so an unlisted one lies beyond an end, and
        # positions never decrease along the numbering: clamp to that end.
        return int(np.searchsorted(self.pos, key[0], side="right" if stop else "left"))

    @overload
    def __getitem__(self, i: int) -> NumberingPair: ...
    @overload
    def __getitem__(self, i: slice) -> NumberingList: ...
    @overload
    def __getitem__(self, i: str | tuple[int, str]) -> str: ...
    def __getitem__(
        self, i: int | slice | str | tuple[int, str]
    ) -> NumberingPair | NumberingList | str:
        if isinstance(i, (int, np.integer)):
            return self._reify()[i]
        if isinstance(i, slice):
            ends = (i.start, i.stop)
            if all(e is None or isinstance(e, (int, np.integer)) for e in ends):
                return self._reify()[i]
            if i.step is not None or any(isinstance(e, (int, np.integer)) for e in ends):
                raise TypeError("slice by labels or by ints, without a step, not both")
            lo = 0 if i.start is None else self._bound(i.start, stop=False)
            hi = len(self) if i.stop is None else self._bound(i.stop, stop=True)
            return self._reify()[lo:hi]
        return self._reify()[self._labels()[_label_key(i)]][1]

    def get(self, label: str | tuple[int, str], default: str | None = None) -> str | None:
        """The residue at scheme position ``label`` (``"111B"`` or
        ``(111, "B")``), or ``default`` if the numbering does not list it."""
        try:
            return self[label]
        except KeyError:
            return default

    def __contains__(self, item: object) -> bool:
        # A label asks for a position; anything else keeps list semantics
        # (a ``((pos, ins), aa)`` pair).
        if isinstance(item, str) or (
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int)
        ):
            try:
                return _label_key(item) in self._labels()
            except KeyError:
                return False
        return item in self._reify()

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
