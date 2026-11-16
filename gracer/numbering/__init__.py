"""IMGT numbering backends and shared types."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np

# Residue letters in either case and the stop mark. Mapped to None, so
# translate() deletes them and leaves only what no backend can align.
# pyhmmer also digitizes its gap marks (-._~), but an aligner reads each as a
# residue: a gapped row would be numbered with its gaps occupying states and
# coordinates that count them, so it is left unannotated instead.
_ALIGNABLE = {ord(c): None for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz*"}


def unalignable_chars(sequence: str) -> str:
    """The characters of ``sequence`` no backend can align (digits,
    whitespace, gaps and other punctuation, non-ASCII), in sequence order; "" when
    there are none. Such a sequence is not aligned and gets no domains."""
    return sequence.translate(_ALIGNABLE)


#: Longest sequence, in residues, any backend aligns. Real antibody and TCR
#: constructs (scFvs, tandems, full-length chains) are well under it. A longer
#: record is left unannotated: past it, the nw backend's re-alignment of each
#: leftover stretch grows quadratically with tandem copies, pyhmmer aborts the
#: whole run (at 100,000 residues), and one record costs as much as thousands.
MAX_RESIDUES = 2_000
#: The same cap for igblastn's nucleotide input: a codon per residue.
MAX_NUCLEOTIDES = 3 * MAX_RESIDUES


def is_alignable(sequence: str, max_length: int = MAX_RESIDUES) -> bool:
    """Whether a backend aligns ``sequence``: at most ``max_length`` residues
    (igblastn passes three times as many nucleotides), none of them outside
    the amino-acid alphabet (see :func:`unalignable_chars`)."""
    return len(sequence) <= max_length and not sequence.translate(_ALIGNABLE)


#: ``StateVector.kind`` codes.
MATCH, INSERT, DELETE = 0, 1, 2
_KIND_CHARS = ("m", "i", "d")
_KIND_CODES = {"m": MATCH, "i": INSERT, "d": DELETE}

# The historical form, still used where a path is written out by hand (tests)
# or walked residue by residue (smooth_insertions, gap re-coding):
# ((imgt_state, kind), sequence_index) with kind in 'm'/'i'/'d' and None for
# a deletion's index.
StatePairs = list[tuple[tuple[int, str], int | None]]


class StateVector:
    """A backend's alignment of one domain to the 128 IMGT states.

    Three parallel int32 arrays, one entry per alignment column: ``state``
    (IMGT state 1–128), ``kind`` (MATCH, INSERT or DELETE) and ``si`` (0-based
    residue index in the query, -1 for a deletion). An insertion is labelled
    with the state that follows it. They are rows of one ``(3, n)`` array,
    ``data``, so a batch concatenates in one call. Both backends emit this;
    Phase 2 numbers a batch of them at once without walking them residue by
    residue.
    """

    __slots__ = ("data",)
    data: np.ndarray

    def __init__(self, state: np.ndarray, kind: np.ndarray, si: np.ndarray) -> None:
        self.data = np.stack([state, kind, si]).astype(np.int32, copy=False)

    @property
    def state(self) -> np.ndarray:
        return cast(np.ndarray, self.data[0])

    @property
    def kind(self) -> np.ndarray:
        return cast(np.ndarray, self.data[1])

    @property
    def si(self) -> np.ndarray:
        return cast(np.ndarray, self.data[2])

    @classmethod
    def from_data(cls, data: np.ndarray) -> StateVector:
        sv = cls.__new__(cls)
        sv.data = data
        return sv

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[tuple[int, str], int | None]]) -> StateVector:
        flat = [v for (s, k), i in pairs for v in (s, _KIND_CODES[k], -1 if i is None else i)]
        return cls.from_data(np.array(flat, dtype=np.int32).reshape(-1, 3).T.copy())

    def pairs(self) -> StatePairs:
        return [
            ((s, _KIND_CHARS[k]), None if i < 0 else i)
            for s, k, i in zip(self.state.tolist(), self.kind.tolist(), self.si.tolist())
        ]

    def copy(self) -> StateVector:
        return StateVector.from_data(self.data.copy())

    def __len__(self) -> int:
        return int(self.data.shape[1])

    def __eq__(self, other: object) -> bool:
        if isinstance(other, StateVector):
            return np.array_equal(self.data, other.data)
        if isinstance(other, list):
            return self.pairs() == other
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"StateVector({self.pairs()!r})"


# What an alignment backend returns for one sequence:
# (hit_table, state_vectors, domain_details, top_score). state_vectors[i] and
# domain_details[i] describe the same domain; top_score is the best score seen
# even below the threshold.
AlignmentResult = tuple[
    list[dict[str, Any]],
    list[StateVector],
    list[dict[str, Any]],
    float,
]
