"""IMGT numbering backends and shared types."""
from __future__ import annotations

# An IMGT state vector: ordered list of (state, sequence_index) entries where
# state is (imgt_position, kind) with kind ∈ {'m', 'i', 'd'} (match/insertion/deletion).
# sequence_index is the 0-based residue index in the query, or None for deletions.
StateVector = list[tuple[tuple[int, str], int | None]]
