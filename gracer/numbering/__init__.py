"""IMGT numbering backends and shared types."""
from __future__ import annotations

from typing import Any

# An IMGT state vector: ordered list of (state, sequence_index) entries where
# state is (imgt_position, kind) with kind ∈ {'m', 'i', 'd'} (match/insertion/deletion).
# sequence_index is the 0-based residue index in the query, or None for deletions.
StateVector = list[tuple[tuple[int, str], int | None]]

# What an alignment backend returns for one sequence:
# (hit_table, state_vectors, domain_details, top_score). state_vectors[i] and
# domain_details[i] describe the same domain; top_score is the best score seen
# even below the threshold.
AlignmentResult = tuple[
    list[dict[str, Any]], list[StateVector], list[dict[str, Any]], float,
]
