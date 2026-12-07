"""The identity a call reports: read residues the germline has no residue for."""

import numpy as np

from gracer.annotation.germline import _scored_identities

GAP = ord("-")


def _row(residues: dict[int, str]) -> np.ndarray:
    """A 128-state row holding ``residues`` (1-based IMGT state -> residue)."""
    row = np.full(128, GAP, dtype=np.uint8)
    for state, aa in residues.items():
        row[state - 1] = ord(aa)
    return row


# A germline holding IMGT 1-10 except 5, and a read matching it everywhere.
GERMLINE = _row({s: "A" for s in range(1, 11) if s != 5})
SCORED = np.zeros((1, 1))


def _identity(read: np.ndarray, inserts: np.ndarray | None = None) -> float:
    return float(_scored_identities(read[None, :], GERMLINE[None, :], SCORED, inserts)[0, 0])


def test_a_matching_read_is_fully_identical():
    assert _identity(_row({s: "A" for s in range(1, 11) if s != 5})) == 1.0


def test_a_residue_opposite_an_inner_germline_gap_counts_as_a_non_match():
    # 9 matches over the germline's 9 residues and the read's extra one.
    assert _identity(_row({s: "A" for s in range(1, 11)})) == 0.9


def test_an_insertion_inside_the_germline_counts_as_a_non_match():
    read = _row({s: "A" for s in range(1, 11) if s != 5})
    inserts = np.zeros((1, 128), dtype=np.int16)
    inserts[0, 7] = 2  # two residues before IMGT 8
    assert _identity(read, inserts) == 9 / 11


def test_residues_past_the_germline_ends_count_for_nothing():
    # IMGT 11-12 lie past the germline's last residue (N or D), and an
    # insertion before IMGT 1 lies before its first.
    read = _row({s: "A" for s in range(1, 13) if s != 5})
    inserts = np.zeros((1, 128), dtype=np.int16)
    inserts[0, 0] = 1
    inserts[0, 11] = 3
    assert _identity(read, inserts) == 1.0
