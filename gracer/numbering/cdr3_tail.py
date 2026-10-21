"""J-anchored recovery of CDR3 residues an alignment left unnumbered.

A heavy-chain read with no W-G-x-G (truncated before FWR4, or with a
frameshifted FWR4) gives the aligner nothing to hold on to past the D region.
The J columns 109-117 of the germline HMMs blend every IGHJ gene and carry
almost no signal, and a Plan7 local alignment cannot end on the I108 insert
run that models CDR3. So hmmer hands the CDR3 tail to the C-terminal flank, and
nw's best-score endpoint stops early for the same reason. The residues are
real, but they are left out of the numbering and ``cdr3_aa``.

The read's J germline still marks where CDR3 ends: every IGHJ allele finishes
its CDR3 share on a short motif (FDY, FDP, MDV, ...). When the alignment stops
inside CDR3 and the motif occurs in the unaligned tail, the residues up to and
including it are CDR3, and the motif's last residue is IMGT 117. Anything past
the motif is left unnumbered. On a frameshifted read that is out-of-frame J,
which must not be passed as FWR4 or CDR3.

No motif means no change: a read cut mid-CDR3 has no evidence of where its
CDR3 ends, so it keeps its current numbering.

The same read can instead come back with a CDR3 Trp on IMGT 118: the
alignment ends on a token FWR4 (``W``, ``WF``, ...) that is really the J's
CDR3 share (``NWFDP``, ``YWYFDL``). A J motif ending after that stub shows
the residues are CDR3, so the stub is handed back to the tail and recovered
the same way (``cdr3_from_short_fwr4``).
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

from . import DELETE, INSERT, MATCH, StateVector

# IMGT positions of CDR3. The J share runs 109-117; residues past the last
# state kept at or below _CDR3_INSERT_AT are re-laid over 112-117, and any
# surplus becomes insertions at the last kept state, as the aligner itself
# would place them.
_CDR3_FIRST = 105
_CDR3_LAST = 117
_CDR3_INSERT_AT = 111

# A CDR3 longer than this from a motif hit is more likely a coincidental match
# downstream than a real junction. Well past the 40-aa tail of human HCDR3s.
_MAX_CDR3_LEN = 60


def extend_cdr3_to_j_motif(
    state_vector: StateVector,
    sequence: str,
    motifs: Collection[str],
) -> StateVector | None:
    """The state vector extended through the first J CDR3-end motif in the
    unaligned tail, or None when it does not apply.

    Applies only when the last aligned residue sits in CDR3 (IMGT 105-117) and
    residues remain after it. The motif may overlap residues that are already
    aligned, but must end after them. Aligned states past 111 are dropped and
    their residues re-laid with the tail, so the motif's last residue always
    lands on 117 whatever the aligner did with the J columns.
    """
    if not motifs or not len(state_vector):
        return None
    state, si = state_vector.state, state_vector.si
    residues = np.flatnonzero(si >= 0)
    if not len(residues):
        return None
    last_state, last_si = int(state[residues[-1]]), int(si[residues[-1]])
    if not _CDR3_FIRST <= last_state <= _CDR3_LAST or last_si >= len(sequence) - 1:
        return None

    cdr3_si = int(si[residues[state[residues] >= _CDR3_FIRST][0]])
    ks = {len(m) for m in motifs}
    end = next(
        (
            e
            for e in range(last_si + 1, len(sequence))
            if any(e + 1 - k >= cdr3_si and sequence[e + 1 - k : e + 1] in motifs for k in ks)
        ),
        None,
    )
    if end is None or end + 1 - cdr3_si > _MAX_CDR3_LEN:
        return None

    # Keep everything up to the insertion anchor; the J share is re-laid.
    past = np.flatnonzero(state <= _CDR3_INSERT_AT)
    keep = int(past[-1]) + 1 if len(past) else 0
    keep = len(state) - int(np.argmax(state[::-1] <= _CDR3_INSERT_AT)) if len(past) else 0
    head = state_vector.data[:, :keep]
    head_res = head[2][head[2] >= 0]
    resume = int(head_res[-1]) + 1 if len(head_res) else cdr3_si
    # The last kept match or deletion state. Both aligners label an insertion
    # with the state that follows it, so the surplus goes on anchor + 1; on
    # the anchor itself, smooth_insertions turns insertions at 105 into
    # duplicate 105 matches.
    head_cols = head[0][head[1] != INSERT]
    anchor = int(head_cols[-1]) if len(head_cols) else _CDR3_FIRST - 1
    n_tail = end + 1 - resume
    n_match = min(n_tail, _CDR3_LAST - anchor)
    n_ins = n_tail - n_match
    first_match = _CDR3_LAST + 1 - n_match
    n_del = first_match - (anchor + 1)

    tail = np.empty((3, n_ins + n_del + n_match), dtype=np.int32)
    tail[0] = np.concatenate(
        [
            np.full(n_ins, anchor + 1),
            np.arange(anchor + 1, first_match),
            np.arange(first_match, _CDR3_LAST + 1),
        ]
    )
    tail[1] = np.repeat([INSERT, DELETE, MATCH], [n_ins, n_del, n_match])
    tail[2] = np.concatenate(
        [
            np.arange(resume, resume + n_ins),
            np.full(n_del, -1),
            np.arange(resume + n_ins, resume + n_ins + n_match),
        ]
    )
    return StateVector.from_data(np.concatenate([head, tail], axis=1))


# An FWR4 this short is not evidence of a J: a read cut inside CDR3 can align
# a CDR3 Trp to 118 and stop. A real FWR4 that short is left alone because no
# J CDR3-end motif follows it.
_FWR4_FIRST = 118
_MAX_STUB_FWR4 = 4


def cdr3_from_short_fwr4(
    state_vector: StateVector,
    sequence: str,
    motifs: Collection[str],
) -> StateVector | None:
    """``extend_cdr3_to_j_motif`` on the state vector with a short FWR4 stub
    removed, or None when there is no stub or no J motif ends past it."""
    if not motifs or not len(state_vector):
        return None
    fwr4 = state_vector.state >= _FWR4_FIRST
    n_stub = int(np.count_nonzero(fwr4 & (state_vector.si >= 0)))
    if not n_stub or n_stub > _MAX_STUB_FWR4:
        return None
    head = StateVector.from_data(state_vector.data[:, ~fwr4])
    return extend_cdr3_to_j_motif(head, sequence, motifs)
