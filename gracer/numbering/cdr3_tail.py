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
"""

from __future__ import annotations

from collections.abc import Collection

from . import StateVector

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
    if not motifs or not state_vector:
        return None
    last = next((k for k in range(len(state_vector) - 1, -1, -1)
                 if state_vector[k][1] is not None), None)
    if last is None:
        return None
    (last_state, _), last_si = state_vector[last]
    assert last_si is not None
    if not _CDR3_FIRST <= last_state <= _CDR3_LAST or last_si >= len(sequence) - 1:
        return None

    cdr3_si = next(si for (state, _), si in state_vector
                   if si is not None and state >= _CDR3_FIRST)
    ks = {len(m) for m in motifs}
    end = next(
        (e for e in range(last_si + 1, len(sequence))
         if any(e + 1 - k >= cdr3_si and sequence[e + 1 - k:e + 1] in motifs
                for k in ks)),
        None,
    )
    if end is None or end + 1 - cdr3_si > _MAX_CDR3_LEN:
        return None

    # Keep everything up to the insertion anchor; the J share is re-laid.
    keep = len(state_vector)
    while keep and state_vector[keep - 1][0][0] > _CDR3_INSERT_AT:
        keep -= 1
    head = state_vector[:keep]
    resume = next((si + 1 for (_, si) in reversed(head) if si is not None), cdr3_si)
    # The last kept match or deletion state. Both aligners label an insertion
    # with the state that follows it, so the surplus goes on anchor + 1; on
    # the anchor itself, smooth_insertions turns insertions at 105 into
    # duplicate 105 matches.
    anchor = next((s for (s, kind), _ in reversed(head) if kind != "i"), _CDR3_FIRST - 1)
    n_tail = end + 1 - resume
    n_match = min(n_tail, _CDR3_LAST - anchor)
    n_ins = n_tail - n_match

    tail: StateVector = [((anchor + 1, "i"), resume + k) for k in range(n_ins)]
    tail += [((s, "d"), None) for s in range(anchor + 1, _CDR3_LAST + 1 - n_match)]
    first_match = _CDR3_LAST + 1 - n_match
    tail += [((first_match + k, "m"), resume + n_ins + k) for k in range(n_match)]
    return head + tail
