"""Germline-guided V layout: number a V region in its germline's IMGT gapping.

The germline HMMs are one consensus profile per species and chain, so a V gene
whose IMGT gaps sit where the rest of its locus has residues is aligned to the
locus's layout. A one-residue framework deletion carries no column-specific
signal, and the profile slides it to wherever the emissions fit best: every
TRAV12-1 read loses the last residue of its CDR2 to FWR3 (IMGT gaps 66,
the locus fills it), TRAV36/DV7 shifts FWR2 47-49, TRAV30 drops its first
residue. The same profile labels a partly seen CDR (a read that
starts inside CDR1) by length rules that do not know the germline's CDR length.

The V allele the read comes from settles both. From the conserved Cys at 104,
which every alignment places, the read's residues are laid backwards onto the
allele's filled IMGT columns. The transfer is kept only when it raises the
read's identity to the allele: a read with a real insertion or deletion
against its germline falls out of register upstream of it and loses
identity, so it keeps the aligner's layout without a special case.

Every domain is V-called (runner.domains); annotation.germline.v_layout_alleles
settles in numpy the ones whose filled states already match their allele, so
only the rest reach this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import DELETE, MATCH, StateVector

_V_LAST = 104
_GAP = ord("-")
_CYS = ord("C")

# Residues the aligner left out that a transfer may number: the N-terminal
# primer residues of a read (TRAV30's first Gln; 1-4 residues on light
# chains). More than this is an out-of-frame stretch the aligner was right to
# leave out.
_MAX_ADDED = 4


def transfer_layout(
    imgt: StateVector,
    backend: StateVector,
    sequence: str,
    rows: Sequence[Any],
    first_free: int = 0,
) -> StateVector | None:
    """``backend`` with its IMGT 1-104 part re-laid in the gapping of the V
    allele(s) in ``rows`` (IMGT-gapped uint8 rows, every allele tied for the
    call), or None when that does not apply or does not help.

    ``imgt`` is the domain's IMGT numbering as a state vector (residue indices
    and their labels), which the identity before and after is scored on;
    ``backend`` keeps its states past 104 untouched. ``first_free`` is the
    first residue the domain may claim (past the previous domain).

    Applies when the Cys at 104 is placed, every tied allele gives the same
    layout, it covers every V residue already numbered, it adds at most
    ``_MAX_ADDED`` residues, and it raises identity to the allele.
    """
    seq = np.frombuffer(sequence.encode("latin-1"), dtype=np.uint8) & 0xDF
    st, kd, si = imgt.state, imgt.kind, imgt.si
    at_104 = np.flatnonzero((st == _V_LAST) & (kd == MATCH) & (si >= 0))
    if len(at_104) != 1:
        return None
    cys = int(si[at_104[0]])
    if seq[cys] != _CYS:
        return None
    old_v = (si >= 0) & (st <= _V_LAST)
    old_idx, old_state, old_match = si[old_v], st[old_v], kd[old_v] == MATCH

    layout = None
    for row in rows:
        if row[_V_LAST - 1] != _CYS:
            return None
        cols = np.flatnonzero(row[:_V_LAST] != _GAP)[::-1] + 1  # 104 first
        n = min(len(cols), cys - first_free + 1)
        idx = np.arange(cys, cys - n, -1)
        if layout is None:
            layout = (idx, cols[:n])
        elif not (np.array_equal(layout[0], idx) and np.array_equal(layout[1], cols[:n])):
            return None
    if layout is None:
        return None
    new_idx, new_state = layout

    if not np.isin(old_idx, new_idx).all():
        return None  # the allele does not reach residues already numbered
    if np.count_nonzero(~np.isin(new_idx, old_idx)) > _MAX_ADDED:
        return None
    row = rows[0]
    before = int((row[old_state[old_match] - 1] == seq[old_idx[old_match]]).sum())
    after = int((row[new_state - 1] == seq[new_idx]).sum())
    if after <= before:
        return None

    # The new V part, N to C: a match per residue, a deletion per gapped
    # column between the first and last.
    new_idx, new_state = new_idx[::-1], new_state[::-1]
    span = np.arange(new_state[0], _V_LAST + 1)
    filled = np.isin(span, new_state)
    head_si = np.full(len(span), -1, dtype=np.int32)
    head_si[filled] = new_idx
    head = np.vstack(
        [span.astype(np.int32), np.where(filled, MATCH, DELETE).astype(np.int32), head_si]
    )

    b_st, b_kd, b_si = backend.state, backend.kind, backend.si
    b_104 = np.flatnonzero((b_st == _V_LAST) & (b_kd == MATCH) & (b_si == cys))
    if len(b_104) != 1:
        return None
    tail = backend.data[:, b_104[0] + 1 :]
    return StateVector.from_data(np.concatenate([head, tail], axis=1))
