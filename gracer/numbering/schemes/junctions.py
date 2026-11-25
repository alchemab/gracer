"""Re-place insertions an aligner put where a framework meets a CDR.

A profile aligner places an insertion where it scores best, which near a
framework/CDR junction is often on the framework side: a mutated conserved
residue (C104, say) lets a CDR residue of the same type take its column, and
the surplus residue lands just inside the framework. The schemes number a CDR
from its length, so the fix is to move that surplus into the CDR and let the
scheme's CDR rule place it. The engine re-lays a batch before any scheme reads
it; only the few domains with an insertion in a zone are touched.

Two kinds of zone are re-laid, and only when the alignment put an insertion in
one and carried on past it (a path that ends inside a zone has nothing after
the zone to anchor it, and keeps its placement):

* A junction zone: the three IMGT states on the framework side of a CDR edge
  (:data:`_JUNCTIONS`). Its residues, deletions dropped, take the three states
  packed against the framework, and every residue beyond three becomes an
  insertion on the CDR side of them. Fewer than three take the states nearest
  the framework.
* The N-terminal stretch of FW1 (states 1-22), when the path skipped at least
  as many states before its first residue (states never reached plus leading
  deletions) as it inserted. A heavily mutated N terminus aligns partly, so
  its insertions are read as residues the aligner failed to place on those
  skipped states: the stretch's residues, in order, take one match state each
  on the states just before its first match and then on its matched states,
  so each insertion pushes the residues before it one state towards the N
  terminus. Fewer skipped states than insertions leave the stretch as
  aligned, since there is nowhere to put them.

Both aligners label an insertion with the state that follows it, which is
what the zone state ranges below are written against.
"""

from __future__ import annotations

import numpy as np

from .. import DELETE, INSERT, MATCH, StateVector

# Each junction zone's first IMGT state, and on which side of the zone its CDR
# lies: +1 when the CDR follows it (FW1, FW2 and FW3 ends; surplus residues
# become insertions after the zone's last state), -1 when the CDR precedes it
# (FW2, FW3 and FW4 starts; surplus residues become insertions before its
# first state).
_JUNCTIONS = ((25, +1), (38, -1), (54, +1), (65, -1), (103, +1), (117, -1))

_FW1 = len(_JUNCTIONS)  # zone id of the N-terminal FW1 stretch
_FW1_LAST_STATE = 22  # the stretch stops short of C23

#: Zone id per IMGT state (index 0 unused, 129 for an insertion after 128):
#: a junction index, :data:`_FW1`, or -1 for a state in no zone.
ZONE_OF_STATE = np.full(130, -1, dtype=np.int8)
ZONE_OF_STATE[1 : _FW1_LAST_STATE + 1] = _FW1
for _z, (_first, _side) in enumerate(_JUNCTIONS):
    ZONE_OF_STATE[_first : _first + 3] = _z


def needs_relayout(data: np.ndarray) -> bool:
    """Whether any column of a batch is an insertion inside a zone."""
    return bool(((data[1] == INSERT) & (ZONE_OF_STATE[data[0]] >= 0)).any())


def relayout(data: np.ndarray, lens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A batch's concatenated ``(3, n)`` columns and per-domain column counts,
    with every zone that holds an insertion re-laid (see the module docstring).
    Returns new columns and counts; the inputs are left untouched."""
    starts = np.cumsum(lens) - lens
    flagged = (data[1] == INSERT) & (ZONE_OF_STATE[data[0]] >= 0)
    dom = np.repeat(np.arange(len(lens)), lens)
    new_lens = lens.copy()
    pieces, at = [], 0
    for d in np.unique(dom[flagged]).tolist():
        start, stop = int(starts[d]), int(starts[d] + lens[d])
        domain = _relayout_domain(data[:, start:stop])
        pieces += [data[:, at:start], domain]
        new_lens[d] = domain.shape[1]
        at = stop
    pieces.append(data[:, at:])
    return np.concatenate(pieces, axis=1), new_lens


def relayout_one(sv: StateVector) -> StateVector:
    """:func:`relayout` for a single domain."""
    data, _ = relayout(sv.data, np.array([len(sv)], dtype=np.int32))
    return StateVector.from_data(data)


def _relayout_domain(cols: np.ndarray) -> np.ndarray:
    """One domain's ``(3, n)`` columns with each zone run re-laid.

    A zone run is a maximal stretch of columns in the same zone. Neighbouring
    zones are always split by a state in none, since a path passes every state
    between them. A run that ends the domain is kept as aligned."""
    zone = ZONE_OF_STATE[cols[0]]
    n = cols.shape[1]
    edges = [0, *(np.flatnonzero(np.diff(zone)) + 1).tolist(), n]
    pieces = []
    for start, stop in zip(edges[:-1], edges[1:]):
        run = cols[:, start:stop]
        z = int(zone[start])
        if z >= 0 and stop < n and (run[1] == INSERT).any():
            run = _relayout_fw1(run) if z == _FW1 else _relayout_junction(run, z)
        pieces.append(run)
    return np.concatenate(pieces, axis=1)


def _relayout_junction(run: np.ndarray, z: int) -> np.ndarray:
    """A junction zone's residues packed against the framework, with any beyond
    three as insertions on the CDR side."""
    residues = run[2][run[1] != DELETE]
    first, side = _JUNCTIONS[z]
    n_matched = min(len(residues), 3)
    n_surplus = len(residues) - n_matched
    if side > 0:
        # CDR after: first, first+1, ... then insertions labelled first+3.
        states = [first + i for i in range(n_matched)] + [first + 3] * n_surplus
        kinds = [MATCH] * n_matched + [INSERT] * n_surplus
    else:
        # CDR before: insertions labelled first, then the states ending at
        # first+2.
        states = [first] * n_surplus + [first + 3 - n_matched + i for i in range(n_matched)]
        kinds = [INSERT] * n_surplus + [MATCH] * n_matched
    return np.array([states, kinds, residues], dtype=np.int32)


def _relayout_fw1(run: np.ndarray) -> np.ndarray:
    """The N-terminal FW1 stretch with its insertions moved onto the states the
    path skipped before it, when there are enough of them."""
    state, kind, si = run
    is_residue = kind != DELETE
    matched = state[kind == MATCH]
    n_insertions = int((kind == INSERT).sum())
    # States before the path's first, plus deletions before the first residue.
    first_residue = int(np.argmax(is_residue))
    skipped = int(state[0]) - 1 + first_residue
    if not len(matched) or skipped < n_insertions:
        return run  # nowhere to put the insertions: keep the alignment's call
    residues = si[is_residue]
    # The residues, in order, take the states just before the first match,
    # one per surplus residue, then the matched states.
    n_lead = len(residues) - len(matched)
    lead = np.arange(matched[0] - n_lead, matched[0])
    states = np.concatenate([lead, matched])
    return np.array([states, np.full(len(residues), MATCH), residues], dtype=np.int32)
