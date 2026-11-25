"""Re-place insertions an aligner put where a framework meets a CDR.

A profile aligner places an insertion where it scores best, which near a
framework/CDR junction is often on the framework side: a mutated conserved
residue (C104, say) lets a CDR residue of the same type take its column, and
the surplus residue lands just inside the framework. The schemes number a CDR
from its length, so the fix is to move that surplus into the CDR and let the
scheme's CDR rule place it. A batch's state vectors are re-laid in one numpy
pass, before any scheme reads them.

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

# Per junction zone, the (state, kind) its k-th re-laid residue takes, for k
# clipped into 0-3: CDR after the zone gives first..first+2 matched, then
# insertions after first+2 (labelled first+3); CDR before it gives insertions
# before first, then first..first+2 matched.
_LAYOUT_STATE = np.array(
    [[f, f + 1, f + 2, f + 3] if side > 0 else [f, f, f + 1, f + 2] for f, side in _JUNCTIONS],
    dtype=np.int32,
)
_LAYOUT_KIND = np.array(
    [
        [MATCH, MATCH, MATCH, INSERT] if side > 0 else [INSERT, MATCH, MATCH, MATCH]
        for _f, side in _JUNCTIONS
    ],
    dtype=np.int32,
)
_CDR_AFTER = np.array([side > 0 for _f, side in _JUNCTIONS] + [False])


def needs_relayout(data: np.ndarray) -> bool:
    """Whether any column of a batch is an insertion inside a zone."""
    return bool(((data[1] == INSERT) & (ZONE_OF_STATE[data[0]] >= 0)).any())


def relayout(data: np.ndarray, lens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A batch's concatenated ``(3, n)`` columns and per-domain column counts,
    with every zone that holds an insertion re-laid (see the module docstring).
    Returns new columns and counts; the inputs are left untouched."""
    state, kind = data[0], data[1]
    n = len(state)
    n_dom = len(lens)
    dom = np.repeat(np.arange(n_dom, dtype=np.int32), lens)
    seg = np.zeros(n, dtype=bool)
    seg[(np.cumsum(lens) - lens)[lens > 0]] = True

    zone = ZONE_OF_STATE[state]
    inside = zone >= 0
    # A zone run is a maximal stretch of in-zone columns within one domain.
    # Neighbouring zones are always split by a state in none, since a path
    # passes every state between them.
    opens = inside & (seg | ~np.concatenate([[False], inside[:-1]]))
    run = np.cumsum(opens) - 1
    cols = np.flatnonzero(inside)
    rc = run[cols]
    n_runs = int(opens.sum())
    if not n_runs:
        return data, lens
    first = np.flatnonzero(opens)
    size = np.bincount(rc, minlength=n_runs)
    last = first + size - 1
    nxt = np.minimum(last + 1, n - 1)
    resumed = (last + 1 < n) & ~seg[nxt]

    is_m, is_i, is_d = kind == MATCH, kind == INSERT, kind == DELETE
    n_ins = np.bincount(rc, weights=is_i[cols], minlength=n_runs)
    n_res = np.bincount(rc, weights=~is_d[cols], minlength=n_runs).astype(np.int64)
    n_match = np.bincount(rc, weights=is_m[cols], minlength=n_runs).astype(np.int64)
    zid = zone[last]

    # Residues before each column within its run: its rank among them.
    res_before = np.cumsum(~is_d) - ~is_d
    rank = res_before - res_before[first][run]

    # FW1: states skipped before the stretch's first residue.
    lead_del = is_d & inside & (rank == 0)
    skipped = state[first] - 1 + np.bincount(rc, weights=lead_del[cols], minlength=n_runs)
    is_fw1 = zid == _FW1
    redo = resumed & (n_ins > 0)
    redo &= ~is_fw1 | ((skipped >= n_ins) & (n_match > 0))
    if not redo.any():
        return data, lens

    hit = np.zeros(n, dtype=bool)
    hit[cols] = redo[rc]
    keep = ~(hit & is_d)
    new_state, new_kind = state.copy(), kind.copy()
    r = run[hit & ~is_d]
    k = rank[hit & ~is_d]
    at = np.flatnonzero(hit & ~is_d)
    z = zid[r]

    jn = z != _FW1
    if jn.any():
        rj, kj, zj = r[jn], k[jn], z[jn]
        slot = np.where(_CDR_AFTER[zj], np.minimum(kj, 3), np.maximum(kj - n_res[rj] + 4, 0))
        new_state[at[jn]] = _LAYOUT_STATE[zj, slot]
        new_kind[at[jn]] = _LAYOUT_KIND[zj, slot]
    if (~jn).any():
        # The residues before the first match take the states just before it;
        # from the first match on, each keeps its matched state in order.
        rf, kf = r[~jn], k[~jn]
        matches = np.flatnonzero(is_m & inside)
        first_match = np.searchsorted(run[matches], rf)
        n_lead = n_res[rf] - n_match[rf]
        lead_state = state[matches[first_match]] - n_lead + kf
        own = matches[np.minimum(first_match + np.maximum(kf - n_lead, 0), len(matches) - 1)]
        new_state[at[~jn]] = np.where(kf < n_lead, lead_state, state[own])
        new_kind[at[~jn]] = MATCH

    out = np.stack([new_state[keep], new_kind[keep], data[2][keep]]).astype(np.int32, copy=False)
    return out, np.bincount(dom[keep], minlength=n_dom).astype(lens.dtype)


def relayout_one(sv: StateVector) -> StateVector:
    """:func:`relayout` for a single domain."""
    data, _ = relayout(sv.data, np.array([len(sv)], dtype=np.int32))
    return StateVector.from_data(data)
