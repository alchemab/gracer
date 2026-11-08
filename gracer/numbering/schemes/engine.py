"""Apply scheme tables (:mod:`gracer.numbering.schemes.tables`) to state vectors.

A batch of domains is numbered in one pass of numpy operations over their
concatenated state vectors, so the per-domain cost is a few microseconds
rather than a Python walk of ~130 states. Three rare cases go through the
historical pair lists instead: an insertion in a CDR-junction buffer
(``smooth_insertions``), a numbering that repeats a label (``gap_missing``
re-codes it) and two-letter insertion codes (``_CompactNumbering.from_pairs``).
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np

from ...exceptions import AlignmentError
from .. import DELETE, INSERT, MATCH, StateVector
from ..compact import _CompactNumbering
from . import _base
from ._base import _MAX_INS_LETTERS, _SMOOTH_BUF_REGION, CDR3_LAST_STATE, alphabet, gap_missing
from .tables import _N_STATES, IMGT, Anchored, FromStart, Rule, Scheme, Symmetric

_Label = tuple[int, str]
_Pair = tuple[_Label, str]

# What a rule makes of a region: new labels, or keep the aligned ones, or
# decline the whole domain (more insertions than A–Z, AA–ZZ can code).
_KEEP: Literal["keep"] = "keep"
_DECLINE: Literal["decline"] = "decline"
_Outcome = list[_Label] | Literal["keep", "decline"]

# Insertion codes are carried as indices into `alphabet`, with -1 for none.
_CODE_INDEX = {c: i for i, c in enumerate(alphabet[:-1])} | {" ": -1}
# First byte of each code, indexed by code + 1. The counter can reach 52
# before it wraps; alphabet[52] is a space.
_CODE_BYTE1 = np.array([32] + [ord(c[0]) for c in alphabet], dtype=np.uint8)
_N_SINGLE = 26  # codes 0-25 are one letter

# Domains numbered per pass. The per-column temporaries scale with it (~10 KB
# a domain, held in every pool worker at once); numpy's per-call overhead is
# amortised by ~500 (16 us/domain at 512 and 1024 on IMGT, 20 at 128).
_CHUNK = 512


@functools.lru_cache(maxsize=4096)
def _anchored_labels(
    gap_order: tuple[int, ...],
    insert_at: int,
    max_gaps: int | None,
    length: int,
) -> _Outcome:
    """Labels for a region of ``length`` residues under an :class:`Anchored`
    rule (or a :class:`FromStart` rule resolved to one)."""
    gaps = len(gap_order) - length
    if max_gaps is not None and gaps > max_gaps:
        return _KEEP
    labels = [(p, " ") for p in sorted(gap_order[max(gaps, 0) :])]
    if gaps < 0:
        if -gaps > _MAX_INS_LETTERS:
            return _DECLINE
        if (insert_at, " ") not in labels:
            return _KEEP
        # Spliced in, not sorted: a string sort would put AA between A and B.
        at = labels.index((insert_at, " ")) + 1
        labels[at:at] = [(insert_at, a) for a in alphabet[:-gaps]]
    return labels


@functools.lru_cache(maxsize=256)
def get_imgt_cdr(length: int, maxlength: int, start: int, end: int) -> list[tuple[int, str] | None]:
    """Symmetric IMGT labels for a CDR of ``length`` residues.

    ``maxlength`` is the CDR's position count before insertions (12 for CDR1,
    10 for CDR2, 13 for CDR3); ``start`` and ``end`` are its first and
    one-past-last positions. Residues fill from both ends inwards, then
    insertions go either side of the centre. A ``None`` entry is a gap.
    """
    # Residues alternate front, back, front, ... so the front gets the odd one.
    filled = min(length, maxlength)
    n_front, n_back = (filled + 1) // 2, filled // 2
    # Insertions alternate the same way from the back, so the right side of
    # the centre gets the odd one. Codes grow from each side's last residue
    # towards the centre, as IMGT 111A, 111B ... 112B, 112A.
    extra = max(length - maxlength, 0)
    left = start + n_front - 1
    right = end - n_back
    gaps: list[tuple[int, str] | None] = [None] * (maxlength - filled)
    return (
        [(start + i, " ") for i in range(n_front)]
        + [(left, c) for c in alphabet[: extra // 2]]
        + gaps
        + [(right, c) for c in reversed(alphabet[: (extra + 1) // 2])]
        + [(right + i, " ") for i in range(n_back)]
    )


def _rule_labels(rule: Rule, length: int, start: int) -> _Outcome:
    """What ``rule`` makes of a region of ``length`` residues whose first
    aligned label is ``start`` (only :class:`FromStart` reads it)."""
    if isinstance(rule, Symmetric):
        maxlength = rule.last - rule.first + 1
        if length > maxlength + 2 * _MAX_INS_LETTERS:
            return _DECLINE
        return [
            a for a in get_imgt_cdr(length, maxlength, rule.first, rule.last + 1) if a is not None
        ]
    if isinstance(rule, FromStart):
        gf = rule.gap_first
        order = ((gf,) if gf is not None and start <= gf <= rule.last else ()) + tuple(
            p for p in range(start, rule.last + 1) if p != gf
        )
        return _anchored_labels(order, rule.insert_at, rule.max_gaps, length)
    return _anchored_labels(rule.gap_order, rule.insert_at, rule.max_gaps, length)


@functools.lru_cache(maxsize=4096)
def _rule_arrays(rule: Rule, length: int, start: int) -> tuple[np.ndarray, np.ndarray] | str:
    """:func:`_rule_labels` as (positions, code indices) arrays."""
    labels = _rule_labels(rule, length, start)
    if isinstance(labels, str):
        return labels
    return (
        np.array([p for p, _ in labels], dtype=np.int32),
        np.array([_CODE_INDEX[c] for _, c in labels], dtype=np.int32),
    )


def _bounded(rule: Rule) -> bool:
    """Whether ``rule`` applies only to a CDR the alignment saw whole.

    The schemes relabel a CDR from its *length*, gapping or inserting around a
    fixed anchor. That is only meaningful for a CDR the alignment saw in full:
    an alignment that starts or stops inside a CDR knows one edge and not the
    other, and relabelling then asserts an extent that was never observed (the
    classic symptom being a truncated CDR3 whose tail is pushed out to 116/117
    with invented gaps before it). Such a CDR keeps its aligned labels.

    An aligned span is contiguous in state space, so one residue in the region
    on either side fixes that edge. A residue matched to IMGT 117, the CDR3's
    last state, fixes the C-terminal edge as well: that is how a CDR3 ends when
    FR4 is lost, both from the J-motif tail extension
    (:mod:`gracer.numbering.cdr3_tail`) and on a read cut at the CDR3 end.
    """
    return isinstance(rule, Symmetric) or (isinstance(rule, Anchored) and rule.bounded)


def _cumsum_by_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Inclusive running sum of ``values`` within each group, in entry order."""
    if len(groups) < 2 or bool((groups[1:] >= groups[:-1]).all()):
        order = np.arange(len(groups))  # already grouped, as aligned paths are
    else:
        order = np.argsort(groups, kind="stable")
    v, g = values[order], groups[order]
    c = np.cumsum(v, dtype=np.int32)
    new = np.empty(len(g), dtype=bool)
    new[:1] = True
    new[1:] = g[1:] != g[:-1]
    starts = np.flatnonzero(new)
    out = np.empty_like(c)
    out[order] = c - (c[starts] - v[starts])[np.cumsum(new, dtype=np.int32) - 1]
    return out


def _walk_insertion_codes(
    kind: np.ndarray,
    istate: np.ndarray,
    region: np.ndarray,
    relabelled: np.ndarray,
) -> np.ndarray | None:
    """One domain's insertion code indices, walked state by state. Used only
    when some code reaches the 52-code limit, where the counter wraps in a
    relabelled region; elsewhere the scheme declines the domain (None)."""
    out = np.full(len(kind), -1, dtype=np.int32)
    ins, prev = -1, DELETE
    for e, (k, at_ins, reg) in enumerate(zip(kind.tolist(), istate.tolist(), region.tolist())):
        if k == INSERT or (at_ins and k == MATCH and prev != DELETE):
            ins += 1
        elif not at_ins:
            ins = -1
        prev = k
        if k == DELETE:
            continue  # no residue, so no code
        out[e] = ins
        if ins >= _MAX_INS_LETTERS:
            if not relabelled[reg]:
                return None
            ins = 0
    return out


class _Labelled(NamedTuple):
    """A numbered batch: one row per residue, grouped by domain then region."""

    dom: np.ndarray
    region: np.ndarray
    pos: np.ndarray
    code: np.ndarray  # index into `alphabet`, -1 for none
    aa: np.ndarray  # uint8
    start: np.ndarray  # per domain, -1 when nothing was numbered
    end: np.ndarray
    declined: np.ndarray  # per domain
    bounds: np.ndarray  # per domain, rows bounds[d]:bounds[d + 1]


class _Columns(NamedTuple):
    """A batch's alignment columns, its domains' state vectors end to end."""

    state: np.ndarray
    kind: np.ndarray
    si: np.ndarray
    dom: np.ndarray  # per column: its domain
    lens: np.ndarray  # per domain: its column count
    first: np.ndarray  # per domain: its first column
    seg: np.ndarray  # per column: whether it is its domain's first


def _columns(svs: list[StateVector]) -> tuple[_Columns, np.ndarray]:
    """The batch's columns after ``smooth_insertions``, and per domain whether
    a residue is matched to the CDR3's last state (see :func:`_bounded`),
    which is read from the path as aligned, before smoothing."""
    n_dom = len(svs)
    lens = np.fromiter((len(sv) for sv in svs), dtype=np.int32, count=n_dom)
    data = (
        np.concatenate([sv.data for sv in svs], axis=1)
        if lens.sum()
        else np.zeros((3, 0), dtype=np.int32)
    )
    state, kind = data[0], data[1]
    dom = np.repeat(np.arange(n_dom, dtype=np.int32), lens)
    has117 = (
        np.bincount(
            dom[(state == CDR3_LAST_STATE) & (kind == MATCH)],
            minlength=n_dom,
        )
        > 0
    )

    buffered = (kind == INSERT) & (_SMOOTH_BUF_REGION[state] != -2)
    if buffered.any():
        # Splice the smoothed domains in: the rest of the batch is copied in
        # a few large slices rather than re-concatenated domain by domain.
        first = np.cumsum(lens, dtype=np.int32) - lens
        pieces, at = [], 0
        for d in np.unique(dom[buffered]).tolist():
            # Through the module so tests can spy on it.
            smoothed = StateVector.from_pairs(_base.smooth_insertions(svs[d].pairs()))
            pieces += [data[:, at : first[d]], smoothed.data]
            at = first[d] + lens[d]
            lens[d] = len(smoothed)
        pieces.append(data[:, at:])
        data = np.concatenate(pieces, axis=1)
        dom = np.repeat(np.arange(n_dom, dtype=np.int32), lens)

    first = np.cumsum(lens, dtype=np.int32) - lens
    seg = np.zeros(len(dom), dtype=bool)
    seg[first[lens > 0]] = True
    return _Columns(data[0], data[1], data[2], dom, lens, first, seg), has117


def _state_map(c: _Columns, scheme: Scheme) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Step 1 of :mod:`.tables`: each column's region, scheme position and
    insertion code, and the domains the codes ran out on."""
    state, seg = c.state, c.seg
    n_dom = len(c.lens)
    entry = np.arange(len(state), dtype=np.int32)
    is_m, is_i, is_d = c.kind == MATCH, c.kind == INSERT, c.kind == DELETE
    # Insertions carry the state after them, so one after the last state is
    # 129; their lookups are never used, so clip rather than index past 128.
    look = np.minimum(state, len(scheme.region_of) - 1)
    istate = scheme.is_insertion[look]

    # An insertion stays in the region of the column before it.
    region = scheme.region_of[look][np.maximum.accumulate(np.where(~is_i | seg, entry, 0))]

    # Offset per entry: the region's, less one per insertion-only state passed
    # in the region so far, including those before the path's first state.
    passed = _cumsum_by_group(
        (istate & ~is_i).astype(np.int32), c.dom * len(scheme.regions) + region
    )
    nonempty = c.lens > 0
    first = c.first[nonempty]
    pre = np.zeros(n_dom, dtype=np.int32)
    first_region = np.full(n_dom, -1, dtype=np.int32)
    pre[nonempty] = scheme.insertions_before[look[first]]
    first_region[nonempty] = region[first]
    rels = scheme.offsets[region] - passed - np.where(region == first_region[c.dom], pre[c.dom], 0)

    # An insertion takes the last match's (or scheme-state deletion's) label.
    # One that opens the path has none: it follows the state before its own,
    # which the alignment did not reach (smooth_insertions can open a path
    # with a CDR insertion, e.g. (38, 'i') on a domain starting at FW2).
    scheme_col = is_m | (is_d & ~istate)
    last_col = np.maximum.accumulate(np.where(scheme_col | seg, entry, 0))
    prev = state[last_col]
    prev_state = np.where(scheme_col[last_col], prev, np.maximum(prev - 1, 1))
    pos = np.where(is_i, prev_state, state) + rels
    code, overflow = _insertion_codes(c, istate, region, scheme)
    return region, pos, code, overflow


def _insertion_codes(
    c: _Columns,
    istate: np.ndarray,
    region: np.ndarray,
    scheme: Scheme,
) -> tuple[np.ndarray, list[int]]:
    """Insertion code per column: counts up over insertions (and over matches
    to insertion-only states, unless just after a deletion), back to none at
    every match or deletion of a scheme state. Also returns the domains whose
    codes ran out where the scheme cannot wrap them."""
    kind, seg = c.kind, c.seg
    is_m, is_i, is_d = kind == MATCH, kind == INSERT, kind == DELETE
    prev_kind = np.empty(len(kind), dtype=np.int32)
    prev_kind[1:] = kind[:-1]
    prev_kind[seg] = DELETE
    inc = (is_i | (is_m & istate & (prev_kind != DELETE))).astype(np.int32)
    reset = (is_m | is_d) & ~istate
    csum = np.cumsum(inc, dtype=np.int32)
    base = np.maximum.accumulate(np.where(reset, csum, np.where(seg, csum - inc, -1)))
    code = csum - base - 1

    # Past ZZ the count wraps in a relabelled region and declines the domain
    # anywhere else, which a running sum cannot express: walk those domains.
    overflow: list[int] = []
    for d in np.unique(c.dom[(is_m | is_i) & (code >= _MAX_INS_LETTERS)]).tolist():
        a, b = c.first[d], c.first[d] + c.lens[d]
        walked = _walk_insertion_codes(kind[a:b], istate[a:b], region[a:b], scheme.relabelled)
        if walked is None:
            overflow.append(d)
            code[a:b] = 0  # never read: the domain is declined
        else:
            code[a:b] = walked
    return code, overflow


def _relabel(
    scheme: Scheme,
    counts: np.ndarray,
    has117: np.ndarray,
    pos: np.ndarray,
    code: np.ndarray,
    span: np.ndarray,
) -> np.ndarray:
    """Step 2 of :mod:`.tables`: relabel each ruled region from its length.

    ``counts`` is residues per (domain, region); ``pos`` and ``code`` are the
    residue rows grouped that way, and are relabelled in place. ``span`` is
    each domain's first and last aligned state (see :func:`_unseen`). Returns
    which domains a rule declined.
    """
    n_dom = len(counts)
    group_start = (np.cumsum(counts.ravel(), dtype=np.int32) - counts.ravel()).reshape(counts.shape)
    declined = np.zeros(n_dom, dtype=bool)
    for r, region_def in enumerate(scheme.regions):
        rule = region_def.rule
        if rule is None:
            continue
        length = counts[:, r]
        active = length > 0
        if _bounded(rule):
            active &= ~((counts[:, r - 1] == 0) | ((counts[:, r + 1] == 0) & ~has117))
        ds = np.flatnonzero(active)
        if not len(ds):
            continue
        gs = group_start[ds, r]
        starts = pos[gs] if isinstance(rule, FromStart) else np.zeros(len(ds), dtype=np.int32)
        before, after = _unseen(scheme, r, rule, span[ds])
        # Domains with the same (length, first label, unseen states) get the
        # same labels; the four are packed into one int (labels stay below
        # 1024, a region has fewer than 64 states).
        keys = ((length[ds].astype(np.int64) * 1024 + starts) * 64 + before) * 64 + after
        for combo in np.unique(keys).tolist():
            rest, a_ = divmod(combo, 64)
            rest, b_ = divmod(rest, 64)
            l_, s_ = divmod(rest, 1024)
            outcome = _rule_arrays(rule, b_ + l_ + a_, s_)
            if outcome == _DECLINE and (b_ or a_):
                # A length only the unseen states make too long to number:
                # count the region as seen, as before they were added.
                b_ = a_ = 0
                outcome = _rule_arrays(rule, l_, s_)
            if outcome == _KEEP:
                continue
            sel = keys == combo
            if outcome == _DECLINE:
                declined[ds[sel]] = True
                continue
            assert not isinstance(outcome, str)
            lab_pos, lab_code = outcome[0][b_ : b_ + l_], outcome[1][b_ : b_ + l_]
            idx = (gs[sel][:, None] + np.arange(l_)).ravel()
            pos[idx] = np.tile(lab_pos, int(sel.sum()))
            code[idx] = np.tile(lab_code, int(sel.sum()))
    return declined


def _unseen(scheme: Scheme, r: int, rule: Rule, span: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per domain, the usually filled states of region ``r`` before and after
    its aligned span (``span``: first and last aligned state per domain).

    Nonzero only for an :class:`Anchored` rule that is not bounded, in a
    region the alignment starts or stops inside: its length rule would read the
    part it saw as the whole (``Scheme.usual_gaps``). A bounded rule skips such
    a region, and ``FromStart`` already numbers from wherever the alignment
    starts.
    """
    zeros = np.zeros(len(span), dtype=np.int64)
    fb = scheme.filled_before
    if fb is None or not isinstance(rule, Anchored) or rule.bounded:
        return zeros, zeros
    starts = [g.first_state for g in scheme.regions] + [_N_STATES + 1]
    first, stop = starts[r], starts[r + 1]  # the region's states: first..stop-1
    s0, s1 = span[:, 0], span[:, 1]
    before = np.where((s0 > first) & (s0 < stop), fb[np.clip(s0, 0, _N_STATES + 1)] - fb[first], 0)
    after = np.where(
        (s1 >= first) & (s1 < stop - 1), fb[stop] - fb[np.clip(s1 + 1, 0, _N_STATES + 1)], 0
    )
    return before.astype(np.int64), after.astype(np.int64)


def _label_batch(
    svs: Sequence[StateVector],
    sequences: Sequence[str],
    scheme: Scheme,
) -> _Labelled:
    """Steps 1 and 2 of :mod:`.tables` for every domain in the batch."""
    n_reg = len(scheme.regions)
    cols, has117 = _columns(list(svs))
    n_dom = len(cols.lens)
    region, pos, code, overflow = _state_map(cols, scheme)

    # Residue rows, grouped by (domain, region) in alignment order.
    rows = np.flatnonzero((cols.kind == MATCH) | (cols.kind == INSERT))
    order = rows[np.argsort(cols.dom[rows] * n_reg + region[rows], kind="stable")]
    r_dom, r_reg, r_si = cols.dom[order], region[order], cols.si[order]
    r_pos, r_code = pos[order], code[order]
    counts = np.bincount(r_dom * n_reg + r_reg, minlength=n_dom * n_reg).reshape(n_dom, n_reg)
    bounds = np.zeros(n_dom + 1, dtype=np.int32)
    bounds[1:] = np.cumsum(counts.sum(axis=1), dtype=np.int32)

    # Start and end follow alignment order, not region order.
    has = bounds[1:] > bounds[:-1]
    res_si = cols.si[rows]
    start = np.full(n_dom, -1, dtype=np.int32)
    end = np.full(n_dom, -1, dtype=np.int32)
    start[has] = res_si[bounds[:-1][has]]
    end[has] = res_si[bounds[1:][has] - 1]

    # Each domain's first and last aligned state: matches and deletions,
    # since an insertion carries the state after it.
    on_state = (cols.kind == MATCH) | (cols.kind == DELETE)
    span = np.zeros((n_dom, 2), dtype=np.int64)
    if on_state.any():
        d_on, st_on = cols.dom[on_state], cols.state[on_state]
        firsts = np.flatnonzero(np.r_[True, d_on[1:] != d_on[:-1]])
        lasts = np.r_[firsts[1:] - 1, len(d_on) - 1]
        span[d_on[firsts], 0] = st_on[firsts]
        span[d_on[firsts], 1] = st_on[lasts]
    declined = _relabel(scheme, counts, has117, r_pos, r_code, span)
    declined[overflow] = True

    seq_bytes = np.frombuffer("".join(sequences).encode("latin-1"), dtype=np.uint8)
    seq_off = np.cumsum([0] + [len(s) for s in sequences[:-1]], dtype=np.int32).astype(np.int32)
    aa = seq_bytes[seq_off[r_dom] + r_si] if len(r_si) else np.zeros(0, dtype=np.uint8)
    return _Labelled(r_dom, r_reg, r_pos, r_code, aa, start, end, declined, bounds)


def _regions(lab: _Labelled, d: int, n_regions: int) -> list[list[_Pair]]:
    """Domain ``d``'s numbered regions as pair lists."""
    regions: list[list[_Pair]] = [[] for _ in range(n_regions)]
    a, b = lab.bounds[d], lab.bounds[d + 1]
    for reg, p, c, x in zip(
        lab.region[a:b].tolist(),
        lab.pos[a:b].tolist(),
        lab.code[a:b].tolist(),
        lab.aa[a:b].tolist(),
    ):
        regions[reg].append(((p, alphabet[c]), chr(x)))
    return regions


def _extend(
    numbering: list[_Pair],
    end: int | None,
    sequence: str,
    scheme: Scheme,
) -> int | None:
    """AHo's extra C-terminal position; see ``Scheme.extend_to``."""
    ext = scheme.extend_to
    if (
        ext is not None
        and numbering
        and end is not None
        and numbering[-1][0] == (ext - 1, " ")
        and numbering[-1][1] != "-"
        and end + 1 < len(sequence)
        and sequence[end + 1] != "*"
    ):
        numbering.append(((ext, " "), sequence[end + 1]))
        end += 1
    return end


def _repeats_a_label(
    dom: np.ndarray,
    pos: np.ndarray,
    code: np.ndarray,
    bounds: np.ndarray,
) -> np.ndarray:
    """Domains whose rows carry the same (position, code) twice.

    Labels run forward, and a run at one position walks its codes one way
    (IMGT 111 up, 112 down), so a repeat needs a backward step, an equal pair,
    or a run that turns. Only domains showing one of those are checked exactly.
    """
    if len(pos) < 2:
        return np.zeros(0, dtype=np.int32)
    same_dom = dom[1:] == dom[:-1]
    dp = pos[1:] - pos[:-1]
    dc = np.sign(code[1:] - code[:-1])
    odd = same_dom & ((dp < 0) | ((dp == 0) & (dc == 0)))
    turn = same_dom[1:] & same_dom[:-1] & (dp[1:] == 0) & (dp[:-1] == 0) & (dc[1:] != dc[:-1])
    odd[1:] |= turn
    out = []
    for d in np.unique(dom[1:][odd]).tolist():
        a, b = bounds[d], bounds[d + 1]
        keys = pos[a:b] * 64 + code[a:b] + 1
        if len(np.unique(keys)) < len(keys):
            out.append(d)
    return np.array(out, dtype=np.int32)


_Result = tuple[_CompactNumbering | list[_Pair], int | None, int | None]


def _number_group(
    svs: Sequence[StateVector],
    sequences: Sequence[str],
    scheme: Scheme,
) -> list[_Result]:
    lab = _label_batch(svs, sequences, scheme)
    n_dom = len(svs)
    dom, pos, code = lab.dom, lab.pos, lab.code

    # Domains the vectorised packing cannot take: a repeated label (gap_missing
    # re-codes it, or the writer would drop a residue) or a two-letter code.
    slow = np.zeros(n_dom, dtype=bool)
    slow[dom[code >= _N_SINGLE]] = True
    slow[_repeats_a_label(dom, pos, code, lab.bounds)] = True

    # Gap fill: every position missing between consecutive labels becomes a
    # '-' row. Nothing is filled before the first label or after the last:
    # the alignment did not see those positions.
    prev = np.empty(len(pos), dtype=np.int32)
    prev[1:] = pos[:-1]
    # A domain's first label starts its run: no gaps before it.
    starts = lab.bounds[:-1][lab.bounds[:-1] < lab.bounds[1:]]
    prev[starts] = pos[starts] - 1
    gaps = np.maximum(pos - prev - 1, 0)
    width = gaps + 1
    row = np.repeat(np.arange(len(pos)), width)
    k = np.arange(int(width.sum())) - np.repeat(np.cumsum(width, dtype=np.int32) - width, width)
    is_gap = k < gaps[row]
    out_pos = np.where(is_gap, prev[row] + 1 + k, pos[row]).astype(np.uint8)
    out_ins = np.where(is_gap, 32, _CODE_BYTE1[code[row] + 1]).astype(np.uint8).tobytes()
    out_aa = np.where(is_gap, 45, lab.aa[row]).astype(np.uint8).tobytes()
    out_bounds = np.concatenate(([0], np.cumsum(width)))[lab.bounds]

    ext = scheme.extend_to
    results: list[_Result] = []
    ob = out_bounds.tolist()
    for d, (start, end, declined, is_slow) in enumerate(
        zip(
            lab.start.tolist(),
            lab.end.tolist(),
            lab.declined.tolist(),
            slow.tolist(),
        )
    ):
        start = None if start < 0 else start
        end = None if end < 0 else end
        a, b = ob[d], ob[d + 1]
        if declined or a == b:
            results.append(([], start, end))
        elif is_slow:
            try:
                numbering = gap_missing(_regions(lab, d, len(scheme.regions)))
            except AlignmentError:
                # No insertion code left to re-code a repeated label with.
                results.append(([], start, end))
                continue
            end = _extend(numbering, end, sequences[d], scheme)
            results.append((_CompactNumbering.from_pairs(numbering), start, end))
        elif (
            ext is not None
            and end is not None
            and end + 1 < len(sequences[d])
            and sequences[d][end + 1] != "*"
            and out_pos[b - 1] == ext - 1
            and out_ins[b - 1] == 32
            and out_aa[b - 1] != 45
        ):
            # Scheme.extend_to: the residue after the domain takes `ext`.
            results.append(
                (
                    _CompactNumbering(
                        np.append(out_pos[a:b], np.uint8(ext)),
                        out_ins[a:b] + b" ",
                        out_aa[a:b] + sequences[d][end + 1].encode("latin-1"),
                    ),
                    start,
                    end + 1,
                )
            )
        else:
            results.append(
                (
                    _CompactNumbering(out_pos[a:b], out_ins[a:b], out_aa[a:b]),
                    start,
                    end,
                )
            )
    return results


def number_batch(
    svs: Sequence[StateVector],
    sequences: Sequence[str],
    schemes: Sequence[Scheme],
) -> list[_Result]:
    """Number each aligned domain under its scheme table, a batch at a time.

    Returns, per domain, the compact numbering (an empty list when the scheme
    declines the domain) and the 0-based inclusive start and end of the
    numbered stretch in its sequence.
    """
    results: list[_Result | None] = [None] * len(svs)
    by_scheme: dict[int, list[int]] = {}
    for i, s in enumerate(schemes):
        by_scheme.setdefault(id(s), []).append(i)
    for idx in by_scheme.values():
        scheme = schemes[idx[0]]
        for at in range(0, len(idx), _CHUNK):
            part = idx[at : at + _CHUNK]
            numbered = _number_group([svs[i] for i in part], [sequences[i] for i in part], scheme)
            for i, res in zip(part, numbered):
                results[i] = res
    return results  # type: ignore[return-value]


def number_compact(state_vector: StateVector, sequence: str, scheme: Scheme) -> _Result:
    """:func:`number_batch` for one domain."""
    return _number_group([state_vector], [sequence], scheme)[0]


def number(
    state_vector: StateVector,
    sequence: str,
    scheme: Scheme,
) -> tuple[list[_Pair], int | None, int | None]:
    """Number one aligned domain: the gapped ``((position, insertion), aa)``
    pairs (empty when the scheme declines it) and the 0-based inclusive start
    and end of the numbered stretch in ``sequence``."""
    numbering, start, end = number_compact(state_vector, sequence, scheme)
    return list(numbering), start, end


def scheme_regions(
    state_vector: StateVector,
    sequence: str,
    scheme: Scheme,
) -> tuple[list[list[_Pair]] | None, int | None, int | None]:
    """The numbered regions, ungapped and before repeated labels are re-coded
    (None when the scheme declines the domain). For tests and probes."""
    lab = _label_batch([state_vector], [sequence], scheme)
    start = int(lab.start[0]) if lab.start[0] >= 0 else None
    end = int(lab.end[0]) if lab.end[0] >= 0 else None
    if lab.declined[0]:
        return None, start, end
    return _regions(lab, 0, len(scheme.regions)), start, end


def number_imgt(
    state_vector: StateVector,
    sequence: str,
) -> tuple[list[_Pair], int | None, int | None]:
    """:func:`number` under IMGT."""
    return number(state_vector, sequence, IMGT)


def number_imgt_compact(state_vector: StateVector, sequence: str) -> _Result:
    """:func:`number_compact` under IMGT."""
    return number_compact(state_vector, sequence, IMGT)
