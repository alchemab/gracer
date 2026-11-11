"""Germline-guided V layout: number a V region in its germline's IMGT gapping.

The germline HMMs are one consensus profile per species and chain, so a V gene
whose IMGT gaps sit where the rest of its locus has residues is aligned to the
locus's layout. A one-residue framework deletion carries no column-specific
signal, and the profile slides it to wherever the emissions fit best: every
TRAV12-1 read loses the last residue of its CDR2 to FWR3 (IMGT gaps 66,
the locus fills it), TRAV36/DV7 shifts FWR2 47-49, TRAV30 drops its first
residue. The same profile labels a partly seen CDR (a read that
starts inside CDR1) by length rules that do not know the germline's CDR length.

The V allele the read comes from settles both. The read's conserved residues
(Cys 23, Trp 41, Cys 104, where the allele carries them too) are pinned to the
allele's, which splits the V region into segments. A segment holding as many
residues as the allele has filled columns there is laid onto them in order; a
read with a short insertion or deletion against its germline (an SHM indel, a
CDR length change) gets one indel in that segment, placed where it keeps the
most residues identical to the allele, in a CDR rather than a framework when
that is as good, and leftmost among placements that are as good, so both
backends land on the same one. The
segment before the first anchor is laid backwards from it, so an N-terminally
truncated read is not mistaken for a deletion.

The new layout is kept only when it is better than the aligner's, scored as
residues identical to the allele minus twice its framework indels against
it. IMGT puts length variation in the CDRs and the frameworks are conserved,
so each framework column of the allele left empty, framework column the
allele gaps filled, or residue inserted in a framework has to be paid for by
two residues it makes identical. At one, a single chance match moved an
extra residue at a CDR edge into the framework (Cobolimab's Ala near
FWR1/CDR1, which IMGT's convention and other tools put in CDR1), and a few
moved a grafted CDR's extra residues into the next framework (a humanised
antibody's 4-residue longer CDR-L1 read as an FWR2 insertion). A real
framework indel shifts a whole framework out of register, so it gains far
more than two (a lambda FWR3 missing its Pro, a kappa FWR3 with an extra
Tyr). A conserved anchor the aligner put
off its column (a Cys of 104 on 105) costs the aligner's layout two more: it
is a structural residue, not one more mutation. A layout that empties a CDR
the allele has is not considered.

Every domain is V-called (runner.domains); annotation.germline.v_layout_alleles
settles in numpy the ones whose filled states already match their allele, so
only the rest reach this module.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import DELETE, INSERT, MATCH, StateVector
from .compact import GAP_BYTE

_V_LAST = 104
_CYS = ord("C")
_TRP = ord("W")
_CDRS = ((27, 38), (56, 65))

# Conserved anchors: (IMGT column, residue, how far the aligner may have put
# it from its column). Cys 104 is required; the others pin a segment when the
# allele and the read both carry them.
_RIGHT = (_V_LAST, _CYS, 2)
_INNER = ((23, _CYS, 2), (41, _TRP, 2))

# Residues the aligner left out that a transfer may number: the N-terminal
# primer residues of a read (TRAV30's first Gln; 1-4 residues on light
# chains). More than this is an out-of-frame stretch the aligner was right to
# leave out.
_MAX_ADDED = 4
# The largest insertion or deletion against the germline placed in one
# segment; anything longer keeps the aligner's layout.
_MAX_INDEL = 6

# What a conserved anchor off its column costs the aligner's layout, against
# the one point a mismatched residue costs.
_ANCHOR_OFF = 2
# What a framework indel against the allele costs, in mismatched residues.
_FW_INDEL = 2

# A layout: residue index -> (IMGT column, inserted?). An inserted residue
# sits before its column, as both aligners label insertions.
_Layout = dict[int, tuple[int, bool]]


# Whether IMGT column 0-105 lies in a CDR (a layout's insertion sits before at
# most column 105).
_IN_CDR_MASK = np.zeros(_V_LAST + 2, dtype=bool)
for _lo, _hi in _CDRS:
    _IN_CDR_MASK[_lo : _hi + 1] = True
_IN_CDR: list[bool] = _IN_CDR_MASK.tolist()


def _score(layout: _Layout, seq: Any, row: Any) -> int:
    """Residues identical to the allele minus ``_FW_INDEL`` per framework
    indel against it, over IMGT 1-104. A framework indel is an inserted residue outside the CDRs, a
    residue on a framework column the allele gaps, or a framework column the
    allele fills left empty between the layout's first and last residues.

    Plain Python over bytes: a layout is ~100 residues, where numpy's per-call
    overhead made this ~2.7x slower."""
    s, r = seq.tobytes(), row.tobytes()
    fw = matches = 0
    on: set[int] = set()
    for i, (c, ins) in layout.items():
        if c > _V_LAST:
            continue
        if ins:
            if not (_IN_CDR[c] or _IN_CDR[c - 1]):
                fw += 1
            continue
        on.add(c)
        allele = r[c - 1]
        if allele == GAP_BYTE:
            if not _IN_CDR[c]:
                fw += 1
        elif allele == s[i]:
            matches += 1
    if on:
        for c in range(min(on), max(on) + 1):
            if c not in on and r[c - 1] != GAP_BYTE and not _IN_CDR[c]:
                fw += 1
    return matches - _FW_INDEL * fw


def _segment(
    res: Sequence[int],
    cols: Sequence[int],
    seq: Any,
    row: Any,
    leading: bool,
) -> _Layout | None:
    """Lay residues ``res`` onto the allele's filled columns ``cols`` (both in
    order), with at most one indel; None when they differ by more than
    ``_MAX_INDEL``, or when every placement would empty a CDR. A leading
    segment (before the first anchor) with fewer residues than columns is a
    truncated read, laid onto the last ones.

    Only the segment differs between placements, so they are scored on it
    alone: identical residues left of the indel and right of it (prefix sums
    over the two registers) minus the framework indels it makes."""
    n, m = len(res), len(cols)
    d = n - m
    if d == 0:
        return {i: (c, False) for i, c in zip(res, cols)}
    if leading and d < 0:
        return {i: (c, False) for i, c in zip(res, cols[m - n :])}
    if abs(d) > _MAX_INDEL or not m:
        return None
    r = seq[np.asarray(res)]
    cols_a = np.asarray(cols)
    g = row[cols_a - 1]
    k = min(n, m)
    # left[p]: identical residues among the first p, in register.
    left = np.concatenate([[0], np.cumsum(r[:k] == g[:k])])
    in_cdr = _IN_CDR_MASK[cols_a]
    if d > 0:
        # res[p : p + d] inserted before cols[p]; res[q + d] on cols[q] after.
        right = np.concatenate([np.cumsum((r[d:] == g)[::-1])[::-1], [0]])
        ps = np.arange(1 if leading else 0, m + 1)
        before = np.append(cols_a, cols_a[-1] + 1)[ps]
        cdr_ins = _IN_CDR_MASK[before] | _IN_CDR_MASK[before - 1]
        score = left[ps] + right[ps] - np.where(cdr_ins, 0, _FW_INDEL * d)
    else:
        e = -d
        # cols[p : p + e] left empty; res[q] on cols[q + e] after.
        right = np.concatenate([np.cumsum((r == g[e:])[::-1])[::-1], [0]])
        ps = np.arange(0, m - e + 1)
        fw_cols = np.concatenate([[0], np.cumsum(~in_cdr)])
        score = left[ps] + right[ps] - _FW_INDEL * (fw_cols[ps + e] - fw_cols[ps])
        # A placement that deletes every column of a CDR here empties it.
        for lo, hi in _CDRS:
            cdr_idx = np.flatnonzero((cols_a >= lo) & (cols_a <= hi))
            if len(cdr_idx):
                emptied = (ps <= cdr_idx[0]) & (ps + e > cdr_idx[-1])
                score = np.where(emptied, np.iinfo(np.int64).min, score)
    if not len(ps) or score.max() == np.iinfo(np.int64).min:
        return None
    p = int(ps[int(np.argmax(score))])  # argmax keeps the first: leftmost
    if d > 0:
        lay: _Layout = {i: (c, False) for i, c in zip(res[:p], cols[:p])}
        at = cols[p] if p < m else cols[-1] + 1
        lay.update({i: (at, True) for i in res[p : p + d]})
        lay.update({i: (c, False) for i, c in zip(res[p + d :], cols[p:])})
    else:
        lay = {i: (c, False) for i, c in zip(res[:p], cols[:p])}
        lay.update({i: (c, False) for i, c in zip(res[p:], cols[p - d :])})
    return lay


def _anchor(matched: dict[int, list[int]], seq: Any, col: int, aa: int, slack: int) -> int | None:
    """The residue the aligner matched within ``slack`` of ``col`` that
    carries the anchor residue ``aa``, nearest ``col`` first, then the lowest
    residue index. ``matched`` maps a column to the residues matched on it."""
    for dist in range(slack + 1):
        near = [i for c in {col - dist, col + dist} for i in matched.get(c, ()) if seq[i] == aa]
        if near:
            return min(near)
    return None


def _layout(
    current: _Layout,
    inner: dict[int, int | None],
    seq: Any,
    row: Any,
    first_free: int,
    cys: int,
) -> _Layout | None:
    """The domain's V region (up to the Cys at ``cys``) laid onto ``row``.
    ``inner`` holds the residue the aligner put on each inner anchor."""
    anchors = [(cys, _V_LAST)]
    for col, aa, _slack in reversed(_INNER):
        if row[col - 1] != aa:
            continue
        i = inner[col]
        if i is not None and i < anchors[0][0]:
            anchors.insert(0, (i, col))
    filled = (np.flatnonzero(row[:_V_LAST] != GAP_BYTE) + 1).tolist()
    layout: _Layout = {i: (c, False) for i, c in anchors}

    # Before the first anchor: the residues the aligner numbered there, plus
    # any it left out before them that the allele has columns for.
    first_i, first_col = anchors[0]
    numbered = [i for i, (c, _) in current.items() if c < first_col and i < first_i]
    start = min(numbered) if numbered else first_i
    lead_cols = filled[: bisect_left(filled, first_col)]
    room = len(lead_cols) - (first_i - start)
    if room > 0:
        start = max(first_free, start - room)
    if start < first_i:
        lead = _segment(range(start, first_i), lead_cols, seq, row, leading=True)
        if lead is None:
            return None
        layout.update(lead)
    for (a_i, a_col), (b_i, b_col) in zip(anchors, anchors[1:]):
        cols = filled[bisect_right(filled, a_col) : bisect_left(filled, b_col)]
        part = _segment(range(a_i + 1, b_i), cols, seq, row, leading=False)
        if part is None:
            return None
        layout.update(part)
    return layout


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
    and their labels), which the layouts before and after are scored on;
    ``backend`` keeps its states past the Cys untouched. ``first_free`` is the
    first residue the domain may claim (past the previous domain).

    Applies when the Cys of 104 is placed within two columns of it, every tied
    allele gives the same layout, it covers every V residue already numbered,
    it adds at most ``_MAX_ADDED`` residues, and it scores better than the
    aligner's layout (see the module docstring).
    """
    seq = np.frombuffer(sequence.encode("latin-1"), dtype=np.uint8)
    current: _Layout = {}
    matched: dict[int, list[int]] = {}
    for s, k, i in zip(imgt.state.tolist(), imgt.kind.tolist(), imgt.si.tolist()):
        if i >= 0:
            current[i] = (s, k == INSERT)
            if k != INSERT:
                matched.setdefault(s, []).append(i)
    cys = _anchor(matched, seq, *_RIGHT)
    if cys is None:
        return None
    inner = {col: _anchor(matched, seq, col, aa, slack) for col, aa, slack in _INNER}
    # Anchors the aligner put off their column count against its layout.
    placed = [(col, aa, inner[col]) for col, aa, _ in _INNER] + [(_V_LAST, _CYS, cys)]
    off = sum(
        1
        for col, aa, i in placed
        if i is not None and current[i] != (col, False) and rows[0][col - 1] == aa
    )
    old = {i: v for i, v in current.items() if i <= cys}
    old_v = {i: v for i, v in old.items() if v[0] <= _V_LAST}

    # Tied alleles identical over IMGT 1-104 lay the read out the same way.
    layout: _Layout | None = None
    seen: set[bytes] = set()
    for row in rows:
        if row[_V_LAST - 1] != _CYS:
            return None
        key = bytes(row[:_V_LAST])
        if key in seen:
            continue
        seen.add(key)
        lay = _layout(current, inner, seq, row, first_free, cys)
        if lay is None or (layout is not None and lay != layout):
            return None
        layout = lay
    if layout is None or layout == old:
        return None
    if not set(old) <= set(layout):
        return None  # the allele does not reach residues already numbered
    if len(set(layout) - set(current)) > _MAX_ADDED:
        return None
    row = rows[0]
    if _score(layout, seq, row) <= _score(old_v, seq, row) - _ANCHOR_OFF * off:
        return None

    # The new V part, N to C: insertions before their column, then a match or
    # a deletion per column from the first residue's to 104.
    inserted: dict[int, list[int]] = {}
    match_at: dict[int, int] = {}
    for i in sorted(layout):
        col, ins = layout[i]
        if ins:
            inserted.setdefault(col, []).append(i)
        else:
            match_at[col] = i
    first = min([*match_at, *inserted])
    entries: list[tuple[int, int, int]] = []
    for col in range(first, _V_LAST + 1):
        entries += [(col, INSERT, i) for i in inserted.get(col, [])]
        entries.append((col, MATCH, match_at[col]) if col in match_at else (col, DELETE, -1))
    head = np.array(entries, dtype=np.int32).T

    # The backend's states after the Cys, whichever state it put the Cys on.
    at = np.flatnonzero(backend.si == cys)
    if len(at) != 1:
        return None
    tail = backend.data[:, at[0] + 1 :]
    if tail.shape[1] and int(tail[0].min()) <= _V_LAST:
        return None
    return StateVector.from_data(np.concatenate([head, tail], axis=1))
