"""
Profile Needleman-Wunsch backend: drop-in replacement for run_hmmer().

Extracts PSSM and position-specific gap costs from the pyhmmer HMM objects
and runs a semi-global profile NW alignment via a numba JIT kernel. Chain
type is selected by picking the best-scoring profile across all loaded HMMs.
Further domains (scFv, bispecific, tandem constructs) are found by aligning
each long stretch the best domain leaves unaligned on its own.

The kernel searches for the best alignment end-point over all (i, j) pairs
rather than forcing the full sequence to be consumed.  Sequence residues
after best_i are treated as a free C-terminal flank, mirroring HMMER's
C-state and preventing artefact tails from being absorbed into FWR4.

Limitations vs the hmmscan backend:
  - ``score_threshold`` here applies to NW log2-odds scores, which run ~15-24
    bits higher than HMMER bit-scores for on-target hits, more on longer
    queries (see docs/score_threshold_calibration.md). ``None`` selects the
    length-aware default (``default_score_threshold``) that matches hmmer's 80;
    a number is applied as given.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .._parallel import map_chunks
from . import DELETE, INSERT, MATCH, AlignmentResult, StateVector, is_alignable
from ._numba import refuse_numba_config
from .profiles import (
    _PRECLASS_MAX_LEN,
    Profile,
    ProfileBuckets,
    _bucket_columns,
    _decide_bucket,
    _decide_species,
    _encode,
    _preclass_encode,
    _scan_targets_from_scores,
    _stack_pssms,
    bucket_profiles,
    get_filtered_profiles,
)

refuse_numba_config()  # before numba reads a .numba_config.yaml in the cwd

import numba  # noqa: E402

# ── Numba first-run JIT notification ─────────────────────────────────────────
# The @_njit kernels below compile on first invocation and
# persist to __pycache__/*.nbc for subsequent runs. Cold-cache compile takes
# a few seconds and looks like a hang to unaware users; warm-cache load is
# effectively instant. We notify only when the cache is cold.

_JIT_CACHE_DIR = Path(__file__).parent / "__pycache__"
# The kernels already checked in this process.
_jit_checked: set[str] = set()
# Set when numba found no writable cache directory: the kernels then compile in
# every process.
_jit_uncached = False


def _njit(**options: Any) -> Callable[[Callable[..., Any]], Any]:
    """``numba.njit(cache=True)``, without the cache where none is writable.

    numba raises when neither this package's ``__pycache__`` nor the user's
    cache directory takes a file (a sandbox, a read-only container or install),
    and does so as the function is decorated, so importing this module failed:
    partway through a default (``hmmer``) run, which imports it only once it
    outgrows the numpy pre-classifier.
    """

    def decorate(func: Callable[..., Any]) -> Any:
        global _jit_uncached
        try:
            return numba.njit(cache=True, **options)(func)
        except RuntimeError as e:
            if "no locator available" not in str(e):
                raise
            _jit_uncached = True
            return numba.njit(**options)(func)

    return decorate


def _maybe_notify_jit_compile(kernel: str) -> None:
    """Print a note to stderr, once per process and *kernel*, when the numba
    disk cache holds no usable compiled *kernel*: its index must be for this
    Python and no older than this source file, which numba otherwise
    rejects and recompiles.

    Keyed on the kernel about to run: any cached kernel used to count, so the
    hmmer pre-classifier's index hid the first nw run's compile (and the
    reverse), as did a stale index.
    """
    if kernel in _jit_checked:
        return
    _jit_checked.add(kernel)
    if _jit_uncached:
        # An index in the package is no use here: numba reads only a cache
        # directory it can write.
        print(
            "gracer: compiling numba kernels (usually a few seconds, on every run: "
            "numba has no writable cache directory; set NUMBA_CACHE_DIR to one to keep them)...",
            file=sys.stderr,
            flush=True,
        )
        return
    tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    pattern = f"profile_nw.{kernel}-*.{tag}.nbi"
    # NUMBA_CACHE_DIR, when set, is where numba keeps the cache instead, in a
    # subdirectory named after this package's path. (The variable is the only
    # way to set it: refuse_numba_config rules out a config file.)
    user_dir = os.environ.get("NUMBA_CACHE_DIR", "")
    try:
        source_mtime = Path(__file__).stat().st_mtime
        indexes = Path(user_dir).rglob(pattern) if user_dir else _JIT_CACHE_DIR.glob(pattern)
        cached = any(f.stat().st_mtime >= source_mtime for f in indexes)
    except OSError:
        cached = False
    if not cached:
        print(
            "gracer: compiling numba kernels on first run "
            "(usually a few seconds; cached to disk for future runs)...",
            file=sys.stderr,
            flush=True,
        )


@_njit(nogil=True, fastmath=True)
def _ungapped_score(seq_enc, pssm):  # type: ignore[no-untyped-def]
    """Maximum-scoring ungapped local segment of the sequence against the
    profile (Smith-Waterman with no gap states), over all diagonals.

    pssm is the (20, M) transposed PSSM from Profile. Unknown residues
    (encoded -1) break every running segment.
    """
    L = len(seq_enc)
    M = pssm.shape[1]
    prev = np.zeros(M + 1, dtype=np.float32)
    cur = np.zeros(M + 1, dtype=np.float32)
    # Per-column running max, reduced once at the end: a scalar
    # `if cur[j] > best` carries a dependency that blocks SIMD.
    bestv = np.zeros(M, dtype=np.float32)
    for i in range(L):
        aa = seq_enc[i]
        if aa < 0:
            cur[:] = np.float32(0.0)
        else:
            row = pssm[aa]
            for j in range(M):
                v = max(prev[j] + row[j], np.float32(0.0))
                cur[j + 1] = v
                bestv[j] = max(bestv[j], v)
        prev, cur = cur, prev
    return bestv.max() if M > 0 else np.float32(0.0)


@_njit(nogil=True, fastmath=True)
def _ungapped_scores_batch(flat_enc, offsets, pssms, lengths):  # type: ignore[no-untyped-def]
    """_ungapped_score for every (sequence, profile) pair in one call.

    flat_enc/offsets hold the encoded sequences back to back; pssms is the
    (P, 20, M_max) stack of transposed PSSMs, zero-padded past lengths[p].
    One call per thread-chunk keeps the GIL-bound dispatch cost per sequence
    negligible, which is what lets the ThreadPoolExecutor fan-out scale.
    """
    n_seq = len(offsets) - 1
    n_prof = pssms.shape[0]
    out = np.empty((n_seq, n_prof), dtype=np.float32)
    # Contiguous copies once per call: a strided pssms[p, :, :M] slice keeps
    # the inner loop from vectorising.
    mats = [np.ascontiguousarray(pssms[p, :, : lengths[p]]) for p in range(n_prof)]
    for n in range(n_seq):
        seq = flat_enc[offsets[n] : offsets[n + 1]]
        for p in range(n_prof):
            out[n, p] = _ungapped_score(seq, mats[p])
    return out


def _narrow_encoded(
    enc: np.ndarray,
    profiles: list[Profile],
    buckets: ProfileBuckets,
) -> list[Profile]:
    """The profiles one encoded sequence runs the full DP against: its
    chain-class bucket's (see the calibration notes in profiles.py), limited to the
    species scoring near that bucket's top (``profiles._decide_species``, the
    rule the hmmer scan uses). All of ``profiles`` when the sequence is
    unclassifiable. ``buckets`` must come from :func:`bucket_profiles` on this
    same ``profiles`` list. Per-sequence variant used by the NW backend;
    :func:`predict_scan_targets` batches the same decision."""
    if len(enc) > _PRECLASS_MAX_LEN:
        return profiles
    scores = np.array([_ungapped_score(enc, p.pssm) for p in profiles], dtype=np.float32)
    bucket = _decide_bucket(scores, len(enc), buckets.cols)
    if bucket is None:
        return profiles
    group = buckets.groups.get(bucket, profiles)
    # A decided bucket always gets a species set; only a None bucket gets None.
    (species,) = _decide_species(scores[None], [bucket], profiles, buckets.cols)
    assert species is not None
    return [p for p in group if p.species in species] or group


def predict_scan_targets(
    seqs: list[str],
    profiles: list[Profile],
    ncpu: int = 1,
) -> list[tuple[str, frozenset[str]] | None]:
    """Predict, per sequence, the chain-class bucket and the species worth
    scanning within it, with the ungapped scorer.

    Each entry is ``(bucket, species)``: a key of :data:`CHAIN_BUCKETS`
    ('H', 'KL', 'TR') and the species scoring near the bucket's top (see
    ``profiles._decide_species``). None when the sequence is unclassifiable,
    too close between two buckets, or long enough to hold more than one
    domain (a full scan then). Fans out over threads (Numba's nogil=True).
    ``profiles`` must hold every chain type, not pre-filtered, so the margin
    test can see the runner-up bucket."""
    if not profiles:
        return [None] * len(seqs)
    _maybe_notify_jit_compile("_ungapped_scores_batch")
    pssms, lengths = _stack_pssms(profiles)
    bucket_cols = _bucket_columns(profiles)

    def _chunk_classify(chunk: list[str]) -> list[tuple[str, frozenset[str]] | None]:
        encs = [_preclass_encode(s) for s in chunk]
        offsets = np.zeros(len(encs) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encs], out=offsets[1:])
        flat = np.concatenate(encs) if encs else np.empty(0, dtype=np.int32)
        scores = _ungapped_scores_batch(flat, offsets, pssms, lengths)
        return _scan_targets_from_scores(scores, np.diff(offsets), profiles, bucket_cols)

    return [r for part in map_chunks(_chunk_classify, seqs, ncpu) for r in part]


def ungapped_scores(
    encs: list[np.ndarray], pssms: np.ndarray, lengths: np.ndarray, ncpu: int = 1
) -> np.ndarray:
    """(sequences, profiles) ungapped scores of encoded sequences against
    the stacked profiles, over ``ncpu`` threads. See
    ``profiles.best_ungapped_scores``, which calls it past its numpy budget."""
    _maybe_notify_jit_compile("_ungapped_scores_batch")

    def _chunk(part: list[np.ndarray]) -> np.ndarray:
        offsets = np.zeros(len(part) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in part], out=offsets[1:])
        flat = np.concatenate(part) if part else np.empty(0, dtype=np.int32)
        out: np.ndarray = _ungapped_scores_batch(flat, offsets, pssms, lengths)
        return out

    parts = map_chunks(_chunk, encs, ncpu)
    return np.concatenate(parts) if parts else np.empty((0, len(lengths)), dtype=np.float32)


_NEG_INF = np.float32(-1e30)
# Shortest unaligned stretch _process_sequence searches for a further domain.
_MIN_SEGMENT_RESIDUES = 70
# A stretch whose best ungapped score (_ungapped_score, over every profile)
# falls below this skips the full DP. Measured: human IGHG1 / IGKC / IGLC2
# score <= 20.4; V domains after a (G4S)3 linker >= 34.3 (2,000 OTS TCR,
# 2,000 PLAbDab-nano VHH, 456 VNAR, 600 Thera-SAbDab VH/VL). This keeps a
# full-length chain's constant region from costing a second full scan.
_MIN_SEGMENT_UNGAPPED = 25.0
_ST_M = np.int8(0)
_ST_I = np.int8(1)
_ST_D = np.int8(2)


# Packed traceback byte layout (one int8 per DP cell):
#   bits 0-1: predecessor of M(i,j)  — _ST_M / _ST_I / _ST_D
#   bit  2  : predecessor of I(i,j)  — 0 = M(i-1,j), 1 = I(i-1,j)
#   bit  3  : predecessor of D(i,j)  — 0 = M(i,j-1), 1 = D(i,j-1)
_TB_M_PRED = 3
_TB_I_FROM_I = 1 << 2
_TB_D_FROM_D = 1 << 3


@numba.njit(inline="always")
def _keep_best(best, score, i, j, state):  # type: ignore[no-untyped-def]
    """``best`` is a (score, i, j, state) endpoint; replace it on a strict gain."""
    if score > best[0]:
        return (score, i, j, state)
    return best


@_njit(nogil=True, fastmath=True)
def _nw_forward(seq_enc, pssm, gaps):  # type: ignore[no-untyped-def]
    """Fill the affine-gap DP of a sequence against a profile.

    Three scores per cell (i = residues consumed, j = profile positions
    consumed), each the best path ending in that state:

      M(i, j)  residue i aligned to position j; entered diagonally from any state
      I(i, j)  residue i inserted after position j; opened from M or extended
      D(i, j)  position j skipped; opened from M or extended

    Row 0 and column 0 of M are 0, so the alignment may skip any profile prefix
    or sequence prefix (free N-terminal flanks); I and D start at -inf. Only
    the previous row is needed to fill the next, so each state keeps two rows,
    and the traceback choices go into one packed int8 matrix (bit layout
    above). The best cell of any state is tracked as the rows are filled.

    fastmath is safe here: the -inf sentinel is a finite float32 (-1e30), no
    NaN/inf ever enters the recurrence, and every choice is a plain >= or ==
    on single-op sums, so reassociation cannot change a tie-break.

    The cell has no branches: every choice is a select, so the compiled loop
    does not mispredict on data-dependent tie-breaks (1.8x faster than the
    branching form, same output). The best endpoint is the first maximum in
    fill order (rows, then columns, then M before I before D): each row keeps
    the first cell that beats its running best, merged into ``best`` at the
    row's end.

    Returns (last_M, last_I, last_D, tb, best) where last_* are row L of each
    score matrix (used by the C-terminal flank policy), tb is the packed
    traceback and best is the (score, i, j, state) endpoint.
    """
    L = len(seq_enc)
    M = pssm.shape[1]

    prev_M = np.zeros(M + 1, dtype=np.float32)  # row 0: free profile prefix
    prev_I = np.full(M + 1, _NEG_INF, dtype=np.float32)
    prev_D = np.full(M + 1, _NEG_INF, dtype=np.float32)
    cur_M = np.empty(M + 1, dtype=np.float32)
    cur_I = np.empty(M + 1, dtype=np.float32)
    cur_D = np.empty(M + 1, dtype=np.float32)
    tb = np.zeros((L + 1, M + 1), dtype=np.int8)
    # An unknown residue (X) scores neutrally. A large penalty made the DP route
    # around it: two X's in FW1 became one CDR1 insertion run and the alignment
    # started inside CDR1. hmmer scores X near zero too (background-weighted).
    unknown_row = np.zeros(M, dtype=np.float32)
    im_cost, dm_cost = gaps.im_cost, gaps.dm_cost
    ins_open, ins_ext = gaps.ins_open, gaps.ins_ext
    del_open, del_ext = gaps.del_open, gaps.del_ext

    best = (np.float32(0.0), 0, 0, _ST_M)

    for i in range(1, L + 1):
        aa = seq_enc[i - 1]
        emit = pssm[aa] if aa >= 0 else unknown_row
        tb_row = tb[i]
        cur_M[0] = np.float32(0.0)  # column 0: free sequence prefix
        cur_I[0] = _NEG_INF
        cur_D[0] = _NEG_INF
        left_M = np.float32(0.0)  # cur_M[j - 1] and cur_D[j - 1], kept in registers
        left_D = _NEG_INF
        row_best = best[0]
        row_j = np.int32(-1)  # -1: nothing in this row beat best
        row_state = np.int32(0)
        # DP column j is profile position j - 1 of the PSSM and the gap costs.
        for j in range(1, M + 1):
            from_M = prev_M[j - 1]
            from_I = prev_I[j - 1] - im_cost[j - 1]
            from_D = prev_D[j - 1] - dm_cost[j - 1]
            i_over_d = from_I >= from_D
            from_ID = from_I if i_over_d else from_D
            m_first = from_M >= from_ID  # from_M >= from_I and from_M >= from_D
            score_M = emit[j - 1] + (from_M if m_first else from_ID)
            tb_cell = np.int32(0) if m_first else (np.int32(1) if i_over_d else np.int32(2))
            cur_M[j] = score_M

            open_I = prev_M[j] - ins_open[j - 1]
            extend_I = prev_I[j] - ins_ext[j - 1]
            opens_I = open_I >= extend_I
            score_I = open_I if opens_I else extend_I
            cur_I[j] = score_I

            open_D = left_M - del_open[j - 1]
            extend_D = left_D - del_ext[j - 1]
            opens_D = open_D >= extend_D
            score_D = open_D if opens_D else extend_D
            cur_D[j] = score_D
            left_M = score_M
            left_D = score_D

            tb_cell |= np.int32(0) if opens_I else np.int32(_TB_I_FROM_I)
            tb_cell |= np.int32(0) if opens_D else np.int32(_TB_D_FROM_D)
            tb_row[j] = np.int8(tb_cell)

            cell_max = max(score_M, max(score_I, score_D))
            cell_state = (
                np.int32(_ST_M)
                if score_M == cell_max
                else (np.int32(_ST_I) if score_I == cell_max else np.int32(_ST_D))
            )
            gain = cell_max > row_best
            row_best = cell_max if gain else row_best
            row_j = np.int32(j) if gain else row_j
            row_state = cell_state if gain else row_state
        if row_j >= 0:
            best = (row_best, i, int(row_j), np.int8(row_state))

        prev_M, cur_M = cur_M, prev_M
        prev_I, cur_I = cur_I, prev_I
        prev_D, cur_D = cur_D, prev_D

    # After the final swap prev_* hold row L (row 0 when L == 0).
    return prev_M, prev_I, prev_D, tb, best


@_njit(nogil=True)
def _apply_ctermflank_policy(last_M, last_I, last_D, L, best):  # type: ignore[no-untyped-def]
    """C-terminal flank policy: if the best endpoint is within 3 residues of L,
    force the endpoint to i=L (last row).

    This treats a trailing 0-3 residues as genuine FWR4 rather than free C-term
    flank, avoiding artefact tails being absorbed into FWR4 while still letting
    real FWR4 residues score. last_* are row L of the three score matrices.
    An endpoint already on the last profile column is kept: no state is left
    for the trailing residues, which would become insertions after IMGT 128
    (128A) where hmmer leaves them out of the domain.
    """
    if L - best[1] > 3 or best[2] == len(last_M) - 1:
        return best
    best = (_NEG_INF, L, best[2], best[3])
    for j in range(len(last_M)):
        best = _keep_best(best, last_M[j], L, j, _ST_M)
        best = _keep_best(best, last_I[j], L, j, _ST_I)
        best = _keep_best(best, last_D[j], L, j, _ST_D)
    return best


@_njit(nogil=True)
def _traceback(tb, best):  # type: ignore[no-untyped-def]
    """Reconstruct the alignment path from the endpoint back to the origin.

    Returns (j_path, si_path, st_path) in forward (5'→3') order, without the
    insertions a path may open with (N-terminal flank). Insertion positions
    are shifted to match HMMER's convention: an insertion after the match at
    column j is recorded at j+1, not j. tb is the packed traceback from
    _nw_forward.
    """
    _, i, j, state = best
    max_path = tb.shape[0] + tb.shape[1]
    j_path = np.empty(max_path, dtype=np.int32)
    si_path = np.empty(max_path, dtype=np.int32)
    st_path = np.empty(max_path, dtype=np.int8)
    n = 0

    # Step back one column at a time until the path reaches row 0 (free
    # profile prefix) or column 0 (free sequence prefix); an insertion stays
    # in its column, so only reaching row 0 ends it.
    while i > 0 and (j > 0 or state == _ST_I):
        j_path[n] = j
        si_path[n] = -1 if state == _ST_D else i - 1
        st_path[n] = state
        n += 1
        cell = tb[i, j]
        if state == _ST_M:
            state = cell & _TB_M_PRED
            i -= 1
            j -= 1
        elif state == _ST_I:
            state = _ST_I if cell & _TB_I_FROM_I else _ST_M
            i -= 1
        else:  # _ST_D
            state = _ST_D if cell & _TB_D_FROM_D else _ST_M
            j -= 1

    # Built endpoint-first. A path that starts with insertions inserted them
    # off row 0 to reach a profile start past column 1. They are N-terminal
    # flank, as on the hmmer backend and on the DP's other route to a late
    # start (a free sequence prefix, then deletions), so they are dropped.
    while n > 0 and st_path[n - 1] == _ST_I:
        n -= 1
    j_path = j_path[:n][::-1]
    si_path = si_path[:n][::-1]
    st_path = st_path[:n][::-1]

    # An insertion is opened from a match in its own column, so it moves one
    # column on.
    for k in range(n):
        if st_path[k] == _ST_I:
            j_path[k] += 1

    return j_path, si_path, st_path


@_njit(nogil=True)
def _nw_jit(seq_enc, pssm, gaps):  # type: ignore[no-untyped-def]
    """Profile-local NW with free N/C-terminal flanks and traceback.

    Returns (best_score, j_path, si_path, st_path) where the *_path arrays
    are in forward (5'→3') order and st_path encodes 0=match, 1=insertion,
    2=deletion. si_path[k] == -1 marks a deletion.
    """
    last_M, last_I, last_D, tb, best = _nw_forward(seq_enc, pssm, gaps)
    best = _apply_ctermflank_policy(last_M, last_I, last_D, len(seq_enc), best)
    j_path, si_path, st_path = _traceback(tb, best)
    return best[0], j_path, si_path, st_path


def _profile_nw(seq_enc: np.ndarray, profile: Profile) -> tuple[float, StateVector]:
    """Score and state vector for one sequence against one profile.

    The production path (_process_sequence) inlines this so it can skip
    building state vectors for losing profiles; this is the single-profile
    entry point the kernel tests call.
    """
    best_score, j_path, si_path, st_path = _nw_jit(seq_enc, profile.pssm, profile.gaps)
    return float(best_score), StateVector(j_path, st_path, si_path)


def _fix_lambda_cdr2_orphan(sv: StateVector) -> None:
    # Lambda CDR2 spans 3 IMGT positions; when NW matches 4 residues to 56-65,
    # relabel the last as a deletion and migrate its residue to the next open
    # slot at IMGT >= 66 (FWR3 start). The slot must come before the next
    # residue, or the residues would leave sequence order; without one the
    # path is left as it is. Mutates sv in place.
    state, kind, si = sv.state, sv.kind, sv.si
    cdr2_matches = np.flatnonzero((state >= 56) & (state <= 65) & (kind == MATCH))
    if len(cdr2_matches) != 4:
        return
    idx = cdr2_matches[-1]
    after = si[idx + 1 :]
    residues = np.flatnonzero(after >= 0)
    limit = residues[0] if len(residues) else len(after)
    open_slots = np.flatnonzero((after[:limit] < 0) & (state[idx + 1 : idx + 1 + limit] >= 66))
    if not len(open_slots):
        return
    k = idx + 1 + open_slots[0]
    kind[k], si[k] = MATCH, si[idx]
    kind[idx], si[idx] = DELETE, -1


def _fix_heavy_fwr4_anchor(sv: StateVector, seq: str, prof: Profile) -> StateVector:
    # When CDR3 contains an internal WGxy motif, NW may anchor FWR4 there
    # instead of the true WG.GT. Search for the canonical heavy-chain FWR4
    # pattern in the FWR4 residues; if its last hit is at offset > 0, the
    # residues before it become CDR3 insertions (at IMGT 117; the junction
    # relayout places them in Phase 2) and FWR4 is laid out again from the
    # true W, one residue per state, so no gap opens where the misplaced
    # anchor left a residue. The last hit, found with overlaps: a CDR3 ending
    # in WG before a J reading WGTGT gives WGWGTGT, whose first hit is the
    # CDR3's WG.
    #
    # A path the misplaced anchor ran off the profile's last state lost the
    # FWR4 residues it pushed past it, so the tail goes on into them while
    # they add to its score, as the DP's free C-terminal end would take them
    # ungapped. ``seq`` ends where the segment does, so the tail never takes
    # another domain's residue. An FWR4 a residue short still takes the next
    # one as 128 (CH1's A) when it scores above zero there, as hmmer and an
    # unshifted path do.
    state, si = sv.state, sv.si
    fwr4 = np.flatnonzero((state >= 118) & (si >= 0))
    if not len(fwr4):
        return sv
    hits = [
        m.start() for m in re.finditer(r"(?=WG.GT)", "".join(seq[i] for i in si[fwr4].tolist()))
    ]
    if not hits or hits[-1] == 0:
        return sv
    w = fwr4[hits[-1]]
    head = sv.data[:, :w].copy()
    moved = head[0] >= 118
    head[0, moved], head[1, moved] = 117, INSERT
    head = head[:, ~moved | (head[2] >= 0)]  # FWR4 deletions before the true W go

    first = int(si[w])
    n = int(si[fwr4[-1]]) + 1 - first  # the residues the path aligned from the true W
    if state[fwr4[-1]] >= prof.M:
        cols = np.arange(117 + n, min(prof.M, 117 + len(seq) - first))  # states 118 + n on
        enc = _encode(seq[first + n : first + n + len(cols)])
        gain = np.cumsum(np.where(enc >= 0, prof.pssm[enc, cols], 0))
        if len(gain) and gain.max() > 0:
            n += int(np.argmax(gain)) + 1
    # One residue per state up to the last; an FWR4 longer than that (an indel
    # in J) keeps its surplus as insertions after it rather than losing it.
    k = np.arange(n, dtype=np.int32)
    on_state = k < prof.M - 117
    tail = np.stack(
        [
            np.where(on_state, 118 + k, prof.M + 1),
            np.where(on_state, MATCH, INSERT),
            first + k,
        ]
    ).astype(np.int32)
    return StateVector.from_data(np.concatenate([head, tail], axis=1))


def _best_domain(
    enc: np.ndarray,
    profiles: list[Profile],
    buckets: ProfileBuckets | None,
) -> tuple[float, Profile | None, StateVector | None]:
    """The best-scoring profile's alignment of ``enc``: (score, profile, state
    vector), with residue indices relative to ``enc``. The state vector is
    built for the winner only."""
    if buckets is not None:
        profiles = _narrow_encoded(enc, profiles, buckets)
    best_score: float = float(_NEG_INF)
    best_profile: Profile | None = None
    best_paths: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for prof in profiles:
        score, j_path, si_path, st_path = _nw_jit(enc, prof.pssm, prof.gaps)
        if score > best_score:
            best_score = float(score)
            best_profile = prof
            best_paths = (j_path, si_path, st_path)
    if best_paths is None:
        return best_score, None, None
    # The kernel's paths are already a state vector's arrays: j_path has
    # insertions shifted (+1), st_path uses StateVector's kind codes.
    j_path, si_path, st_path = best_paths
    return best_score, best_profile, StateVector(j_path, st_path, si_path)


# HMMER bit-scores are length-normalised by the null model and NW scores are
# not, so the same hit's hmmer - nw offset grows with query length: about
# -15 bits on a 60-residue fragment, -19 on a V domain, -24 on a chain carrying
# its constant region, close to 4.7 bits per e-fold. The nw default follows it
# so it rejects what hmmer's flat 80 rejects at every length; it is 98, the
# old flat default, at the length of a V domain.
_DEFAULT_THRESHOLD = 98.0
_DEFAULT_THRESHOLD_LENGTH = 110
_DEFAULT_THRESHOLD_PER_LOG_LENGTH = 4.7


def default_score_threshold(length: int) -> float:
    """The default NW score threshold for a query of ``length`` residues."""
    return _DEFAULT_THRESHOLD + _DEFAULT_THRESHOLD_PER_LOG_LENGTH * math.log(
        max(length, 1) / _DEFAULT_THRESHOLD_LENGTH
    )


def _process_sequence(
    seq: str,
    profiles: list[Profile],
    score_threshold: float | None,
    buckets: ProfileBuckets | None = None,
) -> AlignmentResult:
    """Align one sequence against ``profiles`` and return its domains.

    The best-scoring alignment is the first domain. Each stretch it leaves
    unaligned that is long enough to hold another (``_MIN_SEGMENT_RESIDUES``)
    and scores like a V domain without gaps (``_MIN_SEGMENT_UNGAPPED``) is
    aligned again on its own, until no stretch yields a hit above
    ``score_threshold``, so an scFv or a tandem construct returns every
    domain, ordered N to C as on the hmmer backend. ``None`` uses
    ``default_score_threshold`` for the whole query's length, as HMMER's null
    model scores every domain of a query against its full length.

    ``buckets`` (from :func:`bucket_profiles` on this same ``profiles``
    list) enables per-segment narrowing: the ungapped pre-classifier picks a
    chain-class bucket and the species near its top, and only their profiles
    run the full NW DP (see :func:`_narrow_encoded`). None (or an
    unclassifiable segment) scans every profile.
    """
    _maybe_notify_jit_compile("_nw_jit")
    if not is_alignable(seq):
        # Characters no backend can align, or more residues than any aligns
        # (see numbering.is_alignable): no domain, as on the hmmer backend,
        # rather than aligning them as X or re-aligning a long tandem's
        # leftovers once per copy.
        return [], [], [], 0.0
    enc = _encode(seq)
    if score_threshold is None:
        score_threshold = default_score_threshold(len(seq))

    found: list[tuple[int, StateVector, dict[str, Any]]] = []
    top_score = 0.0
    segments = [(0, len(enc))]
    while segments:
        lo, hi = segments.pop()
        sub = enc[lo:hi]
        if found and max(_ungapped_score(sub, p.pssm) for p in profiles) < _MIN_SEGMENT_UNGAPPED:
            continue
        score, prof, sv = _best_domain(sub, profiles, buckets)
        top_score = max(top_score, score)
        if score < score_threshold or prof is None or sv is None or not len(sv):
            continue
        sv.si[sv.si >= 0] += lo
        ct = prof.chain_type
        if ct == "L":
            _fix_lambda_cdr2_orphan(sv)
        elif ct == "H":
            sv = _fix_heavy_fwr4_anchor(sv, seq[:hi], prof)

        residues = sv.si[sv.si >= 0]
        query_start = int(residues[0]) if len(residues) else lo
        query_end = int(residues[-1]) + 1 if len(residues) else lo
        found.append(
            (
                query_start,
                sv,
                {
                    "id": prof.name,
                    "description": "",
                    # NW is a pure alignment — no null model, so no e-value.
                    # Emitted as NaN rather than 0.0 so downstream filters
                    # can't be silently tricked into treating it as an
                    # infinitely-significant hit.
                    "evalue": math.nan,
                    "bitscore": score,
                    "bias": 0.0,
                    "query_start": query_start,
                    "query_end": query_end,
                    "species": prof.species,
                    "chain_type": ct,
                },
            )
        )
        if query_start - lo >= _MIN_SEGMENT_RESIDUES:
            segments.append((lo, query_start))
        if hi - query_end >= _MIN_SEGMENT_RESIDUES:
            segments.append((query_end, hi))

    found.sort(key=lambda f: f[0])
    details = [d for _, _, d in found]
    return [dict(d) for d in details], [sv for _, sv, _ in found], details, top_score


def run_profile_nw(
    sequence_list: list[tuple[str, str]],
    ncpu: int | None = None,
    score_threshold: float | None = None,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[AlignmentResult]:
    """
    Profile NW batch runner — drop-in replacement for run_hmmer().

    Returns list of (hit_table, state_vectors, top_descriptions, top_score),
    one tuple per input sequence, in the same order.
    """
    sp_profiles = get_filtered_profiles(hmmer_species, restrict)
    buckets = bucket_profiles(sp_profiles)

    def _chunk_worker(chunk: list[tuple[str, str]]) -> list[AlignmentResult]:
        return [_process_sequence(ns[1], sp_profiles, score_threshold, buckets) for ns in chunk]

    # Numba releases the GIL, so threads run the JIT kernel in true parallel.
    return [r for part in map_chunks(_chunk_worker, sequence_list, ncpu) for r in part]


# A human IGHV3-23 heavy chain: one sequence takes every kernel's path.
_WARMUP_SEQUENCE = (
    "EVQLLESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKG"
    "RFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYSSGWYFDYWGQGTLVTVSS"
)


def compile_kernels() -> None:
    """Compile every ``cache=True`` kernel into numba's disk cache.

    The Docker image runs this at build time, so a container starts with the
    kernels compiled. A ``nw`` run compiles all but the batch pre-classifier,
    which only a large default (``hmmer``) run reaches, so that is called too.
    """
    run_profile_nw([("warmup", _WARMUP_SEQUENCE)], ncpu=1)
    predict_scan_targets([_WARMUP_SEQUENCE], get_filtered_profiles())
