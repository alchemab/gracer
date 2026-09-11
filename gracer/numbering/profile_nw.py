"""
Profile Needleman-Wunsch backend: drop-in replacement for run_hmmer().

Extracts PSSM and position-specific gap costs from the pyhmmer HMM objects
and runs a semi-global profile NW alignment via a numba JIT kernel. Chain
type is selected by picking the best-scoring profile across all loaded HMMs.

The kernel searches for the best alignment end-point over all (i, j) pairs
rather than forcing the full sequence to be consumed.  Sequence residues
after best_i are treated as a free C-terminal flank, mirroring HMMER's
C-state and preventing artefact tails from being absorbed into FWR4.

Limitations vs the hmmscan backend:
  - Detects at most one domain per sequence; concatenated or bispecific
    sequences will only have their highest-scoring domain returned.
  - ``score_threshold`` here applies to NW log2-odds scores, which run ~18
    bits higher than HMMER bit-scores for on-target hits (see
    docs/score_threshold_calibration.md). The runner's per-backend default
    (98 for NW vs 80 for HMMER) matches stringency on typical human IG;
    direct callers of this module should pick the NW-scaled value.
"""
from __future__ import annotations

import math
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numba
import numpy as np
import pyhmmer.plan7

from ..build_database import key_to_label
from . import StateVector
from .hmm import _get_hmms

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX: dict[str, int] = {c: i for i, c in enumerate(_AA_ORDER)}
_MAX_GAP = 60.0

# Vectorised amino-acid encoder: ord(char) → PSSM column index, -1 for unknowns.
_AA_TABLE = np.full(128, -1, dtype=np.int32)
for _c, _i in _AA_IDX.items():
    _AA_TABLE[ord(_c)] = _i


class Profile(NamedTuple):
    # del_open/del_ext/im_cost/dm_cost are pre-shifted left by one with a
    # _MAX_GAP boundary so the JIT kernel can index them as arr[j-1] for
    # transitions out of position j-1.  ins_open/ins_ext are not shifted.
    #
    # pssm is stored transposed, shape (20, M): the kernel's inner loop runs
    # over profile columns j for a fixed residue, so pssm[aa, j-1] reads
    # contiguous memory.
    name: str
    M: int
    pssm: np.ndarray
    ins_open: np.ndarray
    ins_ext: np.ndarray
    del_open: np.ndarray
    del_ext: np.ndarray
    im_cost: np.ndarray
    dm_cost: np.ndarray
    species: str
    chain_type: str


_profile_cache: dict[str, list[Profile]] = {}


# ── Numba first-run JIT notification ─────────────────────────────────────────
# The @numba.njit(cache=True) kernels below compile on first invocation and
# persist to __pycache__/*.nbc for subsequent runs. Cold-cache compile takes
# a few seconds and looks like a hang to unaware users; warm-cache load is
# effectively instant. We notify only when the cache is cold.

_jit_notified = False
_JIT_CACHE_DIR = Path(__file__).parent / "__pycache__"
_JIT_CACHE_MARKERS = (
    "profile_nw._nw_jit-", "profile_nw._nw_forward-", "profile_nw._traceback-",
    "profile_nw._ungapped_score-", "profile_nw._ungapped_scores_batch-",
)


def _maybe_notify_jit_compile() -> None:
    """Emit a one-time stderr note if the Numba disk cache is cold.

    Called from every NW entry point; the module-level flag guarantees at
    most one message per process. Sniffing the cache avoids a false alarm
    on warm-cache runs, which are effectively instant.
    """
    global _jit_notified
    if _jit_notified:
        return
    _jit_notified = True
    try:
        cached = _JIT_CACHE_DIR.exists() and any(
            f.name.startswith(_JIT_CACHE_MARKERS) and f.suffix == ".nbi"
            for f in _JIT_CACHE_DIR.iterdir()
        )
    except OSError:
        cached = False
    if not cached:
        print(
            "gracer: compiling NW numba kernel on first run "
            "(usually a few seconds; cached to disk for future runs)...",
            file=sys.stderr, flush=True,
        )


# ── NW single-domain truncation heuristic ────────────────────────────────────
# The NW backend picks the single best-scoring profile per sequence and
# returns only that domain. When the winning alignment leaves a long
# unaligned flank (leading OR trailing), the sequence is likely multi-domain
# (scFv, bispecific) and the caller would probably rather use --backend
# hmmer. The runner scans results after aggregation and emits at most one
# warning per Python process (see runner._maybe_notify_nw_truncation).
#
# Empirical: a single V domain is ~110-130 residues. A leading or trailing
# >100-residue unaligned flank is a strong signal that another domain sits
# beyond the aligned region.
NW_TRUNCATION_FLANK_RESIDUES = 100


def _shift_for_jit(arr: np.ndarray) -> np.ndarray:
    # del_open[k] encodes P(M(k+1)→D(k+2)) but the JIT uses del_open[j-1] for
    # dp_D[i,j], which should be P(M(j-1)→D(j)) = del_open[j-2].  Shift by one
    # so that shifted[j-1] == original[j-2]; boundary j=1 gets _MAX_GAP.
    out = np.empty(arr.shape[0], dtype=arr.dtype)
    out[0] = _MAX_GAP
    out[1:] = arr[:-1]
    return out


def _build_profiles(hmm_database: str) -> list[Profile]:
    hmms = _get_hmms(hmm_database)
    bg: np.ndarray | None = None
    profiles: list[Profile] = []
    eps = 1e-9
    for hmm in hmms:
        if bg is None:
            bg = np.array(pyhmmer.plan7.Background(hmm.alphabet).residue_frequencies, dtype=np.float64)
        name = hmm.name.decode() if isinstance(hmm.name, bytes) else str(hmm.name)
        parts = name.split("_")
        chain_type = parts[-1]
        species = key_to_label("_".join(parts[:-1]))
        M = hmm.M
        mat = np.array(hmm.match_emissions, dtype=np.float64)[1:]  # type: ignore[attr-defined]
        trans = np.array(hmm.transition_probabilities, dtype=np.float64)[1:]  # type: ignore[attr-defined]
        pssm = np.log2(np.maximum(mat, eps) / bg).astype(np.float32)  # (M, 20) log2-odds
        def _gap(col: int, _t: np.ndarray = trans) -> np.ndarray:
            return np.minimum(-np.log2(np.maximum(_t[:, col], eps)), _MAX_GAP).astype(np.float32)  # type: ignore[no-any-return]
        profiles.append(Profile(
            name=name,
            M=M,
            pssm=np.ascontiguousarray(pssm.T),  # (20, M), see Profile
            ins_open=np.ascontiguousarray(_gap(1)),
            ins_ext=np.ascontiguousarray(_gap(4)),
            del_open=_shift_for_jit(_gap(2)),
            del_ext=_shift_for_jit(_gap(6)),
            im_cost=_shift_for_jit(_gap(3)),   # I→M
            dm_cost=_shift_for_jit(_gap(5)),   # D→M
            species=species,
            chain_type=chain_type,
        ))
    return profiles


def _get_profiles(hmm_database: str) -> list[Profile]:
    if hmm_database not in _profile_cache:
        _profile_cache[hmm_database] = _build_profiles(hmm_database)
    return _profile_cache[hmm_database]


def get_filtered_profiles(
    hmm_database: str,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[Profile]:
    """Return profiles filtered by species and chain type, for passing to Pool workers.

    Empty filters (species/chain) yield an empty list rather than silently
    falling back to the unfiltered set — a user who asks for a species not
    in the DB should see zero hits, not human hits they weren't expecting.
    """
    profiles = _get_profiles(hmm_database)
    if hmmer_species:
        sp_set = set(hmmer_species)
        profiles = [p for p in profiles if p.species in sp_set]
    if restrict:
        profiles = [p for p in profiles if p.chain_type in restrict]
    return profiles


# Pre-classifier bucket layout. Chains grouped inside one bucket are structurally
# similar enough that NW score alone can't reliably split them (K vs L, or the
# TCR chains); the actual within-bucket call is left to the full hmmscan on the
# narrowed profile set. Order of buckets doesn't matter — narrowing intersects.
#
# Note H covers conventional mammalian IGH, camelid VHH, and shark VNAR: all
# carry chain_type == "H" and are distinguished by species at emit time, not by
# a distinct bucket here (see runner._VNAR_SPECIES_LABELS for one such split).
CHAIN_BUCKETS: dict[str, frozenset[str]] = {
    "H":  frozenset({"H"}),
    "KL": frozenset({"K", "L"}),
    "TR": frozenset({"A", "B", "G", "D"}),
}
_CHAIN_TO_BUCKET: dict[str, str] = {
    c: bucket for bucket, chains in CHAIN_BUCKETS.items() for c in chains
}

# ── Chain-class pre-classifier ───────────────────────────────────────────────
# Both backends narrow the HMM / profile set per sequence to one bucket before
# the expensive alignment (off-target HMMs are not cheap: an IG heavy chain
# passes the MSV/Viterbi filters of the K/L HMMs and runs the full pipeline,
# ~250 µs each). The classifier is an ungapped local score — the best-scoring
# gap-free diagonal segment, the idea behind HMMER's SSV filter — over the
# same log-odds PSSM the NW kernel uses. It costs ~9 µs per profile against
# ~70 µs for the full NW DP it replaced, needs no traceback, and its cost is
# flat in DB size where the old one grew linearly.
#
# Calibration against the previous full-NW classifier on 122k sequences (OAS
# heavy 50k / kappa 20k / lambda 20k, OAS paired 20k, PLAbDab-nano VHH 2k, OTS
# TCR 10k; 4-HMM GENE-DB build): the two never disagree on a bucket at any
# floor/margin in [20, 50] × [10, 25]. The best-vs-runner-up bucket margin is
# ≥ 11 bits for 99.9 % of true heavy chains (≥ 4.9 for all of them) and the
# floor sits just above the weakest on-target score seen on antibody data
# (27.9). A sequence failing either test gets None and the full set, exactly
# as before, so a miss costs speed only.
#
# Multi-domain safety: an ungapped score cannot tell "a second real domain is
# present" (scFv, bispecific) from ordinary off-target similarity — a light
# chain scores 35–60 against the heavy PSSM. The old classifier caught those
# because gapped NW is far more discriminative. Two V domains cannot fit in
# fewer than ~230 residues, so sequences longer than _PRECLASS_MAX_LEN are
# not narrowed at all; a single domain with a long constant-region tail pays
# the full scan, which is the pre-existing behaviour.
_PRECLASS_MIN_SCORE  = 30.0
_PRECLASS_MIN_MARGIN = 10.0
_PRECLASS_MAX_LEN    = 170


@numba.njit(cache=True, nogil=True, fastmath=True)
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
    best = np.float32(0.0)
    for i in range(L):
        aa = seq_enc[i]
        if aa < 0:
            for j in range(M + 1):
                cur[j] = np.float32(0.0)
        else:
            row = pssm[aa]
            cur[0] = np.float32(0.0)
            for j in range(1, M + 1):
                v = prev[j - 1] + row[j - 1]
                cur[j] = v if v > np.float32(0.0) else np.float32(0.0)
            for j in range(1, M + 1):
                if cur[j] > best:
                    best = cur[j]
        prev, cur = cur, prev
    return best


@numba.njit(cache=True, nogil=True, fastmath=True)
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
    for n in range(n_seq):
        seq = flat_enc[offsets[n]:offsets[n + 1]]
        for p in range(n_prof):
            out[n, p] = _ungapped_score(seq, pssms[p, :, :lengths[p]])
    return out


def _decide_bucket(
    scores: np.ndarray, seq_len: int, bucket_cols: list[tuple[str, np.ndarray]],
) -> str | None:
    """Apply the floor / margin / length rules to one row of per-profile
    ungapped scores. ``bucket_cols`` maps each bucket to its profile columns."""
    if seq_len > _PRECLASS_MAX_LEN or not bucket_cols:
        return None
    ranked = sorted(
        ((float(scores[cols].max()), b) for b, cols in bucket_cols),
        reverse=True,
    )
    top, top_bucket = ranked[0]
    if top < _PRECLASS_MIN_SCORE:
        return None
    if len(ranked) > 1 and top - ranked[1][0] < _PRECLASS_MIN_MARGIN:
        return None
    return top_bucket


def _bucket_columns(profiles: list[Profile]) -> list[tuple[str, np.ndarray]]:
    cols: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(profiles):
        bucket = _CHAIN_TO_BUCKET.get(p.chain_type)
        if bucket is not None:
            cols[bucket].append(i)
    return [(b, np.array(ix, dtype=np.intp)) for b, ix in cols.items()]


def _stack_pssms(profiles: list[Profile]) -> tuple[np.ndarray, np.ndarray]:
    """(P, 20, M_max) zero-padded PSSM stack plus per-profile M, for the
    batched scorer."""
    lengths = np.array([p.M for p in profiles], dtype=np.int64)
    stack = np.zeros((len(profiles), len(_AA_ORDER), int(lengths.max())), dtype=np.float32)
    for i, p in enumerate(profiles):
        stack[i, :, :p.M] = p.pssm
    return stack, lengths


def _classify_encoded(enc: np.ndarray, profiles: list[Profile]) -> str | None:
    """Chain-class bucket for one encoded sequence, or None (see the
    calibration notes above). ``profiles`` must span every bucket the caller
    wants to be able to choose between. Per-sequence variant used by the NW
    backend's own narrowing; predict_chain_types batches the same decision."""
    if len(enc) > _PRECLASS_MAX_LEN:
        return None
    scores = np.array([_ungapped_score(enc, p.pssm) for p in profiles], dtype=np.float32)
    return _decide_bucket(scores, len(enc), _bucket_columns(profiles))


def _encode(seq: str) -> np.ndarray:
    """ord lookup table: ASCII residue → PSSM column index, -1 for unknowns."""
    return _AA_TABLE[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]


def bucket_profiles(profiles: list[Profile]) -> dict[str, list[Profile]] | None:
    """Group ``profiles`` by chain-class bucket for per-sequence narrowing.

    Returns None when the set spans fewer than two buckets — nothing to
    narrow, so callers skip the classifier entirely.
    """
    groups: dict[str, list[Profile]] = defaultdict(list)
    for p in profiles:
        bucket = _CHAIN_TO_BUCKET.get(p.chain_type)
        if bucket is not None:
            groups[bucket].append(p)
    return dict(groups) if len(groups) >= 2 else None


def predict_chain_types(
    seqs: list[str],
    profiles: list[Profile],
    ncpu: int = 1,
) -> list[str | None]:
    """Predict the chain-class bucket per sequence with the ungapped scorer.

    Returns a list parallel to ``seqs`` with each entry drawn from the keys of
    :data:`CHAIN_BUCKETS` (currently 'H', 'KL', 'TR') or ``None`` when the
    sequence is unclassifiable, too close between two buckets, or long enough
    to hold more than one domain (falling back to a full HMMER scan).
    Uses ThreadPoolExecutor — Numba's nogil=True allows true thread parallelism.
    profiles must contain all chain types (not pre-filtered by chain type) so
    that the margin test can see the runner-up bucket.
    """
    if not profiles:
        return [None] * len(seqs)
    _maybe_notify_jit_compile()
    pssms, lengths = _stack_pssms(profiles)
    bucket_cols = _bucket_columns(profiles)

    def _chunk_classify(chunk: list[str]) -> list[str | None]:
        encs = [_encode(s) for s in chunk]
        offsets = np.zeros(len(encs) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encs], out=offsets[1:])
        flat = np.concatenate(encs) if encs else np.empty(0, dtype=np.int32)
        scores = _ungapped_scores_batch(flat, offsets, pssms, lengths)
        return [
            _decide_bucket(scores[i], len(encs[i]), bucket_cols)
            for i in range(len(encs))
        ]

    if ncpu > 1 and len(seqs) > 1:
        chunk_size = max(1, math.ceil(len(seqs) / ncpu))
        chunks = [seqs[i : i + chunk_size] for i in range(0, len(seqs), chunk_size)]
        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            return [r for chunk_res in ex.map(_chunk_classify, chunks) for r in chunk_res]
    return _chunk_classify(seqs)


_NEG_INF = np.float32(-1e30)
_ST_M = 0
_ST_I = 1
_ST_D = 2


# Packed traceback byte layout (one int8 per DP cell):
#   bits 0-1: predecessor of M(i,j)  — _ST_M / _ST_I / _ST_D
#   bit  2  : predecessor of I(i,j)  — 0 = M(i-1,j), 1 = I(i-1,j)
#   bit  3  : predecessor of D(i,j)  — 0 = M(i,j-1), 1 = D(i,j-1)
_TB_I_FROM_I = numba.int8(1 << 2)
_TB_D_FROM_D = numba.int8(1 << 3)


@numba.njit(cache=True, nogil=True, fastmath=True)
def _nw_forward(seq_enc, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost):  # type: ignore[no-untyped-def]
    """Forward DP with two rolling rows per state; track the best endpoint inline.

    Only the traceback needs the full (L+1, M+1) history, so the three score
    matrices are reduced to a previous/current row pair each and the three
    traceback matrices are packed into one int8 matrix (see the bit layout
    above). This cuts per-call allocation ~5× (measured 110 → 78 µs/call on
    OAS heavy with the transposed PSSM and fastmath; paths byte-identical).

    Boundaries encode free N-terminal flanks: dp_M[0, :] = 0 (skip any profile
    prefix) and dp_M[:, 0] = 0 (skip any sequence prefix). dp_I/dp_D start at
    -inf everywhere.

    fastmath is safe here: the -inf sentinel is a finite float32 (-1e30), no
    NaN/inf ever enters the recurrence, and every branch is a plain >= on
    single-op sums, so reassociation cannot change a tie-break.

    Returns (last_M, last_I, last_D, tb, best_score, best_i, best_j, best_state)
    where last_* are row L of each score matrix (used by the C-terminal flank
    policy) and tb is the packed traceback.
    """
    L = len(seq_enc)
    M = pssm.shape[1]

    prev_M = np.zeros(M + 1, dtype=np.float32)          # row 0: free profile prefix
    prev_I = np.full(M + 1, _NEG_INF, dtype=np.float32)
    prev_D = np.full(M + 1, _NEG_INF, dtype=np.float32)
    cur_M = np.empty(M + 1, dtype=np.float32)
    cur_I = np.empty(M + 1, dtype=np.float32)
    cur_D = np.empty(M + 1, dtype=np.float32)
    tb = np.zeros((L + 1, M + 1), dtype=np.int8)

    best_score = np.float32(0.0)
    best_i = numba.int32(0)
    best_j = numba.int32(0)
    best_state = numba.int8(_ST_M)
    unknown_emit = np.float32(-100.0)

    for i in range(1, L + 1):
        aa = seq_enc[i - 1]
        cur_M[0] = np.float32(0.0)                        # column 0: free sequence prefix
        cur_I[0] = _NEG_INF
        cur_D[0] = _NEG_INF
        for j in range(1, M + 1):
            emit = pssm[aa, j - 1] if aa >= 0 else unknown_emit

            fM = prev_M[j - 1]
            fI = prev_I[j - 1] - im_cost[j - 1]
            fD = prev_D[j - 1] - dm_cost[j - 1]
            if fM >= fI and fM >= fD:
                vM = emit + fM
                packed = numba.int8(_ST_M)
            elif fI >= fD:
                vM = emit + fI
                packed = numba.int8(_ST_I)
            else:
                vM = emit + fD
                packed = numba.int8(_ST_D)
            cur_M[j] = vM

            oi = prev_M[j] - ins_open[j - 1]
            ei = prev_I[j] - ins_ext[j - 1]
            if oi >= ei:
                vI = oi
            else:
                vI = ei
                packed |= _TB_I_FROM_I
            cur_I[j] = vI

            od = cur_M[j - 1] - del_open[j - 1]
            ed = cur_D[j - 1] - del_ext[j - 1]
            if od >= ed:
                vD = od
            else:
                vD = ed
                packed |= _TB_D_FROM_D
            cur_D[j] = vD

            tb[i, j] = packed

            if vM > best_score:
                best_score = vM
                best_i = numba.int32(i); best_j = numba.int32(j); best_state = numba.int8(_ST_M)
            if vI > best_score:
                best_score = vI
                best_i = numba.int32(i); best_j = numba.int32(j); best_state = numba.int8(_ST_I)
            if vD > best_score:
                best_score = vD
                best_i = numba.int32(i); best_j = numba.int32(j); best_state = numba.int8(_ST_D)

        prev_M, cur_M = cur_M, prev_M
        prev_I, cur_I = cur_I, prev_I
        prev_D, cur_D = cur_D, prev_D

    # After the final swap prev_* hold row L (row 0 when L == 0).
    return prev_M, prev_I, prev_D, tb, best_score, best_i, best_j, best_state


@numba.njit(cache=True, nogil=True)
def _apply_ctermflank_policy(last_M, last_I, last_D, L, M,  # type: ignore[no-untyped-def]
                             best_score, best_i, best_j, best_state):
    """C-terminal flank policy: if the best endpoint is within 3 residues of L,
    force the endpoint to i=L (last row).

    This treats a trailing 0-3 residues as genuine FWR4 rather than free C-term
    flank, avoiding artefact tails being absorbed into FWR4 while still letting
    real FWR4 residues score. last_* are row L of the three score matrices.
    """
    if L - best_i > 3:
        return best_score, best_i, best_j, best_state
    best_score = _NEG_INF
    best_i = numba.int32(L)
    for j in range(M + 1):
        if last_M[j] > best_score:
            best_score = last_M[j]; best_j = numba.int32(j); best_state = numba.int8(_ST_M)
        if last_I[j] > best_score:
            best_score = last_I[j]; best_j = numba.int32(j); best_state = numba.int8(_ST_I)
        if last_D[j] > best_score:
            best_score = last_D[j]; best_j = numba.int32(j); best_state = numba.int8(_ST_D)
    return best_score, best_i, best_j, best_state


@numba.njit(cache=True, nogil=True)
def _traceback(tb, L, M, best_i, best_j, best_state):  # type: ignore[no-untyped-def]
    """Reconstruct the alignment path from the endpoint back to the origin.

    Emits j_path/si_path/st_path in forward (5'→3') order. Insertion positions
    are shifted to match HMMER's convention: an insertion after the match at
    column j is recorded at j+1, not j. tb is the packed traceback from
    _nw_forward.
    """
    max_path = L + M
    j_path  = np.empty(max_path, dtype=np.int32)
    si_path = np.empty(max_path, dtype=np.int32)
    st_path = np.empty(max_path, dtype=np.int8)
    path_len = numba.int32(0)

    i = numba.int32(best_i)
    j = numba.int32(best_j)
    state = best_state
    while i > 0:
        if state == numba.int8(_ST_M):
            if j <= 0:
                break
            j_path[path_len]  = j
            si_path[path_len] = i - 1
            st_path[path_len] = numba.int8(_ST_M)
            path_len += 1
            state = numba.int8(tb[i, j] & 3)
            i -= 1; j -= 1
        elif state == numba.int8(_ST_I):
            j_path[path_len]  = j
            si_path[path_len] = i - 1
            st_path[path_len] = numba.int8(_ST_I)
            path_len += 1
            state = numba.int8(_ST_I) if (tb[i, j] & _TB_I_FROM_I) else numba.int8(_ST_M)
            i -= 1
        else:  # _ST_D
            if j <= 0:
                break
            j_path[path_len]  = j
            si_path[path_len] = numba.int32(-1)
            st_path[path_len] = numba.int8(_ST_D)
            path_len += 1
            from_d = tb[i, j] & _TB_D_FROM_D
            j -= 1
            state = numba.int8(_ST_D) if from_d else numba.int8(_ST_M)

    lo = numba.int32(0)
    hi = path_len - 1
    while lo < hi:
        j_path[lo],  j_path[hi]  = j_path[hi],  j_path[lo]
        si_path[lo], si_path[hi] = si_path[hi], si_path[lo]
        st_path[lo], st_path[hi] = st_path[hi], st_path[lo]
        lo += 1; hi -= 1

    last_M_j = numba.int32(-1)
    for k in range(path_len):
        if st_path[k] == numba.int8(_ST_M):
            last_M_j = j_path[k]
        elif st_path[k] == numba.int8(_ST_I) and last_M_j >= 0:
            j_path[k] = last_M_j + 1

    return j_path, si_path, st_path, path_len


@numba.njit(cache=True, nogil=True)
def _nw_jit(seq_enc, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost):  # type: ignore[no-untyped-def]
    """Profile-local NW with free N/C-terminal flanks and traceback.

    Returns (best_score, best_i, j_path, si_path, st_path, path_len) where
    the *_path arrays are in forward (5'→3') order and st_path encodes
    0=match, 1=insertion, 2=deletion. si_path[k] == -1 marks a deletion.
    """
    L = len(seq_enc)
    M = pssm.shape[1]
    (last_M, last_I, last_D, tb,
     best_score, best_i, best_j, best_state) = _nw_forward(
        seq_enc, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost,
    )
    best_score, best_i, best_j, best_state = _apply_ctermflank_policy(
        last_M, last_I, last_D, L, M, best_score, best_i, best_j, best_state,
    )
    j_path, si_path, st_path, path_len = _traceback(
        tb, L, M, best_i, best_j, best_state,
    )
    return best_score, best_i, j_path, si_path, st_path, path_len


_ST_CHARS = ('m', 'i', 'd')


def _state_vector_from_paths(
    j_path: np.ndarray, si_path: np.ndarray, st_path: np.ndarray, path_len: int,
) -> StateVector:
    # j_path already has insertion positions shifted (+1) by the Numba kernel.
    # Convert integer arrays to Python lists in one shot; then zip is cheaper
    # than per-element int() calls inside the comprehension.
    j_list  = j_path[:path_len].tolist()
    si_list = si_path[:path_len].tolist()
    st_list = st_path[:path_len].tolist()
    return [
        ((j, _ST_CHARS[st]), None if si < 0 else si)
        for j, si, st in zip(j_list, si_list, st_list)
    ]


def _profile_nw(seq_enc: np.ndarray, profile: Profile) -> tuple[float, StateVector]:
    best_score, _start_i, j_path, si_path, st_path, path_len = _nw_jit(
        seq_enc, profile.pssm,
        profile.ins_open, profile.ins_ext,
        profile.del_open, profile.del_ext,
        profile.im_cost, profile.dm_cost,
    )
    return float(best_score), _state_vector_from_paths(j_path, si_path, st_path, path_len)


def _fix_lambda_cdr2_orphan(sv: StateVector) -> None:
    # Lambda CDR2 spans 3 IMGT positions; when NW matches 4 residues to 56-65,
    # relabel the last as a deletion and migrate its residue to the next open
    # slot at IMGT >= 66 (FWR3 start). Mutates sv in place.
    cdr2_matches = [i for i, ((j, st), _) in enumerate(sv)
                    if 56 <= j <= 65 and st == 'm']
    if len(cdr2_matches) != 4:
        return
    idx = cdr2_matches[-1]
    (j, _), orphan_si = sv[idx]
    sv[idx] = ((j, 'd'), None)
    for k in range(idx + 1, len(sv)):
        (jk, _), sk = sv[k]
        if sk is None and jk >= 66:
            sv[k] = ((jk, 'm'), orphan_si)
            break


def _fix_heavy_fwr4_anchor(sv: StateVector, seq: str) -> None:
    # When CDR3 contains an internal WGxy motif, NW may anchor FWR4 there
    # instead of the true WG.GT.  Search for the canonical heavy-chain FWR4
    # pattern in the FWR4 residues; if found at offset > 0, relabel the prefix
    # as CDR3 insertions (at IMGT 117) and correct the true W/G to match
    # states at 118/119.  smooth_insertions (downstream in _number_regions)
    # then places these insertions correctly.  Mutates sv in place.
    fwr4_entries: list[tuple[int, int]] = [
        (idx, si) for idx, ((j, _st), si) in enumerate(sv)
        if j >= 118 and si is not None
    ]
    if not fwr4_entries:
        return
    fwr4_aas = "".join(seq[si] for _, si in fwr4_entries)
    m = re.search(r'WG.GT', fwr4_aas)
    if not m or m.start() == 0:
        return
    n_prefix = m.start()
    if len(fwr4_entries) < n_prefix + 2:
        return
    for sv_idx, si in fwr4_entries[:n_prefix]:
        sv[sv_idx] = ((117, 'i'), si)
    w_sv_idx, w_si = fwr4_entries[n_prefix]
    sv[w_sv_idx] = ((118, 'm'), w_si)
    g_sv_idx, g_si = fwr4_entries[n_prefix + 1]
    sv[g_sv_idx] = ((119, 'm'), g_si)


def _process_sequence(
    seq: str,
    profiles: list[Profile],
    score_threshold: float,
    buckets: dict[str, list[Profile]] | None = None,
) -> tuple[list[dict[str, Any]], list[StateVector], list[dict[str, Any]], float]:
    """Align one sequence against ``profiles`` and return the best domain.

    ``buckets`` (from :func:`bucket_profiles`) enables per-sequence narrowing:
    the ungapped pre-classifier picks a chain-class bucket and only that
    bucket's profiles run the full NW DP. None (or an unclassifiable
    sequence) scans every profile, as before.
    """
    _maybe_notify_jit_compile()
    enc = _encode(seq)

    if buckets is not None:
        bucket = _classify_encoded(enc, profiles)
        if bucket is not None:
            profiles = buckets.get(bucket, profiles)

    # Loser-skip: call _nw_jit directly so we don't pay _profile_nw's
    # .tolist() + StateVector tuple-comprehension for profiles that lose the
    # best-score race. On multi-profile scans this halves-to-quarters the
    # per-sequence Python-tail cost, which in turn removes GIL contention
    # from ThreadPoolExecutor fan-out in run_profile_nw.
    best_score: float = float(_NEG_INF)
    best_profile: Profile | None = None
    best_j = best_si = best_st = None
    best_path_len = 0

    for prof in profiles:
        score, _start_i, j_path, si_path, st_path, path_len = _nw_jit(
            enc, prof.pssm,
            prof.ins_open, prof.ins_ext,
            prof.del_open, prof.del_ext,
            prof.im_cost, prof.dm_cost,
        )
        if score > best_score:
            best_score = float(score)
            best_profile = prof
            best_j, best_si, best_st, best_path_len = j_path, si_path, st_path, path_len

    if best_score < score_threshold or best_profile is None or best_path_len == 0:
        return [], [], [], 0.0

    assert best_j is not None and best_si is not None and best_st is not None
    best_sv = _state_vector_from_paths(best_j, best_si, best_st, best_path_len)
    if not best_sv:
        return [], [], [], 0.0

    ct = best_profile.chain_type
    if ct == 'L':
        _fix_lambda_cdr2_orphan(best_sv)
    elif ct == 'H':
        _fix_heavy_fwr4_anchor(best_sv, seq)

    # Only si values are needed for query_start/end; avoid nested tuple unpacking.
    non_del_si = [item[1] for item in best_sv if item[1] is not None]
    query_start = non_del_si[0] if non_del_si else 0
    query_end   = non_del_si[-1] + 1 if non_del_si else 0

    details: dict[str, Any] = {
        "id":          best_profile.name,
        "description": "",
        # NW is a pure alignment — no null model, so no e-value. Emitted as NaN
        # rather than 0.0 so downstream filters can't be silently tricked into
        # treating it as an infinitely-significant hit.
        "evalue":      math.nan,
        "bitscore":    best_score,
        "bias":        0.0,
        "query_start": query_start,
        "query_end":   query_end,
        "species":     best_profile.species,
        "chain_type":  ct,
        "scheme":      "imgt",
    }
    return [dict(details)], [best_sv], [details], best_score


def run_profile_nw(
    sequence_list: list[tuple[str, str]],
    hmm_database: str = "germline",
    ncpu: int | None = None,
    score_threshold: float = 98,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[tuple[list[dict[str, Any]], list[StateVector], list[dict[str, Any]], float]]:
    """
    Profile NW batch runner — drop-in replacement for run_hmmer().

    Returns list of (hit_table, state_vectors, top_descriptions, top_score),
    one tuple per input sequence, in the same order.
    """
    sp_profiles = get_filtered_profiles(hmm_database, hmmer_species, restrict)
    buckets = bucket_profiles(sp_profiles)

    def _chunk_worker(chunk: list[tuple[str, str]]) -> list[tuple[list[dict[str, Any]], list[StateVector], list[dict[str, Any]], float]]:
        return [
            _process_sequence(ns[1], sp_profiles, score_threshold, buckets)
            for ns in chunk
        ]

    if ncpu and ncpu > 1 and len(sequence_list) > 1:
        # Numba releases the GIL, so threads run the JIT kernel in true parallel.
        # Submitting one task per sequence causes high thread-dispatch overhead at
        # scale; chunking into ncpu tasks eliminates that cost.
        chunk_size = max(1, math.ceil(len(sequence_list) / ncpu))
        chunks = [
            sequence_list[i : i + chunk_size]
            for i in range(0, len(sequence_list), chunk_size)
        ]
        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            results = [r for chunk_res in ex.map(_chunk_worker, chunks) for r in chunk_res]
    else:
        results = _chunk_worker(sequence_list)

    return results
