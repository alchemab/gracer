"""
Profile Needleman-Wunsch backend: drop-in replacement for run_hmmer().

Extracts PSSM and position-specific gap costs from the pyhmmer HMM objects
and runs a semi-global profile NW alignment via a numba JIT kernel. Chain
type is selected by picking the best-scoring profile across all loaded HMMs.

The default mode (local_c=True) searches for the best alignment end-point
over all (i, j) pairs rather than forcing the full sequence to be consumed.
Sequence residues after best_i are treated as a free C-terminal flank,
mirroring HMMER's C-state and preventing artefact tails from being absorbed
into FWR4.  The original sequence-global behaviour is available via
local_c=False.

Limitations vs the hmmscan backend:
  - Detects at most one domain per sequence; concatenated or bispecific
    sequences will only have their highest-scoring domain returned.
  - The score threshold (bit_score_threshold) is applied to NW log2-odds
    scores, which are on a similar but not identical scale to HMMER bit-scores.
  - The CDR3 long-chain rescue (check_for_j) always falls back to pyhmmer.
"""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numba
import numpy as np
import pyhmmer.plan7

from ..build_database import key_to_label
from .hmm import _get_hmms

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX: dict[str, int] = {c: i for i, c in enumerate(_AA_ORDER)}
_NEG_INF = -1e18
_MAX_GAP = 60.0

# Vectorised amino-acid encoder: ord(char) → PSSM column index, -1 for unknowns.
_AA_TABLE = np.full(128, -1, dtype=np.int32)
for _c, _i in _AA_IDX.items():
    _AA_TABLE[ord(_c)] = _i

_profile_cache: dict[str, list] = {}

_StateVector = list[tuple[tuple[int, str], int | None]]


def _build_profiles(hmm_database: str) -> list:
    hmms = _get_hmms(hmm_database)
    bg: np.ndarray | None = None
    profiles = []
    eps = 1e-9
    for hmm in hmms:
        if bg is None:
            bg = np.array(pyhmmer.plan7.Background(hmm.alphabet).residue_frequencies, dtype=np.float64)
        name = hmm.name.decode() if isinstance(hmm.name, bytes) else str(hmm.name)
        parts = name.split("_")
        chain_type = parts[-1]
        species = key_to_label("_".join(parts[:-1]))
        M = hmm.M
        mat = np.array(hmm.match_emissions, dtype=np.float64)[1:]    # (M, 20)
        trans = np.array(hmm.transition_probabilities, dtype=np.float64)[1:]  # (M, 7)
        pssm = np.log2(np.maximum(mat, eps) / bg).astype(np.float32)  # (M, 20) log2-odds
        def _gap(col: int, _t: np.ndarray = trans) -> np.ndarray:
            return np.minimum(-np.log2(np.maximum(_t[:, col], eps)), _MAX_GAP).astype(np.float32)
        ins_open = np.ascontiguousarray(_gap(1))
        ins_ext  = np.ascontiguousarray(_gap(4))
        del_open = np.ascontiguousarray(_gap(2))
        del_ext  = np.ascontiguousarray(_gap(6))
        im_cost  = np.ascontiguousarray(_gap(3))  # I→M transition cost
        dm_cost  = np.ascontiguousarray(_gap(5))  # D→M transition cost
        pssm     = np.ascontiguousarray(pssm)
        profiles.append((name, M, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost, species, chain_type))
    return profiles


def _get_profiles(hmm_database: str) -> list:
    if hmm_database not in _profile_cache:
        _profile_cache[hmm_database] = _build_profiles(hmm_database)
    return _profile_cache[hmm_database]


def get_filtered_profiles(
    hmm_database: str,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list:
    """Return profiles filtered by species and chain type, for passing to Pool workers."""
    profiles = _get_profiles(hmm_database)
    if hmmer_species:
        sp_set = set(hmmer_species)
        sp_profiles = [p for p in profiles if p[9] in sp_set]
        if not sp_profiles:
            sp_profiles = profiles
    else:
        sp_profiles = profiles
    if restrict:
        ct_profiles = [p for p in sp_profiles if p[10] in restrict]
        if ct_profiles:
            sp_profiles = ct_profiles
    return sp_profiles


def _classify_seq_nw(seq: str, profiles: list, threshold: float) -> str | None:
    """NW chain-type classification for one sequence.

    Scores the sequence against each profile using _profile_nw and tracks the
    best H score and best KL score separately.  H+L multi-domain sequences —
    where both H and KL exceed threshold — return None so HMMER receives the
    full profile set and can detect both domains.  Returns 'H', 'KL', or None.
    """
    raw = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    enc = _AA_TABLE[raw]
    best_h = _NEG_INF
    best_kl = _NEG_INF
    for p in profiles:
        _, M, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost, _, ct = p[:11]
        score, _ = _profile_nw(enc, M, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost, local_c=True)
        if ct == "H":
            if score > best_h:
                best_h = score
        elif ct in ("K", "L"):
            if score > best_kl:
                best_kl = score
    h_above = best_h >= threshold
    kl_above = best_kl >= threshold
    if h_above and kl_above:
        return None   # potential H+L bispecific — full HMMER scan
    if h_above:
        return "H"
    if kl_above:
        return "KL"
    return None   # non-antibody or ambiguous


def predict_chain_types(
    seqs: list[str],
    profiles: list,
    bit_score_threshold: float = 80.0,
    ncpu: int = 1,
) -> list[str | None]:
    """Predict chain-type class per sequence using score-only NW.

    Returns a list of 'H', 'KL', or None parallel to seqs.
    Uses ThreadPoolExecutor — Numba's nogil=True allows true thread parallelism.
    profiles must contain all chain types (not pre-filtered by chain type) so
    that the H+L bispecific fallback check works correctly.
    """
    if not profiles:
        return [None] * len(seqs)

    def _chunk_classify(chunk: list[str]) -> list[str | None]:
        return [_classify_seq_nw(s, profiles, bit_score_threshold) for s in chunk]

    if ncpu > 1 and len(seqs) > 1:
        chunk_size = max(1, math.ceil(len(seqs) / ncpu))
        chunks = [seqs[i : i + chunk_size] for i in range(0, len(seqs), chunk_size)]
        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            return [r for chunk_res in ex.map(_chunk_classify, chunks) for r in chunk_res]
    return _chunk_classify(seqs)


@numba.njit(cache=True, nogil=True)
def _nw_jit(
    seq_enc: np.ndarray,
    pssm: np.ndarray,
    ins_open: np.ndarray,
    ins_ext: np.ndarray,
    del_open: np.ndarray,
    del_ext: np.ndarray,
    im_cost_s: np.ndarray,
    dm_cost_s: np.ndarray,
):
    """Sequence-global, profile-local NW alignment.

    The alignment must consume all L sequence residues (sequence-global) and
    can start/end at any profile position for free (profile-local via the
    dp_M[0, j]=0 initialisation).  Best end is found by scanning row i=L.
    Returns (dp_M, dp_I, dp_D, tb_M, tb_I, tb_D, best_score, best_j, best_state).
    """
    L = len(seq_enc)
    M = pssm.shape[0]
    NI = np.float32(-1e30)
    dp_M = np.full((L + 1, M + 1), NI, dtype=np.float32)
    dp_I = np.full((L + 1, M + 1), NI, dtype=np.float32)
    dp_D = np.full((L + 1, M + 1), NI, dtype=np.float32)
    tb_M = np.zeros((L + 1, M + 1), dtype=numba.int8)
    tb_I = np.zeros((L + 1, M + 1), dtype=numba.int8)
    tb_D = np.zeros((L + 1, M + 1), dtype=numba.int8)
    for j in range(M + 1):
        dp_M[0, j] = np.float32(0.0)
    for i in range(1, L + 1):
        aa = seq_enc[i - 1]
        for j in range(1, M + 1):
            emit = pssm[j - 1, aa] if aa >= 0 else np.float32(-100.0)
            fM = dp_M[i - 1, j - 1]
            fI = dp_I[i - 1, j - 1] - im_cost_s[j - 1]
            fD = dp_D[i - 1, j - 1] - dm_cost_s[j - 1]
            if fM >= fI and fM >= fD:
                dp_M[i, j] = emit + fM
                tb_M[i, j] = numba.int8(0)
            elif fI >= fD:
                dp_M[i, j] = emit + fI
                tb_M[i, j] = numba.int8(1)
            else:
                dp_M[i, j] = emit + fD
                tb_M[i, j] = numba.int8(2)
            oi = dp_M[i - 1, j] - ins_open[j - 1]
            ei = dp_I[i - 1, j] - ins_ext[j - 1]
            if oi >= ei:
                dp_I[i, j] = oi
                tb_I[i, j] = numba.int8(0)
            else:
                dp_I[i, j] = ei
                tb_I[i, j] = numba.int8(1)
            od = dp_M[i, j - 1] - del_open[j - 1]
            ed = dp_D[i, j - 1] - del_ext[j - 1]
            if od >= ed:
                dp_D[i, j] = od
                tb_D[i, j] = numba.int8(0)
            else:
                dp_D[i, j] = ed
                tb_D[i, j] = numba.int8(1)
    best_score = NI
    best_j = numba.int32(0)
    best_state = numba.int8(0)
    for j in range(M + 1):
        if dp_M[L, j] > best_score:
            best_score = dp_M[L, j]
            best_j = numba.int32(j)
            best_state = numba.int8(0)
        if dp_I[L, j] > best_score:
            best_score = dp_I[L, j]
            best_j = numba.int32(j)
            best_state = numba.int8(1)
        if dp_D[L, j] > best_score:
            best_score = dp_D[L, j]
            best_j = numba.int32(j)
            best_state = numba.int8(2)
    return dp_M, dp_I, dp_D, tb_M, tb_I, tb_D, best_score, best_j, best_state


@numba.njit(cache=True, nogil=True)
def _nw_jit_local_c(
    seq_enc: np.ndarray,
    pssm: np.ndarray,
    ins_open: np.ndarray,
    ins_ext: np.ndarray,
    del_open: np.ndarray,
    del_ext: np.ndarray,
    im_cost_s: np.ndarray,
    dm_cost_s: np.ndarray,
):
    """Profile-local NW with free N/C-terminal flanks, inline rescan, and traceback.

    DP: two-row rolling arrays for dp_M/dp_I/dp_D (~3 KB working set vs
    (L+1)×(M+1)×12 B), improving L1/L2 cache utilisation.  Full (L+1)×(M+1)
    int8 traceback matrices are kept for path reconstruction.

    After the DP the best endpoint is rescanned if it is ≤3 residues from the
    end of the sequence (the rescan forces full-sequence consumption for genuine
    FWR4 residues).  The traceback path is then reconstructed here, entirely
    inside the nogil=True Numba context, so both operations are GIL-free.

    Returns (best_score, best_i, j_path, si_path, st_path, path_len) where
    j_path/si_path/st_path are int32/int32/int8 arrays of length path_len
    in forward (5′→3′) order.  st_path encoding: 0=match, 1=insertion, 2=deletion.
    si_path[k] == -1 signals a deletion (no sequence residue consumed).
    """
    L = len(seq_enc)
    M = pssm.shape[0]
    NI = np.float32(-1e30)
    # Rolling two-row DP: row index alternates between 0 and 1.
    dp_M = np.full((2, M + 1), NI, dtype=np.float32)
    dp_I = np.full((2, M + 1), NI, dtype=np.float32)
    dp_D = np.full((2, M + 1), NI, dtype=np.float32)
    # Full traceback matrices required for path reconstruction.
    tb_M = np.zeros((L + 1, M + 1), dtype=numba.int8)
    tb_I = np.zeros((L + 1, M + 1), dtype=numba.int8)
    tb_D = np.zeros((L + 1, M + 1), dtype=numba.int8)
    # Row 0: free profile skip.
    for j in range(M + 1):
        dp_M[0, j] = np.float32(0.0)
    # Boundary cells all have dp_M=0; any real alignment scores well above 0.
    best_score = np.float32(0.0)
    best_i = numba.int32(0)
    best_j = numba.int32(0)
    best_state = numba.int8(0)
    for i in range(1, L + 1):
        cur = i & 1
        prev = cur ^ 1
        dp_M[cur, 0] = np.float32(0.0)   # free N-term sequence skip
        dp_I[cur, 0] = NI
        dp_D[cur, 0] = NI
        aa = seq_enc[i - 1]
        for j in range(1, M + 1):
            emit = pssm[j - 1, aa] if aa >= 0 else np.float32(-100.0)
            fM = dp_M[prev, j - 1]
            fI = dp_I[prev, j - 1] - im_cost_s[j - 1]
            fD = dp_D[prev, j - 1] - dm_cost_s[j - 1]
            if fM >= fI and fM >= fD:
                dp_M[cur, j] = emit + fM
                tb_M[i, j] = numba.int8(0)
            elif fI >= fD:
                dp_M[cur, j] = emit + fI
                tb_M[i, j] = numba.int8(1)
            else:
                dp_M[cur, j] = emit + fD
                tb_M[i, j] = numba.int8(2)
            oi = dp_M[prev, j] - ins_open[j - 1]
            ei = dp_I[prev, j] - ins_ext[j - 1]
            if oi >= ei:
                dp_I[cur, j] = oi
                tb_I[i, j] = numba.int8(0)
            else:
                dp_I[cur, j] = ei
                tb_I[i, j] = numba.int8(1)
            od = dp_M[cur, j - 1] - del_open[j - 1]
            ed = dp_D[cur, j - 1] - del_ext[j - 1]
            if od >= ed:
                dp_D[cur, j] = od
                tb_D[i, j] = numba.int8(0)
            else:
                dp_D[cur, j] = ed
                tb_D[i, j] = numba.int8(1)
            # Track best alignment endpoint inline.
            if dp_M[cur, j] > best_score:
                best_score = dp_M[cur, j]
                best_i = numba.int32(i)
                best_j = numba.int32(j)
                best_state = numba.int8(0)
            if dp_I[cur, j] > best_score:
                best_score = dp_I[cur, j]
                best_i = numba.int32(i)
                best_j = numba.int32(j)
                best_state = numba.int8(1)
            if dp_D[cur, j] > best_score:
                best_score = dp_D[cur, j]
                best_i = numba.int32(i)
                best_j = numba.int32(j)
                best_state = numba.int8(2)

    # Rescan: if ≤3 residues would be C-terminal flank they are likely genuine
    # FWR4 residues — force full-sequence consumption by rescanning the last row.
    if L - best_i <= 3:
        last = L & 1
        best_score = NI
        for j in range(M + 1):
            if dp_M[last, j] > best_score:
                best_score = dp_M[last, j]
                best_i = numba.int32(L)
                best_j = numba.int32(j)
                best_state = numba.int8(0)
            if dp_I[last, j] > best_score:
                best_score = dp_I[last, j]
                best_i = numba.int32(L)
                best_j = numba.int32(j)
                best_state = numba.int8(1)
            if dp_D[last, j] > best_score:
                best_score = dp_D[last, j]
                best_i = numba.int32(L)
                best_j = numba.int32(j)
                best_state = numba.int8(2)

    # Traceback: reconstruct path in reverse, then store forward.
    max_path = L + M
    j_path  = np.empty(max_path, dtype=np.int32)
    si_path = np.empty(max_path, dtype=np.int32)
    st_path = np.empty(max_path, dtype=numba.int8)
    path_len = numba.int32(0)

    i_tb  = numba.int32(best_i)
    j_tb  = numba.int32(best_j)
    st_tb = numba.int8(best_state)
    while i_tb > 0:
        if st_tb == numba.int8(0):           # match
            if j_tb <= 0:
                break
            j_path[path_len]  = j_tb
            si_path[path_len] = i_tb - 1
            st_path[path_len] = numba.int8(0)
            path_len += 1
            src = tb_M[i_tb, j_tb]
            i_tb -= 1; j_tb -= 1; st_tb = src
        elif st_tb == numba.int8(1):         # insertion
            j_path[path_len]  = j_tb
            si_path[path_len] = i_tb - 1
            st_path[path_len] = numba.int8(1)
            path_len += 1
            src = tb_I[i_tb, j_tb]
            i_tb -= 1; st_tb = src
        else:                                # deletion
            if j_tb <= 0:
                break
            j_path[path_len]  = j_tb
            si_path[path_len] = numba.int32(-1)
            st_path[path_len] = numba.int8(2)
            path_len += 1
            src = tb_D[i_tb, j_tb]
            j_tb -= 1
            st_tb = numba.int8(0) if src == numba.int8(0) else numba.int8(2)

    # Reverse in-place to get forward (5'→3') order.
    lo = numba.int32(0)
    hi = path_len - 1
    while lo < hi:
        j_path[lo],  j_path[hi]  = j_path[hi],  j_path[lo]
        si_path[lo], si_path[hi] = si_path[hi], si_path[lo]
        st_path[lo], st_path[hi] = st_path[hi], st_path[lo]
        lo += 1; hi -= 1

    # Shift insertion positions to match HMMER's convention: NW insertions share
    # j with the preceding match, but HMMER records them at last_match_j + 1.
    last_M_j = numba.int32(-1)
    for k in range(path_len):
        if st_path[k] == numba.int8(0):
            last_M_j = j_path[k]
        elif st_path[k] == numba.int8(1) and last_M_j >= 0:
            j_path[k] = last_M_j + 1

    return best_score, best_i, j_path, si_path, st_path, path_len


_ST_CHARS = ('m', 'i', 'd')


def _profile_nw(
    seq_enc: np.ndarray,
    M: int,
    pssm: np.ndarray,
    ins_open: np.ndarray,
    ins_ext: np.ndarray,
    del_open: np.ndarray,
    del_ext: np.ndarray,
    im_cost: np.ndarray,
    dm_cost: np.ndarray,
    local_c: bool = True,
) -> tuple[float, list]:
    # del_open[k] encodes P(M(k+1)→D(k+2)) but the JIT uses del_open[j-1] for
    # dp_D[i,j], which should be P(M(j-1)→D(j)) = del_open[j-2].  Shift by one
    # so that del_open_s[j-1] == del_open[j-2]; boundary j=1 gets _MAX_GAP.
    # The same off-by-one applies to im_cost and dm_cost (same transition indexing).
    del_open_s = np.empty(M, dtype=del_open.dtype)
    del_open_s[0] = _MAX_GAP
    del_open_s[1:] = del_open[:-1]
    del_ext_s = np.empty(M, dtype=del_ext.dtype)
    del_ext_s[0] = _MAX_GAP
    del_ext_s[1:] = del_ext[:-1]
    im_cost_s = np.empty(M, dtype=im_cost.dtype)
    im_cost_s[0] = _MAX_GAP
    im_cost_s[1:] = im_cost[:-1]
    dm_cost_s = np.empty(M, dtype=dm_cost.dtype)
    dm_cost_s[0] = _MAX_GAP
    dm_cost_s[1:] = dm_cost[:-1]

    if local_c:
        best_score, start_i, j_path, si_path, st_path, path_len = _nw_jit_local_c(
            seq_enc, pssm, ins_open, ins_ext, del_open_s, del_ext_s, im_cost_s, dm_cost_s
        )
        # j_path already has insertion positions shifted (+1) by the Numba kernel.
        # Build _StateVector directly, skipping a separate _states_to_sv pass.
        # Convert integer arrays to Python lists in one shot; then zip is cheaper
        # than per-element int() calls inside the comprehension.
        j_list  = j_path[:path_len].tolist()
        si_list = si_path[:path_len].tolist()
        st_list = st_path[:path_len].tolist()
        out: _StateVector = [
            ((j, _ST_CHARS[st]), None if si < 0 else si)
            for j, si, st in zip(j_list, si_list, st_list)
        ]
        return float(best_score), out
    else:
        result = _nw_jit(seq_enc, pssm, ins_open, ins_ext, del_open_s, del_ext_s, im_cost_s, dm_cost_s)
        dp_M, dp_I, dp_D, tb_M, tb_I, tb_D = result[:6]
        best_score = result[6]
        start_i, best_j, best_state = len(seq_enc), int(result[7]), int(result[8])
        out: list = []
        i, j, state = start_i, best_j, best_state
        while i > 0:
            if state == 0:
                if j <= 0: break
                out.append((j, i - 1, 'm'))
                src = int(tb_M[i, j]); i -= 1; j -= 1; state = src
            elif state == 1:
                out.append((j, i - 1, 'i'))
                src = int(tb_I[i, j]); i -= 1; state = src
            else:
                if j <= 0: break
                out.append((j, -1, 'd'))
                src = int(tb_D[i, j]); j -= 1; state = 0 if src == 0 else 2
        out.reverse()
        return float(best_score), out


def _states_to_sv(nw_states: list) -> _StateVector:
    # HMMER records insertions at the profile position AFTER the preceding match
    # (h advances on each match before the insertion is appended). NW keeps j
    # fixed, so NW insertions are at the same profile position as the preceding
    # match. Shift NW insertion positions by +1 to match HMMER's convention so
    # that smooth_insertions (designed for HMMER's encoding) works correctly.
    result = []
    last_M: int | None = None
    for j, seq_idx, st in nw_states:
        if st == 'm':
            last_M = j
        elif st == 'i' and last_M is not None:
            j = last_M + 1
        result.append(((j, st), None if seq_idx < 0 else seq_idx))
    return result


def _process_sequence(
    seq: str,
    profiles: list,
    bit_score_threshold: float,
    local_c: bool = True,
) -> tuple[list, list, list, float]:
    # Vectorised encoding: ord lookup table replaces per-char dict.get() loop.
    raw = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    enc = _AA_TABLE[raw]

    best_score = _NEG_INF
    best_sv: _StateVector = []
    best_profile: tuple | None = None

    for prof in profiles:
        _, M, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost, _, _ = prof
        score, sv = _profile_nw(enc, M, pssm, ins_open, ins_ext, del_open, del_ext, im_cost, dm_cost,
                                local_c=local_c)
        if score > best_score:
            best_score = score
            best_sv = sv
            best_profile = prof

    if best_score < bit_score_threshold or best_profile is None or not best_sv:
        return [], [], [], 0.0

    pname, _M, pssm, ins_open, ins_ext, del_open, del_ext, _im, _dm, spp, ct = best_profile

    # For local_c=True, _profile_nw already returns _StateVector (insertion
    # positions shifted).  For local_c=False (rare fallback), convert now.
    if not local_c:
        best_sv = _states_to_sv(best_sv)  # type: ignore[arg-type]

    if ct == 'L':
        cdr2_matches = [i for i, ((j, st), _) in enumerate(best_sv)
                        if 56 <= j <= 65 and st == 'm']
        if len(cdr2_matches) == 4:
            idx = cdr2_matches[-1]
            (j, _), orphan_si = best_sv[idx]
            best_sv[idx] = ((j, 'd'), None)
            for k in range(idx + 1, len(best_sv)):
                (jk, _), sk = best_sv[k]
                if sk is None and jk >= 66:
                    best_sv[k] = ((jk, 'm'), orphan_si)
                    break

    # Fix false FWR4 anchor: when CDR3 contains an internal WGxy motif, NW may
    # anchor FWR4 at that motif instead of the true WG.GT. Detect by searching for
    # the canonical heavy-chain FWR4 pattern in the FWR4 residues; if found at
    # offset > 0, relabel the prefix entries as CDR3 insertions (at IMGT 117) and
    # correct the true W/G to match states at 118/119.  smooth_insertions (called
    # downstream in _number_regions) then places these insertions correctly.
    if ct == 'H':
        fwr4_residue_entries: list[tuple[int, int]] = []
        for idx, ((j, st), si) in enumerate(best_sv):
            if j >= 118 and si is not None:
                fwr4_residue_entries.append((idx, si))
        if fwr4_residue_entries:
            fwr4_aas = "".join(seq[si] for _, si in fwr4_residue_entries)
            fwr4_match = re.search(r'WG.GT', fwr4_aas)
            if fwr4_match and fwr4_match.start() > 0:
                n_prefix = fwr4_match.start()
                if len(fwr4_residue_entries) >= n_prefix + 2:
                    for sv_idx, si in fwr4_residue_entries[:n_prefix]:
                        best_sv[sv_idx] = ((117, 'i'), si)
                    w_sv_idx, w_si = fwr4_residue_entries[n_prefix]
                    best_sv[w_sv_idx] = ((118, 'm'), w_si)
                    g_sv_idx, g_si = fwr4_residue_entries[n_prefix + 1]
                    best_sv[g_sv_idx] = ((119, 'm'), g_si)

    # Only si values are needed for query_start/end; avoid nested tuple unpacking.
    non_del_si = [item[1] for item in best_sv if item[1] is not None]
    query_start = non_del_si[0] if non_del_si else 0
    query_end   = non_del_si[-1] + 1 if non_del_si else 0

    details: dict[str, Any] = {
        "id":          pname,
        "description": "",
        "evalue":      0.0,
        "bitscore":    best_score,
        "bias":        0.0,
        "query_start": query_start,
        "query_end":   query_end,
        "species":     spp,
        "chain_type":  ct,
        "scheme":      "imgt",
    }
    return [dict(details)], [best_sv], [details], best_score


def run_profile_nw(
    sequence_list: list[tuple[str, str]],
    hmm_database: str = "germline",
    ncpu: int | None = None,
    bit_score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    local_c: bool = True,
) -> list[tuple[list, list, list, float]]:
    """
    Profile NW batch runner — drop-in replacement for run_hmmer().

    Returns list of (hit_table, state_vectors, top_descriptions, top_score),
    one tuple per input sequence, in the same order.

    local_c=True (default): the best alignment end-point is found over all
        (i, j) pairs; residues after it are treated as a free C-terminal flank.
        This prevents artefact sequence tails from being absorbed into FWR4 and
        makes the NW backend more similar to HMMER's C-state behaviour.
    local_c=False: original sequence-global alignment (all residues consumed).
    """
    profiles = _get_profiles(hmm_database)

    # Filter by species (prefer requested species; fall back to all if no match)
    if hmmer_species:
        hmmer_species_set = set(hmmer_species)
        sp_profiles = [p for p in profiles if p[9] in hmmer_species_set]
        if not sp_profiles:
            sp_profiles = profiles
    else:
        sp_profiles = profiles

    # Filter by chain type
    if restrict:
        ct_profiles = [p for p in sp_profiles if p[10] in restrict]
        if ct_profiles:
            sp_profiles = ct_profiles

    def _chunk_worker(chunk: list[tuple[str, str]]) -> list[tuple]:
        return [
            _process_sequence(ns[1], sp_profiles, bit_score_threshold, local_c=local_c)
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
