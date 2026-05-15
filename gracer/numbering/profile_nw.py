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
        pssm     = np.ascontiguousarray(pssm)
        profiles.append((name, M, pssm, ins_open, ins_ext, del_open, del_ext, species, chain_type))
    return profiles


def _get_profiles(hmm_database: str) -> list:
    if hmm_database not in _profile_cache:
        _profile_cache[hmm_database] = _build_profiles(hmm_database)
    return _profile_cache[hmm_database]


@numba.njit(cache=True)
def _nw_jit(
    seq_enc: np.ndarray,
    pssm: np.ndarray,
    ins_open: np.ndarray,
    ins_ext: np.ndarray,
    del_open: np.ndarray,
    del_ext: np.ndarray,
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
            fI = dp_I[i - 1, j - 1]
            fD = dp_D[i - 1, j - 1]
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


@numba.njit(cache=True)
def _nw_jit_local_c(
    seq_enc: np.ndarray,
    pssm: np.ndarray,
    ins_open: np.ndarray,
    ins_ext: np.ndarray,
    del_open: np.ndarray,
    del_ext: np.ndarray,
):
    """Profile-local NW with free N- and C-terminal sequence flanks.

    Identical DP to _nw_jit but initialises dp_M[0,j]=0 for all j (free
    N-terminal profile skip) AND dp_M[i,0]=0 for all i (free N-terminal
    sequence skip), so leading residues that score better as pre-domain flank
    are silently dropped rather than forced into early insertion slots.  The
    best alignment end is tracked inline during the DP fill; residues after
    best_i are discarded as C-terminal flank, mirroring HMMER's N/C-states.

    Returns (dp_M, dp_I, dp_D, tb_M, tb_I, tb_D, best_score, best_i, best_j,
    best_state).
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
    for i in range(L + 1):
        dp_M[i, 0] = np.float32(0.0)
    # Boundary cells (i=0 row and j=0 column) all have dp_M=0; any real
    # antibody alignment scores well above 0, so initialise best from there.
    best_score = np.float32(0.0)
    best_i = numba.int32(0)
    best_j = numba.int32(0)
    best_state = numba.int8(0)
    for i in range(1, L + 1):
        aa = seq_enc[i - 1]
        for j in range(1, M + 1):
            emit = pssm[j - 1, aa] if aa >= 0 else np.float32(-100.0)
            fM = dp_M[i - 1, j - 1]
            fI = dp_I[i - 1, j - 1]
            fD = dp_D[i - 1, j - 1]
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
            # Track best alignment endpoint inline — eliminates a separate O(L×M) scan pass.
            if dp_M[i, j] > best_score:
                best_score = dp_M[i, j]
                best_i = numba.int32(i)
                best_j = numba.int32(j)
                best_state = numba.int8(0)
            if dp_I[i, j] > best_score:
                best_score = dp_I[i, j]
                best_i = numba.int32(i)
                best_j = numba.int32(j)
                best_state = numba.int8(1)
            if dp_D[i, j] > best_score:
                best_score = dp_D[i, j]
                best_i = numba.int32(i)
                best_j = numba.int32(j)
                best_state = numba.int8(2)
    return dp_M, dp_I, dp_D, tb_M, tb_I, tb_D, best_score, best_i, best_j, best_state


def _profile_nw(
    seq_enc: np.ndarray,
    M: int,
    pssm: np.ndarray,
    ins_open: np.ndarray,
    ins_ext: np.ndarray,
    del_open: np.ndarray,
    del_ext: np.ndarray,
    local_c: bool = True,
) -> tuple[float, list]:
    # del_open[k] encodes P(M(k+1)→D(k+2)) but the JIT uses del_open[j-1] for
    # dp_D[i,j], which should be P(M(j-1)→D(j)) = del_open[j-2].  Shift by one
    # so that del_open_s[j-1] == del_open[j-2]; boundary j=1 gets _MAX_GAP.
    del_open_s = np.empty(M, dtype=del_open.dtype)
    del_open_s[0] = _MAX_GAP
    del_open_s[1:] = del_open[:-1]
    del_ext_s = np.empty(M, dtype=del_ext.dtype)
    del_ext_s[0] = _MAX_GAP
    del_ext_s[1:] = del_ext[:-1]

    if local_c:
        result = _nw_jit_local_c(seq_enc, pssm, ins_open, ins_ext, del_open_s, del_ext_s)
        dp_M, dp_I, dp_D, tb_M, tb_I, tb_D = result[:6]
        best_score = result[6]
        start_i, best_j, best_state = int(result[7]), int(result[8]), int(result[9])
        # If fewer than 3 residues would be discarded as C-flank they are likely
        # genuine FWR4 residues, not artefact tail.  Rescan row L of the already-
        # computed matrices to force consumption of all sequence residues.
        L = len(seq_enc)
        if L - start_i <= 3:
            start_i = L
            best_score = _NEG_INF
            for j in range(dp_M.shape[1]):
                if dp_M[L, j] > best_score:
                    best_score, best_j, best_state = float(dp_M[L, j]), j, 0
                if dp_I[L, j] > best_score:
                    best_score, best_j, best_state = float(dp_I[L, j]), j, 1
                if dp_D[L, j] > best_score:
                    best_score, best_j, best_state = float(dp_D[L, j]), j, 2
    else:
        result = _nw_jit(seq_enc, pssm, ins_open, ins_ext, del_open_s, del_ext_s)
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
    enc = np.array([_AA_IDX.get(c, -1) for c in seq.upper()], dtype=np.int32)

    best_score = _NEG_INF
    best_states: list = []
    best_profile: tuple | None = None

    for prof in profiles:
        _, M, pssm, ins_open, ins_ext, del_open, del_ext, _, _ = prof
        score, states = _profile_nw(enc, M, pssm, ins_open, ins_ext, del_open, del_ext,
                                    local_c=local_c)
        if score > best_score:
            best_score = score
            best_states = states
            best_profile = prof

    if best_score < bit_score_threshold or best_profile is None or not best_states:
        return [], [], [], 0.0

    pname, _M, pssm, ins_open, ins_ext, del_open, del_ext, spp, ct = best_profile

    if ct == 'L':
        cdr2_matches = [i for i, (j, si, st) in enumerate(best_states)
                        if 56 <= j <= 65 and st == 'm']
        if len(cdr2_matches) == 4:
            idx = cdr2_matches[-1]
            j, orphan_si, _ = best_states[idx]
            best_states[idx] = (j, -1, 'd')
            # Place the orphaned residue at the first available FW3 deletion
            for k in range(idx + 1, len(best_states)):
                jk, sk, _ = best_states[k]
                if sk < 0 and jk >= 66:
                    best_states[k] = (jk, orphan_si, 'm')
                    break

    non_del = [(j, si) for j, si, st in best_states if si >= 0]
    query_start = non_del[0][1] if non_del else 0
    query_end   = non_del[-1][1] + 1 if non_del else 0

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
    sv = _states_to_sv(best_states)
    return [dict(details)], [sv], [details], best_score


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
        sp_profiles = [p for p in profiles if p[7] in hmmer_species_set]
        if not sp_profiles:
            sp_profiles = profiles
    else:
        sp_profiles = profiles

    # Filter by chain type
    if restrict:
        ct_profiles = [p for p in sp_profiles if p[8] in restrict]
        if ct_profiles:
            sp_profiles = ct_profiles

    def _worker(name_seq: tuple[str, str]) -> tuple:
        return _process_sequence(
            name_seq[1], sp_profiles, bit_score_threshold, local_c=local_c,
        )

    if ncpu and ncpu > 1 and len(sequence_list) > 1:
        # numba releases the GIL, so threading parallelises the JIT'd inner loop
        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            results = list(ex.map(_worker, sequence_list))
    else:
        results = [_worker(ns) for ns in sequence_list]

    return results
