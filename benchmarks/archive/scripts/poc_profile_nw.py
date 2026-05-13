#!/usr/bin/env python3
"""
POC: profile Needleman-Wunsch as a faster replacement for pyhmmer hmmscan.

Extracts match_emissions and transition_probabilities directly from the existing
pyhmmer HMM objects to build a PSSM + position-specific gap costs, then runs a
fully-vectorised (numpy, per-row) global profile NW alignment.

Also includes a numba-JIT'd implementation for realistic speed comparison.

Usage:
    conda run -n better_anarci python benchmark/poc_profile_nw.py [--n N]
"""
import argparse
import time

import numpy as np
import pandas as pd
import pyhmmer.plan7

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

from airrnarci.hmm import run_hmmer

# ── Constants ──────────────────────────────────────────────────────────────────

# HMMER3 protein alphabet order (matches pyhmmer match_emissions columns)
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {c: i for i, c in enumerate(AA_ORDER)}
NEG_INF = -1e18
# Forbidden transitions (zero probability) get this cost instead of +inf
MAX_GAP = 60.0   # ~2^60 ≈ impossible in practice

# ── Profile extraction ────────────────────────────────────────────────────────

def build_profiles(hmm_path: str) -> list:
    """
    Load HMMs and extract (name, pssm, ins_open, ins_ext, del_open, del_ext, cumext).
    pssm shape: (128, 20), gap arrays shape: (128,).
    """
    profiles = []
    bg = None
    with pyhmmer.plan7.HMMFile(hmm_path) as f:
        for hmm in f:
            if bg is None:
                bg = np.array(pyhmmer.plan7.Background(hmm.alphabet).residue_frequencies)

            mat   = np.array(hmm.match_emissions)[1:]        # (128, 20) probs
            trans = np.array(hmm.transition_probabilities)[1:]  # (128, 7)

            eps = 1e-9
            pssm = np.log2(np.maximum(mat, eps) / bg)        # (128, 20) log-odds

            def gap(col: int) -> np.ndarray:
                return np.minimum(-np.log2(np.maximum(trans[:, col], eps)), MAX_GAP)

            ins_open = gap(1)   # M→I  per position
            ins_ext  = gap(4)   # I→I  per position
            del_open = gap(2)   # M→D  per position
            del_ext  = gap(6)   # D→D  per position

            # Precompute cumulative del_ext for vectorised D-state DP
            cumext = np.concatenate([[0.0], np.cumsum(del_ext)])  # (M+1,)

            profiles.append((hmm.name, hmm.M, pssm, ins_open, ins_ext, del_open, del_ext, cumext))
    return profiles


# ── Sequence encoding ─────────────────────────────────────────────────────────

def encode(seq: str) -> np.ndarray:
    return np.array([AA_IDX.get(c, -1) for c in seq.upper()], dtype=np.int32)


# ── Vectorised profile NW forward + traceback ─────────────────────────────────

def profile_nw(seq_enc: np.ndarray, M: int, pssm, ins_open, ins_ext, del_open, del_ext, cumext):
    """
    Semi-global profile NW: free terminal sequence gaps, global over profile.

    Forward DP is fully vectorised (numpy row-by-row):
      • M[i,j] and I[i,j] : element-wise max over j, no sequential dependency
      • D[i,j]             : vectorised via cumsum-max identity

    D[i,j] = max_{k<j} (M[i,k] - del_open[k] + cumext[k+1]) - cumext[j]
           = cummax(val)[j-1] - cumext[j]
    where val[k] = M[i,k] - del_open[k] + cumext[k+1]

    Returns (score, states) where states is a list of
        (hmm_pos_1indexed, seq_idx_0indexed_or_-1, 'm'|'i'|'d').
    """
    L = len(seq_enc)

    # Full tables needed for traceback (O(L*M) memory, fine for L~150, M=128)
    dp_M = np.full((L + 1, M + 1), NEG_INF)
    dp_I = np.full((L + 1, M + 1), NEG_INF)
    dp_D = np.full((L + 1, M + 1), NEG_INF)
    tb_M = np.zeros((L + 1, M + 1), dtype=np.int8)   # 0=M, 1=I, 2=D
    tb_I = np.zeros((L + 1, M + 1), dtype=np.int8)   # 0=M, 1=I
    tb_D = np.zeros((L + 1, M + 1), dtype=np.int8)   # 0=M, 1=D

    # Init: free local entry — sequence can start aligning at any profile position
    dp_M[0, :] = 0.0   # start here for free (analogous to HMMER local entry N→M_j)

    for i in range(1, L + 1):
        aa = seq_enc[i - 1]
        emit = pssm[:, aa] if aa >= 0 else np.full(M, -100.0)

        prev_M = dp_M[i - 1]    # (M+1,)
        prev_I = dp_I[i - 1]
        prev_D = dp_D[i - 1]

        # ── M: diagonal predecessor ──────────────────────────────────────────
        dM = prev_M[:M]
        dI = prev_I[:M]
        dD = prev_D[:M]
        best = np.maximum(np.maximum(dM, dI), dD)
        dp_M[i, 1:] = emit + best
        tb_M[i, 1:] = np.where(dM >= np.maximum(dI, dD), 0, np.where(dI >= dD, 1, 2))

        # ── I: vertical predecessor (same j, prev row) ───────────────────────
        open_i = prev_M[1:] - ins_open
        ext_i  = prev_I[1:] - ins_ext
        dp_I[i, 1:] = np.maximum(open_i, ext_i)
        tb_I[i, 1:] = (ext_i > open_i).astype(np.int8)

        # ── D: vectorised via cumsum-max ─────────────────────────────────────
        # D[i,j] = max_{k=0}^{j-1} val[k] - cumext[j]
        # val[k]  = M[i,k] - del_open[k] + cumext[k+1]
        val           = dp_M[i, :M] - del_open + cumext[1:M + 1]
        cm            = np.maximum.accumulate(val)
        dp_D[i, 1:]   = cm - cumext[1:M + 1]
        prev_cm       = np.concatenate([[NEG_INF], cm[:-1]])
        tb_D[i, 1:]   = (val <= prev_cm).astype(np.int8)   # 0=M, 1=D

    # Best end: allow free trailing profile deletions (sequence may not cover full profile)
    # Find best (i=L, j) over all j using max of all three matrices
    best_by_j = np.maximum(np.maximum(dp_M[L], dp_I[L]), dp_D[L])
    best_j    = int(np.argmax(best_by_j))
    best_score = float(best_by_j[best_j])
    ends       = [dp_M[L, best_j], dp_I[L, best_j], dp_D[L, best_j]]
    state      = int(np.argmax(ends))

    # ── Traceback (stop when i reaches 0 — free local entry consumed) ────────
    out = []
    i, j = L, best_j
    while i > 0:
        if state == 0:          # match
            if j <= 0:
                break
            out.append((j, i - 1, 'm'))
            src = int(tb_M[i, j]); i -= 1; j -= 1; state = src
        elif state == 1:        # insertion in sequence
            out.append((j, i - 1, 'i'))
            src = int(tb_I[i, j]); i -= 1; state = src
        else:                   # deletion from profile
            if j <= 0:
                break
            out.append((j, -1, 'd'))
            src = int(tb_D[i, j]); j -= 1; state = 0 if src == 0 else 2
    out.reverse()
    return best_score, out


# ── Numba JIT forward DP (nested loops, compiled to LLVM) ────────────────────
# Written as plain nested loops rather than numpy slicing so numba can fully
# optimise the inner loop. D-state uses the natural sequential recurrence
# (no cummax needed — just left-to-right j).

if HAS_NUMBA:
    @numba.njit(cache=True)
    def _nw_forward_jit(seq_enc, pssm, ins_open, ins_ext, del_open, del_ext):
        L   = len(seq_enc)
        M   = pssm.shape[0]     # 128 (H) or 127 (K/L)
        NI  = np.float64(-1e18)

        dp_M = np.full((L + 1, M + 1), NI)
        dp_I = np.full((L + 1, M + 1), NI)
        dp_D = np.full((L + 1, M + 1), NI)
        tb_M = np.zeros((L + 1, M + 1), dtype=numba.int8)
        tb_I = np.zeros((L + 1, M + 1), dtype=numba.int8)
        tb_D = np.zeros((L + 1, M + 1), dtype=numba.int8)

        for j in range(M + 1):        # free local entry
            dp_M[0, j] = np.float64(0.0)

        for i in range(1, L + 1):
            aa = seq_enc[i - 1]
            for j in range(1, M + 1):
                emit = pssm[j - 1, aa] if aa >= 0 else np.float64(-100.0)

                # M state — diagonal predecessor
                fM = dp_M[i - 1, j - 1]
                fI = dp_I[i - 1, j - 1]
                fD = dp_D[i - 1, j - 1]
                if fM >= fI and fM >= fD:
                    dp_M[i, j] = emit + fM;  tb_M[i, j] = numba.int8(0)
                elif fI >= fD:
                    dp_M[i, j] = emit + fI;  tb_M[i, j] = numba.int8(1)
                else:
                    dp_M[i, j] = emit + fD;  tb_M[i, j] = numba.int8(2)

                # I state — vertical predecessor (same j, prev row)
                oi = dp_M[i - 1, j] - ins_open[j - 1]
                ei = dp_I[i - 1, j] - ins_ext[j - 1]
                if oi >= ei:
                    dp_I[i, j] = oi;  tb_I[i, j] = numba.int8(0)
                else:
                    dp_I[i, j] = ei;  tb_I[i, j] = numba.int8(1)

                # D state — left-to-right predecessor (same row i)
                od = dp_M[i, j - 1] - del_open[j - 1]
                ed = dp_D[i, j - 1] - del_ext[j - 1]
                if od >= ed:
                    dp_D[i, j] = od;  tb_D[i, j] = numba.int8(0)
                else:
                    dp_D[i, j] = ed;  tb_D[i, j] = numba.int8(1)

        # Best end state — free trailing profile deletions
        best_score = NI
        best_j     = numba.int32(0)
        best_state = numba.int8(0)
        for j in range(M + 1):
            if dp_M[L, j] > best_score:
                best_score = dp_M[L, j];  best_j = numba.int32(j);  best_state = numba.int8(0)
            if dp_I[L, j] > best_score:
                best_score = dp_I[L, j];  best_j = numba.int32(j);  best_state = numba.int8(1)
            if dp_D[L, j] > best_score:
                best_score = dp_D[L, j];  best_j = numba.int32(j);  best_state = numba.int8(2)

        return dp_M, dp_I, dp_D, tb_M, tb_I, tb_D, best_score, best_j, best_state


def profile_nw_numba(seq_enc: np.ndarray, M: int, pssm, ins_open, ins_ext, del_open, del_ext, _cumext):
    """Numba forward DP + Python traceback (traceback is O(L+M), negligible)."""
    dp_M, dp_I, dp_D, tb_M, tb_I, tb_D, best_score, best_j, best_state = \
        _nw_forward_jit(seq_enc, pssm, ins_open, ins_ext, del_open, del_ext)

    # Traceback — identical logic to numpy version
    out = []
    i, j, state = len(seq_enc), int(best_j), int(best_state)
    while i > 0:
        if state == 0:
            if j <= 0:
                break
            out.append((j, i - 1, 'm'))
            src = int(tb_M[i, j]);  i -= 1;  j -= 1;  state = src
        elif state == 1:
            out.append((j, i - 1, 'i'))
            src = int(tb_I[i, j]);  i -= 1;  state = src
        else:
            if j <= 0:
                break
            out.append((j, -1, 'd'))
            src = int(tb_D[i, j]);  j -= 1;  state = 0 if src == 0 else 2
    out.reverse()
    return float(best_score), out


# ── Score all profiles, pick best ─────────────────────────────────────────────

def run_profile_nw(seq: str, profiles: list, use_numba: bool = False):
    enc = encode(seq)
    fn  = profile_nw_numba if (use_numba and HAS_NUMBA) else profile_nw
    best_score, best_states, best_name = NEG_INF, None, None
    for name, M, pssm, ins_open, ins_ext, del_open, del_ext, cumext in profiles:
        score, states = fn(enc, M, pssm, ins_open, ins_ext, del_open, del_ext, cumext)
        if score > best_score:
            best_score, best_states, best_name = score, states, name
    return best_name, best_score, best_states


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()
    N = args.n

    DATA    = "benchmark/ERR220445_Heavy_Bulk.csv.gz"
    HMM_PATH = "airrnarci/build_database/database/hmms/germline.hmm"
    COLS    = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]

    print(f"Loading {N} sequences…")
    df   = pd.read_csv(DATA, skiprows=1, usecols=COLS).dropna()
    seqs = df[COLS].apply("".join, axis=1).drop_duplicates().tolist()[:N]
    print(f"  loaded {len(seqs)} unique sequences\n")

    print("Building profiles from HMMs…")
    profiles = build_profiles(HMM_PATH)
    print(f"  {len(profiles)} profiles: {[p[0] for p in profiles]}\n")

    # ── Warm-up ───────────────────────────────────────────────────────────────
    print("Warming up numpy…")
    run_profile_nw(seqs[0], profiles, use_numba=False)

    if HAS_NUMBA:
        print("Warming up numba (first call triggers JIT compilation)…")
        run_profile_nw(seqs[0], profiles, use_numba=True)
        print("  JIT compiled.\n")

    # ── Benchmark numpy NW ────────────────────────────────────────────────────
    print(f"Timing profile NW numpy  ({N} seqs, 1 CPU)…")
    t0 = time.perf_counter()
    nw_results = [run_profile_nw(s, profiles, use_numba=False) for s in seqs]
    t_nw = time.perf_counter() - t0

    # ── Benchmark numba NW ────────────────────────────────────────────────────
    t_numba = None
    numba_results = None
    if HAS_NUMBA:
        print(f"Timing profile NW numba  ({N} seqs, 1 CPU)…")
        t0 = time.perf_counter()
        numba_results = [run_profile_nw(s, profiles, use_numba=True) for s in seqs]
        t_numba = time.perf_counter() - t0

    # ── Benchmark pyhmmer hmmscan ─────────────────────────────────────────────
    print(f"Timing pyhmmer hmmscan   ({N} seqs, 1 CPU)…")
    seq_pairs   = [(str(i), s) for i, s in enumerate(seqs)]
    t0          = time.perf_counter()
    hmm_results = run_hmmer(seq_pairs, ncpu=1, hmm_database="germline")
    t_hmm       = time.perf_counter() - t0

    # ── Speed summary ─────────────────────────────────────────────────────────
    print(f"\n{'Method':<26} {'Time (s)':>10} {'Seqs/s':>10} {'vs pyhmmer':>12}")
    print("-" * 62)
    def _row(label, t):
        ratio = t_hmm / t
        direction = f"{ratio:.1f}x faster" if ratio > 1 else f"{1/ratio:.1f}x slower"
        print(f"{label:<26} {t:>10.3f} {N/t:>10,.0f} {direction:>12}")

    _row("Profile NW (numpy)", t_nw)
    if t_numba is not None:
        _row("Profile NW (numba)", t_numba)
    _row("pyhmmer hmmscan", t_hmm)

    # ── Correctness spot-check (numba if available, else numpy) ───────────────
    check_results = numba_results if numba_results is not None else nw_results
    check_label   = "numba" if numba_results is not None else "numpy"

    print(f"\nSpot-check [{check_label}] first 20 seqs: chain type + first 5 match IMGT positions")
    print(f"{'#':>3}  {'NW chain':>8}  {'HMM chain':>9}  {'ok':>4}  {'NW score':>9}  first-5 NW IMGT")
    print("-" * 70)

    n_chain_ok = n_pos_ok = 0
    for idx in range(min(20, N)):
        nw_name, nw_score, nw_states = check_results[idx]
        _, hmm_svs, hmm_details, _   = hmm_results[idx]

        nw_chain  = nw_name.split("_")[-1] if nw_name else "?"
        hmm_chain = hmm_details[0]["chain_type"] if hmm_details else "?"

        nw_pos  = [j for j, _, t in nw_states if t == 'm'][:5]
        hmm_pos = [p for (p, _), _ in hmm_svs[0] if _ is not None][:5] if hmm_svs else []

        chain_ok = nw_chain == hmm_chain
        pos_ok   = nw_pos == hmm_pos
        n_chain_ok += chain_ok
        n_pos_ok   += pos_ok

        mark = "✓" if (chain_ok and pos_ok) else ("~" if chain_ok else "✗")
        print(f"{idx:>3}  {nw_chain:>8}  {hmm_chain:>9}  {mark:>4}  {nw_score:>9.1f}  {nw_pos}")

    n = min(20, N)
    print(f"\nChain type correct : {n_chain_ok}/{n}")
    print(f"First-5 IMGT match : {n_pos_ok}/{n}")


if __name__ == "__main__":
    main()
