"""Measure the Python-tail cost in _profile_nw and prototype loser-skip.

_profile_nw currently:
  1. calls _nw_jit  (nogil, kernel work)
  2. .tolist() × 3 (numpy → Python lists)
  3. list-comprehension building [((int, str), int|None), ...] tuples

Steps 2+3 happen for every profile, but only the winning profile's state
vector is actually kept in _process_sequence. This bench:
  - measures per-call cost of _nw_jit alone vs full _profile_nw
  - prototypes a loser-skip variant that only builds the StateVector for
    the winning profile
  - measures serial and threaded fan-out for both variants
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import load_all_sequences, sample_sequences  # noqa: E402

import numpy as np  # noqa: E402
from gracer.numbering.profile_nw import (  # noqa: E402
    _NEG_INF, _ST_CHARS, _nw_jit, _profile_nw,
)
from gracer.numbering.profiles import (  # noqa: E402
    _AA_TABLE, Profile, get_filtered_profiles,
)


def bench(label: str, fn, repeats: int = 3) -> None:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    runs = " ".join(f"{t:.3f}s" for t in ts)
    print(f"  {label:60s}  {runs}   median={median(ts):.3f}s")


def _encode(seq: str) -> np.ndarray:
    raw = np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)
    return _AA_TABLE[raw]


def _process_baseline(seq: str, profiles: list[Profile], threshold: float):
    """Current behaviour: build StateVector for every profile via _profile_nw."""
    enc = _encode(seq)
    best_score = float(_NEG_INF)
    best_sv = None
    best_prof = None
    for prof in profiles:
        score, sv = _profile_nw(enc, prof)
        if score > best_score:
            best_score = score
            best_sv = sv
            best_prof = prof
    if best_score < threshold or best_prof is None or not best_sv:
        return None
    return best_score, best_sv, best_prof


def _process_loserskip(seq: str, profiles: list[Profile], threshold: float):
    """Score all profiles with _nw_jit only (no tuple build). Then build
    StateVector once for the winner."""
    enc = _encode(seq)
    best_score = float(_NEG_INF)
    best_idx = -1
    best_j = best_si = best_st = None
    best_len = 0
    for idx, prof in enumerate(profiles):
        score, _si, j_path, si_path, st_path, path_len = _nw_jit(
            enc, prof.pssm,
            prof.ins_open, prof.ins_ext,
            prof.del_open, prof.del_ext,
            prof.im_cost, prof.dm_cost,
        )
        if score > best_score:
            best_score = float(score)
            best_idx = idx
            best_j, best_si, best_st, best_len = j_path, si_path, st_path, path_len
    if best_score < threshold or best_idx < 0 or best_len == 0:
        return None
    # Build StateVector once, for the winner.
    j_list = best_j[:best_len].tolist()
    si_list = best_si[:best_len].tolist()
    st_list = best_st[:best_len].tolist()
    best_sv = [
        ((j, _ST_CHARS[st]), None if si < 0 else si)
        for j, si, st in zip(j_list, si_list, st_list)
    ]
    return best_score, best_sv, profiles[best_idx]


def run(seqs: list[str], ncpu: int, restrict: set[str], species: list[str] | None,
        repeats: int = 3) -> None:
    sp_profiles = get_filtered_profiles("germline", species, restrict)
    print(f"\nN = {len(seqs):,}, ncpu = {ncpu}, "
          f"restrict={sorted(restrict)}, species={species}, |profiles| = {len(sp_profiles)}")

    # Warmup: JIT compile both paths.
    _ = [_process_baseline(s, sp_profiles, 98.0) for s in seqs[:50]]
    _ = [_process_loserskip(s, sp_profiles, 98.0) for s in seqs[:50]]

    # ── serial ──
    bench("serial baseline (_profile_nw per profile)",
          lambda: [_process_baseline(s, sp_profiles, 98.0) for s in seqs], repeats)
    bench("serial loser-skip (only winner tupled)",
          lambda: [_process_loserskip(s, sp_profiles, 98.0) for s in seqs], repeats)

    # ── threaded fan-out ──
    def _thread_run(fn):
        n_chunks = max(ncpu, ncpu * 4)
        cs = max(1, math.ceil(len(seqs) / n_chunks))
        chunks = [seqs[i:i + cs] for i in range(0, len(seqs), cs)]

        def worker(chunk):
            return [fn(s, sp_profiles, 98.0) for s in chunk]

        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            return [r for cr in ex.map(worker, chunks) for r in cr]

    bench("threads baseline (align+tuple in threads)",
          lambda: _thread_run(_process_baseline), repeats)
    bench("threads loser-skip",
          lambda: _thread_run(_process_loserskip), repeats)

    # ── Pool baseline (current runner.py architecture) — for comparison ──
    # We use the real gracer.number() with matching restrict/species so we're
    # measuring the same workload the runner would dispatch through Pool.
    from gracer import number as _gracer_number
    def pool_run():
        return _gracer_number(
            seqs, scheme="imgt", ncpu=ncpu, backend="nw",
            restrict=restrict, species=species,
        )
    bench("Pool (gracer.number, full pipeline)",
          pool_run, repeats)


if __name__ == "__main__":
    all_seqs = load_all_sequences("oas_heavy")
    seqs, _ = sample_sequences(all_seqs, 50_000)
    # Case 1: 1 profile — loser-skip is a no-op.
    run(seqs, ncpu=10, restrict={"H"}, species=["Homo sapiens"], repeats=3)
    # Case 2: 3 profiles (H+K+L human) — losers now exist. Sequences are heavy,
    # so K/L profiles always lose; we pay their tuple-construction cost today.
    run(seqs, ncpu=10, restrict={"H", "K", "L"}, species=["Homo sapiens"], repeats=3)
    # Case 3: all species H+K+L — many profiles, most losing.
    run(seqs, ncpu=10, restrict={"H", "K", "L"}, species=None, repeats=3)
