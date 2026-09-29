"""Prototype: threaded fan-out for gracer's profile_nw path vs multiprocessing.Pool.

The current runner.number(backend='nw', ncpu>1) path uses multiprocessing.Pool(spawn):
    1. spawn N workers, broadcast sp_profiles via initializer
    2. each worker: [_process_sequence(seq, ...) for seq in chunk] serially
       then number_sequences_from_alignment(chunk, alignments, ...)
    3. worker returns list[SequenceResult] which is pickled back

_process_sequence's inner _nw_forward is @njit(nogil=True). If numbering-from-
alignment (Python, GIL-bound) is a small fraction of per-seq work, a
ThreadPoolExecutor should match Pool's parallelism without paying spawn / pickle
costs.

This bench isolates the choice: same chunking + workload, only the executor
differs. Also decomposes single-thread cost into alignment vs numbering.
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain as _chain
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import load_all_sequences, sample_sequences  # noqa: E402

from gracer import number as _gracer_number  # noqa: E402
from gracer.numbering.profile_nw import _process_sequence  # noqa: E402
from gracer.numbering.profiles import get_filtered_profiles  # noqa: E402
from gracer.runner import number_sequences_from_alignment  # noqa: E402


def bench(label: str, fn, repeats: int = 3) -> None:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    runs = " ".join(f"{t:.3f}s" for t in ts)
    print(f"  {label:60s}  {runs}   median={median(ts):.3f}s")


def run(seqs: list[str], ncpu: int, repeats: int = 3) -> None:
    print(f"\nN = {len(seqs):,}, ncpu = {ncpu}")

    sp_profiles = get_filtered_profiles("germline", ["Homo sapiens"], {"H"})
    named = [(str(i), s) for i, s in enumerate(seqs)]

    # Warmup: JIT compile.
    _ = [_process_sequence(s, sp_profiles, 98.0) for _, s in named[:50]]

    # --- serial single-thread split: alignment vs numbering ---
    t0 = time.perf_counter()
    alns = [_process_sequence(s, sp_profiles, 98.0) for _, s in named]
    t_align = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = number_sequences_from_alignment(named, alns, "imgt", {"H"}, False, False, False, None)
    t_number = time.perf_counter() - t0

    print(f"  serial split: alignment={t_align:.3f}s  numbering={t_number:.3f}s  "
          f"(numbering share = {t_number/(t_align+t_number)*100:.1f}%)")

    # --- ThreadPoolExecutor fan-out variant ---
    def thread_run():
        n_chunks = max(ncpu, ncpu * 4)
        cs = max(1, math.ceil(len(named) / n_chunks))
        chunks = [named[i:i + cs] for i in range(0, len(named), cs)]

        def worker(chunk):
            a = [_process_sequence(s, sp_profiles, 98.0) for _, s in chunk]
            return number_sequences_from_alignment(
                chunk, a, "imgt", {"H"}, False, False, False, None,
            )

        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            return list(_chain.from_iterable(ex.map(worker, chunks)))

    # --- ThreadPoolExecutor, alignment only in threads, numbering on main ---
    def thread_align_serial_number():
        n_chunks = max(ncpu, ncpu * 4)
        cs = max(1, math.ceil(len(named) / n_chunks))
        chunks = [named[i:i + cs] for i in range(0, len(named), cs)]

        def worker(chunk):
            return [_process_sequence(s, sp_profiles, 98.0) for _, s in chunk]

        with ThreadPoolExecutor(max_workers=ncpu) as ex:
            all_alns = list(_chain.from_iterable(ex.map(worker, chunks)))
        return number_sequences_from_alignment(
            named, all_alns, "imgt", {"H"}, False, False, False, None,
        )

    bench("thread-pool (align + number in threads)", thread_run, repeats)
    bench("thread-pool align → serial number on main", thread_align_serial_number, repeats)

    # --- existing gracer.number backend='nw' baseline (uses Pool) ---
    bench("gracer.number backend='nw' (Pool baseline)",
          lambda: _gracer_number(
              seqs, scheme="imgt", ncpu=ncpu, backend="nw",
              restrict={"H"}, species=["Homo sapiens"],
          ),
          repeats)


if __name__ == "__main__":
    all_seqs = load_all_sequences("oas_heavy")
    seqs, _ = sample_sequences(all_seqs, 50_000)
    run(seqs, ncpu=10, repeats=3)
