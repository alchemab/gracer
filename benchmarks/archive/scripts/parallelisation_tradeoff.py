#!/usr/bin/env python3
"""
Test the trade-off between parallelisation initiation overhead and sequence count.

Varies batch_size and ncpu across different sequence counts to find where
multiprocessing Pool overhead is outweighed by parallel gains.

Usage:
    conda run -n better_anarci python benchmark/parallelisation_tradeoff.py
"""
import itertools
import os
import statistics
import time

import pandas as pd

from airrnarci import stream_airrnarci

DATA = "benchmark/ERR220445_Heavy_Bulk.csv.gz"
REPEATS = 3
SEQ_COUNTS = [1_000, 5_000, 10_000, 30_000, 50_000, 100_000]
BATCH_SIZES = [1_000, 5_000, 10_000, 50_000]
NCPUS = [1, 2, 4, 8, 10]


def load_sequences(path: str, n: int) -> list[str]:
    df = pd.read_csv(
        path,
        skiprows=1,
        usecols=["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"],
    ).dropna()
    seqs = (
        df[["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]]
        .apply("".join, axis=1)
        .drop_duplicates()
        .tolist()
    )
    return list(itertools.islice(itertools.cycle(seqs), n))


def run_timed(seqs: list[str], batch_size: int, ncpu: int) -> float:
    t0 = time.perf_counter()
    for _ in stream_airrnarci(seqs, ncpu=ncpu, batch_size=batch_size):
        pass
    return time.perf_counter() - t0


def median(vals: list[float]) -> float:
    return statistics.median(vals)


def main() -> None:
    print(f"Loading up to {max(SEQ_COUNTS):,} sequences from {DATA}...")
    all_seqs = load_sequences(DATA, max(SEQ_COUNTS))
    print(f"Loaded {len(all_seqs):,} sequences\n")

    results = []

    total = len(SEQ_COUNTS) * len(BATCH_SIZES) * len(NCPUS)
    done = 0

    for n_seqs in SEQ_COUNTS:
        seqs = all_seqs[:n_seqs]
        for batch_size in BATCH_SIZES:
            for ncpu in NCPUS:
                times = []
                for rep in range(REPEATS):
                    t = run_timed(seqs, batch_size=batch_size, ncpu=ncpu)
                    times.append(t)
                    done += 1
                    print(
                        f"  [{done}/{total * REPEATS}] n={n_seqs:>7,} batch={batch_size:>6,} ncpu={ncpu}"
                        f"  rep={rep+1}/{REPEATS}  {t:.2f}s",
                        flush=True,
                    )
                med = median(times)
                results.append(
                    {
                        "n_seqs": n_seqs,
                        "batch_size": batch_size,
                        "ncpu": ncpu,
                        "median_s": round(med, 3),
                        "min_s": round(min(times), 3),
                        "max_s": round(max(times), 3),
                        "seqs_per_s": round(n_seqs / med, 1),
                    }
                )

    # ── Summary table ────────────────────────────────────────────────────────
    df = pd.DataFrame(results)
    outpath = "benchmark/results/parallelisation_tradeoff.csv"
    os.makedirs("benchmark/results", exist_ok=True)
    df.to_csv(outpath, index=False)
    print(f"\nResults saved to {outpath}\n")

    # Per-n_seqs pivot: median time by (batch_size, ncpu)
    for n_seqs in SEQ_COUNTS:
        sub = df[df.n_seqs == n_seqs]
        pivot = sub.pivot(index="batch_size", columns="ncpu", values="median_s")
        print(f"=== n_seqs={n_seqs:,}  median wall-time (s) ===")
        print(pivot.to_string())
        print()

    # Highlight best config per n_seqs
    print("=== Best config per sequence count ===")
    print(f"{'n_seqs':>10}  {'batch_size':>10}  {'ncpu':>5}  {'median_s':>9}  {'seqs/s':>10}")
    print("-" * 52)
    for n_seqs, grp in df.groupby("n_seqs"):
        best = grp.loc[grp.median_s.idxmin()]
        print(
            f"{int(n_seqs):>10,}  {int(best.batch_size):>10,}  {int(best.ncpu):>5}"
            f"  {best.median_s:>9.3f}  {best.seqs_per_s:>10,.0f}"
        )


if __name__ == "__main__":
    main()
