#!/usr/bin/env python3
"""
Per-phase timing breakdown for stream_airrnarci.

Measures wall time spent in HMM scan, numbering, and germline assignment
to identify which phase is worth optimising.

Usage:
    conda run -n better_anarci python benchmark/profile_phases.py
    conda run -n better_anarci python benchmark/profile_phases.py --n 2000 --germline
"""
import argparse
import itertools
import logging
import re
import time
from io import StringIO

import pandas as pd

from airrnarci import stream_airrnarci

DATA = "benchmark/ERR220445_Heavy_Bulk.csv.gz"

_TIMING_RE = re.compile(r"\[timing\] (\S+.*?) \((\d+) (?:seqs|domains)\): ([\d.]+)s")


class _TimingHandler(logging.Handler):
    """Collects [timing] log lines into per-phase accumulators."""

    def __init__(self) -> None:
        super().__init__()
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def emit(self, record: logging.LogRecord) -> None:
        m = _TIMING_RE.search(record.getMessage())
        if m:
            phase, n, secs = m.group(1), int(m.group(2)), float(m.group(3))
            self.totals[phase] = self.totals.get(phase, 0.0) + secs
            self.counts[phase] = self.counts.get(phase, 0) + n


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


def run_profile(seqs: list[str], assign_germline: bool, batch_size: int) -> dict:
    handler = _TimingHandler()
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    try:
        t0 = time.perf_counter()
        for _ in stream_airrnarci(
            seqs,
            ncpu=1,
            batch_size=batch_size,
            assign_germline=assign_germline,
        ):
            pass
        wall = time.perf_counter() - t0
    finally:
        logger.removeHandler(handler)

    return {"wall": wall, "totals": handler.totals, "counts": handler.counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5_000, help="Number of sequences")
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument("--germline", action="store_true", help="Enable germline assignment")
    args = parser.parse_args()

    print(f"Loading {args.n:,} sequences from {DATA}...")
    seqs = load_sequences(DATA, args.n)
    print(f"Loaded {len(seqs):,} sequences\n")

    label = "with germline" if args.germline else "no germline"
    print(f"Running profile ({label}, ncpu=1, batch_size={args.batch_size:,})...")
    result = run_profile(seqs, assign_germline=args.germline, batch_size=args.batch_size)

    wall = result["wall"]
    totals = result["totals"]
    counts = result["counts"]

    # Germline is a sub-phase of Numbering — don't double-count it
    t_hmm = totals.get("HMM scan", 0.0)
    t_num = totals.get("Numbering", 0.0)
    t_germ = totals.get("Germline assignment", 0.0)
    t_pure_num = t_num - t_germ
    overhead = wall - t_hmm - t_num

    def _row(label: str, t: float, n: int = 0, indent: bool = False) -> None:
        pct = 100 * t / wall if wall > 0 else 0
        prefix = "  " if indent else ""
        n_str = f"{n:,}" if n else ""
        print(f"{prefix}{label:<28} {t:>10.3f} {pct:>7.1f}% {n_str:>14}")

    print(f"\n{'Phase':<30} {'Total (s)':>10} {'% wall':>8} {'n processed':>14}")
    print("-" * 66)
    _row("HMM scan", t_hmm, counts.get("HMM scan", 0))
    _row("Numbering (total)", t_num, counts.get("Numbering", 0))
    _row("  of which: pure numbering", t_pure_num, indent=True)
    _row("  of which: germline assign", t_germ, counts.get("Germline assignment", 0), indent=True)
    print("-" * 66)
    _row("Overhead / other", overhead)
    print(f"{'Total wall time':<30} {wall:>10.3f}")
    print(f"\nThroughput: {len(seqs)/wall:,.0f} seqs/s")


if __name__ == "__main__":
    main()
