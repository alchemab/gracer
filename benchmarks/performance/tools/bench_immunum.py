"""immunum (vectorized Polars) timing wrapper and standalone benchmark."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import DATASETS, SCHEME, chain_restrict, load_all_sequences, sample_sequences

import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"

try:
    import immunum.polars as _imp
    import polars as _pl
    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False
    print("WARNING: immunum/polars not installed; skipping", file=sys.stderr)


def time_immunum_polars(seqs: list[str], chains: list[str]) -> float:
    df = _pl.DataFrame({"sequence": seqs})
    t0 = time.perf_counter()
    df.with_columns(
        _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
    )
    return time.perf_counter() - t0


def run(dataset: str, counts: list[int], repeats: int) -> dict[int, dict[str, list[float]]]:
    if not HAS_IMMUNUM:
        return {}
    chains = chain_restrict(dataset)["antpack_immunum"]
    all_seqs = load_all_sequences(dataset)
    results: dict[int, dict[str, list[float]]] = {}
    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue
        plain, _ = sample_sequences(all_seqs, count)
        times = []
        print(f"  immunum vectorized: ", end="", flush=True)
        for _ in range(repeats):
            t = time_immunum_polars(plain, chains)
            times.append(t)
            print(f"{t:7.2f}s", end="  ", flush=True)
        print(f"  median={np.median(times):.2f}s")
        results[count] = {"immunum_polars": times}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    parser.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    all_seqs = load_all_sequences(args.dataset)
    print(f"  {len(all_seqs):,} sequences available")

    results = run(args.dataset, args.counts, args.repeats)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"speed_immunum_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")


if __name__ == "__main__":
    main()
