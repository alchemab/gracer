"""antpack timing wrapper and standalone benchmark."""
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
    from antpack import SingleChainAnnotator as _SCA
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)


def time_antpack_batch(seqs: list[str], chains: list[str]) -> float:
    sc = _SCA(chains, scheme=SCHEME)
    t0 = time.perf_counter()
    sc.analyze_seqs(seqs)
    return time.perf_counter() - t0


def run(dataset: str, counts: list[int], repeats: int) -> dict[int, dict[str, list[float]]]:
    if not HAS_ANTPACK:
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
        print(f"  antpack batch: ", end="", flush=True)
        for _ in range(repeats):
            t = time_antpack_batch(plain, chains)
            times.append(t)
            print(f"{t:7.2f}s", end="  ", flush=True)
        print(f"  median={np.median(times):.2f}s")
        results[count] = {"antpack_batch": times}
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
    out = args.outdir / f"speed_antpack_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")


if __name__ == "__main__":
    main()
