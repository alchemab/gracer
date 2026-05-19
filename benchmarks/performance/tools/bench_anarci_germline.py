"""ANARCI germline assignment timing wrapper and standalone benchmark."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import DATASETS, SCHEME, chain_restrict, load_all_sequences, sample_sequences, silence_fd

import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"

try:
    from anarci import run_anarci as _anarci_run
    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False
    print("WARNING: anarci not installed; skipping", file=sys.stderr)


def time_anarci_germline(named: list[tuple[str, str]], ncpu: int, allow) -> float:
    t0 = time.perf_counter()
    with silence_fd(1):
        _anarci_run(named, scheme=SCHEME, output=False, ncpu=ncpu,
                    assign_germline=True, allow=allow, allowed_species=["human"])
    return time.perf_counter() - t0


def run(dataset: str, counts: list[int], repeats: int, ncpu: int) -> dict[int, dict[str, list[float]]]:
    if not HAS_ANARCI:
        return {}
    allow = chain_restrict(dataset)["anarci"]
    all_seqs = load_all_sequences(dataset)
    results: dict[int, dict[str, list[float]]] = {}
    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue
        _, named = sample_sequences(all_seqs, count)
        times = []
        label = f"ANARCI+germline (ncpu={ncpu})"
        print(f"  {label}: ", end="", flush=True)
        for _ in range(repeats):
            t = time_anarci_germline(named, ncpu, allow)
            times.append(t)
            print(f"{t:7.2f}s", end="  ", flush=True)
        print(f"  median={np.median(times):.2f}s")
        results[count] = {"anarci_germline": times}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    parser.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=os.cpu_count())
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    all_seqs = load_all_sequences(args.dataset)
    print(f"  {len(all_seqs):,} sequences available")

    results = run(args.dataset, args.counts, args.repeats, args.ncpu)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"germline_anarci_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")


if __name__ == "__main__":
    main()
