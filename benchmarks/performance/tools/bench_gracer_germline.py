"""GRACER germline assignment timing wrapper and standalone benchmark."""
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
    from gracer import run_gracer as _run_gracer
    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

import shutil
HAS_IGBLASTP = shutil.which("igblastp") is not None


def time_gracer_germline(seqs: list[str], ncpu: int, backend: str, restrict) -> float:
    t0 = time.perf_counter()
    _run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                assign_germline=True, restrict=restrict or None,
                species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_gracer_igblastp(seqs: list[str], ncpu: int, restrict) -> float:
    t0 = time.perf_counter()
    _run_gracer(seqs, igblastp=True, ncpu=ncpu,
                restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def run(dataset: str, counts: list[int], repeats: int, ncpu: int,
        backends: list[str] | None = None) -> dict[int, dict[str, list[float]]]:
    if not HAS_GRACER:
        return {}
    if backends is None:
        backends = ["hmmer", "profile_nw"]
    restrict = chain_restrict(dataset)["gracer"]
    all_seqs = load_all_sequences(dataset)
    results: dict[int, dict[str, list[float]]] = {}
    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue
        plain, _ = sample_sequences(all_seqs, count)
        if "profile_nw" in backends:
            time_gracer_germline(plain[:min(100, len(plain))], ncpu, "profile_nw", restrict)
        r: dict[str, list[float]] = {}
        for backend in backends:
            key = f"gracer_{backend.replace('-', '_')}_germline"
            label = f"GRACER-{backend}+germline (ncpu={ncpu})"
            times = []
            print(f"  {label}: ", end="", flush=True)
            for _ in range(repeats):
                t = time_gracer_germline(plain, ncpu, backend, restrict)
                times.append(t)
                print(f"{t:7.2f}s", end="  ", flush=True)
            print(f"  median={np.median(times):.2f}s")
            r[key] = times
        if HAS_IGBLASTP:
            times = []
            print(f"  GRACER-igblastp+germline (ncpu={ncpu}): ", end="", flush=True)
            for _ in range(repeats):
                t = time_gracer_igblastp(plain, ncpu, restrict)
                times.append(t)
                print(f"{t:7.2f}s", end="  ", flush=True)
            print(f"  median={np.median(times):.2f}s")
            r["gracer_igblastp"] = times
        results[count] = r
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    parser.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=os.cpu_count())
    parser.add_argument("--backends", nargs="+", default=["hmmer", "profile_nw"],
                        choices=["hmmer", "profile_nw"])
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    all_seqs = load_all_sequences(args.dataset)
    print(f"  {len(all_seqs):,} sequences available")

    results = run(args.dataset, args.counts, args.repeats, args.ncpu, args.backends)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"germline_gracer_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")


if __name__ == "__main__":
    main()
