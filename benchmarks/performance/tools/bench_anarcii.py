"""ANARCI-II timing wrapper and standalone benchmark."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import DATASETS, load_all_sequences, sample_sequences

import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"

try:
    from anarcii import Anarcii as _Anarcii
    HAS_ANARCII = True
except ImportError:
    HAS_ANARCII = False
    print("WARNING: anarcii not installed; skipping", file=sys.stderr)

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = _Anarcii(seq_type="antibody")
    return _model


def time_anarcii(seqs: list[str]) -> float:
    model = _get_model()
    t0 = time.perf_counter()
    model.number(seqs)
    return time.perf_counter() - t0


def run(dataset: str, counts: list[int], repeats: int) -> dict[int, dict[str, list[float]]]:
    if not HAS_ANARCII:
        return {}
    all_seqs = load_all_sequences(dataset)
    results: dict[int, dict[str, list[float]]] = {}
    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue
        plain, _ = sample_sequences(all_seqs, count)
        times = []
        print(f"  ANARCI-II (CPU): ", end="", flush=True)
        for _ in range(repeats):
            t = time_anarcii(plain)
            times.append(t)
            print(f"{t:7.2f}s", end="  ", flush=True)
        print(f"  median={np.median(times):.2f}s")
        results[count] = {"anarcii": times}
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
    out = args.outdir / f"speed_anarcii_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")


if __name__ == "__main__":
    main()
