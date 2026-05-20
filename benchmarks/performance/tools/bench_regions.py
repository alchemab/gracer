"""
End-to-end region annotation timing benchmark.

Measures wall-clock time from raw sequences → CDR/FWR strings for each tool.
ANARCI is excluded (no region extraction API).
ANARCI-II is opt-in via --anarcii (very slow on CPU).

Usage:
    python bench_regions.py --dataset oas_heavy --counts 50000 --ncpu 10
    python bench_regions.py --dataset oas_heavy --counts 1000 10000 50000 --anarcii
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    DATASETS, SCHEME, chain_restrict, load_all_sequences,
    region_from_pos_aa, sample_sequences,
)

import numpy as np

RESULTS_DIR = Path(__file__).parent.parent / "results"


# ── GRACER ────────────────────────────────────────────────────────────────────

try:
    from gracer import run_gracer as _run_gracer
    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

HAS_IGBLASTP = shutil.which("igblastp") is not None


def _extract_all_regions(results) -> None:
    for r in results:
        for d in r.domains:
            d._regions()


def time_gracer(seqs: list[str], ncpu: int, backend: str, restrict) -> float:
    t0 = time.perf_counter()
    results = _run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                          restrict=restrict, species=["Homo sapiens"])
    _extract_all_regions(results)
    return time.perf_counter() - t0


def time_gracer_igblastp(seqs: list[str], ncpu: int, restrict) -> float:
    t0 = time.perf_counter()
    results = _run_gracer(seqs, igblastp=True, ncpu=ncpu,
                          restrict=restrict, species=["Homo sapiens"])
    _extract_all_regions(results)
    return time.perf_counter() - t0


# ── antpack ───────────────────────────────────────────────────────────────────

try:
    from antpack import SingleChainAnnotator as _SCA
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)


def time_antpack(seqs: list[str], chains: list[str]) -> float:
    sc = _SCA(chains, scheme=SCHEME)
    t0 = time.perf_counter()
    batch = sc.analyze_seqs(seqs)
    for result_tuple, seq in zip(batch, seqs):
        positions, _pident, _chain_type, err = result_tuple
        if not err and positions:
            pairs = [(pos, aa) for pos, aa in zip(positions, seq) if pos != "-"]
            region_from_pos_aa(pairs)
    return time.perf_counter() - t0


# ── immunum ───────────────────────────────────────────────────────────────────

try:
    import immunum as _immunum
    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False
    print("WARNING: immunum not installed; skipping", file=sys.stderr)


def time_immunum(seqs: list[str], chains: list[str]) -> float:
    ann = _immunum.Annotator(chains=chains, scheme=SCHEME)
    t0 = time.perf_counter()
    for seq in seqs:
        r = ann.number(seq)
        if r and not getattr(r, "error", None) and getattr(r, "numbering", None):
            region_from_pos_aa(list(r.numbering.items()))
    return time.perf_counter() - t0


# ── ANARCI-II ─────────────────────────────────────────────────────────────────

try:
    from anarcii import Anarcii as _Anarcii
    HAS_ANARCII = True
except ImportError:
    HAS_ANARCII = False


def time_anarcii(seqs: list[str]) -> float:
    model = _Anarcii(seq_type="antibody")
    width = len(str(len(seqs)))
    t0 = time.perf_counter()
    results = model.number(seqs)
    for i in range(len(seqs)):
        key = f"Sequence {i + 1:0{width}d}"
        r = results.get(key)
        if r and not r.get("error") and r.get("numbering"):
            pairs = [(pos, aa) for (pos, _ins), aa in r["numbering"] if aa != "-"]
            region_from_pos_aa(pairs)
    return time.perf_counter() - t0


# ── Benchmark runner ──────────────────────────────────────────────────────────

def _run_tool(label: str, fn, repeats: int) -> list[float]:
    times = []
    print(f"  {label}: ", end="", flush=True)
    for _ in range(repeats):
        t = fn()
        times.append(t)
        print(f"{t:7.2f}s", end="  ", flush=True)
    print(f"  median={np.median(times):.2f}s")
    return times


def run(dataset: str, counts: list[int], repeats: int, ncpu: int,
        backends: list[str] | None = None,
        include_anarcii: bool = False) -> dict[int, dict[str, list[float]]]:
    if backends is None:
        backends = ["hmmer", "profile_nw"]

    restrict = chain_restrict(dataset)
    all_seqs = load_all_sequences(dataset)
    results: dict[int, dict[str, list[float]]] = {}

    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue

        plain, _ = sample_sequences(all_seqs, count)
        r: dict[str, list[float]] = {}

        # GRACER
        if HAS_GRACER:
            if "profile_nw" in backends:
                time_gracer(plain[:min(100, len(plain))], ncpu, "profile_nw",
                            restrict["gracer"])
            for backend in backends:
                key = f"gracer_{backend.replace('-', '_')}"
                label = f"GRACER-{backend} (ncpu={ncpu})"
                r[key] = _run_tool(label, lambda b=backend: time_gracer(
                    plain, ncpu, b, restrict["gracer"]), repeats)
            if HAS_IGBLASTP:
                r["gracer_igblastp"] = _run_tool(
                    f"GRACER-igblastp (ncpu={ncpu})",
                    lambda: time_gracer_igblastp(plain, ncpu, restrict["gracer"]),
                    repeats)

        # antpack
        if HAS_ANTPACK:
            chains = restrict["antpack_immunum"]
            r["antpack"] = _run_tool(
                "antpack", lambda: time_antpack(plain, chains), repeats)

        # immunum
        if HAS_IMMUNUM:
            chains = restrict["antpack_immunum"]
            r["immunum"] = _run_tool(
                "immunum", lambda: time_immunum(plain, chains), repeats)

        # ANARCI-II (opt-in)
        if include_anarcii and HAS_ANARCII:
            r["anarcii"] = _run_tool(
                "ANARCI-II", lambda: time_anarcii(plain), repeats)
        elif include_anarcii and not HAS_ANARCII:
            print("  WARNING: anarcii not installed; skipping", file=sys.stderr)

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
    parser.add_argument("--anarcii", action="store_true",
                        help="Include ANARCI-II (very slow on CPU)")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    all_seqs = load_all_sequences(args.dataset)
    print(f"  {len(all_seqs):,} sequences available")

    results = run(args.dataset, args.counts, args.repeats, args.ncpu,
                  args.backends, include_anarcii=args.anarcii)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"regions_{args.dataset}.json"
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")


if __name__ == "__main__":
    main()
