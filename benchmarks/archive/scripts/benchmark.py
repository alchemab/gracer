#!/usr/bin/env python3
"""
Benchmark AirrNARCI vs ANARCI vs immunum vs antpack across different sequence counts.

Usage:
    python benchmark.py [--counts 1000 10000 100000] [--repeats 5] [--ncpu N]

Run inside the better_anarci conda environment:
    conda run -n better_anarci python benchmark/benchmark.py
"""

import argparse
import contextlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from airrnarci import run_airrnarci

    HAS_AIRRNARCI = True
except ImportError:
    HAS_AIRRNARCI = False
    print("WARNING: airrnarci not installed; skipping", file=sys.stderr)

try:
    from anarci import run_anarci as _anarci_run

    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False
    print("WARNING: anarci not installed; skipping", file=sys.stderr)

try:
    import immunum as _immunum
    import immunum.polars as _imp
    import polars as _pl

    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False
    print("WARNING: immunum/polars not installed; skipping", file=sys.stderr)

try:
    from antpack import SingleChainAnnotator as _SingleChainAnnotator

    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)

BENCHMARK_DIR = Path(__file__).parent
RESULTS_DIR = BENCHMARK_DIR / "results_v2"
SCHEME = "imgt"

AA_COLS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]


def load_oas_sequences(path: Path) -> list[str]:
    """Read OAS CSV.gz, concatenate FR/CDR AA columns, deduplicate."""
    df = pd.read_csv(path, skiprows=1, usecols=AA_COLS)
    df = df.dropna()
    df["sequence_aa"] = df[AA_COLS].apply("".join, axis=1)
    df = df.drop_duplicates("sequence_aa")
    return df["sequence_aa"].tolist()


def sample_sequences(
    all_seqs: list[str], n: int, seed: int = 42
) -> tuple[list[str], list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_seqs), size=min(n, len(all_seqs)), replace=False)
    plain = [all_seqs[i] for i in idx]
    named = [(f"seq_{i}", all_seqs[i]) for i in idx]
    return plain, named


def time_airrnarci(seqs: list[str], ncpu: int, assign_germline: bool = False, backend: str = "hmmer") -> float:
    t0 = time.perf_counter()
    run_airrnarci(seqs, scheme=SCHEME, ncpu=ncpu, assign_germline=assign_germline,
                  restrict={"H"}, species=["Homo sapiens"], backend=backend)
    return time.perf_counter() - t0


@contextlib.contextmanager
def _silence_fd(fd: int = 1):
    """Redirect a file descriptor to /dev/null, affecting child processes too."""
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


def time_anarci(named_seqs: list[tuple[str, str]], ncpu: int, assign_germline: bool = False) -> float:
    t0 = time.perf_counter()
    with _silence_fd(1):
        _anarci_run(named_seqs, scheme=SCHEME, output=False, ncpu=ncpu, assign_germline=assign_germline,
                    allow={"H"}, allowed_species=["human"] if assign_germline else None)
    return time.perf_counter() - t0


def time_immunum(seqs: list[str]) -> float:
    ann = _immunum.Annotator(chains=["H"], scheme=SCHEME)
    t0 = time.perf_counter()
    for seq in seqs:
        ann.number(seq)
    return time.perf_counter() - t0


_antpack_worker_sc = None


def _antpack_worker_init() -> None:
    global _antpack_worker_sc
    from antpack import SingleChainAnnotator

    _antpack_worker_sc = SingleChainAnnotator(["H"], scheme=SCHEME)


def _antpack_analyze_one(seq: str) -> object:
    return _antpack_worker_sc.analyze_seq(seq)


def time_antpack(seqs: list[str], ncpu: int) -> float:
    sc = _SingleChainAnnotator(["H"], scheme=SCHEME)
    t0 = time.perf_counter()
    if ncpu == 1:
        for seq in seqs:
            sc.analyze_seq(seq)
    else:
        with Pool(ncpu, initializer=_antpack_worker_init) as pool:
            pool.map(_antpack_analyze_one, seqs)
    return time.perf_counter() - t0


def time_antpack_batch(seqs: list[str]) -> float:
    sc = _SingleChainAnnotator(["H"], scheme=SCHEME)
    t0 = time.perf_counter()
    sc.analyze_seqs(seqs)
    return time.perf_counter() - t0


_antpack_gl_worker_sc = None
_antpack_gl_worker_vj = None


def _antpack_gl_worker_init() -> None:
    global _antpack_gl_worker_sc, _antpack_gl_worker_vj
    from antpack import SingleChainAnnotator, VJGeneTool
    _antpack_gl_worker_sc = SingleChainAnnotator(["H"], scheme=SCHEME)
    _antpack_gl_worker_vj = VJGeneTool(scheme=SCHEME)


def _antpack_gl_one(seq: str) -> object:
    aln = _antpack_gl_worker_sc.analyze_seq(seq)
    _antpack_gl_worker_vj.assign_vj_genes(aln, seq, "human")
    return aln


def time_antpack_germline(seqs: list[str], ncpu: int) -> float:
    from antpack import VJGeneTool
    sc = _SingleChainAnnotator(["H"], scheme=SCHEME)
    vj = VJGeneTool(scheme=SCHEME)
    t0 = time.perf_counter()
    if ncpu == 1:
        for seq in seqs:
            aln = sc.analyze_seq(seq)
            vj.assign_vj_genes(aln, seq, "human")
    else:
        with Pool(ncpu, initializer=_antpack_gl_worker_init) as pool:
            pool.map(_antpack_gl_one, seqs)
    return time.perf_counter() - t0


def time_immunum_polars(seqs: list[str]) -> float:
    df = _pl.DataFrame({"sequence": seqs})
    t0 = time.perf_counter()
    df.with_columns(
        _imp.number(_pl.col("sequence"), chains=["H"], scheme=SCHEME).alias(
            "numbered"
        )
    )
    return time.perf_counter() - t0


def _time_block(label: str, fn, repeats: int, results: dict, key: str) -> None:
    times = []
    print(f"  {label}: ", end="", flush=True)
    for _ in range(repeats):
        t = fn()
        times.append(t)
        print(f"{t:7.2f}s", end="  ", flush=True)
    print(f"  median={np.median(times):.2f}s")
    results[key] = times


def run_benchmarks(
    all_seqs: list[str],
    counts: list[int],
    repeats: int,
    parallel_ncpu: int,
    assign_germline: bool = False,
) -> dict:
    results: dict[int, dict[str, list[float]]] = {}

    for count in counts:
        print(f"── {count:,} sequences ──────────────────────────────")
        plain_seqs, named_seqs = sample_sequences(all_seqs, count)
        r: dict[str, list[float]] = {}

        for ncpu, mode_label in [(1, "single"), (parallel_ncpu, "parallel")]:
            if HAS_AIRRNARCI:
                _time_block(
                    f"AirrNARCI {mode_label:8s} (ncpu={ncpu:2d})",
                    lambda n=ncpu: time_airrnarci(plain_seqs, ncpu=n, assign_germline=assign_germline),
                    repeats, r, f"airrnarci_{mode_label}",
                )
                _time_block(
                    f"AirrNARCI profile_nw {mode_label:8s} (ncpu={ncpu:2d})",
                    lambda n=ncpu: time_airrnarci(plain_seqs, ncpu=n, assign_germline=assign_germline, backend="profile_nw"),
                    repeats, r, f"airrnarci_nw_{mode_label}",
                )

            if HAS_ANARCI:
                _time_block(
                    f"ANARCI    {mode_label:8s} (ncpu={ncpu:2d})",
                    lambda n=ncpu: time_anarci(named_seqs, ncpu=n, assign_germline=assign_germline),
                    repeats, r, f"anarci_{mode_label}",
                )

            if HAS_IMMUNUM and not assign_germline and mode_label == "single":
                _time_block(
                    "immunum   single    (ncpu= 1)",
                    lambda: time_immunum(plain_seqs),
                    repeats, r, "immunum_single",
                )

            if HAS_ANTPACK:
                if assign_germline:
                    _time_block(
                        f"antpack   {mode_label:8s} (ncpu={ncpu:2d})",
                        lambda n=ncpu: time_antpack_germline(plain_seqs, ncpu=n),
                        repeats, r, f"antpack_{mode_label}",
                    )
                elif mode_label == "parallel":
                    _time_block(
                        f"antpack   {mode_label:8s} (ncpu={ncpu:2d})",
                        lambda n=ncpu: time_antpack(plain_seqs, ncpu=n),
                        repeats, r, f"antpack_{mode_label}",
                    )

        if not assign_germline:
            if HAS_IMMUNUM:
                _time_block(
                    "immunum   polars    (vectorized)",
                    lambda: time_immunum_polars(plain_seqs),
                    repeats, r, "immunum_polars",
                )
            if HAS_ANTPACK:
                _time_block(
                    "antpack   batch     (analyze_seqs)",
                    lambda: time_antpack_batch(plain_seqs),
                    repeats, r, "antpack_batch",
                )

        results[count] = r
        print()

    return results


PALETTE = {
    "airrnarci_single": "#1565C0",
    "airrnarci_parallel": "#42A5F5",
    "airrnarci_nw_single": "#0D47A1",
    "airrnarci_nw_parallel": "#90CAF9",
    "anarci_single": "#E65100",
    "anarci_parallel": "#FFAB40",
    "immunum_single": "#2E7D32",
    "immunum_polars": "#66BB6A",
    "antpack_single": "#AD1457",
    "antpack_parallel": "#F06292",
    "antpack_batch": "#AD1457",
}

DISPLAY_LABELS = {
    "airrnarci_single": "AirrNARCI",
    "airrnarci_parallel": "AirrNARCI\nparallel",
    "airrnarci_nw_single": "AirrNARCI\nNW",
    "airrnarci_nw_parallel": "AirrNARCI NW\nparallel",
    "anarci_single": "ANARCI",
    "anarci_parallel": "ANARCI\nparallel",
    "immunum_single": "immunum",
    "immunum_polars": "immunum\nvectorized",
    "antpack_single": "antpack",
    "antpack_parallel": "antpack\nparallel",
    "antpack_batch": "antpack",
}


def plot_results(
    results: dict, parallel_ncpu: int, out_dir: Path, repeats: int | None = None,
    assign_germline: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = sorted(results.keys())
    key_order = [
        "anarci_single",
        "anarci_parallel",
        "airrnarci_single",
        "airrnarci_parallel",
        "airrnarci_nw_single",
        "airrnarci_nw_parallel",
        "immunum_single",
        "immunum_polars",
        "antpack_single",
        "antpack_batch",
        "antpack_parallel",
    ]
    present_keys = [k for k in key_order if any(k in results[c] for c in counts)]

    display_labels = DISPLAY_LABELS

    if repeats is None:
        repeats = max(len(v) for c in counts for v in results[c].values())

    fig, axes = plt.subplots(1, len(counts), figsize=(8 * len(counts), 6), sharey=False)
    if len(counts) == 1:
        axes = [axes]

    gl_tag = " + germline assignment" if assign_germline else ""
    fig.suptitle(
        f"Numbering tool benchmark  —  IMGT{gl_tag}  "
        f"(parallel = {parallel_ncpu} CPUs, n={repeats} repeats)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    for ax, count in zip(axes, counts):
        count_data = results[count]
        keys_here = [k for k in present_keys if k in count_data]
        data = [count_data[k] for k in keys_here]
        colors = [PALETTE[k] for k in keys_here]
        tick_labels = [display_labels[k] for k in keys_here]

        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.55,
            medianprops=dict(color="white", linewidth=2.5),
            whiskerprops=dict(linewidth=1.3),
            capprops=dict(linewidth=1.3),
            showfliers=False,
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.82)

        rng = np.random.default_rng(42)
        for i, (d, color) in enumerate(zip(data, colors), start=1):
            jitter = rng.uniform(-0.15, 0.15, len(d))
            ax.scatter(
                np.full(len(d), i) + jitter,
                d,
                color=color,
                s=35,
                zorder=3,
                alpha=0.95,
                edgecolors="white",
                linewidths=0.6,
            )

        ax.set_title(f"{count:,} sequences", fontsize=11, pad=8)
        ax.set_ylabel("Wall-clock time (s)" if ax is axes[0] else "")
        ax.set_xticks(range(1, len(tick_labels) + 1))
        ax.set_xticklabels(tick_labels, fontsize=8.5)
        ax.set_xlim(0.4, len(tick_labels) + 0.6)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())

    plt.tight_layout()

    suffix = "_germline" if assign_germline else ""
    plot_path = out_dir / f"benchmark{suffix}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot  → {plot_path}")

    json_path = out_dir / f"benchmark{suffix}.json"
    with open(json_path, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"Data  → {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=BENCHMARK_DIR / "ERR220445_Heavy_Bulk.csv.gz",
        help="Path to OAS CSV.gz file (default: benchmark/ERR220445_Heavy_Bulk.csv.gz)",
    )
    parser.add_argument(
        "--counts",
        nargs="+",
        type=int,
        default=[1_000, 10_000, 100_000],
        metavar="N",
        help="Sequence counts to benchmark (default: 1000 10000 100000)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Timed repetitions per configuration (default: 5)",
    )
    parser.add_argument(
        "--ncpu",
        type=int,
        default=os.cpu_count(),
        help=f"CPUs for the parallel runs (default: {os.cpu_count()} = all available)",
    )
    parser.add_argument(
        "--assign-germline",
        action="store_true",
        default=False,
        help="Benchmark with germline gene assignment enabled (skips immunum)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        metavar="DIR",
        help=f"Directory for output files (default: {RESULTS_DIR})",
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Skip benchmarking; load existing results JSON and regenerate the plot",
    )
    args = parser.parse_args()

    out_dir = Path(args.outdir) if args.outdir else RESULTS_DIR

    if args.from_json:
        with open(args.from_json) as fh:
            raw = json.load(fh)
        results = {int(k): v for k, v in raw.items()}
        plot_results(results, args.ncpu, out_dir, assign_germline=args.assign_germline)
        return

    if not any([HAS_AIRRNARCI, HAS_ANARCI, HAS_IMMUNUM, HAS_ANTPACK]):
        sys.exit("No tools installed. Aborting.")

    print(f"Loading sequences from {args.data}")
    all_seqs = load_oas_sequences(args.data)
    print(f"  {len(all_seqs):,} unique sequences available\n")

    if max(args.counts) > len(all_seqs):
        sys.exit(
            f"Requested {max(args.counts):,} sequences but only {len(all_seqs):,} available."
        )

    print(f"Parallel workers : {args.ncpu}")
    print(f"Sequence counts  : {args.counts}")
    print(f"Repeats          : {args.repeats}\n")

    results = run_benchmarks(all_seqs, args.counts, args.repeats, args.ncpu, assign_germline=args.assign_germline)
    plot_results(results, args.ncpu, out_dir, repeats=args.repeats, assign_germline=args.assign_germline)


if __name__ == "__main__":
    main()
