"""
Numbering speed benchmark across tools and datasets.

Runs GRACER-hmmer, GRACER-NW, ANARCI, ANARCI-II (opt-in), immunum, and antpack
for a fair side-by-side comparison. Each tool's timing logic lives in its own
module under tools/ and can be run in isolation.

Usage (from repo root):
    conda run -n better_anarci python benchmarks/performance/speed.py
    conda run -n better_anarci python benchmarks/performance/speed.py --counts 100 --repeats 1

Run a single tool:
    conda run -n better_anarci python benchmarks/performance/tools/bench_gracer.py
    conda run -n better_anarci python benchmarks/performance/tools/bench_antpack.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, load_all_sequences

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from tools.bench_gracer import run as run_gracer, HAS_GRACER
from tools.bench_anarci import run as run_anarci, HAS_ANARCI
from tools.bench_anarcii import run as run_anarcii, HAS_ANARCII
from tools.bench_immunum import run as run_immunum, HAS_IMMUNUM
from tools.bench_antpack import run as run_antpack, HAS_ANTPACK

RESULTS_DIR = Path(__file__).parent / "results"

# ── Plotting ──────────────────────────────────────────────────────────────────

PALETTE = {
    "gracer_hmmer":    "#1565C0",
    "gracer_profile_nw": "#42A5F5",
    "anarci":          "#E65100",
    "anarcii":         "#7B1FA2",
    "immunum_polars":  "#2E7D32",
    "antpack_batch":   "#AD1457",
}

LABELS = {
    "gracer_hmmer":    "GRACER\nHMMER",
    "gracer_profile_nw": "GRACER\nNW",
    "anarci":          "ANARCI",
    "anarcii":         "ANARCI-II",
    "immunum_polars":  "immunum",
    "antpack_batch":   "antpack",
}

KEY_ORDER = [
    "anarci", "anarcii",
    "gracer_hmmer", "gracer_profile_nw",
    "antpack_batch", "immunum_polars",
]


def _merge(base: dict, extra: dict) -> dict:
    for count, r in extra.items():
        base.setdefault(count, {}).update(r)
    return base


def run_benchmarks(dataset: str, counts: list[int], repeats: int, ncpu: int,
                   include_anarcii: bool = False) -> dict[int, dict[str, list[float]]]:
    results: dict[int, dict[str, list[float]]] = {}
    if HAS_GRACER:
        _merge(results, run_gracer(dataset, counts, repeats, ncpu))
    if HAS_ANARCI:
        _merge(results, run_anarci(dataset, counts, repeats, ncpu))
    if include_anarcii and HAS_ANARCII:
        _merge(results, run_anarcii(dataset, counts, repeats))
    if HAS_IMMUNUM:
        _merge(results, run_immunum(dataset, counts, repeats))
    if HAS_ANTPACK:
        _merge(results, run_antpack(dataset, counts, repeats))
    return results


def plot_results(results: dict, dataset: str, ncpu: int, repeats: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = sorted(results.keys())
    present = [k for k in KEY_ORDER if any(k in results[c] for c in counts)]

    fig, axes = plt.subplots(1, len(counts), figsize=(5 * len(counts), 6), sharey=False)
    if len(counts) == 1:
        axes = [axes]

    fig.suptitle(
        f"Numbering speed — {dataset} — IMGT  (parallel ncpu={ncpu}, n={repeats} repeats)",
        fontsize=11, fontweight="bold", y=1.03,
    )

    for ax, count in zip(axes, counts):
        data_here = results[count]
        keys = [k for k in present if k in data_here]
        data = [data_here[k] for k in keys]
        colors = [PALETTE[k] for k in keys]
        labels = [LABELS[k] for k in keys]

        bp = ax.boxplot(
            data, patch_artist=True, widths=0.55,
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
            ax.scatter(np.full(len(d), i) + jitter, d, color=color, s=35, zorder=3,
                       alpha=0.95, edgecolors="white", linewidths=0.6)

        ax.set_title(f"{count:,} sequences", fontsize=10, pad=6)
        ax.set_ylabel("Wall-clock time (s)" if ax is axes[0] else "")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlim(0.4, len(labels) + 0.6)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())

    plt.tight_layout()
    out = out_dir / f"speed_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["oas_heavy"],
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=os.cpu_count())
    parser.add_argument("--anarcii", action="store_true", default=False,
                        help="Include ANARCI-II (very slow on CPU; off by default)")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    out_dir = args.outdir
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print(f"{'='*60}")
        all_seqs = load_all_sequences(dataset)
        print(f"  {len(all_seqs):,} sequences available")
        print(f"  ncpu={args.ncpu}, counts={args.counts}, repeats={args.repeats}\n")

        results = run_benchmarks(dataset, args.counts, args.repeats, args.ncpu,
                                 include_anarcii=args.anarcii)

        json_path = out_dir / f"speed_{dataset}.json"
        with open(json_path, "w") as fh:
            json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
        print(f"\nData → {json_path}")

        plot_results(results, dataset, args.ncpu, args.repeats, out_dir)


if __name__ == "__main__":
    main()
