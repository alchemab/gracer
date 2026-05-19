"""
Merge per-tool JSON results and produce a combined comparison plot.

Usage:
    python benchmarks/performance/plot.py --dataset oas_heavy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"

PALETTE = {
    "gracer_hmmer":      "#1565C0",
    "gracer_profile_nw": "#42A5F5",
    "anarci":            "#E65100",
    "anarcii":           "#7B1FA2",
    "immunum_polars":    "#2E7D32",
    "antpack_batch":     "#AD1457",
}

LABELS = {
    "gracer_hmmer":      "GRACER\nHMMER",
    "gracer_profile_nw": "GRACER\nNW",
    "anarci":            "ANARCI",
    "anarcii":           "ANARCI-II",
    "immunum_polars":    "immunum",
    "antpack_batch":     "antpack",
}

KEY_ORDER = [
    "anarci", "anarcii",
    "gracer_hmmer", "gracer_profile_nw",
    "antpack_batch", "immunum_polars",
]

# Maps tool name → JSON file stem
_TOOL_FILES = {
    "gracer":   "speed_gracer_{dataset}.json",
    "anarci":   "speed_anarci_{dataset}.json",
    "anarcii":  "speed_anarcii_{dataset}.json",
    "antpack":  "speed_antpack_{dataset}.json",
    "immunum":  "speed_immunum_{dataset}.json",
}


def load_results(dataset: str, results_dir: Path) -> dict[int, dict[str, list[float]]]:
    merged: dict[int, dict[str, list[float]]] = {}
    for tool, pattern in _TOOL_FILES.items():
        path = results_dir / pattern.format(dataset=dataset)
        if not path.exists():
            continue
        with open(path) as fh:
            data = json.load(fh)
        for count_str, r in data.items():
            count = int(count_str)
            merged.setdefault(count, {}).update(r)
    return merged


def plot_results(results: dict, dataset: str, out_dir: Path, ncpu: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = sorted(results.keys())
    present = [k for k in KEY_ORDER if any(k in results[c] for c in counts)]

    fig, axes = plt.subplots(1, len(counts), figsize=(5 * len(counts), 6), sharey=False)
    if len(counts) == 1:
        axes = [axes]

    ncpu_str = f"ncpu={ncpu}" if ncpu else "parallel"
    fig.suptitle(
        f"Numbering speed — {dataset} — IMGT  ({ncpu_str})",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--ncpu", type=int, default=None)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    results = load_results(args.dataset, args.outdir)
    if not results:
        print(f"No result JSON files found in {args.outdir} for dataset {args.dataset!r}")
        sys.exit(1)

    plot_results(results, args.dataset, args.outdir, ncpu=args.ncpu)


if __name__ == "__main__":
    main()
