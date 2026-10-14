"""
Merge per-tool JSON results and produce a combined comparison plot.

Also the single source of tool colours and labels: memory.py draws its
figure with ``colours_for`` / ``label_for`` from here, so a tool looks the same
in every plot.

Usage:
    python benchmarks/performance/plot.py --dataset oas_heavy
    python benchmarks/performance/plot.py --dataset oas_heavy --kind germline
    python benchmarks/performance/plot.py --dataset oas_heavy --kind regions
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

# One entry per result key any bench_*.py script writes. Keys differ by
# command (antpack is "antpack_batch" in speed, "antpack_germline" in
# germline, "antpack" in regions) but share a tool colour.
# GRACER is drawn in the two strongest slots of a CVD-validated categorical
# palette (blue, orange) and every comparator in neutral grey, so GRACER reads
# first in every figure; comparators stay identifiable by marker and legend
# (STYLE below), never by colour alone.
PALETTE = {
    "gracer_hmmer":          "#2a78d6",
    "gracer_hmmer_germline": "#2a78d6",
    "gracer_nw":             "#eb6834",
    "gracer_nw_germline":    "#eb6834",
    "gracer_igblastp":       "#86b6ef",
    "anarci":                "#3d3d3a",
    "anarci_germline":       "#3d3d3a",
    "anarci_1cpu":           "#a3a29c",
    "anarcii":               "#5c5b57",
    "antpack_batch":         "#7a7974",
    "antpack_germline":      "#7a7974",
    "antpack":               "#7a7974",
    "immunum_polars":        "#a3a29c",
    "immunum_polars_streaming": "#a3a29c",
    "immunum":               "#a3a29c",
}

# Line-plot styling per tool family: GRACER solid, thick and on top;
# comparators dashed and thinner, each with its own marker.
_COMPARATOR_MARKERS = {"anarci": "s", "anarcii": "^", "antpack": "D", "immunum": "v"}


def _base_key(key: str) -> str | None:
    """The PALETTE key a variant such as ``gracer_nw_annotate`` extends."""
    return max((k for k in PALETTE if key.startswith(k + "_")), key=len, default=None)


def style_for(key: str) -> dict:
    """matplotlib line kwargs for ``key`` (colour is applied separately).

    A GRACER variant (``gracer_hmmer_annotate``) keeps its backend's colour
    but is drawn dotted with hollow markers, so it reads as the same backend.
    """
    if key.startswith("gracer"):
        if key not in PALETTE and _base_key(key):
            return {"linewidth": 1.8, "linestyle": ":", "marker": "o",
                    "markersize": 6, "markerfacecolor": "white", "zorder": 3}
        return {"linewidth": 2.5, "linestyle": "-", "marker": "o",
                "markersize": 6, "zorder": 4}
    family = next((f for f in _COMPARATOR_MARKERS if key.startswith(f)), None)
    style = {"linewidth": 1.5, "linestyle": "--",
             "marker": _COMPARATOR_MARKERS.get(family, "x"),
             "markersize": 5, "zorder": 2}
    if key.endswith("_streaming"):
        # Same tool run another way: its own colour and marker, drawn dotted
        # and hollow so the two modes read as one tool.
        style.update(linestyle=":", markerfacecolor="white")
    return style


LABELS = {
    "gracer_hmmer":          "GRACER\nHMMER",
    "gracer_hmmer_germline": "GRACER\nHMMER",
    "gracer_nw":             "GRACER\nNW",
    "gracer_nw_germline":    "GRACER\nNW",
    "gracer_igblastp":       "GRACER\nigblastp",
    "anarci":                "ANARCI",
    "anarci_germline":       "ANARCI",
    "anarci_1cpu":           "ANARCI\n(ncpu=1)",
    "anarcii":               "ANARCII",
    "antpack_batch":         "AntPack",
    "antpack_germline":      "AntPack",
    "antpack":               "AntPack",
    "immunum_polars":        "immunum",
    "immunum_polars_streaming": "immunum\n(streaming)",
    "immunum":               "immunum",
}

KEY_ORDER = [
    "anarci", "anarci_germline", "anarci_1cpu", "anarcii",
    "gracer_hmmer", "gracer_hmmer_germline", "gracer_nw", "gracer_nw_germline",
    "gracer_igblastp",
    "antpack_batch", "antpack_germline", "antpack",
    "immunum_polars", "immunum_polars_streaming", "immunum",
]

# Colours for keys outside PALETTE — the opt-in variants such as
# gracer_hmmer_stream or gracer_nw_chothia, which are recorded and must
# still be drawn rather than silently filtered out.
_EXTRA_COLOURS = ["#6D4C41", "#546E7A", "#C0CA33", "#8E24AA", "#00ACC1", "#F4511E"]

# kind -> result file patterns. speed/germline write one file per tool;
# regions writes every tool into one file.
_RESULT_FILES = {
    "speed": [f"speed_{tool}_{{dataset}}.json"
              for tool in ("gracer", "anarci", "anarcii", "antpack", "immunum")],
    "germline": [f"germline_{tool}_{{dataset}}.json"
                 for tool in ("gracer", "anarci", "antpack")],
    "regions": ["regions_{dataset}.json"],
}

_TITLES = {
    "speed": "Numbering speed",
    "germline": "Germline assignment speed",
    "regions": "Region annotation speed",
}


def ordered_keys(keys, preferred: list[str] = KEY_ORDER) -> list[str]:
    """``keys`` in ``preferred`` order, then any unlisted keys sorted."""
    keys = set(keys)
    return [k for k in preferred if k in keys] + sorted(keys - set(preferred))


def colours_for(keys: list[str]) -> dict[str, str]:
    """Colour per key: PALETTE, a variant's base-tool colour, then
    _EXTRA_COLOURS for keys with no known base."""
    out = {}
    extras = []
    for k in keys:
        base = k if k in PALETTE else _base_key(k)
        if base:
            out[k] = PALETTE[base]
        else:
            extras.append(k)
    out.update({k: _EXTRA_COLOURS[i % len(_EXTRA_COLOURS)] for i, k in enumerate(extras)})
    return out


def label_for(key: str) -> str:
    """LABELS entry, or for a variant key (gracer_hmmer_stream,
    gracer_nw_annotate_chothia) its base tool's label plus the suffix."""
    if key in LABELS:
        return LABELS[key]
    base = max((k for k in LABELS if key.startswith(k + "_")), key=len, default=None)
    if base is None:
        return key
    return f"{LABELS[base]}\n{key[len(base) + 1:].replace('_', ' ')}"


def load_results(dataset: str, results_dir: Path,
                 kind: str = "speed") -> dict[int, dict[str, list[float]]]:
    merged: dict[int, dict[str, list[float]]] = {}
    for pattern in _RESULT_FILES[kind]:
        path = results_dir / pattern.format(dataset=dataset)
        if not path.exists():
            continue
        with open(path) as fh:
            data = json.load(fh)
        for count_str, r in data.items():
            merged.setdefault(int(count_str), {}).update(r)
    return merged


def plot_results(results: dict, dataset: str, out_dir: Path, ncpu: int | None = None,
                 kind: str = "speed") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = sorted(results.keys())
    present = ordered_keys({k for c in counts for k in results[c]})
    colour = colours_for(present)

    fig, axes = plt.subplots(1, len(counts), figsize=(5 * len(counts), 6), sharey=False)
    if len(counts) == 1:
        axes = [axes]

    ncpu_str = f"ncpu={ncpu}" if ncpu else "parallel"
    fig.suptitle(
        f"{_TITLES[kind]} — {dataset} — IMGT  ({ncpu_str})",
        fontsize=11, fontweight="bold", y=1.03,
    )

    for ax, count in zip(axes, counts):
        data_here = results[count]
        keys = [k for k in present if k in data_here]
        data = [data_here[k] for k in keys]
        colors = [colour[k] for k in keys]
        labels = [label_for(k) for k in keys]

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
    out = out_dir / f"{kind}_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out}")


def replot(kind: str, dataset: str, results_dir: Path, ncpu: int | None = None) -> bool:
    """Plot whatever is recorded for ``kind``; False when nothing is."""
    results = load_results(dataset, results_dir, kind)
    if not results:
        return False
    plot_results(results, dataset, results_dir, ncpu=ncpu, kind=kind)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--kind", default="speed", choices=list(_RESULT_FILES))
    parser.add_argument("--ncpu", type=int, default=None)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if not replot(args.kind, args.dataset, args.outdir, ncpu=args.ncpu):
        print(f"No {args.kind} result JSON in {args.outdir} for dataset {args.dataset!r}")
        sys.exit(1)


if __name__ == "__main__":
    main()
