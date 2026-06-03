"""
Partial-sequence analysis: biological correctness of CDR3 annotation.

Reads per-tool CSVs from compare.py and answers:
  "For sequences that look incomplete (no/short FWR4), which tool's behaviour
   is most biologically meaningful?"

Key insight: a real antibody sequence ends in a conserved FWR4 (WG..G motif).
OAS bulk data contains sequencing reads that may be 5'-truncated or 3'-truncated.
A tool that annotates CDR3 on a 3'-truncated sequence is likely returning a
sequencing artefact — far worse than returning null (which you can filter).

Outputs (to results/plots/):
  partial_cdr3_null_rate_{dataset}.png   — CDR3 null rate: complete vs partial sequences
  partial_cdr3_length_{dataset}.png      — CDR3 length distribution split by completeness
  partial_fpr_{dataset}.png             — "false positive" risk: CDR3 assigned on incomplete seqs

Usage:
    conda run -n better_anarci python qualitative/analyze_partial.py
    conda run -n better_anarci python qualitative/analyze_partial.py --datasets oas_heavy --n 50000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, REGION_COLS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR  = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"

# Exclude antpack — it's a poor comparator for partial sequences
TOOL_ORDER = ["anarci", "anarcii", "gracer_hmmer", "gracer_nw", "immunum"]

TOOL_LABELS = {
    "anarci":       "ANARCI",
    "anarcii":      "ANARCI-II",
    "gracer_hmmer": "GRACER\nHMMER",
    "gracer_nw":    "GRACER\nNW",
    "immunum":      "immunum",
}

PALETTE = {
    "anarci":       "#E65100",
    "anarcii":      "#7B1FA2",
    "gracer_hmmer": "#1565C0",
    "gracer_nw":    "#42A5F5",
    "immunum":      "#2E7D32",
}

# FWR4 is considered "present" if the tool assigned at least this many aa
FWR4_MIN_LEN = 3

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})


def load_tool_data(dataset: str, data_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for tool in TOOL_ORDER:
        path = data_dir / f"{tool}_{dataset}.csv"
        if path.exists():
            frames[tool] = pd.read_csv(path)
    return frames


def is_complete(df: pd.DataFrame) -> pd.Series:
    """True where the tool assigned a non-trivial FWR4 (sequence looks complete)."""
    fwr4 = df["fwr4_aa"].fillna("")
    return fwr4.str.len() >= FWR4_MIN_LEN


def classify_sequences(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """
    A sequence is 'partial' (likely 3'-truncated) if NONE of the tools assigned FWR4.
    Use a majority vote across tools so single-tool quirks don't drive classification.
    """
    if not frames:
        return pd.Series(dtype=bool)
    # Build a DataFrame of fwr4 presence per tool
    presence = pd.DataFrame({
        tool: is_complete(df).values
        for tool, df in frames.items()
    })
    # Partial = fewer than half the tools see FWR4
    frac = presence.mean(axis=1)
    return frac < 0.5   # True means partial/incomplete


# ── Figure 1: CDR3 null rate for complete vs partial sequences ────────────────

def plot_null_rate(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    partial = classify_sequences(frames)
    complete = ~partial

    tools = [t for t in TOOL_ORDER if t in frames]
    x = np.arange(len(tools))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(5, len(tools) * 1.3), 5))

    null_complete = []
    null_partial  = []
    for tool in tools:
        df = frames[tool]
        cdr3_null = df["cdr3_aa"].isna()
        n_complete = complete.sum()
        n_partial  = partial.sum()
        null_complete.append(cdr3_null[complete].mean() * 100 if n_complete else 0.0)
        null_partial.append( cdr3_null[partial].mean()  * 100 if n_partial  else 0.0)

    bars_c = ax.bar(x - width/2, null_complete, width, label="Complete (has FWR4)",
                    color=[PALETTE[t] for t in tools], alpha=0.9)
    bars_p = ax.bar(x + width/2, null_partial,  width, label="Partial (no FWR4)",
                    color=[PALETTE[t] for t in tools], alpha=0.45, hatch="//")
    ax.bar_label(bars_c, fmt="%.1f%%", padding=2, fontsize=7)
    ax.bar_label(bars_p, fmt="%.1f%%", padding=2, fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([TOOL_LABELS[t] for t in tools], fontsize=9)
    ax.set_ylabel("CDR3 null rate (%)")
    ax.set_title(f"CDR3 null rate: complete vs partial sequences\n{dataset}  "
                 f"(complete={complete.sum():,}, partial={partial.sum():,})",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    out = out_dir / f"partial_cdr3_null_rate_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  CDR3 null rate → {out}")


# ── Figure 2: CDR3 length distribution split by completeness ──────────────────

def plot_cdr3_length_by_completeness(
    frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path
):
    partial = classify_sequences(frames)
    complete = ~partial

    tools = [t for t in TOOL_ORDER if t in frames]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle(f"CDR3 length by sequence completeness — {dataset}", fontsize=11, fontweight="bold")

    for ax, mask, label in [(axes[0], complete, "Complete (has FWR4)"),
                             (axes[1], partial,  "Partial  (no FWR4)")]:
        data, labels_v, colors_v = [], [], []
        for tool in tools:
            lengths = frames[tool].loc[mask, "cdr3_aa"].dropna().str.len()
            if len(lengths) < 2:
                continue
            data.append(lengths.values)
            labels_v.append(TOOL_LABELS[tool])
            colors_v.append(PALETTE[tool])

        if data:
            parts = ax.violinplot(data, positions=range(len(data)), showmedians=True, widths=0.7)
            for body, color in zip(parts["bodies"], colors_v):
                body.set_facecolor(color)
                body.set_alpha(0.7)
            parts["cmedians"].set_color("white")
            parts["cmedians"].set_linewidth(2)
            for key in ("cbars", "cmins", "cmaxes"):
                parts[key].set_linewidth(1)

        ax.set_xticks(range(len(labels_v)))
        ax.set_xticklabels(labels_v, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("CDR3 length (aa)" if ax is axes[0] else "")
        ax.set_title(label, fontsize=10)

    plt.tight_layout()
    out = out_dir / f"partial_cdr3_length_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  CDR3 by completeness → {out}")


# ── Figure 3: False-positive risk — CDR3 assigned on partial sequences ────────

def plot_false_positive_risk(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    """
    'False positive CDR3 risk': fraction of partial sequences where the tool
    still annotates a CDR3. These are the sequences most likely to be
    sequencing artefacts — a CDR3 call here is biologically suspect.
    Higher = worse (more artefacts in your data if you don't filter).
    """
    partial = classify_sequences(frames)
    n_partial = partial.sum()
    if n_partial == 0:
        print(f"  No partial sequences detected for {dataset}, skipping FP risk plot")
        return

    tools = [t for t in TOOL_ORDER if t in frames]
    fp_rates = []
    for tool in tools:
        df = frames[tool]
        cdr3_present = df["cdr3_aa"].notna()
        fp_rates.append(cdr3_present[partial].mean() * 100)

    fig, ax = plt.subplots(figsize=(max(5, len(tools) * 1.2), 5))
    colors = [PALETTE[t] for t in tools]
    bars = ax.bar(range(len(tools)), fp_rates, color=colors, alpha=0.85, width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(tools)))
    ax.set_xticklabels([TOOL_LABELS[t] for t in tools], fontsize=9)
    ax.set_ylabel("CDR3 annotated on partial seqs (%)")
    ax.set_ylim(0, 108)
    ax.set_title(
        f"CDR3 'false positive' risk on partial sequences — {dataset}\n"
        f"(n={n_partial:,} seqs with no FWR4; lower = safer / fewer artefacts)",
        fontsize=11, fontweight="bold")
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    plt.tight_layout()
    out = out_dir / f"partial_fpr_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  FP risk → {out}")


# ── Figure 4: CDR length comparison across all CDRs (overview) ───────────────

def plot_cdr_length_overview(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    """Violin plots for CDR1/2/3 side by side, without antpack."""
    tools  = [t for t in TOOL_ORDER if t in frames]
    cdrs   = ["cdr1_aa", "cdr2_aa", "cdr3_aa"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    fig.suptitle(f"CDR length distributions (OAS bulk, no antpack) — {dataset}",
                 fontsize=11, fontweight="bold")

    for ax, cdr in zip(axes, cdrs):
        data, labels_v, colors_v = [], [], []
        for tool in tools:
            lengths = frames[tool][cdr].dropna().str.len()
            if len(lengths) < 2:
                continue
            data.append(lengths.values)
            labels_v.append(TOOL_LABELS[tool])
            colors_v.append(PALETTE[tool])

        if data:
            parts = ax.violinplot(data, positions=range(len(data)), showmedians=True, widths=0.7)
            for body, color in zip(parts["bodies"], colors_v):
                body.set_facecolor(color)
                body.set_alpha(0.7)
            parts["cmedians"].set_color("white")
            parts["cmedians"].set_linewidth(2)
            for key in ("cbars", "cmins", "cmaxes"):
                parts[key].set_linewidth(1)

        ax.set_xticks(range(len(labels_v)))
        ax.set_xticklabels(labels_v, fontsize=9)
        ax.set_ylabel("Length (aa)" if ax is axes[0] else "")
        ax.set_title(cdr.replace("_aa", "").upper())

    plt.tight_layout()
    out = out_dir / f"cdr_lengths_noantpack_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  CDR overview → {out}")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(frames: dict[str, pd.DataFrame], dataset: str):
    partial = classify_sequences(frames)
    complete = ~partial
    n_total    = len(partial)
    n_complete = complete.sum()
    n_partial  = partial.sum()

    print(f"\n  Dataset: {dataset}  (n={n_total:,})")
    print(f"  Complete (FWR4 present, majority vote): {n_complete:,} ({n_complete/n_total*100:.1f}%)")
    print(f"  Partial  (no FWR4, majority vote):      {n_partial:,}  ({n_partial/n_total*100:.1f}%)")
    print()

    header = f"  {'Tool':<18} {'CDR3 null (all)':>16} {'CDR3 null (complete)':>21} {'CDR3 on partial (FPR)':>22}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for tool in TOOL_ORDER:
        if tool not in frames:
            continue
        df = frames[tool]
        cdr3_null = df["cdr3_aa"].isna()
        null_all      = cdr3_null.mean() * 100
        null_complete = cdr3_null[complete].mean() * 100 if n_complete else float("nan")
        fpr           = (~cdr3_null[partial]).mean() * 100 if n_partial else float("nan")
        print(f"  {TOOL_LABELS[tool].replace(chr(10),' '):<18} {null_all:>14.1f}%  "
              f"{null_complete:>19.1f}%  {fpr:>21.1f}%")
    print()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+",
                        default=["oas_heavy", "oas_kappa", "oas_lambda"],
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outdir", type=Path, default=PLOTS_DIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        frames = load_tool_data(dataset, args.data_dir)
        if not frames:
            print(f"  No data in {args.data_dir} for '{dataset}'")
            continue
        print(f"  Tools: {list(frames)}")

        print_summary(frames, dataset)
        plot_null_rate(frames, dataset, args.outdir)
        plot_cdr3_length_by_completeness(frames, dataset, args.outdir)
        plot_false_positive_risk(frames, dataset, args.outdir)
        plot_cdr_length_overview(frames, dataset, args.outdir)

    print("\nDone.")


if __name__ == "__main__":
    main()
