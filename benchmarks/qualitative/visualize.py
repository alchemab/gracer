"""
Publication-quality visualizations for qualitative comparison.

Reads per-tool CSVs produced by compare.py and generates 4 figure types:
  1. Coverage  — % sequences successfully numbered per tool (grouped bar chart)
  2. Numbering agreement — pairwise IMGT position disagreement heatmap vs AirrNARCI-hmmer
  3. CDR length distributions — violin plots per CDR per tool
  4. V-gene concordance — % V-call agreement with AirrNARCI-hmmer per tool

All figures saved to qualitative/results/plots/.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/visualize.py
    conda run -n better_anarci python qualitative/visualize.py --datasets therasabdab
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

DATA_DIR = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"

TOOL_ORDER = [
    "anarci",
    "anarcii",
    "airrnarci_hmmer",
    "airrnarci_nw",
    "airrnarci_igblastp",
    "immunum",
    "antpack",
]

TOOL_LABELS = {
    "anarci":             "ANARCI",
    "anarcii":            "ANARCI-II",
    "airrnarci_hmmer":    "AirrNARCI\nHMMER",
    "airrnarci_nw":       "AirrNARCI\nNW",
    "airrnarci_igblastp": "AirrNARCI\nigblastp",
    "immunum":            "immunum",
    "antpack":            "antpack",
}

PALETTE = {
    "anarci":             "#E65100",
    "anarcii":            "#7B1FA2",
    "airrnarci_hmmer":    "#1565C0",
    "airrnarci_nw":       "#42A5F5",
    "airrnarci_igblastp": "#00695C",
    "immunum":            "#2E7D32",
    "antpack":            "#AD1457",
}

REFERENCE_TOOL = "airrnarci_hmmer"

# ── Plot style ────────────────────────────────────────────────────────────────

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


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_tool_data(dataset: str, data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all available tool CSVs for a dataset."""
    frames = {}
    for tool in TOOL_ORDER:
        path = data_dir / f"{tool}_{dataset}.csv"
        if path.exists():
            frames[tool] = pd.read_csv(path)
    return frames


def parse_numbering(s: str) -> dict[str, str]:
    """Parse 'pos:aa|pos:aa|...' string into {pos: aa} dict."""
    if pd.isna(s) or not s:
        return {}
    result = {}
    for token in s.split("|"):
        if ":" in token:
            pos, aa = token.split(":", 1)
            result[pos] = aa
    return result


# ── Figure 1: Coverage ────────────────────────────────────────────────────────

def plot_coverage(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    tools = [t for t in TOOL_ORDER if t in frames]
    pcts = []
    for tool in tools:
        df = frames[tool]
        pct = df["chain_type"].notna().mean() * 100
        pcts.append(pct)

    fig, ax = plt.subplots(figsize=(max(5, len(tools) * 1.1), 4))
    colors = [PALETTE[t] for t in tools]
    bars = ax.bar(range(len(tools)), pcts, color=colors, alpha=0.85, width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(tools)))
    ax.set_xticklabels([TOOL_LABELS[t] for t in tools], fontsize=9)
    ax.set_ylabel("Sequences numbered (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"Coverage — {dataset}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = out_dir / f"coverage_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Coverage → {out}")


# ── Figure 2: Numbering agreement ─────────────────────────────────────────────

def plot_numbering_agreement(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    if REFERENCE_TOOL not in frames:
        print(f"  Skipping numbering agreement: reference tool '{REFERENCE_TOOL}' not available")
        return

    ref_df = frames[REFERENCE_TOOL]
    ref_num = ref_df["numbering"].apply(parse_numbering)

    tools = [t for t in TOOL_ORDER if t in frames and t != REFERENCE_TOOL]
    disagree_pcts = []

    for tool in tools:
        tool_df = frames[tool]
        # Align on seq_id; only compare sequences numbered by both
        merged = ref_df[["seq_id", "numbering"]].merge(
            tool_df[["seq_id", "numbering"]].rename(columns={"numbering": "numbering_tool"}),
            on="seq_id", how="inner",
        )
        both_numbered = merged.dropna(subset=["numbering", "numbering_tool"])
        if len(both_numbered) == 0:
            disagree_pcts.append(np.nan)
            continue

        n_disagree = 0
        for _, row in both_numbered.iterrows():
            ref_d = parse_numbering(row["numbering"])
            tool_d = parse_numbering(row["numbering_tool"])
            common = set(ref_d) & set(tool_d)
            if common:
                diffs = sum(ref_d[p] != tool_d[p] for p in common)
                n_disagree += diffs / len(common)
        disagree_pcts.append(n_disagree / len(both_numbered) * 100)

    if not tools:
        return

    fig, ax = plt.subplots(figsize=(max(4, len(tools) * 1.1), 4))
    colors = [PALETTE[t] for t in tools]
    bars = ax.bar(range(len(tools)), disagree_pcts, color=colors, alpha=0.85, width=0.6)
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(tools)))
    ax.set_xticklabels([TOOL_LABELS[t] for t in tools], fontsize=9)
    ax.set_ylabel("Mean % positions disagreeing with AirrNARCI-HMMER")
    ax.set_title(f"Numbering agreement — {dataset}\n(vs AirrNARCI-HMMER reference, lower is better)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = out_dir / f"numbering_agreement_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Numbering agreement → {out}")


# ── Figure 3: CDR length distributions ───────────────────────────────────────

CDR_COLS = ["cdr1_aa", "cdr2_aa", "cdr3_aa"]


def plot_cdr_lengths(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    tools = [t for t in TOOL_ORDER if t in frames]
    if not tools:
        return

    fig, axes = plt.subplots(1, len(CDR_COLS), figsize=(5 * len(CDR_COLS), 5), sharey=False)
    fig.suptitle(f"CDR length distributions — {dataset}", fontsize=11, fontweight="bold")

    for ax, cdr in zip(axes, CDR_COLS):
        data = []
        labels = []
        colors = []
        for tool in tools:
            lengths = frames[tool][cdr].dropna().str.len()
            if len(lengths) == 0:
                continue
            data.append(lengths.values)
            labels.append(TOOL_LABELS[tool])
            colors.append(PALETTE[tool])

        parts = ax.violinplot(data, positions=range(len(data)), showmedians=True,
                              widths=0.7)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_alpha(0.7)
        parts["cmedians"].set_color("white")
        parts["cmedians"].set_linewidth(2)
        for key in ("cbars", "cmins", "cmaxes"):
            parts[key].set_linewidth(1)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(cdr.replace("_aa", "").upper())
        ax.set_ylabel("Length (aa)" if ax is axes[0] else "")

    plt.tight_layout()
    out = out_dir / f"cdr_lengths_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  CDR lengths → {out}")


# ── Figure 4: V-gene concordance ──────────────────────────────────────────────

def plot_vgene_concordance(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    if REFERENCE_TOOL not in frames:
        print(f"  Skipping V-gene concordance: reference tool '{REFERENCE_TOOL}' not available")
        return

    ref_df = frames[REFERENCE_TOOL][["seq_id", "v_call"]].dropna(subset=["v_call"])
    tools = [t for t in TOOL_ORDER if t in frames and t != REFERENCE_TOOL]

    concordances = []
    valid_tools = []
    for tool in tools:
        tool_df = frames[tool][["seq_id", "v_call"]].dropna(subset=["v_call"])
        merged = ref_df.merge(tool_df.rename(columns={"v_call": "v_call_tool"}),
                              on="seq_id", how="inner")
        if len(merged) == 0:
            continue
        # Compare at gene-family level (IGHV1-2*01 → IGHV1-2)
        ref_gene = merged["v_call"].str.split("*").str[0]
        tool_gene = merged["v_call_tool"].str.split("*").str[0]
        concordances.append((ref_gene == tool_gene).mean() * 100)
        valid_tools.append(tool)

    if not valid_tools:
        print(f"  Skipping V-gene concordance: no tools have v_call data")
        return

    fig, ax = plt.subplots(figsize=(max(4, len(valid_tools) * 1.1), 4))
    colors = [PALETTE[t] for t in valid_tools]
    bars = ax.bar(range(len(valid_tools)), concordances, color=colors, alpha=0.85, width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(valid_tools)))
    ax.set_xticklabels([TOOL_LABELS[t] for t in valid_tools], fontsize=9)
    ax.set_ylabel("V-gene agreement with AirrNARCI-HMMER (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"V-gene concordance — {dataset}\n(gene-family level, vs AirrNARCI-HMMER reference)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = out_dir / f"vgene_concordance_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  V-gene concordance → {out}")


# ── Combined multi-panel figure ───────────────────────────────────────────────

def plot_combined(frames: dict[str, pd.DataFrame], dataset: str, out_dir: Path):
    """4-panel publication summary figure."""
    tools = [t for t in TOOL_ORDER if t in frames]
    if not tools:
        return

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.4)

    # Panel A: Coverage
    ax_cov = fig.add_subplot(gs[0, :2])
    pcts = [frames[t]["chain_type"].notna().mean() * 100 for t in tools]
    colors = [PALETTE[t] for t in tools]
    bars = ax_cov.bar(range(len(tools)), pcts, color=colors, alpha=0.85, width=0.6)
    ax_cov.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    ax_cov.set_xticks(range(len(tools)))
    ax_cov.set_xticklabels([TOOL_LABELS[t] for t in tools], fontsize=8)
    ax_cov.set_ylabel("Sequences numbered (%)")
    ax_cov.set_ylim(0, 112)
    ax_cov.set_title("A. Coverage", fontweight="bold", loc="left")

    # Panel B: V-gene concordance
    ax_vg = fig.add_subplot(gs[0, 2:])
    if REFERENCE_TOOL in frames:
        ref_df = frames[REFERENCE_TOOL][["seq_id", "v_call"]].dropna(subset=["v_call"])
        comp_tools = [t for t in tools if t != REFERENCE_TOOL]
        conc_vals, conc_tools = [], []
        for tool in comp_tools:
            tool_df = frames[tool][["seq_id", "v_call"]].dropna(subset=["v_call"])
            merged = ref_df.merge(tool_df.rename(columns={"v_call": "v_call_tool"}),
                                  on="seq_id", how="inner")
            if len(merged) == 0:
                continue
            ref_gene = merged["v_call"].str.split("*").str[0]
            tool_gene = merged["v_call_tool"].str.split("*").str[0]
            conc_vals.append((ref_gene == tool_gene).mean() * 100)
            conc_tools.append(tool)
        if conc_tools:
            bars_vg = ax_vg.bar(range(len(conc_tools)), conc_vals,
                                color=[PALETTE[t] for t in conc_tools], alpha=0.85, width=0.6)
            ax_vg.bar_label(bars_vg, fmt="%.1f%%", padding=2, fontsize=8)
            ax_vg.set_xticks(range(len(conc_tools)))
            ax_vg.set_xticklabels([TOOL_LABELS[t] for t in conc_tools], fontsize=8)
            ax_vg.set_ylim(0, 112)
    ax_vg.set_ylabel("V-gene agreement (%)")
    ax_vg.set_title("B. V-gene concordance vs AirrNARCI-HMMER", fontweight="bold", loc="left")

    # Panel C-E: CDR length distributions
    for col_i, cdr in enumerate(CDR_COLS):
        ax = fig.add_subplot(gs[1, col_i])
        data, labels_v, colors_v = [], [], []
        for tool in tools:
            lengths = frames[tool][cdr].dropna().str.len()
            if len(lengths) == 0:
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
        ax.set_xticklabels(labels_v, fontsize=7, rotation=30, ha="right")
        ax.set_ylabel("Length (aa)" if col_i == 0 else "")
        ax.set_title(f"{'CDE'[col_i]}. {cdr.replace('_aa','').upper()} length",
                     fontweight="bold", loc="left")

    # Panel F: Numbering agreement
    ax_na = fig.add_subplot(gs[1, 3])
    if REFERENCE_TOOL in frames:
        ref_df2 = frames[REFERENCE_TOOL][["seq_id", "numbering"]]
        na_tools, na_vals = [], []
        for tool in tools:
            if tool == REFERENCE_TOOL:
                continue
            tool_df = frames[tool][["seq_id", "numbering"]].rename(
                columns={"numbering": "numbering_tool"})
            merged = ref_df2.merge(tool_df, on="seq_id", how="inner").dropna(
                subset=["numbering", "numbering_tool"])
            if len(merged) == 0:
                continue
            disagree_sum = 0
            for _, row in merged.iterrows():
                ref_d = parse_numbering(row["numbering"])
                tool_d = parse_numbering(row["numbering_tool"])
                common = set(ref_d) & set(tool_d)
                if common:
                    disagree_sum += sum(ref_d[p] != tool_d[p] for p in common) / len(common)
            na_vals.append(disagree_sum / len(merged) * 100)
            na_tools.append(tool)
        if na_tools:
            bars_na = ax_na.bar(range(len(na_tools)), na_vals,
                                color=[PALETTE[t] for t in na_tools], alpha=0.85, width=0.6)
            ax_na.bar_label(bars_na, fmt="%.2f%%", padding=2, fontsize=7)
            ax_na.set_xticks(range(len(na_tools)))
            ax_na.set_xticklabels([TOOL_LABELS[t] for t in na_tools], fontsize=7,
                                   rotation=30, ha="right")
    ax_na.set_ylabel("Mean % positions disagreeing")
    ax_na.set_title("F. Numbering disagreement", fontweight="bold", loc="left")

    fig.suptitle(f"Qualitative comparison — {dataset}", fontsize=13, fontweight="bold", y=1.01)

    out = out_dir / f"combined_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Combined → {out}")


def parse_numbering(s):
    if pd.isna(s) or not s:
        return {}
    result = {}
    for token in str(s).split("|"):
        if ":" in token:
            pos, aa = token.split(":", 1)
            result[pos] = aa
    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--outdir", type=Path, default=PLOTS_DIR)
    args = parser.parse_args()

    data_dir = args.data_dir
    args.outdir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        frames = load_tool_data(dataset, data_dir)
        if not frames:
            print(f"  No data found in {DATA_DIR} for dataset '{dataset}'")
            continue
        print(f"  Tools available: {list(frames)}")

        plot_coverage(frames, dataset, args.outdir)
        plot_numbering_agreement(frames, dataset, args.outdir)
        plot_cdr_lengths(frames, dataset, args.outdir)
        plot_vgene_concordance(frames, dataset, args.outdir)
        plot_combined(frames, dataset, args.outdir)

    print("\nDone.")


if __name__ == "__main__":
    main()
