"""
§3.4 figure — FR4 length distribution per tool on the 2,178 adapter-contaminated
OAS heavy-chain reads (main-text consensus flag) and on the clean unflagged
subset. The QC threshold (FR4 ≥ 8 aa) that generates the false-positive pass
rate in Table 7 is marked; the panel-A distribution shows the mechanism
directly: immunum and ANARCI-II confidently emit near-canonical 11-aa FR4s
into adapter sequence, while GRACER and ANARCI truncate at 0–4 aa.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_adapter_fr4_lengths.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR   = RESULTS_DIR / "plots"

CSV_PATH = RESULTS_DIR / "adapter_analysis_oas_heavy.csv"

# Tool order matches Table 7 (most-aggressive first, most-conservative last)
TOOLS = [
    ("anarcii",      "ANARCI-II",    "#7B1FA2"),
    ("immunum",      "immunum",      "#2E7D32"),
    ("anarci",       "ANARCI",       "#E65100"),
    ("gracer_hmmer", "GRACER-HMMER", "#1565C0"),
    ("gracer_nw",    "GRACER-NW",    "#42A5F5"),
]

QC_THRESHOLD = 8


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    flagged   = df[df["adapter_contaminated"]]
    unflagged = df[~df["adapter_contaminated"]]
    print(f"  flagged={len(flagged):,}  unflagged={len(unflagged):,}")

    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.size":         10,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "axes.grid.axis":    "y",
        "grid.alpha":        0.35,
        "grid.linestyle":    "--",
    })

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for ax, (label_suffix, subset) in zip(
        axes,
        [(f"Flagged reads (n={len(flagged):,})", flagged),
         (f"Unflagged reads (n={len(unflagged):,})", unflagged)],
    ):
        # Common integer bins covering all tools
        all_lens = []
        for tool, _, _ in TOOLS:
            all_lens.extend(subset[f"{tool}_fwr4_len"].fillna(0).astype(int).tolist())
        max_len = min(max(all_lens) if all_lens else 0, 15)
        min_len = 0
        centers = np.arange(min_len, max_len + 1)

        n_tools = len(TOOLS)
        width = 0.8 / n_tools
        for i, (tool, label, color) in enumerate(TOOLS):
            vals = subset[f"{tool}_fwr4_len"].fillna(0).astype(int)
            counts = np.array([(vals == c).sum() for c in centers])
            pct = counts / counts.sum() * 100 if counts.sum() else counts
            offset = (i - (n_tools - 1) / 2) * width
            ax.bar(centers + offset, pct, width=width * 0.9,
                   color=color, alpha=0.85, label=label)

        ax.axvline(QC_THRESHOLD - 0.5, color="black", linestyle="--",
                   linewidth=1, alpha=0.6,
                   label=f"QC threshold (FR4 ≥ {QC_THRESHOLD} aa)")
        ax.set_xlabel("FR4 length (aa)")
        ax.set_ylabel("% of reads in subset")
        ax.set_title(label_suffix, fontweight="bold")
        ax.set_xticks(centers[::2])
        ax.set_xlim(min_len - 0.5, max_len + 0.5)

    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    plt.tight_layout()

    out = PLOTS_DIR / "adapter_fr4_length_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  §3.4 figure → {out}")


if __name__ == "__main__":
    main()
