"""
Figure 6 — CDR1 and CDR2 length distributions comparing GRACER-NW and ANARCI
on the subset of OAS bulk heavy-chain reads (ERR220445) with a canonical
FWR4 anchor (starts WG, ends VTVSS/VTVSL). This is the natural quality
subset for cross-tool length comparison — 5'-truncated and adapter-
contaminated reads are excluded by the FR4 canonicalness filter, so any
residual disagreement reflects genuine numbering differences.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_cdr_lengths_canonical.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"

DATASET = "oas_heavy"
TOOLS = [("gracer_nw", "GRACER-NW", "#42A5F5"),
         ("anarci",    "ANARCI",    "#E65100")]
CDRS = ["cdr1_aa", "cdr2_aa"]
CDR_LABELS = {"cdr1_aa": "CDR1", "cdr2_aa": "CDR2"}
CANONICAL_START = "WG"
CANONICAL_TAILS = ("VTVSS", "VTVSL")


def load_tool(tool: str) -> pd.DataFrame:
    return pd.read_csv(
        DATA_DIR / f"{tool}_{DATASET}.csv",
        usecols=["fwr4_aa"] + CDRS,
    )


def canonical_mask(fr4: pd.Series) -> pd.Series:
    s = fr4.fillna("").str.upper()
    return s.str.startswith(CANONICAL_START) & s.str.endswith(CANONICAL_TAILS)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load each tool and filter to canonical FR4 (tool-specific mask)
    frames = {}
    for tool, _, _ in TOOLS:
        df = load_tool(tool)
        m = canonical_mask(df["fwr4_aa"])
        frames[tool] = df[m].reset_index(drop=True)
        print(f"  {tool}: canonical-FR4 subset n={m.sum():,} / {len(df):,}")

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

    fig, axes = plt.subplots(1, len(CDRS), figsize=(11, 4.2), sharey=False)
    for ax, cdr in zip(axes, CDRS):
        # Compute integer length distribution per tool on tool-specific canonical subset
        length_series = {}
        for tool, _, _ in TOOLS:
            s = frames[tool][cdr].dropna().str.len().astype(int)
            length_series[tool] = s

        # Common bins covering both distributions
        min_len = min(s.min() for s in length_series.values())
        max_len = max(s.max() for s in length_series.values())
        bins = np.arange(min_len - 0.5, max_len + 1.5, 1)
        centers = np.arange(min_len, max_len + 1)
        n_tools = len(TOOLS)
        width = 0.35

        for i, (tool, label, color) in enumerate(TOOLS):
            counts, _ = np.histogram(length_series[tool], bins=bins)
            pct = counts / counts.sum() * 100
            offset = (i - (n_tools - 1) / 2) * width
            ax.bar(centers + offset, pct, width=width * 0.9,
                   color=color, alpha=0.85,
                   label=f"{label} (n={len(length_series[tool]):,})")

        ax.set_xlabel(f"{CDR_LABELS[cdr]} length (aa)")
        ax.set_ylabel("% of sequences" if cdr == CDRS[0] else "")
        ax.set_title(f"{CDR_LABELS[cdr]} length distribution", fontweight="bold")
        # Restrict x-axis to non-degenerate region for readability
        # (both CDRs cluster tightly; anything <3 or >20 is trivial noise)
        lengths_flat = np.concatenate([s.values for s in length_series.values()])
        p1, p99 = int(np.percentile(lengths_flat, 1)), int(np.percentile(lengths_flat, 99))
        ax.set_xlim(max(min_len, p1 - 1) - 0.5, min(max_len, p99 + 1) + 0.5)
        ax.legend(loc="upper right", frameon=False, fontsize=9)

    fig.suptitle(
        "CDR1 and CDR2 length distributions on OAS heavy-chain bulk reads with canonical FWR4\n"
        "(GRACER-NW vs ANARCI; ERR220445, sequences filtered to WG…VTVSS/L FR4 anchor per tool)",
        fontsize=11, fontweight="bold", y=1.03,
    )
    plt.tight_layout()

    out = PLOTS_DIR / "cdr_lengths_canonical_oas_heavy.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure 6 → {out}")


if __name__ == "__main__":
    main()
