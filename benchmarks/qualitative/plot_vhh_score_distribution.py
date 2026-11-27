"""
vhh_score distribution (not in the paper; the camel results are Supplementary Section S13) on OAS bactrian camel bulk heavy reads.

Reads GRACER-NW numbering from
    benchmarks/qualitative/results/data/gracer_nw_oas_camelid_heavy.csv
and derives vhh_score per sequence from the FR2 tetrad (same procedure as
`analyze_camelid_bulk.py`). Plots the resulting histogram with the VH /
ambiguous / VHH-likely bands shaded and the strong-VHH threshold (p ≥ 0.75)
overlaid.

Usage (from benchmarks/):
    python qualitative/plot_vhh_score_distribution.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gracer.annotation.vhh_score import compute_vhh_score  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"
INPUT_CSV = DATA_DIR / "gracer_nw_oas_camelid_heavy.csv"
OUT = PLOTS_DIR / "vhh_score_distribution_oas_camelid_heavy.png"

STRONG_VHH_THRESHOLD = 0.75


def _numbering_str_to_tuples(s):
    if pd.isna(s) or not s:
        return []
    out = []
    for tok in str(s).split("|"):
        if ":" not in tok:
            continue
        pos_str, aa = tok.split(":", 1)
        try:
            pos = int(pos_str)
        except ValueError:
            continue
        out.append(((pos, " "), aa))
    return out


def _vhh_score(row):
    if pd.isna(row["chain_type"]) or pd.isna(row["numbering"]):
        return None
    numbering = _numbering_str_to_tuples(row["numbering"])
    return compute_vhh_score(numbering, scheme="imgt", chain_type=row["chain_type"])


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df["vhh_score"] = df.apply(_vhh_score, axis=1)
    probs = df["vhh_score"].dropna().to_numpy()
    n_total = len(df)
    n_scored = len(probs)

    # Fractions are reported as a share of input (matches Supplementary Table S5 convention);
    # unscored sequences (chain_type/numbering missing) are counted in the
    # denominator but not attributed to any band.
    vh_frac = float(np.sum(probs <= 0.25) / n_total)
    amb_frac = float(np.sum((probs > 0.25) & (probs < 0.50)) / n_total)
    vhh_frac = float(np.sum(probs >= 0.50) / n_total)
    strong_frac = float(np.sum(probs >= STRONG_VHH_THRESHOLD) / n_total)

    print(f"n_total {n_total:,}  n_scored {n_scored:,}")
    print(f"  VH        (p ≤ 0.25)       {vh_frac * 100:5.2f}%")
    print(f"  ambiguous (0.25<p<0.50)    {amb_frac * 100:5.2f}%")
    print(f"  VHH-likely(p ≥ 0.50)       {vhh_frac * 100:5.2f}%")
    print(f"  strong VHH(p ≥ 0.75)       {strong_frac * 100:5.2f}%")

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    bins = np.linspace(0, 1, 51)
    ax.hist(probs, bins=bins, color="#607D8B", edgecolor="white", linewidth=0.4)

    ax.axvspan(0.00, 0.25, color="#1565C0", alpha=0.10, lw=0)
    ax.axvspan(0.25, 0.50, color="#9E9E9E", alpha=0.12, lw=0)
    ax.axvspan(0.50, 1.00, color="#AD1457", alpha=0.10, lw=0)
    ax.axvline(STRONG_VHH_THRESHOLD, color="#AD1457", linestyle="--", lw=1.2, alpha=0.85)

    ymax = ax.get_ylim()[1]
    ax.text(
        0.12, ymax * 0.90, f"VH\n{vh_frac * 100:.1f}%", ha="center", fontsize=10, color="#0D47A1"
    )
    ax.text(
        0.375,
        ymax * 0.90,
        f"ambiguous\n{amb_frac * 100:.1f}%",
        ha="center",
        fontsize=9,
        color="#424242",
    )
    ax.text(
        0.85,
        ymax * 0.90,
        f"VHH-likely\n{vhh_frac * 100:.1f}%",
        ha="center",
        fontsize=10,
        color="#880E4F",
    )
    ax.text(
        0.755,
        ymax * 0.55,
        f"strong VHH\np ≥ {STRONG_VHH_THRESHOLD}\n({strong_frac * 100:.1f}%)",
        ha="left",
        fontsize=8.5,
        color="#AD1457",
    )

    ax.set_xlabel("vhh_score (GRACER-NW, per-domain FR2 tetrad score)")
    ax.set_ylabel(f"reads (bin width 0.02, n={n_scored:,})")
    ax.set_xlim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"  Figure → {OUT}")


if __name__ == "__main__":
    main()
