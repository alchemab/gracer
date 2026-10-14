"""Aggregate per-donor D-D fusion rates from gracer_results/ and write:

  - dd_fusion/per_donor_rates.tsv     (one row per cell × donor)
  - dd_fusion/per_cell_rates.tsv      (one row per cell, pooled across donors)
  - dd_fusion/cdr3_lengths.tsv        (per-sequence CDR3 lengths by D-status)
  - dd_fusion/plots/dd_fusion_2x2.png
  - dd_fusion/plots/cdr3_length_dd_vs_single.png

D-D fusion rate denominator = sequences with a d_call (any D1 hit).
Sequences without a D1 hit are excluded because they can't have a D-D fusion
by definition.

d2_call is populated when two non-overlapping D stretches each score
_D2_MIN_SCORE (gracer/annotation/germline.py) and together beat the best
single D. Rates are reported per sequence and per unique CDR3, since bulk
pools carry expanded clones.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / "gracer_results"
PLOTS_DIR = BASE / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CELL_ORDER = ["naive_sc", "activated_sc", "naive_bulk", "activated_bulk"]
CELL_LABEL = {
    "naive_sc": "Naive (single-cell)",
    "activated_sc": "Activated (single-cell)",
    "naive_bulk": "Naive (bulk)",
    "activated_bulk": "Activated (bulk)",
}
CELL_STUDY = {
    "naive_sc": "Jaffe 2022",
    "activated_sc": "Jaffe 2022",
    "naive_bulk": "Rubelt 2016",
    "activated_bulk": "Rubelt 2016",
}
COLORS = {
    "naive_sc": "#4C72B0",
    "activated_sc": "#DD8452",
    "naive_bulk": "#55A868",
    "activated_bulk": "#C44E52",
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (center - half, center + half)


def load_all_results() -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("*.csv.gz"))]
    return pd.concat(frames, ignore_index=True)


def per_donor_rates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cell, donor), g in df.groupby(["cell", "donor"]):
        with_d1 = g["d_call"].notna()
        with_d2 = g["d2_call"].notna()
        n_total = len(g)
        n_d1 = int(with_d1.sum())
        n_dd = int((with_d1 & with_d2).sum())
        rate = n_dd / n_d1 if n_d1 else math.nan
        lo, hi = wilson_ci(n_dd, n_d1) if n_d1 else (math.nan, math.nan)
        med_cdr3_dd = g.loc[with_d1 & with_d2, "cdr3_aa_len"].median()
        med_cdr3_single = g.loc[with_d1 & ~with_d2, "cdr3_aa_len"].median()
        rows.append(
            {
                "cell": cell,
                "donor": donor,
                "n_total": n_total,
                "n_with_d1": n_d1,
                "n_dd": n_dd,
                "rate": rate,
                "rate_lo95": lo,
                "rate_hi95": hi,
                "median_cdr3_dd": med_cdr3_dd,
                "median_cdr3_single_d": med_cdr3_single,
            }
        )
    return pd.DataFrame(rows).sort_values(["cell", "donor"]).reset_index(drop=True)


def per_cell_rates(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cell, g in df.groupby("cell"):
        with_d1 = g["d_call"].notna()
        with_d2 = g["d2_call"].notna()
        n_d1 = int(with_d1.sum())
        n_dd = int((with_d1 & with_d2).sum())
        rate = n_dd / n_d1 if n_d1 else math.nan
        lo, hi = wilson_ci(n_dd, n_d1)
        # Bulk pools carry expanded clones, which one D-D CDR3 can dominate;
        # the unique-CDR3 rate counts each junction once.
        u_d1 = g.loc[with_d1, "cdr3_aa"].nunique()
        u_dd = g.loc[with_d1 & with_d2, "cdr3_aa"].nunique()
        u_lo, u_hi = wilson_ci(u_dd, u_d1)
        rows.append(
            {
                "cell": cell,
                "n_total": len(g),
                "n_with_d1": n_d1,
                "n_dd": n_dd,
                "rate": rate,
                "rate_lo95": lo,
                "rate_hi95": hi,
                "unique_cdr3_with_d1": u_d1,
                "unique_cdr3_dd": u_dd,
                "unique_rate": u_dd / u_d1 if u_d1 else math.nan,
                "unique_rate_lo95": u_lo,
                "unique_rate_hi95": u_hi,
            }
        )
    return pd.DataFrame(rows).set_index("cell").loc[CELL_ORDER].reset_index()


def plot_2x2(per_donor: pd.DataFrame, per_cell: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.0, 0.85]})

    # ── Panel A: pooled rate per cell + per-donor scatter ─────────────────────
    ax = axes[0]
    xs = np.arange(len(CELL_ORDER))
    pooled = per_cell.set_index("cell").loc[CELL_ORDER]
    yerr_lo = pooled["rate"] - pooled["rate_lo95"]
    yerr_hi = pooled["rate_hi95"] - pooled["rate"]
    ax.bar(
        xs,
        pooled["rate"] * 100,
        yerr=[yerr_lo * 100, yerr_hi * 100],
        capsize=4,
        color=[COLORS[c] for c in CELL_ORDER],
        alpha=0.55,
        edgecolor="black",
        linewidth=0.8,
        error_kw=dict(elinewidth=1, ecolor="black"),
    )
    # per-donor jitter
    rng = np.random.default_rng(0)
    for i, cell in enumerate(CELL_ORDER):
        donor_rates = per_donor[per_donor.cell == cell]["rate"].values
        jitter = rng.uniform(-0.18, 0.18, size=len(donor_rates))
        ax.scatter(
            np.full_like(donor_rates, i) + jitter,
            donor_rates * 100,
            color="black",
            s=14,
            zorder=3,
            alpha=0.75,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [f"{CELL_LABEL[c]}\n({CELL_STUDY[c]})" for c in CELL_ORDER],
        fontsize=9,
    )
    ax.set_ylabel("D-D fusion rate (% of D-assigned sequences)")
    ax.set_title("A. D-D fusion rate by cell state and modality")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(6.0, (pooled["rate_hi95"].max() + 0.01) * 100))

    # ── Panel B: within-study slopes (naive → activated per donor) ────────────
    ax = axes[1]
    for study, (naive_cell, act_cell) in {
        "Jaffe 2022": ("naive_sc", "activated_sc"),
        "Rubelt 2016": ("naive_bulk", "activated_bulk"),
    }.items():
        sub_n = per_donor[per_donor.cell == naive_cell].set_index("donor")
        sub_a = per_donor[per_donor.cell == act_cell].set_index("donor")
        common = sorted(set(sub_n.index) & set(sub_a.index))
        x = [0, 1]
        color = COLORS[act_cell]
        for d in common:
            y = [sub_n.loc[d, "rate"] * 100, sub_a.loc[d, "rate"] * 100]
            ax.plot(x, y, marker="o", color=color, alpha=0.55, linewidth=1.2, markersize=4.5)
        # study mean
        ymean = [sub_n.loc[common, "rate"].mean() * 100, sub_a.loc[common, "rate"].mean() * 100]
        ax.plot(
            x, ymean, color=color, linewidth=2.5, marker="s", markersize=8, label=f"{study} mean"
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Naive", "Activated"], fontsize=10)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("D-D fusion rate (%)")
    ax.set_title("B. Within-study naive → activated")
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cdr3_length(df: pd.DataFrame, out: Path):
    """CDR3 length distribution: single-D vs D-D, faceted by cell."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, cell in zip(axes, CELL_ORDER):
        g = df[df.cell == cell].copy()
        with_d1 = g["d_call"].notna() & g["cdr3_aa_len"].notna()
        is_dd = with_d1 & g["d2_call"].notna()
        is_single = with_d1 & ~g["d2_call"].notna()
        single_lens = g.loc[is_single, "cdr3_aa_len"].values
        dd_lens = g.loc[is_dd, "cdr3_aa_len"].values
        if len(dd_lens) == 0 or len(single_lens) == 0:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(CELL_LABEL[cell], fontsize=9)
            continue
        parts = ax.violinplot(
            [single_lens, dd_lens], positions=[0, 1], showmeans=False, showmedians=True, widths=0.7
        )
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor("#4C72B0" if i == 0 else "#C44E52")
            body.set_alpha(0.55)
            body.set_edgecolor("black")
        for key in ("cmedians", "cmins", "cmaxes", "cbars"):
            if key in parts:
                parts[key].set_color("black")
                parts[key].set_linewidth(1)
        med_s = float(np.median(single_lens))
        med_d = float(np.median(dd_lens))
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"Single D\n(med={med_s:.0f})", f"D-D\n(med={med_d:.0f})"], fontsize=8)
        ax.set_title(CELL_LABEL[cell], fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("CDR3 length (aa)")
    plt.suptitle("CDR3 length: D-D fusion candidates vs single-D sequences", fontsize=10, y=1.02)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_all_results()
    print(f"Loaded {len(df)} sequences across {df.cell.nunique()} cells")

    per_donor = per_donor_rates(df)
    per_cell = per_cell_rates(df)

    per_donor.to_csv(BASE / "per_donor_rates.tsv", sep="\t", index=False)
    per_cell.to_csv(BASE / "per_cell_rates.tsv", sep="\t", index=False)

    print("\n=== Per-cell pooled rates ===")
    pretty = per_cell.copy()
    pretty["rate_pct"] = (pretty["rate"] * 100).round(2)
    pretty["ci95_pct"] = pretty.apply(
        lambda r: f"[{r['rate_lo95'] * 100:.2f}, {r['rate_hi95'] * 100:.2f}]", axis=1
    )
    print(pretty[["cell", "n_with_d1", "n_dd", "rate_pct", "ci95_pct"]].to_string(index=False))

    print("\n=== Per-donor summary ===")
    by_cell = per_donor.groupby("cell")["rate"].agg(["mean", "std", "min", "max"]) * 100
    by_cell.columns = [f"{c}_pct" for c in by_cell.columns]
    print(by_cell.round(2).to_string())

    plot_2x2(per_donor, per_cell, PLOTS_DIR / "dd_fusion_2x2.png")
    plot_cdr3_length(df, PLOTS_DIR / "cdr3_length_dd_vs_single.png")
    print(f"\nFigures → {PLOTS_DIR}")


if __name__ == "__main__":
    main()
