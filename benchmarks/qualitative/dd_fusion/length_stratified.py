"""CDR3-length-stratified D-D fusion rate analysis.

Bins sequences by CDR3 length and recomputes the per-cell D-D rate within
each bin. If the naive > activated effect persists within length bins, the
"long CDR3s have more spurious D-D hits" confound is ruled out.

Also reports a length-matched comparison: subsample activated and naive
pools to the same CDR3 length distribution and recompute the global rate.

Outputs:
  - length_stratified_rates.tsv
  - length_matched_rates.tsv
  - plots/length_stratified_rates.png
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
CELL_COLOR = {
    "naive_sc": "#4C72B0",
    "activated_sc": "#DD8452",
    "naive_bulk": "#55A868",
    "activated_bulk": "#C44E52",
}

BIN_EDGES = [5, 10, 13, 16, 19, 22, 25, 30, 60]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (center - half, center + half)


def load_all() -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("*.csv.gz"))],
        ignore_index=True,
    )


def length_stratified(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["d_call"].notna() & df["cdr3_aa_len"].notna()].copy()
    df["bin"] = pd.cut(df["cdr3_aa_len"], bins=BIN_EDGES, right=False, include_lowest=True)
    rows = []
    for cell in CELL_ORDER:
        g_cell = df[df.cell == cell]
        for bin_label, g_bin in g_cell.groupby("bin", observed=True):
            n = len(g_bin)
            k = int(g_bin["d2_call"].notna().sum())
            rate = k / n if n else math.nan
            lo, hi = wilson_ci(k, n)
            rows.append(
                {
                    "cell": cell,
                    "bin": str(bin_label),
                    "bin_left": bin_label.left,
                    "bin_right": bin_label.right,
                    "n_with_d1": n,
                    "n_dd": k,
                    "rate": rate,
                    "lo95": lo,
                    "hi95": hi,
                }
            )
    return pd.DataFrame(rows)


def length_matched(df: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """For each (study, activated_cell vs naive_cell), match the activated CDR3
    length distribution to the naive one and recompute the rate.

    Resamples naive sequences with replacement so that the distribution of
    cdr3_aa_len matches the activated distribution exactly bin-by-bin.
    Then both pools have the same CDR3 length composition.
    """
    rng = np.random.default_rng(seed)
    matched_rows = []
    for naive_cell, act_cell, study in [
        ("naive_sc", "activated_sc", "Jaffe 2022 (SC)"),
        ("naive_bulk", "activated_bulk", "Rubelt 2016 (bulk)"),
    ]:
        nv = df[(df.cell == naive_cell) & df.d_call.notna() & df.cdr3_aa_len.notna()].copy()
        ac = df[(df.cell == act_cell) & df.d_call.notna() & df.cdr3_aa_len.notna()].copy()
        nv["bin"] = pd.cut(nv["cdr3_aa_len"], bins=BIN_EDGES, right=False, include_lowest=True)
        ac["bin"] = pd.cut(ac["cdr3_aa_len"], bins=BIN_EDGES, right=False, include_lowest=True)
        # Reweight naive to match activated bin counts
        ac_counts = ac["bin"].value_counts()
        nv_resamp = []
        for bin_label, target_n in ac_counts.items():
            pool = nv[nv["bin"] == bin_label]
            if len(pool) == 0 or target_n == 0:
                continue
            idx = rng.choice(pool.index, size=target_n, replace=True)
            nv_resamp.append(nv.loc[idx])
        if not nv_resamp:
            continue
        nv_matched = pd.concat(nv_resamp)
        for label, sub in (("naive_matched", nv_matched), ("activated", ac)):
            k = int(sub.d2_call.notna().sum())
            n = len(sub)
            rate = k / n if n else math.nan
            lo, hi = wilson_ci(k, n)
            matched_rows.append(
                {
                    "study": study,
                    "label": label,
                    "n_with_d1": n,
                    "n_dd": k,
                    "rate": rate,
                    "lo95": lo,
                    "hi95": hi,
                }
            )
    return pd.DataFrame(matched_rows)


def plot_stratified(strat: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, study_cells in zip(
        axes,
        [
            ("naive_sc", "activated_sc", "Jaffe 2022 (single-cell)"),
            ("naive_bulk", "activated_bulk", "Rubelt 2016 (bulk)"),
        ],
    ):
        naive_cell, act_cell, title = study_cells
        for cell in (naive_cell, act_cell):
            g = strat[strat.cell == cell].copy()
            g = g[g.n_with_d1 >= 30]  # drop very sparse bins
            x = [(r["bin_left"] + r["bin_right"]) / 2 for _, r in g.iterrows()]
            ax.plot(
                x,
                g["rate"] * 100,
                marker="o",
                color=CELL_COLOR[cell],
                linewidth=2,
                markersize=6,
                label=CELL_LABEL[cell],
            )
            ax.fill_between(x, g["lo95"] * 100, g["hi95"] * 100, color=CELL_COLOR[cell], alpha=0.18)
        ax.set_xlabel("CDR3 length (aa, bin centre)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("D-D fusion rate (%)")
    plt.suptitle("D-D fusion rate stratified by CDR3 length", y=1.02)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_all()
    print(f"Loaded {len(df)} sequences")

    strat = length_stratified(df)
    strat.to_csv(BASE / "length_stratified_rates.tsv", sep="\t", index=False)
    print("\n=== Length-stratified rates ===")
    pretty = strat.copy()
    pretty["rate_pct"] = (pretty["rate"] * 100).round(2)
    pretty["ci"] = pretty.apply(
        lambda r: f"[{r.lo95 * 100:.2f}, {r.hi95 * 100:.2f}]" if not math.isnan(r.lo95) else "—",
        axis=1,
    )
    print(pretty[["cell", "bin", "n_with_d1", "n_dd", "rate_pct", "ci"]].to_string(index=False))

    matched = length_matched(df)
    matched.to_csv(BASE / "length_matched_rates.tsv", sep="\t", index=False)
    print("\n=== Length-matched (naive resampled to match activated CDR3 distribution) ===")
    pm = matched.copy()
    pm["rate_pct"] = (pm["rate"] * 100).round(2)
    pm["ci"] = pm.apply(
        lambda r: f"[{r.lo95 * 100:.2f}, {r.hi95 * 100:.2f}]" if not math.isnan(r.lo95) else "—",
        axis=1,
    )
    print(pm[["study", "label", "n_with_d1", "n_dd", "rate_pct", "ci"]].to_string(index=False))

    plot_stratified(strat, PLOTS_DIR / "length_stratified_rates.png")
    print(f"\nFigure → {PLOTS_DIR}/length_stratified_rates.png")


if __name__ == "__main__":
    main()
