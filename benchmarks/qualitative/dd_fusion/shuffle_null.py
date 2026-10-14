"""CDR3 shuffle null: estimate the false-positive D-D fusion rate by
shuffling the amino acid order of each real junction and re-scoring against
GRACER's D-gene database.

Only the residues between the V- and J-explained ends are shuffled (the part
D calling searches), so length, composition and the germline ends are kept
and only the D/N structure is destroyed. If the shuffled D-D rate is
comparable to the observed rate, our calls are mostly chance. If much lower,
the observed calls reflect real recombination signal.

Outputs:
  - shuffle_null_rates.tsv: per-cell observed vs shuffled D-D rates
  - shuffle_null_by_length.tsv: per-(cell, length-bin) comparison
  - plots/shuffle_null_overlay.png
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gracer.annotation.germline import (
    GermlineHit,
    _cdr3_germline_ends,
    _ensure_loaded,
    _germline_explained,
    _score_d_genes,
)

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE / "gracer_results"
PLOTS_DIR = BASE / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CELL_ORDER = ["naive_sc", "activated_sc", "naive_bulk", "activated_bulk"]
CELL_LABEL = {
    "naive_sc": "Naive (SC)",
    "activated_sc": "Activated (SC)",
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
SEED = 42


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (center - half, center + half)


def shuffle_score(cdr3: str, v_gene: str, j_gene: str, rng: random.Random) -> tuple[bool, bool]:
    """Shuffle a CDR3's junction interior and re-score. Returns (has_d1, has_d2)."""
    v_tail, j_head = _cdr3_germline_ends(
        "H",
        GermlineHit("Homo sapiens", v_gene, 1.0, []),
        GermlineHit("Homo sapiens", j_gene, 1.0, []) if isinstance(j_gene, str) else None,
    )
    lo = _germline_explained(cdr3, v_tail, from_end=False)
    hi = len(cdr3) - _germline_explained(cdr3[lo:], j_head, from_end=True)
    mid = list(cdr3[lo:hi])
    rng.shuffle(mid)
    shuf = cdr3[:lo] + "".join(mid) + cdr3[hi:]
    d1, d2 = _score_d_genes(shuf, "H", "Homo sapiens", v_tail, j_head)
    return d1 is not None, d2 is not None


def main():
    _ensure_loaded()
    print("Germline tables loaded")

    df = pd.concat(
        [pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("*.csv.gz"))],
        ignore_index=True,
    )
    df = df[df["d_call"].notna() & df["cdr3_aa"].notna()].copy()
    df["cdr3_aa_len"] = df["cdr3_aa"].str.len()
    print(f"{len(df):,} sequences with d_call to test")

    rng = random.Random(SEED)
    has_d1_shuf = np.zeros(len(df), dtype=bool)
    has_d2_shuf = np.zeros(len(df), dtype=bool)
    cdr3s = df["cdr3_aa"].tolist()
    for i, (c, v, j) in enumerate(zip(cdr3s, df["v_call"], df["j_call"])):
        has_d1_shuf[i], has_d2_shuf[i] = shuffle_score(c, v, j, rng)
        if (i + 1) % 50_000 == 0:
            print(f"  {i + 1:,}/{len(cdr3s):,}")
    df["shuf_has_d1"] = has_d1_shuf
    df["shuf_has_d2"] = has_d2_shuf
    df["obs_has_d2"] = df["d2_call"].notna()

    # ── Per-cell observed vs shuffled ─────────────────────────────────────────
    rows = []
    for cell in CELL_ORDER:
        g = df[df.cell == cell]
        n_obs_d1 = len(g)
        n_obs_d2 = int(g["obs_has_d2"].sum())
        n_shuf_d1 = int(g["shuf_has_d1"].sum())
        n_shuf_d2 = int(g["shuf_has_d2"].sum())
        obs_rate = n_obs_d2 / n_obs_d1
        shuf_rate = n_shuf_d2 / n_shuf_d1 if n_shuf_d1 else math.nan
        obs_lo, obs_hi = wilson_ci(n_obs_d2, n_obs_d1)
        shuf_lo, shuf_hi = wilson_ci(n_shuf_d2, n_shuf_d1)
        rows.append(
            {
                "cell": cell,
                "n_with_d1_observed": n_obs_d1,
                "n_dd_observed": n_obs_d2,
                "rate_obs": obs_rate,
                "rate_obs_lo95": obs_lo,
                "rate_obs_hi95": obs_hi,
                "n_with_d1_shuffled": n_shuf_d1,
                "n_dd_shuffled": n_shuf_d2,
                "rate_shuf": shuf_rate,
                "rate_shuf_lo95": shuf_lo,
                "rate_shuf_hi95": shuf_hi,
                "obs_over_shuf": obs_rate / shuf_rate if shuf_rate else math.nan,
            }
        )
    per_cell = pd.DataFrame(rows)
    per_cell.to_csv(BASE / "shuffle_null_rates.tsv", sep="\t", index=False)

    print("\n=== Per-cell observed vs CDR3-shuffled D-D rates ===")
    pretty = per_cell.copy()
    pretty["obs_pct"] = (pretty["rate_obs"] * 100).round(2)
    pretty["shuf_pct"] = (pretty["rate_shuf"] * 100).round(2)
    pretty["obs_ci"] = pretty.apply(
        lambda r: f"[{r.rate_obs_lo95 * 100:.2f}, {r.rate_obs_hi95 * 100:.2f}]", axis=1
    )
    pretty["shuf_ci"] = pretty.apply(
        lambda r: f"[{r.rate_shuf_lo95 * 100:.2f}, {r.rate_shuf_hi95 * 100:.2f}]", axis=1
    )
    pretty["ratio"] = pretty["obs_over_shuf"].round(2)
    print(
        pretty[["cell", "obs_pct", "obs_ci", "shuf_pct", "shuf_ci", "ratio"]].to_string(index=False)
    )

    # ── Per-(cell, length-bin) ────────────────────────────────────────────────
    df["bin"] = pd.cut(df["cdr3_aa_len"], bins=BIN_EDGES, right=False, include_lowest=True)
    rows_bin = []
    for cell in CELL_ORDER:
        for bin_label, g in df[df.cell == cell].groupby("bin", observed=True):
            n_obs = len(g)
            k_obs = int(g["obs_has_d2"].sum())
            n_shuf = int(g["shuf_has_d1"].sum())
            k_shuf = int(g["shuf_has_d2"].sum())
            rows_bin.append(
                {
                    "cell": cell,
                    "bin": str(bin_label),
                    "bin_left": bin_label.left,
                    "bin_right": bin_label.right,
                    "n_obs": n_obs,
                    "k_obs": k_obs,
                    "rate_obs": k_obs / n_obs if n_obs else math.nan,
                    "n_shuf": n_shuf,
                    "k_shuf": k_shuf,
                    "rate_shuf": k_shuf / n_shuf if n_shuf else math.nan,
                }
            )
    per_bin = pd.DataFrame(rows_bin)
    per_bin.to_csv(BASE / "shuffle_null_by_length.tsv", sep="\t", index=False)

    # ── Plot: observed vs shuffled per cell, with length curves overlay ───────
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
            g = per_bin[per_bin.cell == cell].copy()
            g = g[g.n_obs >= 30]
            x = [(r["bin_left"] + r["bin_right"]) / 2 for _, r in g.iterrows()]
            ax.plot(
                x,
                g["rate_obs"] * 100,
                marker="o",
                color=CELL_COLOR[cell],
                linewidth=2,
                markersize=6,
                label=f"{CELL_LABEL[cell]} — observed",
            )
            ax.plot(
                x,
                g["rate_shuf"] * 100,
                marker="x",
                linestyle="--",
                color=CELL_COLOR[cell],
                linewidth=1.3,
                markersize=6,
                alpha=0.75,
                label=f"{CELL_LABEL[cell]} — shuffled null",
            )
        ax.set_xlabel("CDR3 length (aa, bin centre)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("D-D fusion rate (%)")
    plt.suptitle(
        "Observed D-D rate vs CDR3-shuffle null (preserves length + composition)",
        y=1.02,
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shuffle_null_overlay.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure → {PLOTS_DIR}/shuffle_null_overlay.png")


if __name__ == "__main__":
    main()
