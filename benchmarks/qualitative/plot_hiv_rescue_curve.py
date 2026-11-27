"""
Supplementary Figure S2 — long-CDR3 ablation (Supplementary Section S12), pooled over three HIV-donor bulk repertoires.

For each CDR3 length bucket (IgBLAST CDR3 length from the OAS export), the
share of unique CDR3s that GRACER-HMMER numbers with a full FR4, with the
V-J junction retune (Supplementary Section S3) on and off. Reads the per-read results written by
`analyze_hiv_rescue.py`; matches Supplementary Table S6 in the draft. Wilson 95% CIs are drawn
as ribbons; unique-CDR3 counts per bucket appear as a faint log-scale
background bar for scale context.

Usage (from benchmarks/):
    python qualitative/plot_hiv_rescue_curve.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import matplotlib
from utils import len_nogap  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data" / "hiv_bulk"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"
OUT = PLOTS_DIR / "hiv_rescue_curve_pooled.png"

FR4_MIN = 8
DONORS = ["cap256_johnson_2018", "cap351_setliff_2018", "z258_huang_2016"]
BUCKETS = [
    ("≤20", 0, 20),
    ("21–25", 21, 25),
    ("26–30", 26, 30),
    ("31–35", 31, 35),
    ("36–40", 36, 40),
]


def _wilson(k: float, n: float, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_pooled() -> pd.DataFrame:
    frames = [pd.read_csv(DATA_DIR / f"ablation_{d}.csv").assign(donor=d) for d in DONORS]
    m = pd.concat(frames, ignore_index=True)
    m["cdr3_len"] = m["igblast_cdr3"].apply(len_nogap)
    m["on_full"] = m["on_fwr4"].apply(len_nogap) >= FR4_MIN
    m["off_full"] = m["off_fwr4"].apply(len_nogap) >= FR4_MIN
    return m


def compute_buckets(m: pd.DataFrame) -> pd.DataFrame:
    # Unique-CDR3 basis per donor, summed across donors (as in Supplementary Table S6): a
    # unique IgBLAST CDR3 counts as full if any read carrying it is.
    rows = []
    for label, lo, hi in BUCKETS:
        sub = m[(m["cdr3_len"] >= lo) & (m["cdr3_len"] <= hi)]
        g = sub.groupby(["donor", "igblast_cdr3"])[["on_full", "off_full"]].any()
        n = len(g)
        row = {"bucket": label, "uniq_all": n}
        for key in ("on", "off"):
            k = int(g[f"{key}_full"].sum())
            lo_ci, hi_ci = _wilson(k, n)
            row.update(
                {
                    f"{key}_k": k,
                    f"{key}_rate": k / n if n else 0.0,
                    f"{key}_lo": lo_ci,
                    f"{key}_hi": hi_ci,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    m = load_pooled()
    buckets = compute_buckets(m)
    print(buckets.to_string(index=False))

    xpos = np.arange(len(buckets))
    n_uniq = buckets["uniq_all"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax_bg = ax.twinx()
    ax_bg.bar(xpos, n_uniq, width=0.55, color="#B0BEC5", alpha=0.35, edgecolor="none", zorder=0)
    ax_bg.set_yscale("log")
    ax_bg.set_ylabel("unique CDR3s (log, background)", color="#607D8B", fontsize=9)
    ax_bg.tick_params(axis="y", colors="#607D8B", labelsize=8)
    ax_bg.set_ylim(1, max(5e5, n_uniq.max() * 2))

    for key, label, color, dy in (
        ("on", "retune on", "#1565C0", 8),
        ("off", "retune off", "#9E9E9E", -16),
    ):
        rate = buckets[f"{key}_rate"].to_numpy() * 100
        ax.fill_between(
            xpos,
            buckets[f"{key}_lo"] * 100,
            buckets[f"{key}_hi"] * 100,
            color=color,
            alpha=0.18,
            zorder=2,
        )
        ax.plot(xpos, rate, "o-", color=color, lw=2.0, ms=6, zorder=3, label=label)
        for x, r in zip(xpos, rate):
            # Labels below a point near zero would sit on the x-axis.
            ax.annotate(
                f"{r:.0f}%",
                xy=(x, r),
                xytext=(0, dy if r > 8 else 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=color,
            )

    ax.set_xticks(xpos)
    ax.set_xticklabels(buckets["bucket"].tolist())
    ax.set_xlabel("CDR3 length (aa)")
    ax.set_ylabel("unique CDR3s with full FR4 (%)")
    ax.set_ylim(0, 105)
    ax.set_zorder(ax_bg.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_bg.spines["top"].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"  Figure → {OUT}")


if __name__ == "__main__":
    main()
