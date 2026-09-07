"""
Figure — §3.8 pooled HIV-donor long-CDR3 rescue rate as a curve over CDR3 length.

Companion to `plot_hiv_rescue_per_donor.py`: same underlying merged data,
but pooled across the three donors and plotted as the aggregate rescue-rate
curve that matches Table 9 in the draft. Wilson 95% CIs are drawn as a
ribbon; unique-CDR3 counts per bucket appear as a faint log-scale
background bar for scale context.

Usage (from benchmarks/):
    python qualitative/plot_hiv_rescue_curve.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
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
    ("≤20",   0, 20),
    ("21–25", 21, 25),
    ("26–30", 26, 30),
    ("31–35", 31, 35),
    ("36–40", 36, 40),
]


def _len_nogap(s):
    if pd.isna(s) or not s:
        return 0
    return sum(1 for c in str(s) if c != "-")


def _wilson(k: float, n: float, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_pooled() -> pd.DataFrame:
    frames = []
    for donor in DONORS:
        gh = pd.read_csv(DATA_DIR / f"gracer_hmmer_{donor}.csv")
        an = pd.read_csv(DATA_DIR / f"anarci_{donor}.csv")
        m = gh.merge(an, on="seq_id")
        m["donor"] = donor
        frames.append(m)
    m = pd.concat(frames, ignore_index=True)
    m["gh_cdr3_len"] = m["gh_cdr3"].apply(_len_nogap)
    m["gh_fr4_len"] = m["gh_fwr4"].apply(_len_nogap)
    m["an_fr4_len"] = m["an_fwr4"].apply(_len_nogap)
    m["gh_full"] = m["gh_fr4_len"] >= FR4_MIN
    m["an_full"] = m["an_fr4_len"] >= FR4_MIN
    return m


def compute_buckets(m: pd.DataFrame) -> pd.DataFrame:
    # Unique-CDR3 basis: dedup by GRACER-called CDR3 within each bucket.
    rows = []
    for label, lo, hi in BUCKETS:
        sub = m[(m["gh_cdr3_len"] >= lo) & (m["gh_cdr3_len"] <= hi)].copy()
        uniq_all = sub["gh_cdr3"].dropna().nunique()
        rescued = sub[sub["gh_full"] & ~sub["an_full"]]
        uniq_rescued = rescued["gh_cdr3"].dropna().nunique()
        rate = uniq_rescued / uniq_all if uniq_all else 0.0
        lo_ci, hi_ci = _wilson(uniq_rescued, uniq_all)
        rows.append({
            "bucket": label, "uniq_all": uniq_all,
            "uniq_rescued": uniq_rescued, "rate": rate,
            "lo": lo_ci, "hi": hi_ci,
        })
    return pd.DataFrame(rows)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    m = load_pooled()
    buckets = compute_buckets(m)
    print(buckets.to_string(index=False))

    xpos = np.arange(len(buckets))
    rate = buckets["rate"].to_numpy() * 100
    lo = buckets["lo"].to_numpy() * 100
    hi = buckets["hi"].to_numpy() * 100
    n_uniq = buckets["uniq_all"].to_numpy(dtype=float)
    n_res = buckets["uniq_rescued"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax_bg = ax.twinx()
    ax_bg.bar(xpos, n_uniq, width=0.55, color="#B0BEC5", alpha=0.35,
              edgecolor="none", zorder=0)
    ax_bg.set_yscale("log")
    ax_bg.set_ylabel("unique CDR3s (log, background)",
                    color="#607D8B", fontsize=9)
    ax_bg.tick_params(axis="y", colors="#607D8B", labelsize=8)
    ax_bg.set_ylim(1, max(5e5, n_uniq.max() * 2))

    ax.fill_between(xpos, lo, hi, color="#C62828", alpha=0.18, zorder=2)
    ax.plot(xpos, rate, "o-", color="#C62828", lw=2.0, ms=7, zorder=3,
            label="rescue rate (unique CDR3s)")
    for x, r, n in zip(xpos, rate, n_res):
        ax.annotate(f"{r:.2f}%\n(n={int(n)})",
                    xy=(x, r), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8, color="#B71C1C")

    ax.set_xticks(xpos)
    ax.set_xticklabels(buckets["bucket"].tolist())
    ax.set_xlabel("CDR3 length (aa)")
    ax.set_ylabel("rescue rate (%)", color="#C62828")
    ax.tick_params(axis="y", colors="#C62828")
    ax.set_ylim(0, max(22, hi.max() + 4))
    ax.set_zorder(ax_bg.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.spines["top"].set_visible(False)
    ax_bg.spines["top"].set_visible(False)

    ax.axvspan(1.5, 4.5, color="#FFF3E0", alpha=0.35, zorder=0)
    ax.text(3.0, ax.get_ylim()[1] * 0.95, "§2.6 boost regime",
            ha="center", fontsize=8.5, color="#E65100")

    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"  Figure → {OUT}")


if __name__ == "__main__":
    main()
