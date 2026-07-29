"""
Figure — HIV-donor long-CDR3 rescue rate by CDR3 length bucket, split by donor.

For each of the three HIV donors (CAP256/Johnson_2018, CAP351/Setliff_2018,
Z258/Huang_2016) we bucket GRACER-called CDR3 lengths (unique-CDR3-sequence
basis) and compute the fraction where GRACER-HMMER emits a canonical FR4
(≥8 aa) but ANARCI truncates before FR4. Grouped bars per bucket per donor;
the pooled rate from Table 9 is overlaid as a horizontal marker per bucket.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_hiv_rescue_per_donor.py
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

FR4_MIN = 8

DONORS = [
    ("cap256_johnson_2018", "CAP256\n(Johnson 2018, VRC26)",  "#C62828"),
    ("cap351_setliff_2018", "CAP351\n(Setliff 2018)",         "#EF6C00"),
    ("z258_huang_2016",     "Z258\n(Huang 2016, VRC-PG05)",   "#1565C0"),
]

BUCKETS = [("≤20", 0, 20), ("21–25", 21, 25), ("26–30", 26, 30),
           ("31–35", 31, 35), ("36–40", 36, 40)]


def _len_nogap(s):
    if pd.isna(s):
        return 0
    return sum(1 for c in str(s) if c != "-")


def compute_donor_buckets(donor: str) -> pd.DataFrame:
    gh = pd.read_csv(DATA_DIR / f"gracer_hmmer_{donor}.csv")
    an = pd.read_csv(DATA_DIR / f"anarci_{donor}.csv")
    m = gh.merge(an, on="seq_id")
    m["gh_cdr3_len"] = m["gh_cdr3"].apply(_len_nogap)
    m["gh_fr4_len"]  = m["gh_fwr4"].apply(_len_nogap)
    m["an_fr4_len"]  = m["an_fwr4"].apply(_len_nogap)
    m["gh_full"] = m["gh_fr4_len"] >= FR4_MIN
    m["an_full"] = m["an_fr4_len"] >= FR4_MIN

    rows = []
    for label, lo, hi in BUCKETS:
        sub = m[(m["gh_cdr3_len"] >= lo) & (m["gh_cdr3_len"] <= hi)]
        uniq_all = sub["gh_cdr3"].dropna().nunique()
        uniq_res = sub[sub["gh_full"] & ~sub["an_full"]]["gh_cdr3"].dropna().nunique()
        rate = 100 * uniq_res / uniq_all if uniq_all else 0.0
        rows.append({"bucket": label, "uniq_all": uniq_all,
                     "uniq_rescued": uniq_res, "rate_pct": rate})
    return pd.DataFrame(rows)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    per_donor = {}
    for donor, _, _ in DONORS:
        per_donor[donor] = compute_donor_buckets(donor)
        print(f"  {donor}:")
        print(per_donor[donor].to_string(index=False))
        print()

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

    fig, ax = plt.subplots(figsize=(9, 4.5))
    n_buckets = len(BUCKETS)
    n_donors  = len(DONORS)
    x = np.arange(n_buckets)
    width = 0.75 / n_donors

    for i, (donor, label, color) in enumerate(DONORS):
        df = per_donor[donor]
        rates = df["rate_pct"].values
        offset = (i - (n_donors - 1) / 2) * width
        bars = ax.bar(x + offset, rates, width * 0.95,
                      color=color, alpha=0.85, label=label,
                      edgecolor="white")
        # Annotate rescued-unique counts on tall bars only, to reduce clutter
        for bx, v, n_res, n_all in zip(x + offset, rates,
                                        df["uniq_rescued"], df["uniq_all"]):
            if v >= 5:
                ax.text(bx, v + 0.5, f"{int(n_res)}\n/{int(n_all)}",
                        ha="center", va="bottom", fontsize=7,
                        color="black")

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in BUCKETS])
    ax.set_xlabel("CDR3 length (aa)")
    ax.set_ylabel("Unique-CDR3 rescue rate (%)")
    ax.set_ylim(0, max(28, ax.get_ylim()[1]))
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.axvspan(1.5, 4.5, alpha=0.06, color="orange", zorder=0)
    ax.text(3.0, ax.get_ylim()[1] * 0.94,
            "§2.7 boost regime\n(CDR3 26–40 aa)",
            ha="center", va="top", fontsize=9, color="darkorange")

    plt.tight_layout()
    out = PLOTS_DIR / "hiv_rescue_per_donor.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure → {out}")


if __name__ == "__main__":
    main()
