"""
Figure 8 — OAS bulk camelid heavy VHH benchmark.

Three panels:
  (a) vhh_prob distribution (computed from GRACER-NW numbering per §2.8),
      overlaid with the strong-VHH threshold (p ≥ 0.75) and VH/VHH call
      band boundaries.
  (b) Per-tool coverage on all reads and on the strong-VHH subset.
  (c) CDR3 length distribution on the strong-VHH subset — GRACER-HMMER vs
      ANARCI — highlighting the long-CDR3 tail where the §2.7 tuning has
      an effect.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_camelid_bulk.py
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

from gracer.annotation.vhh_score import compute_vhh_prob  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"

DATASET = "oas_camelid_heavy"
REFERENCE = "gracer_nw"
STRONG_VHH_THRESHOLD = 0.75

TOOLS_ORDER = [
    ("antpack",     "AntPack",     "#AD1457"),
    ("immunum",     "immunum",     "#2E7D32"),
    ("anarcii",     "ANARCI-II",   "#7B1FA2"),
    ("anarci",      "ANARCI",      "#E65100"),
    ("gracer_hmmer","GRACER-HMMER","#1565C0"),
    ("gracer_nw",   "GRACER-NW",   "#42A5F5"),
]


def numbering_str_to_tuples(s):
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


def load_tool(tool: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{tool}_{DATASET}.csv")


def compute_vhh_prob_series(df: pd.DataFrame) -> pd.Series:
    probs = []
    for _, r in df.iterrows():
        if pd.isna(r["chain_type"]) or pd.isna(r["numbering"]):
            probs.append(None); continue
        numbering = numbering_str_to_tuples(r["numbering"])
        probs.append(compute_vhh_prob(numbering, scheme="imgt", chain_type=r["chain_type"]))
    return pd.Series(probs, index=df.index)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    frames = {t: load_tool(t) for t, _, _ in TOOLS_ORDER}
    ref = frames[REFERENCE].copy()
    n_total = len(ref)
    print(f"  Total input sequences: {n_total:,}")
    print("  Computing vhh_prob from GRACER-NW numbering...")
    ref["vhh_prob"] = compute_vhh_prob_series(ref)
    scored = ref["vhh_prob"].dropna()
    print(f"  vhh_prob computed for {len(scored):,} sequences")

    strong_vhh_ids = set(ref.loc[ref["vhh_prob"] >= STRONG_VHH_THRESHOLD, "seq_id"])
    print(f"  Strong-VHH subset (p ≥ {STRONG_VHH_THRESHOLD}): {len(strong_vhh_ids):,}")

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

    fig = plt.figure(figsize=(15, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.3, 1.6], wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # ── Panel (a) vhh_prob distribution ──────────────────────────────────────
    bins = np.linspace(0, 1, 41)
    ax_a.hist(scored, bins=bins, color="#42A5F5", alpha=0.85, edgecolor="white", linewidth=0.5)
    for x, style, label in [(0.25, ":", "VH ≤ 0.25"),
                             (0.50, "--", "VHH ≥ 0.50"),
                             (STRONG_VHH_THRESHOLD, "-", f"strong VHH ≥ {STRONG_VHH_THRESHOLD}")]:
        ax_a.axvline(x, color="black" if style == "-" else "gray",
                     linestyle=style, linewidth=1, alpha=0.7)
    ax_a.set_xlabel("vhh_prob")
    ax_a.set_ylabel("Number of sequences")
    ax_a.set_title(f"(a) vhh_prob distribution\n(n={len(scored):,} scored)", fontweight="bold")
    ax_a.set_xlim(0, 1)

    # Threshold labels
    pct_vhh    = (scored >= 0.50).mean() * 100
    pct_vh     = (scored <= 0.25).mean() * 100
    pct_strong = (scored >= STRONG_VHH_THRESHOLD).mean() * 100
    ax_a.text(0.02, 0.98,
              f"VHH (p≥0.50): {pct_vhh:.1f}%\n"
              f"strong (p≥0.75): {pct_strong:.1f}%\n"
              f"VH (p≤0.25): {pct_vh:.1f}%",
              transform=ax_a.transAxes, va="top", ha="left", fontsize=9,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                        edgecolor="lightgray", alpha=0.9))

    # ── Panel (b) per-tool coverage on all reads ─────────────────────────────
    tools_present = [(t, label, color) for (t, label, color) in TOOLS_ORDER if t in frames]
    n_all = [frames[t]["chain_type"].notna().mean() * 100 for t, _, _ in tools_present]
    x = np.arange(len(tools_present))
    ax_b.bar(x, n_all,
             color=[c for _, _, c in tools_present],
             alpha=0.85, width=0.65, edgecolor="white")
    for bx, v in zip(x, n_all):
        ax_b.text(bx, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label for _, label, _ in tools_present],
                         rotation=25, ha="right", fontsize=9)
    ax_b.set_ylabel("Coverage (%)")
    ax_b.set_ylim(0, 115)
    ax_b.set_title(f"(b) Per-tool coverage (all reads, n=50,000)", fontweight="bold")

    # ── Panel (c) rescue rate by CDR3 length bucket (matches Figure 2 style) ──
    gh = frames["gracer_hmmer"][["seq_id", "cdr3_aa", "fwr4_aa"]]
    an = frames["anarci"][["seq_id", "cdr3_aa", "fwr4_aa"]]
    merged = gh.merge(an, on="seq_id", suffixes=("_gh", "_an"))
    merged["gh_cdr3_len"] = merged["cdr3_aa_gh"].fillna("").str.len().astype(int)
    merged["gh_full"] = merged["fwr4_aa_gh"].fillna("").str.len() >= 8
    merged["an_full"] = merged["fwr4_aa_an"].fillna("").str.len() >= 8

    buckets = [("≤20", 0, 20), ("21–25", 21, 25), ("26–30", 26, 30),
               ("31–35", 31, 35), ("36–40", 36, 40)]
    rates, ns_all, ns_res = [], [], []
    for _, lo, hi in buckets:
        sub = merged[(merged["gh_cdr3_len"] >= lo) & (merged["gh_cdr3_len"] <= hi)]
        n_all = sub["cdr3_aa_gh"].dropna().nunique()
        n_res = sub[sub["gh_full"] & ~sub["an_full"]]["cdr3_aa_gh"].dropna().nunique()
        rates.append(100 * n_res / n_all if n_all else 0.0)
        ns_all.append(n_all)
        ns_res.append(n_res)

    x = np.arange(len(buckets))
    ax_c.bar(x, rates, color="#1565C0", alpha=0.85, width=0.65, edgecolor="white")
    for bx, v, n_res, n_all in zip(x, rates, ns_res, ns_all):
        if v >= 1:
            ax_c.text(bx, v + 0.4, f"{n_res}\n/{n_all}",
                      ha="center", va="bottom", fontsize=8)
    ax_c.axvspan(1.5, 4.5, alpha=0.06, color="orange", zorder=0)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([b[0] for b in buckets])
    ax_c.set_xlabel("CDR3 length (aa)")
    ax_c.set_ylabel("Unique-CDR3 rescue rate (%)")
    ax_c.set_ylim(0, max(28, max(rates) * 1.35))
    ax_c.text(3.0, ax_c.get_ylim()[1] * 0.94,
              "§2.7 boost regime\n(CDR3 26–40 aa)",
              ha="center", va="top", fontsize=9, color="darkorange")
    ax_c.set_title("(c) GRACER-HMMER rescue rate vs ANARCI",
                    fontweight="bold")

    plt.tight_layout()

    out = PLOTS_DIR / "vhh_summary_oas_camelid_heavy.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure 8 → {out}")


if __name__ == "__main__":
    main()
