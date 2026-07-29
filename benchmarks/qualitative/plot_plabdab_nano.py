"""
Supplementary Figure S2 — PLAbDab-nano VHH benchmarks (extended detail for §3.8).

Two panels:
  (a) Per-tool CDRH3 exact-match rate against the PLAbDab-nano-published
      reference CDRH3 (from the release's `cdr_sequences` field).
      Bar labels show absolute exact-match count / n scored.
  (b) CDR3 length distribution across the PLAbDab-nano reference set,
      binned as ≤10 / 11-15 / 16-20 / 21-25 / 26-30 / 31+.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_plabdab_nano.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"
REF_PATH = Path(__file__).parent.parent / "data" / "plabdab_nano_vhh.csv.gz"

DATASET = "plabdab_nano_vhh"

TOOLS = [
    ("antpack",     "AntPack",     "#AD1457"),
    ("anarci",      "ANARCI",      "#E65100"),
    ("anarcii",     "ANARCI-II",   "#7B1FA2"),
    ("gracer_hmmer","GRACER-HMMER","#1565C0"),
    ("gracer_nw",   "GRACER-NW",   "#42A5F5"),
    ("immunum",     "immunum",     "#2E7D32"),
]

LENGTH_BINS = [(0, 10, "≤10"), (11, 15, "11–15"), (16, 20, "16–20"),
               (21, 25, "21–25"), (26, 30, "26–30"), (31, 999, "31+")]


def load_reference() -> pd.DataFrame:
    df = (pd.read_csv(REF_PATH)
            .dropna(subset=["sequence"])
            .drop_duplicates(subset=["sequence"])
            .reset_index(drop=True))
    def get_h3(s):
        try:
            d = ast.literal_eval(s) if isinstance(s, str) else s
            return d.get("CDRH3")
        except Exception:
            return None
    df["ref_cdrh3"] = df["cdr_sequences"].apply(get_h3)
    return df[["sequence", "ref_cdrh3"]].dropna()


def score_tool(ref: pd.DataFrame, tool: str) -> tuple[int, int]:
    tool_df = pd.read_csv(DATA_DIR / f"{tool}_{DATASET}.csv",
                          usecols=["sequence", "cdr3_aa"])
    m = tool_df.merge(ref, on="sequence", how="inner")
    scored = m[m["cdr3_aa"].notna() & m["ref_cdrh3"].notna()]
    exact = (scored["cdr3_aa"].str.upper() == scored["ref_cdrh3"].str.upper()).sum()
    return int(exact), int(len(scored))


def length_distribution(ref: pd.DataFrame) -> tuple[list[str], list[int]]:
    lengths = ref["ref_cdrh3"].str.len().astype(int)
    labels, counts = [], []
    for lo, hi, label in LENGTH_BINS:
        n = int(((lengths >= lo) & (lengths <= hi)).sum())
        labels.append(label)
        counts.append(n)
    return labels, counts


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ref = load_reference()
    print(f"  PLAbDab-nano reference: {len(ref)} unique sequences with CDRH3")

    # Panel a — per-tool CDRH3 exact-match rate
    rates, n_scored, labels, colors = [], [], [], []
    for tool, label, color in TOOLS:
        try:
            exact, n = score_tool(ref, tool)
        except FileNotFoundError:
            print(f"  Missing {tool} data — skipping")
            continue
        rates.append(exact / n * 100 if n else float("nan"))
        n_scored.append(n)
        labels.append(label)
        colors.append(color)
        print(f"  {tool}: n_scored={n}, exact={exact} ({rates[-1]:.1f}%)")

    # Panel b — CDR3 length distribution
    len_labels, len_counts = length_distribution(ref)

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

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # --- Panel a ---
    ax = axes[0]
    x = np.arange(len(labels))
    bars = ax.bar(x, rates, color=colors, alpha=0.85, width=0.6)
    for i, (r, n) in enumerate(zip(rates, n_scored)):
        ax.text(i, r + 0.03, f"{r:.1f}%\n(n={n:,})",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("CDRH3 exact-match rate vs PLAbDab-nano reference (%)")
    ax.set_ylim(99.0, 100.1)
    ax.set_title("(a) CDRH3 exact-match", fontweight="bold")

    # --- Panel b ---
    ax = axes[1]
    total = sum(len_counts)
    pct = [c / total * 100 for c in len_counts]
    bars = ax.bar(range(len(len_labels)), pct,
                  color="#1565C0", alpha=0.85, width=0.7)
    for i, (p, c) in enumerate(zip(pct, len_counts)):
        ax.text(i, p + 0.5, f"{p:.1f}%\n(n={c:,})",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(len_labels)))
    ax.set_xticklabels(len_labels)
    ax.set_xlabel("CDR3 length (aa)")
    ax.set_ylabel("% of PLAbDab-nano reference sequences")
    ax.set_ylim(0, max(pct) * 1.2)
    ax.set_title(f"(b) CDR3 length distribution (n={total:,})", fontweight="bold")

    fig.suptitle(
        "Supplementary Figure S2 — PLAbDab-nano CDRH3 concordance and CDR3 length distribution",
        fontweight="bold", fontsize=12, y=1.03,
    )
    plt.tight_layout()

    out = PLOTS_DIR / "vhh_summary_plabdab_nano.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Supp Figure S2 → {out}")


if __name__ == "__main__":
    main()
