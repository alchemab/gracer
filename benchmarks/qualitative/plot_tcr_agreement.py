"""
Figure 7 — TCR numbering position concordance by IMGT region, per chain.

Splits the 10,000-sequence OTS paired subsample (5,000 TRB then 5,000 TRA,
per compare.py's beta-first-then-alpha ordering) into TRB and TRA panels
and, within each, reports per-tool mean per-position disagreement rate
vs the GRACER-HMMER reference numbering, bucketed by IMGT region
(FR1 1-26, CDR1 27-38, FR2 39-55, CDR2 56-65, FR3 66-104, CDR3 105-117,
FR4 118-128).

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_tcr_agreement.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import IMGT_REGIONS  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"
PLOTS_DIR = Path(__file__).parent / "results" / "plots"

DATASET = "ots_paired"
REFERENCE = "gracer_hmmer"
TOOLS = ["anarci", "anarcii", "gracer_nw", "antpack", "immunum"]

TOOL_LABELS = {
    "anarci":       "ANARCI",
    "anarcii":      "ANARCI-II",
    "gracer_nw":    "GRACER-NW",
    "antpack":      "AntPack",
    "immunum":      "immunum",
}
PALETTE = {
    "anarci":   "#E65100",
    "anarcii":  "#7B1FA2",
    "gracer_nw":"#42A5F5",
    "antpack":  "#AD1457",
    "immunum":  "#2E7D32",
}

# Region ordering — display left-to-right N→C
REGIONS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]
REGION_LABELS = {
    "fwr1_aa": "FR1", "cdr1_aa": "CDR1",
    "fwr2_aa": "FR2", "cdr2_aa": "CDR2",
    "fwr3_aa": "FR3", "cdr3_aa": "CDR3",
    "fwr4_aa": "FR4",
}


def parse_numbering(s):
    if pd.isna(s) or not s:
        return {}
    out = {}
    for tok in str(s).split("|"):
        if ":" in tok:
            pos, aa = tok.split(":", 1)
            out[pos] = aa
    return out


def pos_to_region(pos_str: str) -> str | None:
    """Map an IMGT position token (e.g. '112', '112A') to a region key."""
    ipos = int("".join(c for c in pos_str if c.isdigit()))
    for r, (lo, hi) in IMGT_REGIONS.items():
        if lo <= ipos <= hi:
            return r
    return None


def per_region_disagreement(ref_df: pd.DataFrame,
                            tool_df: pd.DataFrame) -> dict[str, float]:
    """
    For each region, mean per-position disagreement between tool and reference,
    averaged over sequences numbered by both.
    """
    merged = ref_df[["seq_id", "numbering"]].merge(
        tool_df[["seq_id", "numbering"]].rename(columns={"numbering": "numbering_tool"}),
        on="seq_id", how="inner",
    ).dropna(subset=["numbering", "numbering_tool"])
    if merged.empty:
        return {r: float("nan") for r in REGIONS}

    # per-region running sum of disagreement fractions + count of sequences with data
    sum_disagree = {r: 0.0 for r in REGIONS}
    n_seq = {r: 0 for r in REGIONS}

    for _, row in merged.iterrows():
        ref_d = parse_numbering(row["numbering"])
        tool_d = parse_numbering(row["numbering_tool"])
        common = set(ref_d) & set(tool_d)
        if not common:
            continue
        # bucket positions to regions
        buckets = {r: [] for r in REGIONS}
        for pos in common:
            region = pos_to_region(pos)
            if region is None:
                continue
            buckets[region].append(ref_d[pos] != tool_d[pos])
        for r in REGIONS:
            if buckets[r]:
                sum_disagree[r] += sum(buckets[r]) / len(buckets[r])
                n_seq[r] += 1

    return {
        r: (sum_disagree[r] / n_seq[r] * 100 if n_seq[r] else float("nan"))
        for r in REGIONS
    }


def load_tool(tool: str) -> pd.DataFrame:
    p = DATA_DIR / f"{tool}_{DATASET}.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def split_by_chain(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """OTS compare.py loads beta_0..N-1 then alpha_N..2N-1. Split by seq_id."""
    n = len(df)
    half = n // 2
    return {
        "TRB": df.iloc[:half].reset_index(drop=True),
        "TRA": df.iloc[half:].reset_index(drop=True),
    }


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ref = load_tool(REFERENCE)
    ref_by_chain = split_by_chain(ref)

    # results[chain][tool][region] = disagreement %
    results: dict[str, dict[str, dict[str, float]]] = {"TRB": {}, "TRA": {}}
    for tool in TOOLS:
        try:
            df = load_tool(tool)
        except FileNotFoundError:
            print(f"  Missing {tool} data — skipping")
            continue
        for chain, df_chain in split_by_chain(df).items():
            results[chain][tool] = per_region_disagreement(ref_by_chain[chain], df_chain)

    _plot(results)


def _plot(results: dict[str, dict[str, dict[str, float]]]) -> None:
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

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, chain in zip(axes, ("TRB", "TRA")):
        chain_res = results[chain]
        tools_present = [t for t in TOOLS if t in chain_res]
        n_tools = len(tools_present)
        n_regions = len(REGIONS)
        x = np.arange(n_regions)
        width = 0.8 / max(n_tools, 1)
        for i, tool in enumerate(tools_present):
            vals = [chain_res[tool].get(r, float("nan")) for r in REGIONS]
            offset = (i - (n_tools - 1) / 2) * width
            ax.bar(x + offset, vals, width=width * 0.9,
                   color=PALETTE[tool], alpha=0.85,
                   label=TOOL_LABELS[tool])
        ax.set_xticks(x)
        ax.set_xticklabels([REGION_LABELS[r] for r in REGIONS])
        ax.set_title(f"{chain} (n=5,000)", fontweight="bold")
        ax.set_xlabel("IMGT region")
    axes[0].set_ylabel("Mean % positions disagreeing with GRACER-HMMER")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)

    fig.suptitle(
        "TCR numbering concordance by IMGT region (OTS paired, vs GRACER-HMMER)",
        fontweight="bold", fontsize=12, y=1.02,
    )
    plt.tight_layout()

    out = PLOTS_DIR / "tcr_agreement_ots_paired.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure 7 → {out}")


if __name__ == "__main__":
    main()
