"""
Adapter-contamination analysis for bulk repertoire sequencing data.

Some OAS bulk datasets contain sequences where a primer or adapter is appended
after the real CDR3, beginning with a tryptophan residue that mimics the
conserved FWR4 anchor at IMGT position 118. Tools that extend their annotation
into the adapter produce CDR3+FWR4 annotations that look like valid complete
antibodies, inflating false positive rates under standard length-based QC filters.

Methodology
-----------
Adapter-contaminated sequences are identified without any reference tool by
requiring that BOTH immunum AND ANARCI-II — the two tools with the most
aggressive extension behaviour — assign an FWR4 of length >= FWR4_MIN_LEN
that is non-canonical at BOTH ends: it neither starts with the canonical WG
motif (IMGT positions 118-119 in all known human/mouse IGH J alleles) nor
ends with the canonical J-element tail VTVSS/VTVSL (IMGT positions 124-128).
Requiring both ends to be non-canonical in two independent aggressive
annotators excludes genuine reads with point errors at a single conserved
residue and isolates sequences whose entire FWR4 is non-canonical.

For each tool, the false-positive pass rate is the fraction of
adapter-contaminated sequences on which the tool would produce output passing
a CDR3 >= CDR3_THRESH aa AND FWR4 >= FWR4_THRESH aa QC filter — i.e., the
fraction that are indistinguishable from complete antibodies under that filter.

Orthogonal validations
----------------------
Two independent checks confirm the flag captures real contamination, not
tool-agreement noise between immunum and ANARCI-II:

1. Germline FR4 divergence (NT-independent). For each flagged read, compare
   its C-terminal 11 AA to the last 11 AA of the OAS-IgBLAST-called
   `germline_alignment_aa` (a fixed germline reference, independent of any
   AA-only numbering tool). Real antibody FR4 matches germline at ~90-100%
   identity; adapter-contaminated FR4 diverges to near-random identity.

2. Negative control (bulk-vs-clean). Apply the same immunum + ANARCI-II
   consensus criterion to the paired single-cell heavy-chain dataset from
   §3.3 (OAS 1287171 IGH, n=5,000), which cannot contain 3' adapter
   contamination. The flag should fire on ~0% of clean input.

Outputs
-------
- Printed summary table (stdout)
- results/adapter_analysis_{dataset}.csv  — per-sequence labels + per-tool lengths
- results/plots/adapter_fpr_{dataset}.png — bar chart of false-positive pass rates

Usage
-----
    conda run -n better_anarci python qualitative/partial_seq_analysis.py
    conda run -n better_anarci python qualitative/partial_seq_analysis.py --datasets oas_heavy --n 50000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────

# Canonical FWR4 anchors.
# Start: IMGT positions 118-119 in all known human/mouse IGH J alleles.
# Tail:  IMGT positions 124-128 (final J-element residues) — the two variants
#        cover the human/mouse IGH J allele set.
CANONICAL_FWR4_START = "WG"
CANONICAL_FWR4_TAILS = ("VTVSS", "VTVSL")

# An adapter-contaminated sequence is flagged when BOTH of these tools
# assign a non-canonical FWR4 of at least this length.
ADAPTER_TOOLS  = ["immunum", "anarcii"]
FWR4_MIN_LEN   = 5  # minimum FWR4 length to count as a non-canonical annotation

# QC filter thresholds: sequences passing CDR3 >= X AND FWR4 >= Y are considered
# false positives when they are adapter-contaminated.
CDR3_THRESH = 8
FWR4_THRESH = 8

TOOL_ORDER  = ["anarci", "anarcii", "gracer_hmmer", "gracer_nw", "immunum"]
TOOL_LABELS = {
    "anarci":       "ANARCI",
    "anarcii":      "ANARCI-II",
    "gracer_hmmer": "GRACER-HMMER",
    "gracer_nw":    "GRACER-NW",
    "immunum":      "immunum",
}
PALETTE = {
    "anarci":       "#E65100",
    "anarcii":      "#7B1FA2",
    "gracer_hmmer": "#1565C0",
    "gracer_nw":    "#42A5F5",
    "immunum":      "#2E7D32",
}

DATA_DIR    = Path(__file__).parent / "results" / "data"
RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR   = RESULTS_DIR / "plots"

# ── Orthogonal validation config ─────────────────────────────────────────────

# Length of C-terminal window compared between read and germline for the
# FR4-divergence check. 11 matches the length of the canonical J-element AA
# tail (WGQGTLVTVSS and variants) that terminates a complete human/mouse IGH.
FR4_TAIL_LEN = 11

# Datasets used as the negative control for the flag criterion (clean paired
# single-cell heavy chains, no 3' adapter contamination expected).
NEG_CONTROL_DATASETS = ["paired"]
NEG_CONTROL_CHAIN    = "H"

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

# ── Data loading ──────────────────────────────────────────────────────────────

def load_tool_frames(dataset: str, data_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for tool in TOOL_ORDER:
        path = data_dir / f"{tool}_{dataset}.csv"
        if path.exists():
            frames[tool] = pd.read_csv(path, usecols=["cdr3_aa", "fwr4_aa"])
    return frames

# ── Adapter mask ──────────────────────────────────────────────────────────────

def build_adapter_mask(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """
    Returns a boolean Series: True where BOTH adapter-detecting tools assign
    a FWR4 of length >= FWR4_MIN_LEN that is non-canonical at BOTH ends
    (does not start with WG and does not end with VTVSS/VTVSL).
    """
    per_tool = {}
    for tool in ADAPTER_TOOLS:
        if tool not in frames:
            raise RuntimeError(f"Adapter-detection tool '{tool}' not in loaded frames")
        fwr4 = frames[tool]["fwr4_aa"].fillna("").str.upper()
        long_enough  = fwr4.str.len() >= FWR4_MIN_LEN
        bad_start    = ~fwr4.str.startswith(CANONICAL_FWR4_START)
        bad_tail     = ~fwr4.str.endswith(CANONICAL_FWR4_TAILS)
        per_tool[tool] = long_enough & bad_start & bad_tail

    mask = pd.Series(True, index=per_tool[ADAPTER_TOOLS[0]].index)
    for series in per_tool.values():
        mask = mask & series
    return mask

# ── Analysis ──────────────────────────────────────────────────────────────────

def compute_pass_rate(df: pd.DataFrame, mask: pd.Series) -> float:
    """Fraction of masked sequences passing CDR3_THRESH AND FWR4_THRESH."""
    cdr3_len = df["cdr3_aa"].fillna("").str.len()
    fwr4_len = df["fwr4_aa"].fillna("").str.len()
    passes   = (cdr3_len >= CDR3_THRESH) & (fwr4_len >= FWR4_THRESH)
    return passes[mask].mean() * 100

# ── Orthogonal validation ─────────────────────────────────────────────────────

def load_oas_germline_ref(dataset: str, n: int) -> pd.DataFrame | None:
    """
    Load the OAS source file for `dataset` and return a DataFrame aligned
    row-by-row with the tool CSVs (which use compare.load_sequences_ordered:
    first n non-null sequence_alignment_aa rows in file order).

    Returns None if the source is not a single-file OAS dump (i.e., we cannot
    do the row-index-aligned germline lookup).
    """
    from utils import DATASETS
    path = DATASETS.get(dataset)
    if path is None or isinstance(path, list):
        return None
    if dataset not in ("oas_heavy", "oas_kappa", "oas_lambda"):
        return None
    df = pd.read_csv(
        path, skiprows=1, nrows=n,
        usecols=["sequence_alignment_aa", "germline_alignment_aa"],
    )
    df = df.dropna(subset=["sequence_alignment_aa"]).reset_index(drop=True)
    return df.iloc[:n].reset_index(drop=True)


def _tail_identity(read: str, germ: str, tail_len: int) -> float:
    """
    Per-position identity between the last `tail_len` residues of `read` and
    `germ`. Positions where germline is X or - are excluded from the match
    count but retained in the denominator (a divergent read position over an
    ambiguous germline position still counts as a mismatch).
    """
    if not isinstance(read, str) or not isinstance(germ, str):
        return float("nan")
    r, g = read[-tail_len:], germ[-tail_len:]
    n = min(len(r), len(g))
    if n < 4:
        return float("nan")
    r, g = r[-n:], g[-n:]
    matches = sum(1 for a, b in zip(r, g) if a == b and a not in ("X", "-"))
    return matches / n


def validate_flag_via_germline(
    dataset: str, adapter_mask: pd.Series, out_dir: Path, n: int,
) -> pd.Series | None:
    """
    Orthogonal validation of the adapter flag using the OAS-IgBLAST
    germline_alignment_aa reference. For each read, compute the per-position
    identity between the C-terminal FR4_TAIL_LEN AA and the corresponding
    germline positions. Real antibodies match at ~1.0; adapter-contaminated
    reads diverge. Prints a summary comparing flagged vs unflagged reads.

    Returns a per-read Series of tail identities (or None if unavailable).
    """
    ref = load_oas_germline_ref(dataset, n)
    if ref is None:
        print("  Orthogonal germline validation: not applicable for this dataset")
        return None
    if len(ref) != len(adapter_mask):
        print(f"  Orthogonal germline validation: row count mismatch "
              f"({len(ref)} OAS vs {len(adapter_mask)} tool) — skipping")
        return None

    identity = pd.Series(
        [_tail_identity(r, g, FR4_TAIL_LEN)
         for r, g in zip(ref["sequence_alignment_aa"],
                         ref["germline_alignment_aa"])],
        index=adapter_mask.index, name="germline_fr4_identity",
    )
    flagged   = identity[adapter_mask]
    unflagged = identity[~adapter_mask]

    print("\nOrthogonal validation — read vs germline C-terminal identity")
    print(f"  (last {FR4_TAIL_LEN} AA of sequence_alignment_aa vs "
          f"germline_alignment_aa; independent of AA-only numbering tools)")
    print()
    print(f"  {'Group':<28} {'n':>7} {'mean':>7} {'median':>7} "
          f"{'<0.5':>7} {'<0.2':>7}")
    print("  " + "-" * 68)
    for label, series in (("Flagged (contaminated?)", flagged),
                          ("Unflagged (baseline)",    unflagged)):
        s = series.dropna()
        print(f"  {label:<28} {len(s):>7,} {s.mean():>7.3f} "
              f"{s.median():>7.3f} {(s < 0.5).mean() * 100:>6.1f}% "
              f"{(s < 0.2).mean() * 100:>6.1f}%")
    print()
    return identity


def validate_flag_negative_control(data_dir: Path) -> None:
    """
    Apply the immunum + ANARCI-II consensus criterion to the paired
    single-cell heavy-chain dataset (clean, no 3' adapter contamination
    expected). Report the flag rate — should be near-zero.
    """
    for dataset in NEG_CONTROL_DATASETS:
        try:
            frames = load_tool_frames(dataset, data_dir)
        except FileNotFoundError:
            continue
        if not all(t in frames for t in ADAPTER_TOOLS):
            continue
        try:
            chain_col = pd.read_csv(
                data_dir / f"{ADAPTER_TOOLS[0]}_{dataset}.csv",
                usecols=["chain_type"],
            )["chain_type"]
        except (FileNotFoundError, ValueError):
            continue

        # Restrict to heavy chains — flag criterion is IGH-specific
        mask_chain = (chain_col == NEG_CONTROL_CHAIN).values
        clean_frames = {t: frames[t].iloc[mask_chain].reset_index(drop=True)
                        for t in frames}
        clean_mask = build_adapter_mask(clean_frames)
        n = len(clean_mask); fired = int(clean_mask.sum())
        print(f"\nNegative control — flag on clean paired single-cell {NEG_CONTROL_CHAIN}")
        print(f"  Dataset: {dataset}  chain: {NEG_CONTROL_CHAIN}  n={n:,}")
        print(f"  Flagged as contaminated: {fired:,} "
              f"({fired / n * 100:.2f}%)  "
              f"[expected ≈ 0% on clean input]\n")


# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary(frames: dict[str, pd.DataFrame], adapter_mask: pd.Series,
                  dataset: str) -> None:
    n_total   = len(adapter_mask)
    n_adapter = adapter_mask.sum()
    print(f"\n{'='*70}")
    print(f"Dataset: {dataset}  (n={n_total:,})")
    tail_str = "/".join(CANONICAL_FWR4_TAILS)
    print(f"\nAdapter contamination definition:")
    print(f"  BOTH {' and '.join(ADAPTER_TOOLS)} assign FWR4 >= {FWR4_MIN_LEN} aa "
          f"NOT starting with '{CANONICAL_FWR4_START}' and NOT ending with '{tail_str}'")
    print(f"  Adapter-contaminated sequences: {n_adapter:,} ({n_adapter/n_total*100:.1f}%)")
    print()
    print(f"QC filter applied to adapter-contaminated sequences:")
    print(f"  CDR3 >= {CDR3_THRESH} aa  AND  FWR4 >= {FWR4_THRESH} aa")
    print(f"  (fraction that would pass = false positive pass rate)")
    print()
    print(f"  {'Tool':<16}  {'FPR on adapter seqs':>20}  {'CDR3 coverage (all)':>20}")
    print("  " + "-" * 62)
    tools_present = [t for t in TOOL_ORDER if t in frames]
    for tool in tools_present:
        df  = frames[tool]
        fpr = compute_pass_rate(df, adapter_mask)
        cov = df["cdr3_aa"].notna().mean() * 100
        print(f"  {TOOL_LABELS[tool]:<16}  {fpr:>19.1f}%  {cov:>19.1f}%")
    print()

# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_fpr(frames: dict[str, pd.DataFrame], adapter_mask: pd.Series,
             dataset: str, out_dir: Path) -> None:
    if adapter_mask.sum() == 0:
        print(f"  No adapter sequences detected for {dataset}, skipping plot")
        return

    tools_present = [t for t in TOOL_ORDER if t in frames]
    fprs = [compute_pass_rate(frames[t], adapter_mask) for t in tools_present]
    labels = [TOOL_LABELS[t] for t in tools_present]
    colors = [PALETTE[t]     for t in tools_present]

    fig, ax = plt.subplots(figsize=(max(6, len(tools_present) * 1.4), 5))
    bars = ax.bar(range(len(tools_present)), fprs, color=colors, alpha=0.85, width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(tools_present)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(f"CDR3 ≥ {CDR3_THRESH} aa AND FWR4 ≥ {FWR4_THRESH} aa (%)")
    ax.set_ylim(0, 110)
    ax.set_title(
        f"False-positive pass rate on adapter-contaminated sequences — {dataset}\n"
        f"(n={adapter_mask.sum():,} sequences; lower = more conservative)",
        fontsize=11, fontweight="bold",
    )
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()

    out = out_dir / f"adapter_fpr_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot → {out}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["oas_heavy"],
        choices=list(DATASETS), metavar="DATASET",
    )
    parser.add_argument("--n", type=int, default=50_000,
                        help="Number of sequences per dataset (default: 50000)")
    parser.add_argument("--data-dir", type=Path, default=str(DATA_DIR))
    parser.add_argument("--outdir",   type=Path, default=str(RESULTS_DIR))
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    plots_dir = Path(args.outdir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\nAnalysing: {dataset}")
        frames = load_tool_frames(dataset, data_dir)
        if not frames:
            print(f"  No data found in {data_dir} for '{dataset}'")
            continue

        try:
            adapter_mask = build_adapter_mask(frames)
        except RuntimeError as e:
            print(f"  Skipping: {e}")
            continue

        print_summary(frames, adapter_mask, dataset)
        plot_fpr(frames, adapter_mask, dataset, plots_dir)

        identity = validate_flag_via_germline(
            dataset, adapter_mask, plots_dir, n=args.n,
        )
        validate_flag_negative_control(data_dir)

        # Save per-sequence labels
        out_csv = Path(args.outdir) / f"adapter_analysis_{dataset}.csv"
        result_df = pd.DataFrame({"adapter_contaminated": adapter_mask})
        if identity is not None:
            result_df["germline_fr4_identity"] = identity.values
        for tool in TOOL_ORDER:
            if tool in frames:
                result_df[f"{tool}_cdr3_len"] = frames[tool]["cdr3_aa"].str.len()
                result_df[f"{tool}_fwr4_len"] = frames[tool]["fwr4_aa"].str.len()
        result_df.to_csv(out_csv, index=False)
        print(f"  Results CSV → {out_csv}")

    print("\nDone.")


if __name__ == "__main__":
    main()
