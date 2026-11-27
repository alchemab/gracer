"""
Frameshifted-J analysis for bulk repertoire sequencing data.

A single-base insertion or deletion inside the J segment (typically a
sequencing error) shifts the reading frame, so the amino-acid translation
from that point on is out-of-frame J sequence rather than FR4. The read still
carries a tryptophan near IMGT 118, so tools that extend the alignment through
the frameshift output an FR4 that looks complete, and downstream length-based
quality filters cannot tell it from a real one.

Methodology
-----------
The reference set is defined from the nucleotide level, independently of every
amino-acid numbering tool under test: a read is J-frameshifted when IgBLAST's J
alignment, as shipped in the OAS export (`j_cigar`), has a net indel length
that is not a multiple of 3.

For each tool, the false-positive pass rate is the fraction of J-frameshifted
reads on which the tool produces output passing a CDR3 >= CDR3_THRESH aa AND
FWR4 >= FWR4_THRESH aa QC filter — i.e., the fraction that are
indistinguishable from complete antibodies under that filter. The same filter
applied to reads with no J indel is the control: every tool should pass those.

Supporting checks
-----------------
1. Germline FR4 divergence. For each read, compare its C-terminal 11 AA to the
   last 11 AA of the OAS-IgBLAST `germline_alignment_aa`. In-frame FR4 matches
   germline at ~90-100% identity; frameshifted FR4 diverges.

2. Clean single-cell data. Report the J-frameshift rate on the paired
   single-cell heavy-chain dataset of Supplementary Section S8 (OAS 1287171), where it should be
   ~0%, showing the artefact is a property of the bulk data.

Outputs
-------
- Printed summary table (stdout)
- results/j_frameshift_analysis_{dataset}.csv — per-sequence labels + per-tool lengths
- results/plots/j_frameshift_fpr_{dataset}.png — bar chart of false-positive pass rates

Usage
-----
    python qualitative/partial_seq_analysis.py
    python qualitative/partial_seq_analysis.py --datasets oas_heavy --n 50000
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import matplotlib
from utils import DATASETS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────

# QC filter thresholds: J-frameshifted sequences passing CDR3 >= X AND
# FWR4 >= Y are false positives.
CDR3_THRESH = 8
FWR4_THRESH = 8

TOOL_ORDER = ["anarci", "anarcii", "gracer_hmmer", "gracer_nw", "immunum", "antpack"]
TOOL_LABELS = {
    "anarci": "ANARCI",
    "anarcii": "ANARCII",
    "gracer_hmmer": "GRACER-HMMER",
    "gracer_nw": "GRACER-NW",
    "immunum": "immunum",
    "antpack": "AntPack",
}
PALETTE = {
    "anarci": "#E65100",
    "anarcii": "#7B1FA2",
    "gracer_hmmer": "#1565C0",
    "gracer_nw": "#42A5F5",
    "immunum": "#2E7D32",
    "antpack": "#757575",
}
# AntPack rejects most of these reads outright, so its pass rate is reported
# but left out of the plot (see Supplementary Section S11).
PLOT_EXCLUDE = {"antpack"}

DATA_DIR = Path(__file__).parent / "results" / "data"
RESULTS_DIR = Path(__file__).parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Length of C-terminal window compared between read and germline for the
# FR4-divergence check. 11 matches the length of the canonical J-element AA
# tail (WGQGTLVTVSS and variants) that terminates a complete human/mouse IGH.
FR4_TAIL_LEN = 11

# Clean paired single-cell heavy chains, where J frameshifts should be absent.
CLEAN_DATASET = "paired"
CLEAN_N = 5_000

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    }
)

# ── Data loading ──────────────────────────────────────────────────────────────


def load_tool_frames(dataset: str, data_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for tool in TOOL_ORDER:
        path = data_dir / f"{tool}_{dataset}.csv"
        if path.exists():
            frames[tool] = pd.read_csv(path, usecols=["cdr3_aa", "fwr4_aa"])
    return frames


def load_oas_reference(dataset: str, n: int) -> pd.DataFrame | None:
    """
    Load the OAS source file for `dataset`, aligned row-by-row with the tool
    CSVs (which use utils.load_sequences: first n non-null
    sequence_alignment_aa rows in file order).

    Returns None if the source is not a single-file OAS dump.
    """
    path = DATASETS.get(dataset)
    if path is None or isinstance(path, list):
        return None
    if dataset not in ("oas_heavy", "oas_kappa", "oas_lambda"):
        return None
    df = pd.read_csv(
        path,
        skiprows=1,
        nrows=n,
        usecols=["sequence_alignment_aa", "germline_alignment_aa", "j_cigar"],
    )
    df = df.dropna(subset=["sequence_alignment_aa"]).reset_index(drop=True)
    return df.iloc[:n].reset_index(drop=True)


# ── Reference set ─────────────────────────────────────────────────────────────


def net_indel(cigar: object) -> int:
    """Net indel length (insertions minus deletions) of a CIGAR string."""
    c = str(cigar)
    ins = sum(int(x) for x in re.findall(r"(\d+)I", c))
    dels = sum(int(x) for x in re.findall(r"(\d+)D", c))
    return ins - dels


def has_indel(cigar: object) -> bool:
    return bool(re.search(r"\d+[ID]", str(cigar)))


def build_masks(ref: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Returns (frameshift, intact): reads whose IgBLAST J alignment shifts the
    frame, and reads whose J alignment has no indel at all (the control).
    """
    frameshift = ref["j_cigar"].map(net_indel) % 3 != 0
    intact = ~ref["j_cigar"].map(has_indel)
    return frameshift, intact


# ── Analysis ──────────────────────────────────────────────────────────────────


def compute_pass_rate(df: pd.DataFrame, mask: pd.Series) -> float:
    """Fraction of masked sequences passing CDR3_THRESH AND FWR4_THRESH."""
    cdr3_len = df["cdr3_aa"].fillna("").str.len()
    fwr4_len = df["fwr4_aa"].fillna("").str.len()
    passes = (cdr3_len >= CDR3_THRESH) & (fwr4_len >= FWR4_THRESH)
    return passes[mask.values].mean() * 100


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


def germline_fr4_identity(ref: pd.DataFrame, frameshift: pd.Series) -> pd.Series:
    """
    Per-read identity between the C-terminal FR4_TAIL_LEN AA and the
    IgBLAST-called germline, with a summary comparing frameshifted reads to
    the rest.
    """
    identity = pd.Series(
        [
            _tail_identity(r, g, FR4_TAIL_LEN)
            for r, g in zip(ref["sequence_alignment_aa"], ref["germline_alignment_aa"])
        ],
        name="germline_fr4_identity",
    )
    print("\nGermline FR4 divergence — read vs germline C-terminal identity")
    print(f"  (last {FR4_TAIL_LEN} AA of sequence_alignment_aa vs germline_alignment_aa)")
    print()
    print(f"  {'Group':<28} {'n':>7} {'mean':>7} {'median':>7} {'<0.5':>7} {'<0.2':>7}")
    print("  " + "-" * 68)
    for label, series in (
        ("J-frameshifted", identity[frameshift.values]),
        ("Other reads", identity[~frameshift.values]),
    ):
        s = series.dropna()
        print(
            f"  {label:<28} {len(s):>7,} {s.mean():>7.3f} "
            f"{s.median():>7.3f} {(s < 0.5).mean() * 100:>6.1f}% "
            f"{(s < 0.2).mean() * 100:>6.1f}%"
        )
    print()
    return identity


def clean_frameshift_rate() -> None:
    """J-frameshift rate on clean paired single-cell heavy chains."""
    path = DATASETS.get(CLEAN_DATASET)
    if path is None or isinstance(path, list):
        return
    df = pd.read_csv(
        path, skiprows=1, nrows=CLEAN_N, usecols=["sequence_alignment_aa_heavy", "j_cigar_heavy"]
    )
    df = df.dropna(subset=["sequence_alignment_aa_heavy"])
    fired = int((df["j_cigar_heavy"].map(net_indel) % 3 != 0).sum())
    print(f"\nClean single-cell control — {CLEAN_DATASET} heavy chains, n={len(df):,}")
    print(f"  J-frameshifted: {fired:,} ({fired / len(df) * 100:.2f}%)  [expected ≈ 0%]\n")


# ── Summary ───────────────────────────────────────────────────────────────────


def print_summary(
    frames: dict[str, pd.DataFrame], frameshift: pd.Series, intact: pd.Series, dataset: str
) -> None:
    n_total = len(frameshift)
    n_fs = int(frameshift.sum())
    print(f"\n{'=' * 78}")
    print(f"Dataset: {dataset}  (n={n_total:,})")
    print("\nReference set: IgBLAST J alignment with a net indel not a multiple of 3")
    print(f"  J-frameshifted reads: {n_fs:,} ({n_fs / n_total * 100:.1f}%)")
    print(f"  Control (no J indel): {int(intact.sum()):,}")
    print()
    print(f"QC filter: CDR3 >= {CDR3_THRESH} aa  AND  FWR4 >= {FWR4_THRESH} aa")
    print()
    print(
        f"  {'Tool':<14} {'pass, frameshifted':>20} {'pass, control':>15} "
        f"{'output on frameshifted':>24}"
    )
    print("  " + "-" * 76)
    for tool in [t for t in TOOL_ORDER if t in frames]:
        df = frames[tool]
        cov = df["cdr3_aa"].notna()[frameshift.values].mean() * 100
        print(
            f"  {TOOL_LABELS[tool]:<14} {compute_pass_rate(df, frameshift):>19.1f}% "
            f"{compute_pass_rate(df, intact):>14.1f}% {cov:>23.1f}%"
        )
    print()


# ── Plot ──────────────────────────────────────────────────────────────────────


def plot_fpr(
    frames: dict[str, pd.DataFrame], frameshift: pd.Series, dataset: str, out_dir: Path
) -> None:
    tools_present = [t for t in TOOL_ORDER if t in frames and t not in PLOT_EXCLUDE]
    fprs = [compute_pass_rate(frames[t], frameshift) for t in tools_present]
    labels = [TOOL_LABELS[t] for t in tools_present]
    colors = [PALETTE[t] for t in tools_present]

    fig, ax = plt.subplots(figsize=(max(6, len(tools_present) * 1.4), 5))
    bars = ax.bar(range(len(tools_present)), fprs, color=colors, alpha=0.85, width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(tools_present)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(f"CDR3 ≥ {CDR3_THRESH} aa AND FWR4 ≥ {FWR4_THRESH} aa (%)")
    ax.set_ylim(0, 110)
    ax.set_title(
        f"False-positive pass rate on J-frameshifted reads — {dataset}\n"
        f"(n={int(frameshift.sum()):,} sequences; lower = more conservative)",
        fontsize=11,
        fontweight="bold",
    )
    ax.axhline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()

    out = out_dir / f"j_frameshift_fpr_{dataset}.png"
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
        "--datasets",
        nargs="+",
        default=["oas_heavy"],
        choices=list(DATASETS),
        metavar="DATASET",
    )
    parser.add_argument(
        "--n", type=int, default=50_000, help="Number of sequences per dataset (default: 50000)"
    )
    parser.add_argument("--data-dir", type=Path, default=str(DATA_DIR))
    parser.add_argument("--outdir", type=Path, default=str(RESULTS_DIR))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    plots_dir = Path(args.outdir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\nAnalysing: {dataset}")
        frames = load_tool_frames(dataset, data_dir)
        if not frames:
            print(f"  No data found in {data_dir} for '{dataset}'")
            continue
        ref = load_oas_reference(dataset, args.n)
        if ref is None:
            print(f"  Skipping: '{dataset}' has no OAS IgBLAST reference")
            continue
        for tool, df in frames.items():
            if len(df) != len(ref):
                raise RuntimeError(
                    f"Row-count mismatch: {tool} has {len(df):,} rows, "
                    f"OAS reference has {len(ref):,}"
                )

        frameshift, intact = build_masks(ref)
        print_summary(frames, frameshift, intact, dataset)
        plot_fpr(frames, frameshift, dataset, plots_dir)
        identity = germline_fr4_identity(ref, frameshift)
        clean_frameshift_rate()

        out_csv = Path(args.outdir) / f"j_frameshift_analysis_{dataset}.csv"
        result_df = pd.DataFrame(
            {
                "j_frameshift": frameshift.values,
                "j_intact": intact.values,
                "germline_fr4_identity": identity.values,
            }
        )
        for tool in TOOL_ORDER:
            if tool in frames:
                result_df[f"{tool}_cdr3_len"] = frames[tool]["cdr3_aa"].str.len()
                result_df[f"{tool}_fwr4_len"] = frames[tool]["fwr4_aa"].str.len()
        result_df.to_csv(out_csv, index=False)
        print(f"  Results CSV → {out_csv}")

    print("\nDone.")


if __name__ == "__main__":
    main()
