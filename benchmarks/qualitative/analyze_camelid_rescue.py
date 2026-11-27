"""
Measure the long-CDR3 rescue rate on bactrian camel bulk repertoire (OAS Li 2017).

Compares GRACER-HMMER (with V-J junction tuning) against ANARCI (default HMM
transitions, no tuning) on ~50k raw bactrian camel heavy-chain sequences. The
tuning story: ANARCI's default HMM prefers V-only local alignments for CDR3s
above ~30 AA, truncating the annotation before FR4. GRACER's boosted I→I
transition at position 108 (Supplementary Section S3) rescues these. The empirical prediction is
that on a bulk immunised camelid repertoire — which contains VHH with
naturally long CDR3s — GRACER produces full FR4 annotations for a
non-trivial fraction of sequences ANARCI leaves truncated.

Usage (from benchmarks/):
    python qualitative/analyze_camelid_rescue.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd  # noqa: E402
from utils import len_nogap  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"

# FR4 length threshold below which we consider it truncated / incomplete.
# Canonical VHH FR4 is 11 residues (WGXGTQVTVSS-like); 8 is the same QC
# threshold used in Supplementary Section S11 for J-frameshifted reads.
_FR4_MIN = 8


def analyze():
    gh = pd.read_csv(DATA_DIR / "gracer_hmmer_oas_camelid_heavy.csv")
    an = pd.read_csv(DATA_DIR / "anarci_oas_camelid_heavy.csv")

    for name, df in (("GRACER-HMMER", gh), ("ANARCI", an)):
        df["_cdr3_len"] = df["cdr3_aa"].apply(len_nogap)
        df["_fr4_len"] = df["fwr4_aa"].apply(len_nogap)
        df["_full"] = df["_fr4_len"] >= _FR4_MIN

    m = (
        gh[["seq_id", "sequence", "_cdr3_len", "_full"]]
        .rename(columns={"_cdr3_len": "gh_cdr3", "_full": "gh_full"})
        .merge(
            an[["seq_id", "_cdr3_len", "_full"]].rename(
                columns={"_cdr3_len": "an_cdr3", "_full": "an_full"}
            ),
            on="seq_id",
        )
    )
    m["seq_len"] = m["sequence"].str.len()
    N = len(m)

    print(f"\nBactrian camel heavy bulk (OAS Li 2017): N = {N:,} unique sequences\n")

    # Overall FR4 success rate
    gh_full = m["gh_full"].sum()
    an_full = m["an_full"].sum()
    print(f"Full FR4 (≥{_FR4_MIN} residues) present:")
    print(f"  GRACER: {gh_full:,} ({100 * gh_full / N:.1f}%)")
    print(f"  ANARCI: {an_full:,} ({100 * an_full / N:.1f}%)")

    # Rescue: sequences where GRACER numbered fully but ANARCI didn't
    rescued = m[m["gh_full"] & ~m["an_full"]]
    inverse = m[~m["gh_full"] & m["an_full"]]
    print("\nRescued by GRACER tuning (GRACER full, ANARCI truncated):")
    print(f"  {len(rescued):,} sequences ({100 * len(rescued) / N:.2f}% of all reads)")
    print("Reverse case (ANARCI full, GRACER truncated):")
    print(f"  {len(inverse):,} sequences ({100 * len(inverse) / N:.2f}% of all reads)")

    # CDR3 length distribution of rescued sequences (per GRACER)
    print("\nCDR3 length distribution of rescued sequences (GRACER-called):")
    buckets = [
        ("≤20", lambda x: x <= 20),
        ("21-25", lambda x: 21 <= x <= 25),
        ("26-30", lambda x: 26 <= x <= 30),
        ("31-35", lambda x: 31 <= x <= 35),
        ("36-40", lambda x: 36 <= x <= 40),
        ("41+", lambda x: x >= 41),
    ]
    for label, pred in buckets:
        subset = rescued[rescued["gh_cdr3"].apply(pred)]
        total_in_bucket = m[m["gh_cdr3"].apply(pred)]
        n_rescued = len(subset)
        n_bucket = len(total_in_bucket)
        rate = 100 * n_rescued / n_bucket if n_bucket else 0
        print(
            f"  CDR3 {label:5s}: {n_rescued:5d} rescued / {n_bucket:5d} in bucket "
            f"({rate:5.1f}% of bucket rescued)"
        )

    # CDR3 length distribution overall — GRACER vs ANARCI, split by tool
    print("\nCDR3 length distribution (GRACER vs ANARCI):")
    print("| bucket | GRACER n | ANARCI n |")
    print("| --- | ---: | ---: |")
    for label, pred in buckets:
        gh_n = m["gh_cdr3"].apply(pred).sum()
        an_n = m["an_cdr3"].apply(pred).sum()
        print(f"| {label:5s} | {gh_n:6d} | {an_n:6d} |")

    print(f"\nMax CDR3 length: GRACER={m['gh_cdr3'].max()}, ANARCI={m['an_cdr3'].max()}")


if __name__ == "__main__":
    analyze()
