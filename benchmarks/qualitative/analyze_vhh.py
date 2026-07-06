"""
Compute §3.7 VHH benchmark numbers from compare.py output on plabdab_nano_vhh.

Mirrors the §3.6 analysis structure with two additions:
  - CDRH3 concordance vs the PLAbDab-nano-published (structure-linked) CDR
  - CDR3 length distribution split for the §2.7 long-CDR3 tuning story

V-gene concordance is intentionally omitted: OGRDB has no VHH curation and
IMGT/GENE-DB covers only a handful of camelid V alleles, so a V-gene
concordance number would be a self-referential comparison across tools
drawing from the same tiny reference set.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/analyze_vhh.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, REGION_COLS

import pandas as pd

DATA_DIR = Path(__file__).parent / "results" / "data"
TOOLS = ["gracer_hmmer", "gracer_nw", "anarci", "anarcii", "antpack", "immunum"]
REFERENCE = "gracer_hmmer"


def parse_numbering(s):
    if pd.isna(s) or not s:
        return {}
    d = {}
    for tok in str(s).split("|"):
        if ":" in tok:
            pos, aa = tok.split(":", 1)
            d[pos] = aa
    return d


def load_tool(tool: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{tool}_plabdab_nano_vhh.csv")


def _region_populated(row) -> bool:
    return any(pd.notna(row.get(c)) and row.get(c) for c in REGION_COLS)


def _load_ground_truth():
    """Map sequence → structure-linked CDRH3 from PLAbDab-nano."""
    df = pd.read_csv(DATASETS["plabdab_nano_vhh"],
                     usecols=["sequence", "cdr_sequences"]).dropna()
    df = df.drop_duplicates(subset="sequence").reset_index(drop=True)
    gt = {}
    for _, r in df.iterrows():
        try:
            cdrs = ast.literal_eval(r["cdr_sequences"])
            gt[r["sequence"]] = cdrs.get("CDRH3")
        except (SyntaxError, ValueError):
            pass
    return gt


def _fmt(v, na="—"):
    if isinstance(v, str):
        return v
    if v != v:
        return na
    return f"{v:.1f}%"


def analyze():
    frames = {t: load_tool(t) for t in TOOLS}
    ref = frames[REFERENCE]
    n_total = len(ref)
    gt = _load_ground_truth()

    print(f"\n### VHH (n={n_total})\n")
    print(f"| Tool | Coverage | Numbering concordance | CDR/FWR annotation | CDRH3 exact match vs PLAbDab-nano |")
    print(f"| --- | --- | --- | --- | --- |")

    for tool in TOOLS:
        df = frames[tool]

        # Coverage
        cov = df["chain_type"].notna().mean() * 100

        # Numbering concordance vs GRACER-HMMER
        if tool == REFERENCE:
            num_conc = 100.0
        else:
            merged = ref[["seq_id", "numbering"]].merge(
                df[["seq_id", "numbering"]].rename(columns={"numbering": "num_t"}),
                on="seq_id", how="inner",
            ).dropna(subset=["numbering", "num_t"])
            if len(merged):
                agree_sum, n_seq = 0.0, 0
                for _, r in merged.iterrows():
                    rd = parse_numbering(r["numbering"])
                    td = parse_numbering(r["num_t"])
                    common = set(rd) & set(td)
                    if common:
                        n_seq += 1
                        agree_sum += sum(rd[p] == td[p] for p in common) / len(common)
                num_conc = 100.0 * agree_sum / n_seq if n_seq else float("nan")
            else:
                num_conc = float("nan")

        # CDR/FWR annotation availability
        numbered = df[df["chain_type"].notna()]
        if len(numbered):
            pop = numbered.apply(_region_populated, axis=1)
            pop_frac = pop.mean() * 100
            region_ann = "N/A" if pop_frac == 0.0 else pop_frac
        else:
            region_ann = float("nan")

        # CDRH3 exact match vs PLAbDab-nano ground truth
        m = df[["seq_id", "sequence", "cdr3_aa"]].dropna(subset=["cdr3_aa"])
        if len(m):
            m = m.assign(gt_cdrh3=m["sequence"].map(gt))
            m = m.dropna(subset=["gt_cdrh3"])
            if len(m):
                match_rate = (m["cdr3_aa"].str.replace("-", "") == m["gt_cdrh3"]).mean() * 100
                cdr3_match = f"{match_rate:.1f}% (n={len(m)})"
            else:
                cdr3_match = "—"
        else:
            cdr3_match = "N/A"

        per_pos = "\\*" if tool in ("anarcii", "antpack", "immunum") else ""
        print(f"| {tool} | {_fmt(cov)} | {_fmt(num_conc)}{per_pos} | {_fmt(region_ann)} | {cdr3_match} |")

    # CDR3 length distribution from the reference (GRACER-HMMER)
    print("\n### VHH CDR3 length distribution (GRACER-HMMER reference)\n")
    ref_len = ref["cdr3_aa"].dropna().str.replace("-", "").str.len()
    n = len(ref_len)
    buckets = [
        ("≤10", (0, 10)),
        ("11-15", (11, 15)),
        ("16-20", (16, 20)),
        ("21-25", (21, 25)),
        ("26-30", (26, 30)),
        ("31+",   (31, 999)),
    ]
    print(f"| Length | n | % |")
    print(f"| --- | ---: | ---: |")
    for label, (lo, hi) in buckets:
        m = ((ref_len >= lo) & (ref_len <= hi)).sum()
        pct = 100 * m / n if n else 0
        print(f"| {label} | {m} | {pct:.1f}% |")
    print(f"| **total** | **{n}** |  |")
    print(f"\nmedian={ref_len.median():.0f}, max={ref_len.max()}, mean={ref_len.mean():.1f}")


if __name__ == "__main__":
    analyze()
