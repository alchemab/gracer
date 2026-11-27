"""
Survey of reads in OAS that fast numbering tools pass as complete antibodies
but GRACER does not — beyond the J frameshifts of Supplementary Section S11.

Samples ROWS_PER_UNIT reads from each of N_UNITS randomly chosen OAS human
heavy-chain Illumina units (one per study), numbers them with every tool and
keeps IgBLAST's own annotation from the OAS export alongside. A read "passes"
when a tool reports CDR3 >= 8 aa and FR4 >= 8 aa. Discordant reads (ANARCII or
immunum pass, GRACER-HMMER does not) are classified from IgBLAST evidence:

  - J frameshift: net J indel not a multiple of 3 (Supplementary Section S11);
  - FR4 divergence: last 11 residues share < 50% identity with the
    IgBLAST-called germline, with no J indel;
  - J truncated: IgBLAST's J alignment stops > 6 nt short of the germline end;
  - none of the above: no IgBLAST evidence of an artefact (a possible GRACER
    false negative, reported as such).

Outputs results/oas_artefact_survey.csv (one row per read) and a summary.

Usage (from benchmarks/, needs network access to OAS):
    python qualitative/oas_artefact_survey.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from analyze_hiv_rescue import run_tool  # noqa: E402
from j_frameshift_replication import first_indel_from_end  # noqa: E402
from oas_frameshift_prevalence import CACHE_DIR as OAS_CACHE  # noqa: E402
from oas_frameshift_prevalence import list_units, stream_rows
from partial_seq_analysis import _tail_identity, has_indel, net_indel  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = RESULTS_DIR / "data" / "oas_artefact_survey"
N_UNITS = 40
ROWS_PER_UNIT = 1_000
SEED = 1
QC = 8
KEEP = [
    "sequence_alignment_aa",
    "germline_alignment_aa",
    "j_cigar",
    "j_sequence_alignment",
    "j_germline_alignment",
    "j_germline_end",
    "j_call",
    "v_identity",
    "j_identity",
    "cdr3_aa",
    "fwr4_aa",
    "ANARCI_status",
]
TOOLS = {
    "gracer_hmmer": "GRACER-HMMER",
    "gracer_nw": "GRACER-NW",
    "anarci": "ANARCI",
    "anarcii": "ANARCII",
    "immunum": "immunum",
}


def sample_reads() -> pd.DataFrame:
    cache = CACHE_DIR / "reads.csv"
    if cache.exists():
        return pd.read_csv(cache)
    units = list_units()
    ena = pd.read_csv(OAS_CACHE / "ena_platforms.csv")
    heavy = units[(units["organism"] == "human") & (units["chain"] == "Heavy")].merge(
        ena[["run_accession", "instrument_platform"]], left_on="run", right_on="run_accession"
    )
    pool = (
        heavy[heavy["instrument_platform"] == "ILLUMINA"]
        .sort_values("unique", ascending=False)
        .drop_duplicates("study")
    )
    pick = pool.sample(min(N_UNITS, len(pool)), random_state=SEED)
    parts = []
    for _, u in pick.iterrows():
        rows = stream_rows(u["url"], ROWS_PER_UNIT)
        rows = rows[[c for c in KEEP if c in rows.columns]]
        rows = rows[rows["sequence_alignment_aa"] != ""]
        parts.append(rows.assign(study=u["study"], file=u["file"]))
        print(f"    {u['study']:28s} {len(rows):,}", flush=True)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("sequence_alignment_aa")
    df = df[df["sequence_alignment_aa"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")]
    df = df.reset_index(drop=True)
    df.to_csv(cache, index=False)
    return df


def classify(df: pd.DataFrame) -> pd.Series:
    fs = df["j_cigar"].map(net_indel) % 3 != 0
    tail = [
        _tail_identity(r, g, 11)
        for r, g in zip(df["sequence_alignment_aa"], df["germline_alignment_aa"])
    ]
    diverged = (pd.Series(tail) < 0.5) & ~df["j_cigar"].map(has_indel)
    j_end = pd.to_numeric(df["j_germline_end"], errors="coerce")
    gene_end = j_end.groupby(df["j_call"]).transform("max")
    truncated = j_end < gene_end - 6
    cat = np.select(
        [fs, diverged, truncated],
        ["J frameshift", "FR4 divergence", "J truncated"],
        default="no IgBLAST evidence",
    )
    return pd.Series(cat, index=df.index)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = sample_reads()
    print(f"{len(df):,} unique reads from {df['study'].nunique()} studies", flush=True)
    seqs = df["sequence_alignment_aa"].tolist()
    for tool, label in TOOLS.items():
        cache = CACHE_DIR / f"{tool}.csv"
        if cache.exists():
            res = pd.read_csv(cache)
        else:
            print(f"    {label}...", flush=True)
            res = run_tool(tool, seqs)
            res.to_csv(cache, index=False)
        cdr3 = res["cdr3_aa"].fillna("").str.replace("-", "").str.len()
        fwr4 = res["fwr4_aa"].fillna("").str.replace("-", "").str.len()
        df[f"{tool}_pass"] = ((cdr3 >= QC) & (fwr4 >= QC)).values
        df[f"{tool}_fwr4"] = res["fwr4_aa"].values
    df["category"] = classify(df)
    df["dist"] = [
        first_indel_from_end(a, b)
        for a, b in zip(df["j_sequence_alignment"], df["j_germline_alignment"])
    ]
    df.to_csv(RESULTS_DIR / "oas_artefact_survey.csv", index=False)

    print("\nPass rate (%) by IgBLAST category")
    g = df.groupby("category")
    tab = g[[f"{t}_pass" for t in TOOLS]].mean().mul(100).round(1)
    tab.columns = list(TOOLS.values())
    tab.insert(0, "n", g.size())
    print(tab.to_string())

    disc = df[(df["anarcii_pass"] | df["immunum_pass"]) & ~df["gracer_hmmer_pass"]]
    print(
        f"\nDiscordant (ANARCII or immunum pass, GRACER-HMMER fails): {len(disc):,} "
        f"of {len(df):,} ({100 * len(disc) / len(df):.2f}%)"
    )
    print(disc["category"].value_counts().to_string())
    rev = df[df["gracer_hmmer_pass"] & ~(df["anarcii_pass"] | df["immunum_pass"])]
    print(f"\nReverse (GRACER-HMMER passes, neither ANARCII nor immunum): {len(rev):,}")


if __name__ == "__main__":
    main()
