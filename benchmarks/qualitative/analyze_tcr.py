"""
Compute the TCR concordance numbers (Supplementary Section S14, Table S14) from compare.py output.

Mirrors the paired-chain methodology of Supplementary Section S8 (whose numbers come from visualize.py):
  - Coverage: fraction of sequences numbered as their true locus
  - Wrong locus: fraction numbered as another chain type; these are not
    coverage, though a scheme shared by both loci numbers them alike
  - Numbering concordance: per-residue agreement vs GRACER-HMMER over the
    union of the positions either numbers a residue at, so a residue only
    one of them places counts against it (gaps are dropped first: tools
    write them inconsistently, some as '-', some not at all)
  - V-gene concordance: gene-family match vs GRACER-HMMER (drop *allele)
  - CDR/FWR annotation: fraction of numbered sequences where the tool
    populates at least one FWR/CDR region column (N/A if tool never does)

Split reporting by chain (TRB vs TRA), inferred from seq_id ordering
(compare.py loads OTS as [beta_0..N/2-1] then [alpha_N/2..N-1]).

Usage (from benchmarks/):
    python qualitative/analyze_tcr.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from utils import REGION_COLS, parse_numbering

DATA_DIR = Path(__file__).parent / "results" / "data"
TOOLS = ["gracer_hmmer", "gracer_nw", "anarci", "anarcii", "antpack", "immunum"]
REFERENCE = "gracer_hmmer"

TCR_CHAINS = {"beta": "B", "alpha": "A"}


def load_tool(tool: str, dataset: str) -> pd.DataFrame:
    p = DATA_DIR / f"{tool}_{dataset}.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)


def _residues(numbering) -> dict[str, str]:
    """Position → residue, gaps dropped."""
    return {p: aa for p, aa in parse_numbering(numbering).items() if aa not in ("-", ".")}


def region_populated(row) -> bool:
    return any(pd.notna(row.get(c)) and row.get(c) for c in REGION_COLS)


def analyze(dataset: str = "ots_paired"):
    frames = {t: load_tool(t, dataset) for t in TOOLS}
    n_total = len(frames[REFERENCE])
    # By construction, first half of seq_ids are TRB, second half TRA
    half = n_total // 2
    chain_of_seq = {i: "B" if i < half else "A" for i in range(n_total)}

    ref = frames[REFERENCE].copy()
    ref["true_chain"] = ref["seq_id"].map(chain_of_seq)

    for chain_label, chain_code in TCR_CHAINS.items():
        ref_chain = ref[ref["true_chain"] == chain_code]
        n_chain = len(ref_chain)
        print(f"\n### TR{chain_code} (n={n_chain})")
        print(
            "| Tool | Coverage | Wrong locus | Numbering concordance | V gene concordance "
            "| CDR/FWR annotation |"
        )
        print("| --- | --- | --- | --- | --- | --- |")

        for tool in TOOLS:
            df = frames[tool].copy()
            df["true_chain"] = df["seq_id"].map(chain_of_seq)
            df_chain = df[df["true_chain"] == chain_code]

            # Coverage: numbered as the true locus; another locus is an error
            cov = (df_chain["chain_type"] == chain_code).mean() * 100
            wrong = (df_chain["chain_type"].notna() & (df_chain["chain_type"] != chain_code)).mean()
            wrong *= 100

            # Numbering concordance vs GRACER-HMMER (per-position AA agreement)
            if tool == REFERENCE:
                num_conc = 100.0
            else:
                merged = (
                    ref_chain[["seq_id", "numbering"]]
                    .merge(
                        df_chain[["seq_id", "numbering"]].rename(columns={"numbering": "num_t"}),
                        on="seq_id",
                        how="inner",
                    )
                    .dropna(subset=["numbering", "num_t"])
                )
                if len(merged):
                    agree_sum, n_seq = 0.0, 0
                    for _, r in merged.iterrows():
                        rd = _residues(r["numbering"])
                        td = _residues(r["num_t"])
                        union = set(rd) | set(td)
                        if union:
                            n_seq += 1
                            agree_sum += sum(rd.get(p) == td.get(p) for p in union) / len(union)
                    num_conc = 100.0 * agree_sum / n_seq if n_seq else float("nan")
                else:
                    num_conc = float("nan")

            # V gene concordance vs GRACER-HMMER (gene-family level)
            if df_chain["v_call"].notna().sum() == 0:
                v_conc = "N/A"
            elif tool == REFERENCE:
                v_conc = 100.0
            else:
                m = (
                    ref_chain[["seq_id", "v_call"]]
                    .dropna(subset=["v_call"])
                    .merge(
                        df_chain[["seq_id", "v_call"]]
                        .dropna(subset=["v_call"])
                        .rename(columns={"v_call": "v_t"}),
                        on="seq_id",
                        how="inner",
                    )
                )
                if len(m):
                    ref_g = m["v_call"].astype(str).str.split("*").str[0]
                    tool_g = m["v_t"].astype(str).str.split("*").str[0]
                    v_conc = (ref_g == tool_g).mean() * 100
                else:
                    v_conc = float("nan")

            # CDR/FWR annotation: fraction of numbered sequences with any region populated
            numbered = df_chain[df_chain["chain_type"].notna()]
            if len(numbered):
                pop = numbered.apply(region_populated, axis=1)
                pop_frac = pop.mean() * 100
                if pop_frac == 0.0:
                    region_ann = "N/A"
                else:
                    region_ann = pop_frac
            else:
                region_ann = float("nan")

            # Format cells
            def fmt(v, suffix=""):
                if isinstance(v, str):
                    return v
                if v != v:  # NaN
                    return "—"
                return f"{v:.1f}%" + suffix

            per_pos_note = "\\*" if tool in ("anarcii", "antpack", "immunum") else ""
            print(
                f"| {tool} | {fmt(cov)} | {fmt(wrong)} | {fmt(num_conc)}{per_pos_note} "
                f"| {fmt(v_conc)} | {fmt(region_ann)} |"
            )


if __name__ == "__main__":
    analyze()
