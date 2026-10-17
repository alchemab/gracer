"""How much of the GRACER–ANARCI V-call disagreement is naming, not scoring.

Two IMGT allele names can denote the same germline protein (``IGHV3-33*01``
and ``IGHV3-30-5*03``), and GRACER lists every allele tied for the top
identity in ``v_call`` while ANARCI reports one. This resolves each tool's V
labels to the germline protein sequences in that tool's own database and
compares the calls four ways, per chain group:

  gene_first     gene of GRACER's first listed allele == ANARCI's gene
                 (the Supplementary Table S4 metric)
  gene_any       ANARCI's gene is the gene of any allele GRACER lists
  allele_seq     ANARCI's allele has the same germline protein as an allele
                 GRACER lists (stricter: allele-level)
  gene_or_seq    gene_any, or allele_seq (a different name for the same
                 germline counts as agreement)
  gracer_igblast GRACER's genes overlap the genes of IgBLAST's nucleotide
                 ``v_call`` in the OAS export (both may list ties)
  anarci_igblast ANARCI's gene is among IgBLAST's genes

Germline proteins are compared ungapped over the IMGT V region (positions
1–104 in IMGT numbering, i.e. the first 104 columns of the gapped string),
so that differences in how far each database's records run past the
conserved Cys do not count.

Inputs are the cached per-tool outputs written by ``compare.py`` for the
``paired`` dataset (OAS 1287171). GRACER's germlines come from the installed
database (``GRACER_DB_DIR``); ANARCI's from its package. Needs ``anarci``
importable (the comparison-tools environment).

Usage (from the repository root)
--------------------------------
    python benchmarks/qualitative/v_call_label_ties.py
    python benchmarks/qualitative/v_call_label_ties.py --gracer-csv path/to/gracer_hmmer_paired.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gracer import paths

DATA_DIR = Path(__file__).parent / "results" / "data"
OAS_PAIRED = Path(__file__).parent.parent / "data" / "1287171_1_Paired_All.csv.gz"
OUT = Path(__file__).parent / "results" / "v_call_label_ties_paired.csv"
_IMGT_V_END = 104  # conserved Cys; everything after is CDR3/J territory


def _vseq(gapped: str) -> str:
    return gapped[:_IMGT_V_END].replace("-", "").replace(".", "")


def _germlines(db: dict, chain: str) -> dict[str, str]:
    """allele label -> ungapped V-region protein, human only."""
    return {a: _vseq(s) for a, s in db["V"].get(chain, {}).get(_species(db, chain), {}).items()}


def _genes(call: object) -> set[str]:
    return {x.split("*")[0] for x in str(call).split(",")} if isinstance(call, str) else set()


def _species(db: dict, chain: str) -> str:
    keys = db["V"].get(chain, {}).keys()
    return "human" if "human" in keys else "Homo sapiens"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gracer-csv", type=Path, default=DATA_DIR / "gracer_hmmer_paired.csv")
    ap.add_argument("--anarci-csv", type=Path, default=DATA_DIR / "anarci_paired.csv")
    args = ap.parse_args()

    from anarci.germlines import all_germlines as anarci_db

    gracer_db = json.loads(paths.GERMLINE_JSON.read_text())
    cols = ["seq_id", "chain_type", "v_call"]
    oas = pd.read_csv(OAS_PAIRED, skiprows=1)
    igblast: dict[str, str] = {}
    for chain in ("heavy", "light"):
        for seq, call in zip(oas[f"sequence_alignment_aa_{chain}"], oas[f"v_call_{chain}"]):
            igblast.setdefault(seq, call)
    g = pd.read_csv(args.gracer_csv, usecols=[*cols, "sequence"])
    g["v_call_igblast"] = g.pop("sequence").map(igblast)
    a = pd.read_csv(args.anarci_csv, usecols=cols)
    m = g.merge(a, on="seq_id", suffixes=("_g", "_a")).dropna(subset=["v_call_g", "v_call_a"])

    rows = []
    for group, chains in (("IGH", ("H",)), ("IGK/L", ("K", "L"))):
        sub = m[m["chain_type_g"].isin(chains)]
        counts = dict.fromkeys(
            (
                "gene_first",
                "gene_any",
                "allele_seq",
                "gene_or_seq",
                "gracer_igblast",
                "anarci_igblast",
            ),
            0,
        )
        for _, r in sub.iterrows():
            chain = r["chain_type_g"]
            g_alleles = r["v_call_g"].split(",")
            a_allele = r["v_call_a"]
            g_seqs = {_germlines(gracer_db, chain).get(x) for x in g_alleles} - {None}
            a_seq = _germlines(anarci_db, chain).get(a_allele)
            a_gene = a_allele.split("*")[0]
            gene_any = a_gene in {x.split("*")[0] for x in g_alleles}
            seq = a_seq is not None and a_seq in g_seqs
            counts["gene_first"] += g_alleles[0].split("*")[0] == a_gene
            counts["gene_any"] += gene_any
            counts["allele_seq"] += seq
            counts["gene_or_seq"] += gene_any or seq
            ig_genes = _genes(r["v_call_igblast"])
            counts["gracer_igblast"] += bool(_genes(r["v_call_g"]) & ig_genes)
            counts["anarci_igblast"] += a_gene in ig_genes
        rows.append({"chain": group, "n": len(sub), **{k: v / len(sub) for k, v in counts.items()}})

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False, float_format=lambda x: f"{100 * x:.2f}%"))
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
