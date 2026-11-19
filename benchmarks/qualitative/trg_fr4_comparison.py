"""
Where each tool ends FR4 on human TCR gamma chains (Supplementary Section S14).

IMGT defines FR4 as position 118 (J-PHE/J-TRP of the F/W-G-x-G motif) to at
most 129, 10–12 residues depending on the J gene. Human TRGJ1, TRGJ2 and TRGJP
carry 10 (FR4 ends at 127): the next residue, D, starts TRGC1/TRGC2 (UniProt
P0CF51, P03986 begin DKQLDAD), its codon split across the J/C splice. TRGJP1
and TRGJP2 carry 12 (FAEG…TSP, 118–129); GRACER numbers the last as 129, the
other tools stop at 128.

Inputs are the gamma chains of three PDB entries, which carry their constant
region, plus a TRGV9 + TRGJP1 chain built from germline because no deposited
structure uses TRGJP1. Each tool numbers them under IMGT, restricted to the
gamma chain; the table shows the residue each puts at IMGT 115–129.

Usage (from the repository root; ANARCI, ANARCII, AntPack and immunum live in
the comparison environment, see benchmarks/README.md):
    python benchmarks/qualitative/trg_fr4_comparison.py
"""

from __future__ import annotations

import re

CHAINS = {
    # PDB chain: (J gene, sequence)
    "1HXM_2": (
        "TRGJP",
        "AGHLEQPQISSTKTLSKTARLECVVSGITISATSVYWYRERPGEVIQFLVSISYDGTVRKESGIPSGKFEVDRIPETSTSTLTIHNVEKQDIATYYCALWEAQQELGKKIKVFGPGTKLIITDKQLDADVSPKPTIFLPSIAETKLQKAGTYLCLLEKFFPDVIKIHWEEKKSNTILGSQEGNTMKTNDTYMKFSWLTVP",
    ),
    "4LFH_2": (
        "TRGJ1",
        "ETGSSNLEGGTKSVTRPTRSSAEITCDLTVINAFYIHWYLHQEGKAPQRLLYYDVSNSKDVLESGLSPGKYYTHTPRRWSWILILRNLIENDSGVYYCATWDRGNPKTHYYKKLFGSGTTLVVTDKQLDADVSPKPTIFLPSIAETKLQKAGTYLCLLEKFFPDVIKIHWQEKKSNTILGSQEGNTMKTNDTYMKFSWLT",
    ),
    # TRBC-grafted gamma chain: the residue after FR4 is the E of TRBC.
    "7LLI_3": (
        "TRGJ1",
        "TGSSNLEGRTKSVTRPTGSSAVITCDLPVENAVYTHWYLHQEGKAPQRLLYYDSYNSRVVLESGISREKYHTYASTGKSLKFILENLIERDSGVYYCATWDYKKLFGSGTTLVVTEDLKNVFPPEVAVFEPSEAEISHTQKATLVCLATGFYPDHVELSWWVNGKEVHSGVCTDPQPLKEQPALNDSRYALSSRLRVSAT",
    ),
    "TRGV9+TRGJP1 (germline)": (
        "TRGJP1",
        "AGHLEQPQISSTKTLSKTARLECVVSGITISATSVYWYRERPGEVIQFLVSISYDGTVRKESGIPSGKFEVDRIPETSTSTLTIHNVEKQDIATYYCALWEVRQKIFAEGTKLIVTSPDKQLDADVSPKPTIFLPSIAETKLQKAGTYLCLLEKFFPDVIKIHWEEKKSNTILGSQEG",
    ),
}
POSITIONS = [str(p) for p in range(115, 130)]


def _labels(pairs) -> dict[str, str]:
    """IMGT label -> residue for whole-number positions (insertions skipped)."""
    return {
        str(p).strip(): a for p, a in pairs if a != "-" and re.fullmatch(r"\d+", str(p).strip())
    }


def run_gracer(seqs: list[str], backend: str) -> list[dict[str, str]]:
    from gracer import number

    res = number(
        seqs, scheme="imgt", backend=backend, species=["Homo sapiens"], restrict={"G"}, ncpu=1
    )
    return [_labels(((p, a) for (p, _i), a in r.domains[0].numbering)) for r in res]


def run_anarci(seqs: list[str]) -> list[dict[str, str]]:
    from anarci import anarci

    num, _, _ = anarci(
        [(str(i), s) for i, s in enumerate(seqs)],
        scheme="imgt",
        allow={"G"},
        allowed_species=["human"],
    )
    return [_labels(((p, a) for (p, _i), a in n[0][0])) if n else {} for n in num]


def run_anarcii(seqs: list[str]) -> list[dict[str, str]]:
    from anarcii import Anarcii

    out = Anarcii(seq_type="tcr", cpu=True).number(seqs)
    return [_labels(((p, a) for (p, _i), a in out[k]["numbering"])) for k in sorted(out)]


def run_antpack(seqs: list[str]) -> list[dict[str, str]]:
    from antpack import SingleChainAnnotator

    sc = SingleChainAnnotator(["G"], scheme="imgt")
    return [_labels(zip(sc.analyze_seq(s)[0], s)) for s in seqs]


def run_immunum(seqs: list[str]) -> list[dict[str, str]]:
    import sys
    from pathlib import Path

    import immunum.polars as ip
    import polars as pl

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils import immunum_pairs, immunum_version

    print(f"immunum {immunum_version()}, polars {pl.__version__}")
    df = pl.DataFrame({"s": seqs}).with_columns(
        ip.number(pl.col("s"), chains=["G"], scheme="imgt").alias("n")
    )
    return [_labels(immunum_pairs(r)) if r else {} for r in df["n"].to_list()]


def main() -> None:
    seqs = [s for _, s in CHAINS.values()]
    tools = {
        "GRACER-HMMER": lambda: run_gracer(seqs, "hmmer"),
        "GRACER-NW": lambda: run_gracer(seqs, "nw"),
        "ANARCI": lambda: run_anarci(seqs),
        "ANARCII": lambda: run_anarcii(seqs),
        "AntPack": lambda: run_antpack(seqs),
        "immunum": lambda: run_immunum(seqs),
    }
    numbered = {}
    for tool, fn in tools.items():
        try:
            numbered[tool] = fn()
        except ImportError:
            print(f"  {tool}: not installed, skipped")
    for k, (name, (j_gene, _)) in enumerate(CHAINS.items()):
        print(f"\n{name} ({j_gene})\n")
        print("| Tool | " + " | ".join(POSITIONS) + " |")
        print("| --- |" + " :-: |" * len(POSITIONS))
        for tool, rows in numbered.items():
            print(f"| {tool} | " + " | ".join(rows[k].get(p, "–") for p in POSITIONS) + " |")


if __name__ == "__main__":
    main()
