"""
Replicates the J-frameshift result (Supplementary Section S11, Table S8) across bulk heavy-chain datasets.

For each dataset, reads are classified from IgBLAST's J alignment in the OAS
export exactly as in `partial_seq_analysis.py`: J-frameshifted when the net
indel length of `j_cigar` is not a multiple of 3, control when the J alignment
has no indel. Up to SAMPLE reads of each class are drawn from the first
SCAN_N reads and numbered by every tool; the false-positive pass rate is the
fraction passing CDR3 >= 8 aa AND FR4 >= 8 aa.

Also reports J-frameshift prevalence over the scanned reads, how many of the
frameshifted reads OAS labels productive, and — pooled over datasets — the
pass rate by how far the first J indel lies from the end of the J alignment,
which sets how many FR4 codons the frameshift corrupts.

Outputs results/j_frameshift_replication.csv (per dataset),
results/j_frameshift_by_position.csv (pooled, by indel position) and a printed
summary. Per-tool
outputs are cached under results/data/j_frameshift_replication/.

With --nucleotide, the same sampled reads are numbered from OAS's raw
``sequence`` column with ``number(nucleotide=True)`` instead, by the GRACER
backends only, to check that translation in gracer gives the same result as
the amino-acid translation OAS supplies. Outputs then end in ``_nt``.

Usage (from benchmarks/, with the comparison tools installed):
    python qualitative/j_frameshift_replication.py
    python qualitative/j_frameshift_replication.py --nucleotide
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from analyze_hiv_rescue import run_gracer, run_tool
from partial_seq_analysis import has_indel, net_indel

BENCH_ROOT = Path(__file__).parent.parent
DATA_DIR = BENCH_ROOT / "data"
RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = RESULTS_DIR / "data" / "j_frameshift_replication"

SCAN_N = 500_000
SAMPLE = 2_000
SEED = 0
CDR3_THRESH = 8
FWR4_THRESH = 8

DATASETS = {
    "ERR220445 (Bashford-Rogers 2013)": DATA_DIR / "ERR220445_Heavy_Bulk.csv.gz",
    "CAP351 (Setliff 2018)": DATA_DIR / "hiv_bulk" / "SRR6206386_CAP351_Heavy_Bulk.csv.gz",
    "CAP256 (Johnson 2018)": DATA_DIR / "hiv_bulk" / "SRR6266461_CAP256_Heavy_Bulk.csv.gz",
    "Z258 (Huang 2016)": DATA_DIR / "hiv_bulk" / "SRR4417619_Z258_Heavy_Bulk.csv.gz",
}
# Distance (nt) of the first J indel from the end of the J alignment. FR4
# spans the last 34 nt of J (11 codons plus the splice G), so <=9 nt leaves at
# least 8 FR4 codons in frame and >=16 nt corrupts five or more.
POSITION_BINS = [0, 9, 15, 21, 27, 10_000]
POSITION_LABELS = ["≤9", "10–15", "16–21", "22–27", "≥28"]

TOOLS = {
    "gracer_hmmer": "GRACER-HMMER",
    "gracer_nw": "GRACER-NW",
    "anarci": "ANARCI",
    "anarcii": "ANARCII",
    "immunum": "immunum",
    "antpack": "AntPack",
}


def sample_reads(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(
        path,
        skiprows=1,
        nrows=SCAN_N,
        usecols=[
            "sequence",
            "sequence_alignment_aa",
            "j_cigar",
            "productive",
            "j_sequence_alignment",
            "j_germline_alignment",
        ],
    )
    df = df.dropna(subset=["sequence_alignment_aa"]).reset_index(drop=True)
    fs = df["j_cigar"].map(net_indel) % 3 != 0
    intact = ~df["j_cigar"].map(has_indel)
    stats = {
        "scanned": len(df),
        "frameshifted": int(fs.sum()),
        "productive_fs": int((df["productive"][fs] == "T").sum()),
    }
    picked = pd.concat(
        [
            df[fs].sample(min(SAMPLE, int(fs.sum())), random_state=SEED).assign(group="frameshift"),
            df[intact]
            .sample(min(SAMPLE, int(intact.sum())), random_state=SEED)
            .assign(group="control"),
        ],
        ignore_index=True,
    )
    return picked, stats


def first_indel_from_end(seq_aln: object, germ_aln: object) -> float:
    """nt from the first gap in IgBLAST's J alignment to the alignment end."""
    s, g = str(seq_aln), str(germ_aln)
    for i, (a, b) in enumerate(zip(s, g)):
        if a == "-" or b == "-":
            return float(len(s) - i)
    return float("nan")


def passes(res: pd.DataFrame) -> pd.Series:
    cdr3 = res["cdr3_aa"].fillna("").str.replace("-", "").str.len()
    fwr4 = res["fwr4_aa"].fillna("").str.replace("-", "").str.len()
    return (cdr3 >= CDR3_THRESH) & (fwr4 >= FWR4_THRESH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--nucleotide", action="store_true", help="GRACER on the raw reads, nucleotide=True"
    )
    nucleotide = parser.parse_args().nucleotide
    tools = {t: TOOLS[t] for t in ("gracer_hmmer", "gracer_nw")} if nucleotide else TOOLS
    sfx = "_nt" if nucleotide else ""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows, pooled = [], []
    for name, path in DATASETS.items():
        print(f"\n>>> {name}", flush=True)
        reads, stats = sample_reads(path)
        n_fs = int((reads["group"] == "frameshift").sum())
        print(
            f"    scanned {stats['scanned']:,}; J-frameshifted {stats['frameshifted']:,} "
            f"({100 * stats['frameshifted'] / stats['scanned']:.1f}%), "
            f"{stats['productive_fs']:,} labelled productive; sampled {n_fs:,} + "
            f"{len(reads) - n_fs:,} control",
            flush=True,
        )
        slug = path.name.split("_")[0]
        seqs = reads["sequence" if nucleotide else "sequence_alignment_aa"].tolist()
        row = {"dataset": name, **stats, "n_frameshift": n_fs, "n_control": len(reads) - n_fs}
        for tool, label in tools.items():
            cache = CACHE_DIR / f"{slug}_{tool}{sfx}.csv"
            if cache.exists():
                res = pd.read_csv(cache)
            else:
                print(f"    {label}...", flush=True)
                res = (
                    run_gracer(seqs, backend=tool.removeprefix("gracer_"), nucleotide=True)
                    if nucleotide
                    else run_tool(tool, seqs)
                )
                res.to_csv(cache, index=False)
            ok = passes(res)
            row[f"{tool}_fs"] = 100 * ok[(reads["group"] == "frameshift").values].mean()
            row[f"{tool}_ctrl"] = 100 * ok[(reads["group"] == "control").values].mean()
        rows.append(row)

        fs_mask = (reads["group"] == "frameshift").values
        pos = reads[fs_mask][["j_sequence_alignment", "j_germline_alignment"]].copy()
        pos["dist"] = [
            first_indel_from_end(a, b)
            for a, b in zip(pos["j_sequence_alignment"], pos["j_germline_alignment"])
        ]
        pos = pos[["dist"]].assign(dataset=name)
        for tool in tools:
            res = pd.read_csv(CACHE_DIR / f"{slug}_{tool}{sfx}.csv")
            pos[tool] = passes(res).values[fs_mask]
        pooled.append(pos)

    by_pos = pd.concat(pooled, ignore_index=True)
    by_pos["position"] = pd.cut(by_pos["dist"], bins=POSITION_BINS, labels=POSITION_LABELS)
    grp = by_pos.groupby("position", observed=True)
    pos_table = grp[list(tools)].mean().mul(100)
    pos_table.insert(0, "n", grp.size())
    pos_table.to_csv(RESULTS_DIR / f"j_frameshift_by_position{sfx}.csv")
    print("\nPass rate by first-indel distance from the J end (nt), pooled over datasets")
    print(pos_table.rename(columns=tools).round(1).to_string())
    print("\nReads per position bin and dataset")
    print(pd.crosstab(by_pos["position"], by_pos["dataset"]).to_string())

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / f"j_frameshift_replication{sfx}.csv", index=False)
    print("\nFalse-positive pass rate on J-frameshifted reads (control in brackets)")
    for _, r in out.iterrows():
        cells = "  ".join(f"{tools[t]} {r[t + '_fs']:.1f} ({r[t + '_ctrl']:.1f})" for t in tools)
        print(f"  {r['dataset']:34s} n={r['n_frameshift']:>5,}  {cells}")


if __name__ == "__main__":
    main()
