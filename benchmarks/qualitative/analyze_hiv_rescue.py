"""
Long-CDR3 benchmark on HIV-donor bulk repertoires (OAS).

Two parts, both bucketed by IgBLAST's CDR3 length from the OAS export so that
no tool under test decides which reads count as long:

1. Ablation. GRACER-HMMER with the V-J junction retune (Supplementary Section S3) vs the same
   backend, HMMs and database with the retune switched off, on 500,000-read
   samples from three HIV-donor bulk heavy-chain studies. Reports, per CDR3
   length bucket, how many unique CDR3s each variant numbers with a full FR4.

     - CAP256 (Johnson_2018)  — VRC26 lineage, CDR3s to ~37 aa
     - CAP351 (Setliff_2018)  — CAPRISA cohort
     - Z258   (Huang_2016)    — VRC-PG05 donor

2. Tool comparison. Every tool on the unique long-CDR3 sequences (IgBLAST
   CDR3 >= LONG_MIN aa) pooled across donors: fraction with a full FR4, and
   fraction whose CDR3 matches IgBLAST's exactly.

The retune is switched off by patching gracer.numbering.hmm in this script's
worker processes only; the package itself is unchanged.

Usage (from benchmarks/, with the comparison tools installed):
    python qualitative/analyze_hiv_rescue.py
"""

from __future__ import annotations

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from utils import ensure_dataset, len_nogap

BENCH_ROOT = Path(__file__).parent.parent
DATA_DIR = BENCH_ROOT / "data" / "hiv_bulk"
OUT_DIR = BENCH_ROOT / "qualitative" / "results" / "data" / "hiv_bulk"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N = 500_000
SCHEME = "imgt"
FR4_MIN = 8
LONG_MIN = 26
NCPU = 8

DATASETS = {
    "cap256_johnson_2018": DATA_DIR / "SRR6266461_CAP256_Heavy_Bulk.csv.gz",
    "cap351_setliff_2018": DATA_DIR / "SRR6206386_CAP351_Heavy_Bulk.csv.gz",
    "z258_huang_2016": DATA_DIR / "SRR4417619_Z258_Heavy_Bulk.csv.gz",
}

BUCKETS = [
    ("≤20", 0, 20),
    ("21-25", 21, 25),
    ("26-30", 26, 30),
    ("31-35", 31, 35),
    ("36-40", 36, 40),
    ("41+", 41, 999),
]

TOOL_LABELS = {
    "gracer_hmmer": "GRACER-HMMER",
    "gracer_hmmer_untuned": "GRACER-HMMER, retune off",
    "gracer_nw": "GRACER-NW",
    "anarci": "ANARCI",
    "anarcii": "ANARCII",
    "immunum": "immunum",
    "antpack": "AntPack",
}


def load_sequences(path: Path, n: int) -> pd.DataFrame:
    """First n reads of length 80-250 with no stop or ambiguity code, with
    IgBLAST's CDR3 from the same row."""
    df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa", "cdr3_aa"], nrows=n * 2)
    df = df.dropna(subset=["sequence_alignment_aa"])
    s = df["sequence_alignment_aa"]
    keep = s.str.len().between(80, 250) & ~s.str.contains(r"[*X]", regex=True)
    df = df[keep].head(n).reset_index(drop=True)
    return df.rename(columns={"sequence_alignment_aa": "sequence", "cdr3_aa": "igblast_cdr3"})


# ── GRACER, with and without the retune ──────────────────────────────────────


def _disable_retune() -> None:
    import gracer.numbering.hmm as hmm

    hmm._tune_junction_transitions = lambda _hmm: None
    hmm._hmm_cache.clear()


def _number_chunk(args: tuple[list[str], str, bool]) -> list[tuple[str | None, str | None]]:
    seqs, backend, nucleotide = args
    from gracer import number

    results = number(
        seqs,
        scheme=SCHEME,
        ncpu=1,
        backend=backend,
        assign_germline=False,
        restrict={"H"},
        species=["Homo sapiens"],
        nucleotide=nucleotide,
    )
    out = []
    for r in results:
        d = r.domains[0] if r.domains else None
        out.append((d.cdr3_aa, d.fwr4_aa) if d else (None, None))
    return out


def run_gracer(
    seqs: list[str], backend: str = "hmmer", tuned: bool = True, nucleotide: bool = False
) -> pd.DataFrame:
    """Numbers in our own process pool so the untuned variant can patch every
    worker; the tuned variant goes through the same path for symmetry."""
    chunk = max(1, len(seqs) // (NCPU * 8) + 1)
    chunks = [(seqs[i : i + chunk], backend, nucleotide) for i in range(0, len(seqs), chunk)]
    init = None if tuned else _disable_retune
    # Previous tools can initialize native threads; avoid forking that state.
    with ProcessPoolExecutor(
        max_workers=NCPU,
        initializer=init,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        rows = [row for part in pool.map(_number_chunk, chunks) for row in part]
    return pd.DataFrame(rows, columns=["cdr3_aa", "fwr4_aa"])


# ── Part 1: ablation ─────────────────────────────────────────────────────────


def ablation(name: str, df: pd.DataFrame) -> pd.DataFrame:
    cache = OUT_DIR / f"ablation_{name}.csv"
    if cache.exists():
        print(f"    reusing {cache.name}", flush=True)
        return pd.read_csv(cache)
    seqs = df["sequence"].tolist()
    print("    GRACER-HMMER, retune on...", flush=True)
    on = run_gracer(seqs, tuned=True)
    print("    GRACER-HMMER, retune off...", flush=True)
    off = run_gracer(seqs, tuned=False)
    out = pd.DataFrame(
        {
            "igblast_cdr3": df["igblast_cdr3"],
            "on_cdr3": on["cdr3_aa"],
            "on_fwr4": on["fwr4_aa"],
            "off_cdr3": off["cdr3_aa"],
            "off_fwr4": off["fwr4_aa"],
        }
    )
    out.to_csv(cache, index=False)
    return out


def add_flags(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["cdr3_len"] = m["igblast_cdr3"].apply(len_nogap)
    m["on_full"] = m["on_fwr4"].apply(len_nogap) >= FR4_MIN
    m["off_full"] = m["off_fwr4"].apply(len_nogap) >= FR4_MIN
    return m


def bucket_table(m: pd.DataFrame) -> pd.DataFrame:
    """Unique-CDR3 basis: a unique IgBLAST CDR3 counts as numbered with a full
    FR4 if any read carrying it is."""
    rows = []
    for label, lo, hi in BUCKETS:
        sub = m[(m["cdr3_len"] >= lo) & (m["cdr3_len"] <= hi)]
        g = sub.groupby("igblast_cdr3")[["on_full", "off_full"]].any()
        rescued = int((g["on_full"] & ~g["off_full"]).sum())
        lost = int((~g["on_full"] & g["off_full"]).sum())
        rows.append(
            {
                "bucket": label,
                "uniq_all": len(g),
                "full_off": int(g["off_full"].sum()),
                "full_on": int(g["on_full"].sum()),
                "uniq_rescued": rescued,
                "uniq_lost": lost,
            }
        )
    return pd.DataFrame(rows)


def report_ablation(name: str, m: pd.DataFrame) -> pd.DataFrame:
    rescued = m[m["on_full"] & ~m["off_full"]]
    lost = m[~m["on_full"] & m["off_full"]]
    print(f"\n=== {name}  (N = {len(m):,}) ===")
    print(
        f"Full FR4 (>={FR4_MIN} aa):  retune on {int(m['on_full'].sum()):,}   "
        f"retune off {int(m['off_full'].sum()):,}"
    )
    print(
        f"Rescued by the retune: {len(rescued):,} reads   lost by the retune: {len(lost):,} reads"
    )
    t = bucket_table(m)
    print(t.to_string(index=False))
    return t.assign(donor=name)


# ── Part 2: tool comparison on long CDR3s ────────────────────────────────────


def run_tool(tool: str, seqs: list[str]) -> pd.DataFrame:
    if tool == "gracer_hmmer":
        return run_gracer(seqs, tuned=True)
    if tool == "gracer_hmmer_untuned":
        return run_gracer(seqs, tuned=False)
    if tool == "gracer_nw":
        return run_gracer(seqs, backend="nw")
    import compare

    if tool == "anarci":
        df = compare.run_anarci(seqs, allow={"H"}, ncpu=NCPU)
    elif tool == "anarcii":
        df = compare.run_anarcii(seqs)
    elif tool == "immunum":
        df = compare.run_immunum(seqs, chains=["H"])
    elif tool == "antpack":
        df = compare.run_antpack(seqs, chains=["H"])
    else:
        raise ValueError(tool)
    return df[["cdr3_aa", "fwr4_aa"]].reset_index(drop=True)


def tool_comparison(long_df: pd.DataFrame) -> pd.DataFrame:
    seqs = long_df["sequence"].tolist()
    rows = []
    for tool, label in TOOL_LABELS.items():
        cache = OUT_DIR / f"long_cdr3_{tool}.csv"
        if cache.exists():
            res = pd.read_csv(cache)
        else:
            print(f"    {label}...", flush=True)
            res = run_tool(tool, seqs)
            res.to_csv(cache, index=False)
        full = res["fwr4_aa"].apply(len_nogap) >= FR4_MIN
        exact = res["cdr3_aa"].fillna("").str.replace("-", "") == long_df["igblast_cdr3"]
        rows.append(
            {
                "tool": label,
                "numbered": res["cdr3_aa"].notna().mean() * 100,
                "full_fr4": full.mean() * 100,
                "cdr3_exact": exact.mean() * 100,
            }
        )
    return pd.DataFrame(rows)


def main():
    ensure_dataset("hiv_bulk_heavy")
    tables, long_parts = [], []
    for name, path in DATASETS.items():
        print(f"\n>>> {name} ({path.name})", flush=True)
        df = load_sequences(path, N)
        print(f"    loaded {len(df):,} sequences (target {N:,})", flush=True)
        m = add_flags(ablation(name, df))
        tables.append(report_ablation(name, m))
        long_rows = df[df["igblast_cdr3"].apply(len_nogap) >= LONG_MIN]
        long_parts.append(long_rows.assign(donor=name))

    pooled = (
        pd.concat(tables)
        .groupby("bucket", sort=False)[
            ["uniq_all", "full_off", "full_on", "uniq_rescued", "uniq_lost"]
        ]
        .sum()
    )
    pooled["off_pct"] = 100 * pooled["full_off"] / pooled["uniq_all"].replace(0, 1)
    pooled["on_pct"] = 100 * pooled["full_on"] / pooled["uniq_all"].replace(0, 1)
    print("\n===== Ablation, pooled across donors (unique CDR3s) =====")
    print(pooled.to_string())

    long_df = pd.concat(long_parts).drop_duplicates("sequence").reset_index(drop=True)
    print(
        f"\n>>> Tool comparison on {len(long_df):,} unique long-CDR3 sequences "
        f"(IgBLAST CDR3 >= {LONG_MIN} aa)",
        flush=True,
    )
    long_df.to_csv(OUT_DIR / "long_cdr3_subset.csv", index=False)
    comp = tool_comparison(long_df)
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    (OUT_DIR / "summary.txt").write_text(
        "Ablation, pooled (unique CDR3s)\n" + pooled.to_string() + "\n\n"
        f"Tool comparison, {len(long_df):,} unique sequences with IgBLAST CDR3 >= {LONG_MIN} aa\n"
        + comp.to_string(index=False, float_format=lambda v: f"{v:.1f}")
        + "\n"
    )


if __name__ == "__main__":
    main()
