"""
Long-CDR3 rescue benchmark on HIV-donor bulk repertoires (OAS).

Runs GRACER-HMMER (with §2.7 V-J junction tuning) vs ANARCI (default HMM
transitions) on 50,000-read samples from three HIV-donor bulk heavy-chain
studies and reports the rescue rate by CDR3 length bucket:

  - CAP256 (Johnson_2018)  — VRC26 lineage, CDR3s to ~37 aa
  - CAP351 (Setliff_2018)  — CAPRISA cohort
  - Z258   (Huang_2016)    — VRC-PG05 donor

Usage:
    conda run -n better_anarci python benchmarks/qualitative/analyze_hiv_rescue.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import ensure_dataset, silence_fd

import pandas as pd

BENCH_ROOT = Path(__file__).parent.parent
DATA_DIR = BENCH_ROOT / "data" / "hiv_bulk"
OUT_DIR = BENCH_ROOT / "qualitative" / "results" / "data" / "hiv_bulk"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N = 500_000
SCHEME = "imgt"
FR4_MIN = 8

DATASETS = {
    "cap256_johnson_2018": DATA_DIR / "SRR6266461_CAP256_Heavy_Bulk.csv.gz",
    "cap351_setliff_2018": DATA_DIR / "SRR6206386_CAP351_Heavy_Bulk.csv.gz",
    "z258_huang_2016":     DATA_DIR / "SRR4417619_Z258_Heavy_Bulk.csv.gz",
}


def load_sequences(path: Path, n: int) -> list[str]:
    df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"], nrows=n * 2)
    seqs = df["sequence_alignment_aa"].dropna().tolist()
    # Filter to length 80-250 (matches §S4 criteria), no ambiguity or stops
    seqs = [
        s for s in seqs
        if 80 <= len(s) <= 250 and "*" not in s and "X" not in s
    ]
    return seqs[:n]


def _len_nogap(s):
    if pd.isna(s) or not s:
        return 0
    return len(str(s).replace("-", "").replace(".", ""))


def run_gracer_hmmer(seqs):
    from gracer import run_gracer
    results = run_gracer(
        seqs, scheme=SCHEME, ncpu=8, backend="hmmer",
        assign_germline=False, restrict=["H"], species=["Homo sapiens"],
    )
    rows = []
    for i, r in enumerate(results):
        d = r.domains[0] if r.domains else None
        rows.append({
            "seq_id": i,
            "gh_cdr3": getattr(d, "cdr3_aa", None) if d else None,
            "gh_fwr4": getattr(d, "fwr4_aa", None) if d else None,
        })
    return pd.DataFrame(rows)


def run_anarci_on(seqs):
    from anarci import run_anarci
    named = [(f"s{i}", s) for i, s in enumerate(seqs)]
    with silence_fd(2):  # anarci prints hmmscan warnings to stderr
        result = run_anarci(
            named, scheme=SCHEME, output=False, ncpu=8,
            assign_germline=False, allow={"H"},
            allowed_species=["human"],
        )
    details_all = result[1]
    rows = []
    for i, details in enumerate(details_all):
        cdr3 = fwr4 = None
        if details and details[0]:
            numbering_raw, _, _ = details[0]
            # numbering_raw: list of ((pos_int, ins_char), aa)
            # CDR3 = 105..117 (inclusive), FR4 = 118..128
            cdr3_chars = []
            fwr4_chars = []
            for (pos, _ins), aa in numbering_raw:
                if aa == "-":
                    continue
                if 105 <= pos <= 117:
                    cdr3_chars.append(aa)
                elif 118 <= pos <= 128:
                    fwr4_chars.append(aa)
            cdr3 = "".join(cdr3_chars) or None
            fwr4 = "".join(fwr4_chars) or None
        rows.append({"seq_id": i, "an_cdr3": cdr3, "an_fwr4": fwr4})
    return pd.DataFrame(rows)


def summarize(name: str, seqs: list[str], gh: pd.DataFrame, an: pd.DataFrame) -> dict:
    m = gh.merge(an, on="seq_id")
    m["gh_cdr3_len"] = m["gh_cdr3"].apply(_len_nogap)
    m["gh_fr4_len"] = m["gh_fwr4"].apply(_len_nogap)
    m["an_cdr3_len"] = m["an_cdr3"].apply(_len_nogap)
    m["an_fr4_len"] = m["an_fwr4"].apply(_len_nogap)
    m["gh_full"] = m["gh_fr4_len"] >= FR4_MIN
    m["an_full"] = m["an_fr4_len"] >= FR4_MIN

    N_ = len(m)
    gh_full = int(m["gh_full"].sum())
    an_full = int(m["an_full"].sum())
    rescued = m[m["gh_full"] & ~m["an_full"]]
    inverse = m[~m["gh_full"] & m["an_full"]]

    # Unique-CDR3 basis (dedup by GRACER's CDR3 for the rescued set)
    rescued_uniq = rescued["gh_cdr3"].dropna().nunique()

    print(f"\n=== {name}  (N = {N_:,}) ===")
    print(f"Full FR4 (>={FR4_MIN} aa):  GRACER {gh_full:,} ({100*gh_full/N_:.2f}%)   ANARCI {an_full:,} ({100*an_full/N_:.2f}%)")
    print(f"Rescued (GRACER full, ANARCI truncated): {len(rescued):,} reads  ({rescued_uniq:,} unique CDR3s)")
    print(f"Reverse (ANARCI full, GRACER truncated): {len(inverse):,} reads")

    # Rescue rate by CDR3 length bucket (unique CDR3 basis, GRACER-called)
    buckets = [
        ("≤20", 0, 20), ("21-25", 21, 25), ("26-30", 26, 30),
        ("31-35", 31, 35), ("36-40", 36, 40), ("41+", 41, 999),
    ]
    print(f"\n  {'CDR3 len':10s} {'unique in bucket':>18s} {'unique rescued':>16s} {'rate':>8s}")
    bucket_rows = []
    for label, lo, hi in buckets:
        sub = m[(m["gh_cdr3_len"] >= lo) & (m["gh_cdr3_len"] <= hi)]
        uniq_all = sub["gh_cdr3"].dropna().nunique()
        uniq_rescued = sub[sub["gh_full"] & ~sub["an_full"]]["gh_cdr3"].dropna().nunique()
        rate = 100 * uniq_rescued / uniq_all if uniq_all else 0.0
        print(f"  {label:10s} {uniq_all:>18,} {uniq_rescued:>16,} {rate:>7.1f}%")
        bucket_rows.append({"bucket": label, "uniq_all": uniq_all, "uniq_rescued": uniq_rescued, "rate_pct": rate})

    return {
        "name": name, "N": N_,
        "gh_full": gh_full, "an_full": an_full,
        "rescued_reads": len(rescued),
        "rescued_uniq_cdr3": rescued_uniq,
        "buckets": bucket_rows,
    }


def main():
    ensure_dataset("hiv_bulk_heavy")
    all_summaries = []
    for name, path in DATASETS.items():
        print(f"\n>>> Loading {name} from {path.name}...", flush=True)
        seqs = load_sequences(path, N)
        print(f"    loaded {len(seqs):,} sequences (target {N:,})", flush=True)

        gh_cache = OUT_DIR / f"gracer_hmmer_{name}.csv"
        an_cache = OUT_DIR / f"anarci_{name}.csv"

        if gh_cache.exists():
            print(f"    reusing cached GRACER-HMMER results ({gh_cache.name})", flush=True)
            gh = pd.read_csv(gh_cache)
        else:
            print("    running GRACER-HMMER...", flush=True)
            gh = run_gracer_hmmer(seqs)
            gh.to_csv(gh_cache, index=False)

        if an_cache.exists():
            print(f"    reusing cached ANARCI results ({an_cache.name})", flush=True)
            an = pd.read_csv(an_cache)
        else:
            print("    running ANARCI...", flush=True)
            an = run_anarci_on(seqs)
            an.to_csv(an_cache, index=False)

        all_summaries.append(summarize(name, seqs, gh, an))

    print("\n\n===== Summary across all HIV donors =====")
    for s in all_summaries:
        print(f"\n{s['name']}: N={s['N']:,}  rescued reads={s['rescued_reads']:,}  unique CDR3s rescued={s['rescued_uniq_cdr3']:,}")

    # Combined table
    print("\n===== Combined rescue rate (unique CDR3, across donors) =====")
    combined = pd.concat(
        [pd.DataFrame(s["buckets"]).assign(donor=s["name"]) for s in all_summaries],
        ignore_index=True,
    )
    combined_agg = combined.groupby("bucket", sort=False).agg(
        uniq_all=("uniq_all", "sum"),
        uniq_rescued=("uniq_rescued", "sum"),
    )
    combined_agg["rate_pct"] = 100 * combined_agg["uniq_rescued"] / combined_agg["uniq_all"].replace(0, 1)
    print(combined_agg.to_string())

    (OUT_DIR / "summary.txt").write_text(combined_agg.to_string() + "\n")


if __name__ == "__main__":
    main()
