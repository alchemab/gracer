"""Pool, QC-filter, and subsample 10k sequences per (cell, donor) pair.

For each (cell, donor) in download_manifest.tsv:
  1. Load all OAS CSVs in that group, extracting heavy-chain columns only.
  2. QC: productive=T, stop_codon=F, locus=H, vj_in_frame=T,
         len(sequence_alignment_aa) >= 80, fwr4_aa non-empty (>= 5 aa),
         drop duplicates on sequence_alignment_aa.
  3. Random sample 10k (seed=42) — fewer if pool is smaller.
  4. Write to dd_fusion/pools/<cell>__<donor>.csv.gz with columns:
        sequence, isotype, source_file

Per-(cell, donor) QC counts written to pools/qc_report.tsv.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE.parent.parent / "data"
POOLS_DIR = BASE / "pools"
POOLS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = BASE / "download_manifest.tsv"

SAMPLE_N = 10_000
SEED = 42
MIN_AA_LEN = 80
MIN_FWR4_AA = 5


def load_manifest() -> list[dict]:
    with open(MANIFEST) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def parse_isotype_from_meta(local_path: Path) -> str:
    """Read the JSON metadata header from line 1 of an OAS CSV."""
    with gzip.open(local_path, "rt") as fh:
        first = fh.readline()
    try:
        row = next(csv.reader(io.StringIO(first)))
        return json.loads(row[0]).get("Isotype", "")
    except Exception:
        return ""


def load_paired_heavy(local_path: Path) -> pd.DataFrame:
    """Read Jaffe paired CSV; return heavy chain only."""
    cols = [
        "sequence_alignment_aa_heavy",
        "productive_heavy",
        "stop_codon_heavy",
        "locus_heavy",
        "vj_in_frame_heavy",
        "fwr4_aa_heavy",
        "cdr3_aa_heavy",
        "Isotype_heavy",
    ]
    df = pd.read_csv(
        local_path,
        skiprows=1,
        usecols=lambda c: c in cols,
        dtype=str,
        low_memory=False,
    )
    df = df.rename(columns={c: c.removesuffix("_heavy") for c in df.columns})
    return df


def load_unpaired(local_path: Path) -> pd.DataFrame:
    cols = [
        "sequence_alignment_aa",
        "productive",
        "stop_codon",
        "locus",
        "vj_in_frame",
        "fwr4_aa",
        "cdr3_aa",
    ]
    df = pd.read_csv(
        local_path,
        skiprows=1,
        usecols=lambda c: c in cols,
        dtype=str,
        low_memory=False,
    )
    df["isotype"] = parse_isotype_from_meta(local_path)
    return df.rename(columns={"Isotype": "isotype"} if "Isotype" in df.columns else {})


def qc_filter(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply QC. Return filtered df and per-step counts (cumulative)."""
    counts = {"start": len(df)}

    df = df[df["productive"] == "T"]
    counts["productive_T"] = len(df)

    df = df[df["stop_codon"] == "F"]
    counts["no_stop"] = len(df)

    df = df[df["locus"] == "H"]
    counts["locus_H"] = len(df)

    df = df[df["vj_in_frame"] == "T"]
    counts["vj_in_frame"] = len(df)

    sa = df["sequence_alignment_aa"].fillna("").str.replace("-", "", regex=False)
    df = df.assign(sequence=sa)
    df = df[df["sequence"].str.len() >= MIN_AA_LEN]
    counts[f"aa_len_ge_{MIN_AA_LEN}"] = len(df)

    fwr4 = df["fwr4_aa"].fillna("").str.replace("-", "", regex=False)
    df = df[fwr4.str.len() >= MIN_FWR4_AA]
    counts[f"fwr4_aa_ge_{MIN_FWR4_AA}"] = len(df)

    df = df.drop_duplicates(subset=["sequence"])
    counts["dedup"] = len(df)
    return df, counts


def process_group(cell: str, donor: str, rows: list[dict]) -> dict:
    """Pool, QC, sample one (cell, donor) group. Return summary stats."""
    kind = rows[0]["kind"]
    frames = []
    for r in rows:
        local = DATA_DIR / r["local_path"]
        if not local.exists():
            print(f"  MISSING: {local}", file=sys.stderr)
            continue
        try:
            df = load_paired_heavy(local) if kind == "paired" else load_unpaired(local)
        except Exception as e:
            print(f"  ERR reading {local.name}: {e}", file=sys.stderr)
            continue
        df["source_file"] = local.name
        if "isotype" not in df.columns:
            df["isotype"] = r.get("isotype", "")
        frames.append(df)
    if not frames:
        return {"cell": cell, "donor": donor, "n_pooled": 0, "n_post_qc": 0, "n_sampled": 0}
    pooled = pd.concat(frames, ignore_index=True)
    n_pooled = len(pooled)
    filtered, qc_counts = qc_filter(pooled)
    n_post_qc = len(filtered)
    n_sample = min(SAMPLE_N, n_post_qc)
    sampled = filtered.sample(n=n_sample, random_state=SEED) if n_sample else filtered
    out = sampled[["sequence", "isotype", "source_file", "cdr3_aa"]].copy()
    out.insert(0, "donor", donor)
    out.insert(0, "cell", cell)
    out_path = POOLS_DIR / f"{cell}__{donor}.csv.gz"
    out.to_csv(out_path, index=False, compression="gzip")
    return {
        "cell": cell,
        "donor": donor,
        "kind": kind,
        "n_files": len(rows),
        "n_pooled": n_pooled,
        **qc_counts,
        "n_sampled": n_sample,
        "out": str(out_path.relative_to(BASE)),
    }


def main():
    manifest = load_manifest()
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in manifest:
        groups[(r["cell"], r["donor"])].append(r)
    print(f"Processing {len(groups)} (cell, donor) groups\n")

    summaries = []
    for (cell, donor), rows in sorted(groups.items()):
        print(f"[{cell:16s} {donor:20s}] {len(rows)} files", end=" ... ", flush=True)
        s = process_group(cell, donor, rows)
        summaries.append(s)
        print(
            f"pooled={s.get('n_pooled', 0):>7d}  "
            f"post_qc={s.get('dedup', s.get('n_post_qc', 0)):>7d}  "
            f"sampled={s.get('n_sampled', 0):>5d}"
        )

    # QC report TSV
    rpt = pd.DataFrame(summaries)
    rpt.to_csv(POOLS_DIR / "qc_report.tsv", sep="\t", index=False)
    print(f"\nWrote qc_report.tsv ({len(summaries)} rows)")
    print("\nSummary (sampled per cell):")
    by_cell = rpt.groupby("cell")["n_sampled"].agg(["count", "sum"])
    print(by_cell.to_string())


if __name__ == "__main__":
    main()
