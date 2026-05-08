"""
Compare hmmer vs profile_nw backends on TheraSAbDab or OAS sequences.

Identifies sequences where numbering differs between the two backends,
showing the first position of disagreement and the full numbered output.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from airrnarci import run_airrnarci

THERASABDAB = ROOT / "benchmark" / "data" / "therasabdab.csv"
SCHEME = "imgt"


def _numbered_str(result) -> str | None:
    """Return a canonical string representation of the first domain's numbering."""
    if not result.domains:
        return None
    d = result.domains[0]
    return "|".join(f"{pos}{ins}:{aa}" for (pos, ins), aa in d.numbering)


def load_oas(path: Path, n: int) -> tuple[list[str], list[str]]:
    df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"])
    df = df.dropna(subset=["sequence_alignment_aa"])
    if n < len(df):
        df = df.sample(n=n, random_state=42)
    seqs = df["sequence_alignment_aa"].tolist()
    names = [f"oas_{i}" for i in range(len(seqs))]
    return seqs, names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oas", type=Path, help="Path to OAS csv.gz file")
    parser.add_argument("--n", type=int, help="Number of sequences to sample from OAS")
    args = parser.parse_args()

    if args.oas:
        all_seqs, all_names = load_oas(args.oas, args.n or 50_000)
    else:
        df = pd.read_csv(THERASABDAB)

        heavy_rows = df[["Therapeutic", "HeavySequence"]].dropna().drop_duplicates("HeavySequence")
        heavy_seqs = heavy_rows["HeavySequence"].tolist()
        heavy_names = heavy_rows["Therapeutic"].tolist()

        light_rows = df[["Therapeutic", "LightSequence"]].dropna().drop_duplicates("LightSequence")
        light_seqs = light_rows["LightSequence"].tolist()
        light_names = [f"{n}_L" for n in light_rows["Therapeutic"].tolist()]

        all_seqs = heavy_seqs + light_seqs
        all_names = heavy_names + light_names

    N = len(all_seqs)
    print(f"Running {N} sequences through both backends...", flush=True)

    results_hmmer = run_airrnarci(all_seqs, scheme=SCHEME, ncpu=4, backend="hmmer")
    print("  hmmer done", flush=True)
    results_nw = run_airrnarci(all_seqs, scheme=SCHEME, ncpu=4, backend="profile_nw")
    print("  profile_nw done", flush=True)

    rows = []
    hmmer_only_fail = 0
    nw_only_fail = 0
    both_fail = 0
    mismatches = 0

    for name, seq, rh, rn in zip(all_names, all_seqs, results_hmmer, results_nw):
        sh = _numbered_str(rh)
        sn = _numbered_str(rn)

        if sh is None and sn is None:
            both_fail += 1
            continue
        if sh is None:
            hmmer_only_fail += 1
            rows.append({
                "name": name, "sequence": seq, "diff_type": "hmmer_fail",
                "hmmer_numbering": None, "profile_nw_numbering": sn,
            })
            continue
        if sn is None:
            nw_only_fail += 1
            rows.append({
                "name": name, "sequence": seq, "diff_type": "nw_fail",
                "hmmer_numbering": sh, "profile_nw_numbering": None,
            })
            continue
        if sh != sn:
            mismatches += 1
            rows.append({
                "name": name, "sequence": seq, "diff_type": "mismatch",
                "hmmer_numbering": sh, "profile_nw_numbering": sn,
            })

    total_diffs = len(rows)
    print(f"\nResults ({N} sequences):")
    print(f"  Both failed to number  : {both_fail}")
    print(f"  hmmer-only failure     : {hmmer_only_fail}")
    print(f"  profile_nw-only failure: {nw_only_fail}")
    print(f"  Numbering mismatches   : {mismatches}")
    print(f"  Total differences      : {total_diffs}")

    suffix = f"_oas_{N}" if args.oas else ""
    out = Path(__file__).parent / "results" / f"backend_comparison{suffix}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {total_diffs} differing sequences → {out}")


if __name__ == "__main__":
    main()
