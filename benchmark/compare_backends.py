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

THERASABDAB = ROOT / "TheraSAbDab_SeqStruc_OnlineDownload-copy.csv"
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

        heavy_rows = df[["Therapeutic", "sequence"]].dropna().drop_duplicates("sequence")
        heavy_seqs = heavy_rows["sequence"].tolist()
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

    diffs = []
    hmmer_only_fail = 0
    nw_only_fail = 0
    both_fail = 0

    for name, seq, rh, rn in zip(all_names, all_seqs, results_hmmer, results_nw):
        sh = _numbered_str(rh)
        sn = _numbered_str(rn)

        if sh is None and sn is None:
            both_fail += 1
            continue
        if sh is None:
            hmmer_only_fail += 1
            diffs.append({"name": name, "diff_type": "hmmer_fail", "seq_len": len(seq), "detail": ""})
            continue
        if sn is None:
            nw_only_fail += 1
            diffs.append({"name": name, "diff_type": "nw_fail", "seq_len": len(seq), "detail": ""})
            continue
        if sh != sn:
            # Find first differing position
            h_pairs = sh.split("|")
            n_pairs = sn.split("|")
            first_diff = next(
                (p for p, (a, b) in enumerate(zip(h_pairs, n_pairs)) if a != b),
                min(len(h_pairs), len(n_pairs)),
            )
            detail = (
                f"len(hmmer)={len(h_pairs)} len(nw)={len(n_pairs)} "
                f"first_diff@{first_diff}: hmmer={h_pairs[first_diff] if first_diff < len(h_pairs) else 'EOF'!r} "
                f"nw={n_pairs[first_diff] if first_diff < len(n_pairs) else 'EOF'!r}"
            )
            diffs.append({"name": name, "diff_type": "mismatch", "seq_len": len(seq), "detail": detail})

    total_diffs = len(diffs)
    print(f"\nResults ({N} sequences):")
    print(f"  Both failed to number : {both_fail}")
    print(f"  hmmer-only failure    : {hmmer_only_fail}")
    print(f"  profile_nw-only failure: {nw_only_fail}")
    print(f"  Numbering mismatches  : {sum(1 for d in diffs if d['diff_type'] == 'mismatch')}")
    print(f"  Total differences     : {total_diffs}")

    if diffs:
        suffix = f"_oas_{N}" if args.oas else ""
        out = Path(__file__).parent / "results" / f"backend_comparison{suffix}.csv"
        out.parent.mkdir(exist_ok=True)
        pd.DataFrame(diffs).to_csv(out, index=False)
        print(f"\nSaved {total_diffs} differences → {out}")

        # Print a sample
        mismatches = [d for d in diffs if d["diff_type"] == "mismatch"]
        print(f"\nFirst 10 mismatches:")
        for d in mismatches[:10]:
            print(f"  {d['name']} (len={d['seq_len']}): {d['detail']}")


if __name__ == "__main__":
    main()
