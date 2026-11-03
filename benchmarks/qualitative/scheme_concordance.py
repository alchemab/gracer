"""Numbering concordance with ANARCI in every scheme on paired single-cell data.

Numbers the same paired chains as ``compare.py`` (OAS 1287171: the heavy chains,
then the light chains, of the first ``n / 2`` pairs) with GRACER-HMMER,
GRACER-NW and ANARCI in IMGT, Chothia, Kabat, Martin and AHo, and reports per
scheme and chain group:

- exact: share of chains numbered by both tools whose numbered residues
  (position, insertion code and residue; gaps ignored) are identical;
- per-position: mean share of shared positions carrying the same residue.

IMGT is included as a check against the existing ``compare.py`` figures.

Usage (from the repo root, with ANARCI installed):
    python benchmarks/qualitative/scheme_concordance.py
    python benchmarks/qualitative/scheme_concordance.py --n 2000 --schemes chothia kabat
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from compare import number, run_anarci
from utils import load_sequences, parse_numbering

SCHEMES = ["imgt", "chothia", "kabat", "martin", "aho"]
OUT_DIR = Path(__file__).parent / "results" / "scheme_concordance"
PAIRS = [("anarci", "gracer_hmmer"), ("anarci", "gracer_nw"), ("gracer_hmmer", "gracer_nw")]


def _residues(numbering) -> dict[str, str]:
    return {pos: aa for pos, aa in parse_numbering(numbering).items() if aa != "-"}


def _run_tools(seqs: list[str], scheme: str, ncpu: int, rerun: bool) -> dict[str, pd.DataFrame]:
    allow = {"H", "K", "L"}
    runners = {
        "gracer_hmmer": lambda: number(seqs, "hmmer", allow, ncpu, scheme=scheme),
        "gracer_nw": lambda: number(seqs, "nw", allow, ncpu, scheme=scheme),
        "anarci": lambda: run_anarci(seqs, allow, ncpu, scheme=scheme),
    }
    frames = {}
    for tool, run in runners.items():
        path = OUT_DIR / f"{tool}_{scheme}.csv"
        if path.exists() and not rerun:
            frames[tool] = pd.read_csv(path)
            continue
        print(f"  {scheme}: running {tool}...", flush=True)
        df = run()
        df.to_csv(path, index=False)
        frames[tool] = df
    return frames


def _compare(a: pd.DataFrame, b: pd.DataFrame, ids: set[int]) -> dict[str, float | int]:
    merged = a[["seq_id", "numbering"]].merge(
        b[["seq_id", "numbering"]], on="seq_id", suffixes=("_a", "_b")
    )
    merged = merged[merged["seq_id"].isin(ids)].dropna(subset=["numbering_a", "numbering_b"])
    exact = 0
    per_position = 0.0
    for na, nb in zip(merged["numbering_a"], merged["numbering_b"]):
        ra, rb = _residues(na), _residues(nb)
        exact += ra == rb
        shared = ra.keys() & rb.keys()
        if shared:
            per_position += sum(ra[p] == rb[p] for p in shared) / len(shared)
    n = len(merged)
    return {
        "n_both": n,
        "exact_pct": 100 * exact / n if n else float("nan"),
        "per_position_pct": 100 * per_position / n if n else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=10_000, help="Chains (half heavy, half light)")
    parser.add_argument("--schemes", nargs="+", default=SCHEMES, choices=SCHEMES)
    parser.add_argument("--ncpu", type=int, default=8)
    parser.add_argument("--rerun", action="store_true", help="Ignore cached per-tool CSVs")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seqs = load_sequences("paired", args.n)
    half = len(seqs) // 2
    groups = {"IGH": set(range(half)), "IGK/L": set(range(half, len(seqs)))}
    print(f"{len(seqs):,} chains ({half:,} heavy, {len(seqs) - half:,} light)")

    rows = []
    for scheme in args.schemes:
        frames = _run_tools(seqs, scheme, args.ncpu, args.rerun)
        for tool, df in frames.items():
            for group, ids in groups.items():
                numbered = df[df["seq_id"].isin(ids)]["numbering"].notna().mean() * 100
                rows.append(
                    {
                        "scheme": scheme,
                        "group": group,
                        "comparison": f"{tool} coverage",
                        "n_both": len(ids),
                        "exact_pct": numbered,
                        "per_position_pct": numbered,
                    }
                )
        for a, b in PAIRS:
            for group, ids in groups.items():
                rows.append(
                    {
                        "scheme": scheme,
                        "group": group,
                        "comparison": f"{a} vs {b}",
                        **_compare(frames[a], frames[b], ids),
                    }
                )

    result = pd.DataFrame(rows)
    (OUT_DIR / "scheme_concordance.json").write_text(
        json.dumps(result.to_dict(orient="records"), indent=2)
    )
    table = result.to_markdown(index=False, floatfmt=".2f")
    (OUT_DIR / "scheme_concordance.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
