"""Measure the raw-HMM long-CDR3 alignment failure rate at swept I→I values.

For each requested `_JUNCTION_II` value, counts how many sequences exhibit the
truncation-with-Cys-anchor pattern the tuning is designed to eliminate.

Failure criterion, per sequence (post score/species/non-overlap selection in
`_parse_hmmer_query`):
  1. Exactly one accepted domain.
  2. That domain's alignment terminates before IMGT state 123 (J-partial).
  3. The conserved Cys is aligned at IMGT state 104 (correct anchor).
  4. The query has ≥4 residues past the alignment endpoint (material the HMM
     could have aligned but didn't).

Datasets (both taken in file order, unique, filtered to length 80–250 and no
`X`/`*`):
  - `oas_heavy` (ERR220445): first 50,000 heavy `sequence_alignment_aa`.
  - `paired_1287156` (Jaffe 2022): first 10,000 heavy `sequence_alignment_aa_heavy`.

Usage (from repo root):
    python benchmarks/qualitative/long_cdr3_failure_rate.py
    python benchmarks/qualitative/long_cdr3_failure_rate.py --ii baseline 0.93 0.95
    python benchmarks/qualitative/long_cdr3_failure_rate.py --datasets oas_heavy
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import DATA_DIR, ensure_dataset  # noqa: E402

from gracer.numbering import hmm as hmm_mod  # noqa: E402

PAIRED_1287156 = DATA_DIR / "1287156_1_Paired_All.csv.gz"
_ORIGINAL_IG_CHAINS = hmm_mod._IG_CHAINS


def _filter_and_take(seqs: list[str], n: int) -> list[str]:
    out: list[str] = []
    for s in seqs:
        if 80 <= len(s) <= 250 and "X" not in s and "*" not in s:
            out.append(s)
            if len(out) >= n:
                break
    return out


def _load_oas_heavy(n: int) -> list[str]:
    ensure_dataset("oas_heavy")
    df = pd.read_csv(
        DATA_DIR / "ERR220445_Heavy_Bulk.csv.gz",
        skiprows=1,
        usecols=["sequence_alignment_aa"],
    )
    return _filter_and_take(df["sequence_alignment_aa"].dropna().drop_duplicates().tolist(), n)


def _load_paired_1287156(n: int) -> list[str]:
    if not PAIRED_1287156.exists():
        raise FileNotFoundError(
            f"Missing {PAIRED_1287156}. Fetch OAS 1287156 (Jaffe 2022) from "
            "https://opig.stats.ox.ac.uk/webapps/oas/ and place it there."
        )
    df = pd.read_csv(PAIRED_1287156, skiprows=1, usecols=["sequence_alignment_aa_heavy"])
    return _filter_and_take(
        df["sequence_alignment_aa_heavy"].dropna().drop_duplicates().tolist(), n
    )


LOADERS = {
    "oas_heavy": (_load_oas_heavy, 50_000),
    "paired_1287156": (_load_paired_1287156, 10_000),
}


def _apply_junction(ii: float | None) -> None:
    """Configure `_tune_junction_transitions` for the next `_get_hmms` call.

    `ii=None` disables tuning entirely (baseline hmmbuild transitions).

    Sets the module globals `_tune_junction_transitions` reads at call time, so
    the production tuning function runs unmodified. This only reaches HMMs
    loaded in this process, which holds because `run_hmmer` is called
    directly (pyhmmer threads, no spawned pool).
    """
    hmm_mod._hmm_cache.clear()
    hmm_mod._IG_CHAINS = frozenset() if ii is None else _ORIGINAL_IG_CHAINS
    if ii is not None:
        hmm_mod._JUNCTION_II = ii
        hmm_mod._JUNCTION_IM = 1.0 - ii


def _count_failures(seqs: list[str], ncpu: int) -> int:
    named = [(f"s{i}", s) for i, s in enumerate(seqs)]
    results = hmm_mod.run_hmmer(
        named,
        hmm_database="germline",
        ncpu=ncpu,
        score_threshold=80,
        hmmer_species=None,
        restrict=frozenset({"H"}),
    )
    failures = 0
    for seq, (_hits, state_vectors, top_descriptions, _top) in zip(seqs, results):
        if len(state_vectors) != 1:
            continue
        max_match, cys_at_104 = 0, False
        for (pos, kind), idx in state_vectors[0].pairs():
            if kind != "m":
                continue
            if pos > max_match:
                max_match = pos
            if pos == 104 and idx is not None and seq[idx] == "C":
                cys_at_104 = True
        if max_match >= 123 or not cys_at_104:
            continue
        # query_end == pyhmmer target_to (1-based inclusive).
        if len(seq) - int(top_descriptions[0]["query_end"]) < 4:
            continue
        failures += 1
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS), choices=list(LOADERS))
    ap.add_argument(
        "--ii",
        nargs="+",
        default=["baseline", "0.93", "0.95"],
        help="'baseline' = untuned; otherwise a probability in (0,1).",
    )
    ap.add_argument("--ncpu", type=int, default=os.cpu_count() or 1)
    ap.add_argument(
        "--outfile",
        type=Path,
        default=Path(__file__).parent / "results" / "long_cdr3_failure_rate.tsv",
    )
    args = ap.parse_args()

    ii_values: list[float | None] = [None if v == "baseline" else float(v) for v in args.ii]

    rows: list[dict[str, object]] = []
    for ds in args.datasets:
        load, n = LOADERS[ds]
        print(f"\n=== {ds}  requested_n={n:,}  ncpu={args.ncpu} ===", flush=True)
        seqs = load(n)
        print(f"  {len(seqs):,} sequences after length/ambiguity filter", flush=True)
        for ii in ii_values:
            _apply_junction(ii)
            fails = _count_failures(seqs, args.ncpu)
            label = "baseline" if ii is None else f"{ii:g}"
            pct = 100.0 * fails / len(seqs) if seqs else 0.0
            print(
                f"  II={label:<8}  failures={fails:>5d} / {len(seqs):>6d}  ({pct:.3f}%)", flush=True
            )
            rows.append(
                {
                    "dataset": ds,
                    "ii": label,
                    "failures": fails,
                    "total": len(seqs),
                    "pct": round(pct, 4),
                }
            )

    args.outfile.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.outfile, sep="\t", index=False)
    print(f"\nWrote {args.outfile}")


if __name__ == "__main__":
    main()
