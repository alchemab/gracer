"""
Empirical check: does the position-108 I→I boost affect IG numbering?

For each IG dataset, run GRACER-HMMER twice — once with the boost enabled
(current default) and once with it disabled — on the same sequences, and
report per-position numbering agreement between the two runs, split by
CDR3 length bucket. If the boost is truly neutral for IG, all buckets
should show 100% agreement.

The boost is disabled by monkey-patching _IG_CHAINS to an empty frozenset
and clearing the HMM cache between runs so profiles are re-tuned.

Usage (from benchmarks/):
    PYTHONPATH=/Users/aretasg/software_projects/gracer conda run -n better_anarci \\
        python qualitative/test_boost_neutrality.py --n 5000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import chain_restrict

import pandas as pd


DATASETS = {
    "oas_heavy":     ("H",),
    "oas_kappa":     ("K",),
    "oas_lambda":    ("L",),
    "paired_heavy":  ("H",),
    "paired_light":  ("K", "L"),
}


def _load_sequences(name: str, n: int) -> list[str]:
    from utils import DATASETS as _DS
    if name in ("oas_heavy", "oas_kappa", "oas_lambda"):
        df = pd.read_csv(_DS[name], skiprows=1, usecols=["sequence_alignment_aa"], nrows=n)
        return df["sequence_alignment_aa"].dropna().tolist()[:n]
    if name == "paired_heavy":
        df = pd.read_csv(_DS["paired"], skiprows=1,
                         usecols=["sequence_alignment_aa_heavy"], nrows=n)
        return df["sequence_alignment_aa_heavy"].dropna().tolist()[:n]
    if name == "paired_light":
        df = pd.read_csv(_DS["paired"], skiprows=1,
                         usecols=["sequence_alignment_aa_light"], nrows=n)
        return df["sequence_alignment_aa_light"].dropna().tolist()[:n]
    raise ValueError(f"Unknown dataset: {name}")


def _parse_numbering(s: str) -> dict[str, str]:
    if pd.isna(s) or not s:
        return {}
    d = {}
    for tok in str(s).split("|"):
        if ":" in tok:
            p, a = tok.split(":", 1)
            d[p] = a
    return d


def _cdr3_length(pairs: dict[str, str]) -> int:
    """Count non-gap CDR3 residues (IMGT positions 105-117 inclusive, plus
    any insertion codes like 111.1, 111A, 112.1)."""
    count = 0
    for pos, aa in pairs.items():
        # normalise position to integer prefix
        pos_num = "".join(c for c in pos if c.isdigit() or c == ".")
        try:
            base = int(pos_num.split(".")[0])
        except ValueError:
            continue
        if 105 <= base <= 117 and aa != "-":
            count += 1
    return count


def _run_gracer(seqs: list[str], restrict: frozenset[str]) -> list[dict]:
    from gracer import run_gracer as _run
    results = _run(seqs, scheme="imgt", ncpu=4, backend="hmmer",
                   assign_germline=False, restrict=set(restrict),
                   species=["Homo sapiens"])
    rows = []
    for i, r in enumerate(results):
        d = r.domains[0] if r.domains else None
        if d is None:
            rows.append({"seq_id": i, "numbering": None})
            continue
        pairs = []
        for (pos, ins), aa in d.numbering:
            label = f"{pos}{ins.strip()}" if isinstance(ins, str) else str(pos)
            pairs.append(f"{label}:{aa}")
        rows.append({"seq_id": i, "numbering": "|".join(pairs)})
    return rows


def _compare(rows_a: list[dict], rows_b: list[dict]) -> tuple[list[float], list[int]]:
    """Returns (per_seq_agreement_pct, per_seq_cdr3_length) aligned by seq_id."""
    pcts, lengths = [], []
    for a, b in zip(rows_a, rows_b):
        if a["numbering"] is None or b["numbering"] is None:
            continue
        da = _parse_numbering(a["numbering"])
        db = _parse_numbering(b["numbering"])
        common = set(da) & set(db)
        if not common:
            continue
        agree = sum(da[p] == db[p] for p in common) / len(common)
        pcts.append(100.0 * agree)
        lengths.append(_cdr3_length(da))
    return pcts, lengths


def _bucket_report(pcts: list[float], lengths: list[int]) -> None:
    buckets = [
        ("≤8",   lambda x: x <= 8),
        ("9-11", lambda x: 9 <= x <= 11),
        ("12-14",lambda x: 12 <= x <= 14),
        ("15-19",lambda x: 15 <= x <= 19),
        ("20+",  lambda x: x >= 20),
    ]
    print(f"    n_compared={len(pcts)}")
    for label, pred in buckets:
        pairs = [(p, l) for p, l in zip(pcts, lengths) if pred(l)]
        if not pairs:
            print(f"    CDR3 {label:5s}: —")
            continue
        n = len(pairs)
        avg = sum(p for p, _ in pairs) / n
        # Also count how many have <100% agreement (i.e. any disagreement)
        any_disagree = sum(1 for p, _ in pairs if p < 100.0)
        print(f"    CDR3 {label:5s}: n={n:5d}  mean_agreement={avg:6.2f}%  "
              f"seqs_with_any_disagreement={any_disagree}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    choices=list(DATASETS))
    args = ap.parse_args()

    import gracer.numbering.hmm as h
    original_ig = h._IG_CHAINS

    for name in args.datasets:
        restrict = frozenset(DATASETS[name])
        print(f"\n=== {name} (chain={list(restrict)[0]}, n={args.n}) ===")
        seqs = _load_sequences(name, args.n)
        print(f"  Loaded {len(seqs)} sequences.")

        # Run 1: boost enabled (current default)
        h._IG_CHAINS = original_ig
        h._hmm_cache.clear()
        print("  Running with boost ENABLED...", flush=True)
        rows_boost = _run_gracer(seqs, restrict)

        # Run 2: boost disabled — set _IG_CHAINS to empty so all HMMs
        # (including IG) skip the tuning.
        h._IG_CHAINS = frozenset()
        h._hmm_cache.clear()
        print("  Running with boost DISABLED...", flush=True)
        rows_noboost = _run_gracer(seqs, restrict)

        # Restore for downstream cleanliness
        h._IG_CHAINS = original_ig
        h._hmm_cache.clear()

        pcts, lengths = _compare(rows_boost, rows_noboost)
        _bucket_report(pcts, lengths)


if __name__ == "__main__":
    main()
