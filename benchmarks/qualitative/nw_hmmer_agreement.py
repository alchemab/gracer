"""Per-residue numbering agreement between the `hmmer` and `nw` backends.

Both backends are run with their defaults (no species or chain restriction,
default score thresholds, IMGT) on the same inputs. Agreement is anchored on
the sequence index, never on matching residue strings: each residue gets the
label (domain k, IMGT position, insertion code) each backend gave it, or none.

Per dataset the script reports how many sequences come back identically
numbered, how many differ in domain count or chain class, and, over residues
numbered by both, where the label differs, broken down by IMGT region.

Each disagreeing domain is also scored against the conserved anchors (Cys23,
Trp41, Cys104, Trp/Phe118): a backend that puts a non-anchor residue on an
anchor position, where the other backend put the anchor residue, is the one
that is wrong by gene structure. Disagreements are written out for manual
review.

Datasets:
  oas_heavy / oas_kappa / oas_lambda  OAS bulk (Bashford-Rogers 2013, ERR3004231/2)
  ots_tcr                             OTS paired TCR, alpha and beta chains
  vhh / vnar                          PLAbDab-nano
  therasabdab                         therapeutic VH and VL
  hiv_long_cdr3                       HIV donor heavy chains with IMGT CDR3 >= 22 aa
  truncated                           OAS heavy, both ends trimmed by 3-30 residues (seeded)

Usage (from the repository root):
    python benchmarks/qualitative/nw_hmmer_agreement.py
    python benchmarks/qualitative/nw_hmmer_agreement.py --n 2000 --datasets oas_heavy vhh
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import DATA_DIR, DATASETS, load_sequences  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SUMMARY = RESULTS_DIR / "nw_hmmer_agreement.tsv"
DIFFS = RESULTS_DIR / "nw_hmmer_agreement_diffs.tsv"

AA = set("ACDEFGHIKLMNPQRSTVWY")
REGIONS = [
    ("FWR1", 1, 26),
    ("CDR1", 27, 38),
    ("FWR2", 39, 55),
    ("CDR2", 56, 65),
    ("FWR3", 66, 104),
    ("CDR3", 105, 117),
    ("FWR4", 118, 128),
]
ANCHORS = {23: "C", 41: "W", 104: "C", 118: "WF"}


def _region(pos: int) -> str:
    for name, lo, hi in REGIONS:
        if lo <= pos <= hi:
            return name
    return "other"


def _clean(seqs: list[str]) -> list[str]:
    out = []
    seen = set()
    for s in seqs:
        if not isinstance(s, str):
            continue
        s = s.replace("-", "").upper()
        if 70 <= len(s) <= 300 and set(s) <= AA and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load(dataset: str, n: int) -> list[str]:
    if dataset == "ots_tcr":
        return _clean(load_sequences("ots_paired", n))
    if dataset == "vhh":
        return _clean(load_sequences("plabdab_nano_vhh"))[:n]
    if dataset == "vnar":
        df = pd.read_csv(DATA_DIR / "plabdab_nano_vnar.csv.gz", usecols=["sequence"])
        return _clean(df["sequence"].tolist())[:n]
    if dataset == "therasabdab":
        return _clean(load_sequences("therasabdab"))[:n]
    if dataset == "hiv_long_cdr3":
        frames = [
            pd.read_csv(p, skiprows=1, usecols=["sequence_alignment_aa", "cdr3_aa"])
            for p in DATASETS["hiv_bulk_heavy"]
        ]
        df = pd.concat(frames, ignore_index=True).dropna()
        df = df[df["cdr3_aa"].str.len() >= 22]
        return _clean(df["sequence_alignment_aa"].tolist())[:n]
    if dataset == "truncated":
        # Sequences past the ones oas_heavy uses, so the two sets don't overlap.
        base = _clean(load_sequences("oas_heavy", 20 * n))[n : 2 * n]
        rng = random.Random(0)
        out = []
        for s in base:
            a, b = rng.randint(3, 30), rng.randint(3, 30)
            out.append(s[a : len(s) - b])
        return _clean(out)
    return _clean(load_sequences(dataset, n))


def labels(result) -> dict[int, tuple[int, int, str, str]]:
    """Sequence index -> (domain k, IMGT position, insertion code, chain class)."""
    out = {}
    for k, d in enumerate(result.domains):
        if d.start is None:
            continue
        i = d.start
        for (pos, ins), aa in d.numbering:
            if aa == "-":
                continue
            out[i] = (k, pos, ins.strip(), d.chain_type)
            i += 1
    return out


def anchor_errors(seq: str, lab: dict, other: dict) -> int:
    """Anchors this backend gets wrong where the other gets them right."""

    def placed(lb):
        got = {}
        for i, (k, pos, ins, _) in lb.items():
            if not ins and pos in ANCHORS:
                got[(k, pos)] = seq[i]
        return got

    mine, theirs = placed(lab), placed(other)
    n = 0
    for (k, pos), aa in theirs.items():
        if aa in ANCHORS[pos] and mine.get((k, pos), "") not in ANCHORS[pos]:
            n += 1
    return n


def _fmt(lab: dict, seq: str) -> str:
    return " ".join(f"{seq[i]}{p}{ins}" for i, (_, p, ins, _) in sorted(lab.items()))


def compare(dataset: str, seqs: list[str], ncpu: int) -> tuple[dict, list[dict]]:
    import gracer

    runs = {b: gracer.number(seqs, backend=b, ncpu=ncpu) for b in ("hmmer", "nw")}
    stats: Counter = Counter()
    region_diff: Counter = Counter()
    diffs = []
    for idx, seq in enumerate(seqs):
        rh, rn = runs["hmmer"][idx], runs["nw"][idx]
        lh, ln = labels(rh), labels(rn)
        stats["sequences"] += 1
        nh, nn = len(rh.domains), len(rn.domains)
        if nh == 0 and nn == 0:
            stats["both_unnumbered"] += 1
            continue
        if nh != nn:
            stats["domain_count_differs"] += 1
            stats[
                "only_hmmer_numbers" if nn == 0 else "only_nw_numbers" if nh == 0 else "count_other"
            ] += 1
        ch = [d.chain_type for d in rh.domains]
        cn = [d.chain_type for d in rn.domains]
        if nh == nn and ch != cn:
            stats["chain_differs"] += 1
        both = lh.keys() & ln.keys()
        stats["residues_hmmer"] += len(lh)
        stats["residues_nw"] += len(ln)
        stats["residues_both"] += len(both)
        stats["residues_only_hmmer"] += len(lh.keys() - ln.keys())
        stats["residues_only_nw"] += len(ln.keys() - lh.keys())
        moved = [i for i in both if lh[i][1:3] != ln[i][1:3]]
        stats["residues_relabelled"] += len(moved)
        for i in moved:
            region_diff[_region(lh[i][1])] += 1
        same = lh == ln and ch == cn
        if same:
            stats["identical"] += 1
            continue
        span_only = not moved and ch == cn
        stats["span_only" if span_only else "internal"] += 1
        eh, en = anchor_errors(seq, lh, ln), anchor_errors(seq, ln, lh)
        stats["anchor_wrong_hmmer"] += eh > 0
        stats["anchor_wrong_nw"] += en > 0
        diffs.append(
            {
                "dataset": dataset,
                "idx": idx,
                "kind": "span_only" if span_only else "internal",
                "chains_hmmer": "".join(ch),
                "chains_nw": "".join(cn),
                "n_relabelled": len(moved),
                "regions": ",".join(sorted({_region(lh[i][1]) for i in moved})),
                "only_hmmer": len(lh.keys() - ln.keys()),
                "only_nw": len(ln.keys() - lh.keys()),
                "anchor_wrong_hmmer": eh,
                "anchor_wrong_nw": en,
                "bits_hmmer": ";".join(f"{d.bitscore:.1f}" for d in rh.domains),
                "bits_nw": ";".join(f"{d.bitscore:.1f}" for d in rn.domains),
                "sequence": seq,
                "hmmer": _fmt(lh, seq),
                "nw": _fmt(ln, seq),
            }
        )
    row = {"dataset": dataset, **stats}
    for r, c in region_diff.items():
        row[f"relabelled_{r}"] = c
    return row, diffs


ALL = [
    "oas_heavy",
    "oas_kappa",
    "oas_lambda",
    "ots_tcr",
    "vhh",
    "vnar",
    "therasabdab",
    "hiv_long_cdr3",
    "truncated",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--n", type=int, default=10_000, help="sequences per dataset (cap)")
    ap.add_argument("--ncpu", type=int, default=8)
    args = ap.parse_args()

    rows, diffs = [], []
    for ds in args.datasets:
        seqs = load(ds, args.n)
        row, d = compare(ds, seqs, args.ncpu)
        rows.append(row)
        diffs.extend(d)
        print(
            f"{ds:15s} n={row['sequences']:6d}  identical={row.get('identical', 0) / row['sequences']:.2%}"
            f"  internal={row.get('internal', 0)}  span_only={row.get('span_only', 0)}"
            f"  domain_count={row.get('domain_count_differs', 0)}  chain={row.get('chain_differs', 0)}"
            f"  anchor_wrong h/n={row.get('anchor_wrong_hmmer', 0)}/{row.get('anchor_wrong_nw', 0)}",
            flush=True,
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).fillna(0).to_csv(SUMMARY, sep="\t", index=False)
    pd.DataFrame(diffs).to_csv(DIFFS, sep="\t", index=False)
    print(f"wrote {SUMMARY} and {DIFFS}")


if __name__ == "__main__":
    main()
