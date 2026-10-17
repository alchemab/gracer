"""Target-decoy test of the nucleotide filter used to identify inverted D genes.

Prabakaran et al. (2025, Commun. Biol. 8:133) identify inverted D (InvD) in
CDR-H3s by BLASTn of the reverse-complemented IGHD genes against CDR3
nucleotides, keeping ungapped hits of at least 12-20 nt (per gene) with at
most one mismatch (two for the long InvDs). The paper reports no background
rate for that filter. This script supplies one: it applies the same filter to
real CDR3s with the real InvD queries and with decoy queries that cannot be
biological,

- **shuffled**: each InvD with its nucleotides shuffled (composition kept),
  ``--decoys`` times;
- **reversed**: each forward D reversed but not complemented (composition
  and local structure kept, wrong strand logic);

plus the forward D genes as a positive control.

**Result (2026-10-17): the filter does not separate InvD from decoys.**

==============  =======  =========  =====  ===============  ========  ==========
repertoire      CDR3s    forward D  InvD   shuffled median  rank (p)  reversed D
==============  =======  =========  =====  ===============  ========  ==========
oas_heavy       107,994  41.8%      0.75%  0.28%            0.050     0.85%
rubelt_naive    200,000  48.2%      0.72%  0.24%            0.045     0.65%
rubelt_memory    71,065  26.7%      0.54%  0.28%            0.085     0.88%
hiv_bulk_heavy  200,000  33.2%      0.64%  0.35%            0.129     1.09%
==============  =======  =========  =====  ===============  ========  ==========

(Share of unique productive CDR3s with at least one hit, 200 shuffles per
repertoire; rank is the share of shuffled decoys hitting at least as often as
InvD, +1 smoothed. The shuffled rates are skewed, 0.10-3.17% overall, because
some shuffles land on low-complexity runs.) InvD hits two to three times the
median shuffled decoy but sits only in the top 4-13% of them (borderline at
p ~ 0.05 in two repertoires, not significant in two); and the reversed-D
decoy, which keeps the D
genes' local sequence structure, hits as often or more in three of four.
Forward D runs ~100x above the decoys. The excess over shuffled decoys is
consistent with sequence structure that D genes share with N additions, not
with orientation. A real InvD signal of order 0.1% could hide under that
background, but this filter cannot show it. This is why gracer does not call
inverted D (``_d_table`` in ``gracer/annotation/germline.py``); the
amino-acid-level evidence is in ``d_call_agreement.py``. Not reported in the
paper.

Approximations: ``*01`` alleles only, and the paper's exclusion of hits whose
CDR3 carries a CX4C motif (InvD6-6, InvD6-25, InvD6-13) is not applied. Both
apply equally to the InvD and decoy arms.

Needs the IgBLAST nucleotide databases (``gracer db build`` with
``makeblastdb`` on PATH), whose ``D.fasta`` supplies the IGHD nucleotides.

Usage (from the repository root):
    python benchmarks/qualitative/inverted_d_nt_decoy.py --dataset oas_heavy --label x
    python benchmarks/qualitative/inverted_d_nt_decoy.py --dataset rubelt_naive --n 200000 --label x
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, ensure_dataset

from gracer.paths import IGBLAST_NT_DB_DIR

RESULTS_DIR = Path(__file__).parent / "results"

# Minimum ungapped hit length per IGHD gene, from the paper's Methods.
MIN_LEN = {
    "1-7": 12, "1-20": 12, "4-4": 12, "4-17": 12, "1-14": 13, "1-1": 15, "6-6": 16, "6-25": 16,
    "1-26": 12, "2-21": 12, "4-23": 12, "5-5": 12, "5-12": 12, "5-24": 12, "6-19": 17, "6-13": 17,
    "2-8": 17, "2-15": 17, "3-3": 17, "3-9": 17, "3-10": 17, "3-16": 17, "3-22": 17, "2-2": 20,
}  # fmt: skip
# The long InvDs allow two mismatches; the rest one.
LONG = frozenset(("2-8", "2-15", "3-3", "3-9", "3-10", "3-16", "3-22", "2-2"))
_PREFIX = "Homo_sapiens_IGHD"
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_CODE = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _CODE[_b] = _i


def reverse_complement(nt: str) -> str:
    return nt.translate(_COMPLEMENT)[::-1]


def load_ighd() -> dict[str, str]:
    """``{gene: nt}`` for the human ``*01`` alleles of the genes in MIN_LEN."""
    path = IGBLAST_NT_DB_DIR / "D.fasta"
    if not path.exists():
        sys.exit(f"{path} not found: build the IgBLAST databases (makeblastdb on PATH)")
    seqs: dict[str, str] = {}
    name = None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
        elif name:
            seqs[name] = seqs.get(name, "") + line.strip().upper()
    out = {}
    for gene in MIN_LEN:
        nt = seqs.get(f"{_PREFIX}{gene}*01")
        if nt is None:
            sys.exit(f"{_PREFIX}{gene}*01 missing from {path}")
        out[gene] = nt.replace(".", "")
    return out


def _code(kmer: str) -> int:
    value = 0
    for c in kmer:
        value = value * 4 + "ACGT".index(c)
    return value


def _neighbours(kmer: str, mismatches: int) -> set[str]:
    """*kmer* and every sequence within *mismatches* substitutions of it."""
    out = {kmer}
    for n in range(1, mismatches + 1):
        for positions in itertools.combinations(range(len(kmer)), n):
            for subs in itertools.product("ACGT", repeat=n):
                chars = list(kmer)
                for p, b in zip(positions, subs):
                    chars[p] = b
                out.add("".join(chars))
    return out


def query_index(queries: dict[str, str]) -> dict[int, np.ndarray]:
    """Sorted k-mer codes, by k, of every window a hit could start with.

    A hit of at least k nt with at most m mismatches contains a k-nt window with
    at most m, so testing every k-window against these neighbourhoods is exact.
    """
    by_k: dict[int, set[int]] = {}
    for gene, q in queries.items():
        k, mm = MIN_LEN[gene], 2 if gene in LONG else 1
        codes = by_k.setdefault(k, set())
        for i in range(len(q) - k + 1):
            codes.update(_code(v) for v in _neighbours(q[i : i + k], mm))
    return {k: np.array(sorted(codes), dtype=np.int64) for k, codes in by_k.items()}


class Cdr3s:
    """Encoded CDR3s, with each k's window codes computed once and reused."""

    def __init__(self, cdr3s: list[str]) -> None:
        width = max(map(len, cdr3s))
        mat = np.full((len(cdr3s), width), 255, dtype=np.uint8)
        for i, s in enumerate(cdr3s):
            mat[i, : len(s)] = _CODE[np.frombuffer(s.encode(), dtype=np.uint8)]
        self.valid = mat != 255
        self.mat = np.where(self.valid, mat, 0).astype(np.int64)
        self._windows: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def windows(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        if k not in self._windows:
            win = np.lib.stride_tricks.sliding_window_view(self.mat, k, axis=1)
            codes = (win * (4 ** np.arange(k - 1, -1, -1, dtype=np.int64))).sum(-1)
            ok = np.lib.stride_tricks.sliding_window_view(self.valid, k, axis=1).all(-1)
            self._windows[k] = (codes, ok)
        return self._windows[k]

    def hit_rate(self, queries: dict[str, str]) -> float:
        hit = np.zeros(self.mat.shape[0], dtype=bool)
        for k, codes_k in query_index(queries).items():
            codes, ok = self.windows(k)
            hit |= (np.isin(codes, codes_k) & ok).any(axis=1)
        return float(hit.mean())


def load_cdr3s(dataset: str, n: int, suffix: str = "") -> list[str]:
    """Up to *n* unique productive CDR3 nucleotide sequences."""
    ensure_dataset(dataset)
    paths = DATASETS[dataset]
    paths = paths if isinstance(paths, list) else [paths]
    seqs: dict[str, None] = {}
    for p in paths:
        cols = ["cdr3" + suffix, "productive" + suffix]
        df = pd.read_csv(p, skiprows=1, usecols=cols, low_memory=False)
        df = df[df[cols[1]].astype(str).isin(["T", "True"])]
        seqs.update(dict.fromkeys(s for s in df[cols[0]].dropna().str.upper() if s))
        if len(seqs) >= n:
            break
    return list(seqs)[:n]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="oas_heavy")
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--decoys", type=int, default=200, help="Shuffled decoy query sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="Column suffix, e.g. _heavy for paired sets")
    ap.add_argument("--label", required=True)
    ap.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    cdr3s = Cdr3s(load_cdr3s(args.dataset, args.n, args.suffix))
    n = cdr3s.mat.shape[0]
    print(f"{args.dataset}: {n:,} unique productive CDR3s", flush=True)

    forward = load_ighd()
    inverted = {g: reverse_complement(s) for g, s in forward.items()}
    rng = random.Random(args.seed)
    shuffled = [
        cdr3s.hit_rate({g: "".join(rng.sample(s, len(s))) for g, s in inverted.items()})
        for _ in range(args.decoys)
    ]
    summary = {
        "n": n,
        "forward_d": round(cdr3s.hit_rate(forward), 6),
        "inverted_d": round(cdr3s.hit_rate(inverted), 6),
        "shuffled_decoy_mean": round(float(np.mean(shuffled)), 6),
        "shuffled_decoy_sd": round(float(np.std(shuffled)), 6),
        "shuffled_decoy_min": round(min(shuffled), 6),
        "shuffled_decoy_max": round(max(shuffled), 6),
        "reversed_d_decoy": round(cdr3s.hit_rate({g: s[::-1] for g, s in forward.items()}), 6),
        "shuffled_decoys": [round(r, 6) for r in shuffled],
    }
    inv = summary["inverted_d"]
    # Share of shuffled decoys hitting at least as often as InvD (+1 smoothing).
    summary["decoys_at_or_above_inverted"] = round(
        (sum(r >= inv for r in shuffled) + 1) / (len(shuffled) + 1), 4
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "shuffled_decoys"}, indent=2))

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"inverted_d_nt_decoy_{args.dataset}.json"
    merged = json.loads(out.read_text()) if out.exists() else {}
    merged[args.label] = summary
    out.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"→ {out} [{args.label}]")


if __name__ == "__main__":
    main()
