"""Length dependence of the hmmer - nw score offset, and the nw default it sets.

HMMER bit-scores are normalised for the query's length by the null model; NW
log2-odds are not. This script measures the offset ``hmmer - nw`` on the same
hit across query lengths, fits ``offset ~ a + b * ln(L)``, and checks what the
nw default (``profile_nw.default_score_threshold``) does against hmmer's flat
80: how many queries one backend numbers and the other rejects.

Inputs (seeded): Thera-SAbDab VH/VL, OTS TCR, PLAbDab-nano VHH, OAS kappa and
lambda, each query either full length, trimmed by 0-35 residues at both ends,
or carrying constant-region flanks (CK or CH1, sometimes CH1 three times).
OAS heavy is held out, so ``nw_hmmer_agreement.py``'s ``truncated`` set
validates the fit. A residue-shuffled copy of every query gives a null.

Usage (from the repository root):
    python benchmarks/qualitative/nw_threshold_length_calibration.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nw_hmmer_agreement import load  # noqa: E402

import gracer  # noqa: E402
from gracer.numbering.profile_nw import default_score_threshold  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "nw_threshold_length_calibration.tsv"

CH1 = (
    "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLG"
    "TQTYICNVNHKPSNTKVDKKVEPKSC"
)
CK = (
    "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKA"
    "DYEVYKHKVYACEVTHQGLSSPVTKSFNRGEC"
)
DATASETS = [
    ("therasabdab", 1500),
    ("ots_tcr", 1500),
    ("vhh", 1000),
    ("oas_kappa", 1000),
    ("oas_lambda", 1000),
]


def queries(rng: random.Random) -> list[tuple[str, str, str]]:
    out = []
    for ds, n in DATASETS:
        for s in load(ds, n):
            kind = rng.choice(["full", "trim", "trim", "flank"])
            if kind == "trim":
                a, b = rng.randint(0, 35), rng.randint(0, 35)
                s = s[a : len(s) - b]
            elif kind == "flank":
                s += CK if ds.startswith("oas_") else CH1
                if rng.random() < 0.5:
                    s += CH1 + CH1
            if len(s) >= 40:
                out.append((ds, kind, s))
    return out


def score(seqs: list[str]) -> dict[str, list]:
    res = {b: gracer.number(seqs, backend=b, ncpu=8, score_threshold=0) for b in ("hmmer", "nw")}
    cols: dict[str, list] = {}
    for b, rr in res.items():
        cols[f"{b}_score"] = [r.domains[0].bitscore if r.domains else np.nan for r in rr]
        cols[f"{b}_chain"] = [r.domains[0].chain_type if r.domains else None for r in rr]
    return cols


def main() -> None:
    rng = random.Random(1)
    rows = queries(rng)
    seqs = [s for _, _, s in rows]
    shuffled = ["".join(rng.sample(s, len(s))) for s in seqs]
    frames = []
    for label, ss in (("real", seqs), ("shuffled", shuffled)):
        df = pd.DataFrame(score(ss))
        df["set"], df["L"] = label, [len(s) for s in ss]
        df["dataset"], df["kind"] = [r[0] for r in rows], [r[1] for r in rows]
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, sep="\t", index=False)

    real = d[(d.set == "real") & (d.hmmer_chain == d.nw_chain)].dropna(
        subset=["hmmer_score", "nw_score"]
    )
    delta = real.hmmer_score - real.nw_score
    bins = pd.cut(real.L, [0, 60, 75, 90, 105, 120, 140, 250, 600])
    print("offset hmmer - nw by query length (median, IQR):")
    print(delta.groupby(bins, observed=True).describe()[["count", "50%", "25%", "75%"]])
    b, a = np.polyfit(np.log(real.L), delta, 1)
    print(
        f"fit offset = {a:.2f} + {b:.2f} * ln(L); hmmer's 80 is nw {80 - a:.1f} + {-b:.2f} * ln(L)"
    )

    real = d[d.set == "real"]
    h = real.hmmer_score.fillna(0) >= 80
    for name, thr in (
        ("flat 98", np.full(len(real), 98.0)),
        ("default", real.L.map(default_score_threshold)),
    ):
        n = real.nw_score.fillna(0) >= thr
        print(
            f"{name:8s}: numbered by hmmer only {int((h & ~n).sum())}, by nw only {int((~h & n).sum())}"
        )
    null = d[d.set == "shuffled"]
    print(
        f"shuffled null: max hmmer {null.hmmer_score.max():.1f}, max nw {null.nw_score.max():.1f}"
    )


if __name__ == "__main__":
    main()
