"""
Are conventional-library camel reads that ``vhh_score`` calls VHH real VHHs?

Labels each read by the type of the germline V gene it is called to, a label
independent of the read's own hallmark residues: every alpaca IGHV allele is
typed VH or VHH by ``vhh_score``'s tetrad formula applied to its germline
residues at IMGT 42, 49, 50 and 52. The reads are the bactrian camel libraries
of Li et al. (PRJNA321369; OAS bulk units), scored by vhh_classifier_eval.py;
GENE-DB has IGH germlines for alpaca but not camel, so calls are cross-species.
Reads whose tied V calls span both types are reported as ``mixed``.

Needs a database with alpaca IGH (the paper's: the publication lockfile; calls
are restricted to alpaca, so any build with the same alpaca germlines gives the
same result) and the cached scores from vhh_classifier_eval.py:

    gracer db build --build-config benchmarks/lockfiles/publication.lock.yml --force
    python qualitative/vhh_classifier_eval.py     # writes camelid_scores.csv

Usage (from benchmarks/):
    python qualitative/camelid_germline_type.py [--n-per-library 10000]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from gracer import number
from gracer.annotation.vhh_score import _position_tables

SCORES = (
    Path(__file__).resolve().parent
    / "results"
    / "data"
    / "vhh_classifier_eval"
    / "camelid_scores.csv"
)
CONVENTIONAL = {"SRR3544217", "SRR3544219", "SRR3544221"}  # the rest are heavy-chain-only
SPECIES = "Vicugna pacos"
TETRAD = (42, 49, 50, 52)


def germline_types() -> dict[str, str | None]:
    """Alpaca IGHV allele -> "VH" / "VHH" by its germline tetrad (None: gapped)."""
    db = json.loads((Path(os.environ["GRACER_DB_DIR"]) / "database.json").read_text())
    tables = _position_tables()
    out: dict[str, str | None] = {}
    for allele, gapped in db["V"]["H"][SPECIES].items():
        res = [gapped[p - 1] if len(gapped) >= p else "-" for p in TETRAD]
        if any(r in "-." for r in res):
            out[allele] = None
            continue
        score = (sum(t[a] for t, a in zip(tables, res)) / 4 + 1) / 2
        out[allele] = "VHH" if score >= 0.5 else "VH"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-per-library", type=int, default=10_000)
    args = ap.parse_args()

    gtype = germline_types()
    print("germline V alleles:", pd.Series(gtype).value_counts(dropna=False).to_dict())
    df = pd.read_csv(SCORES).dropna(subset=["vhh_score"])
    df = pd.concat(
        [
            g.sample(n=min(args.n_per_library, len(g)), random_state=0)
            for _, g in df.groupby("group")
        ],
        ignore_index=True,
    )
    res = number(
        df["sequence"].tolist(), restrict={"H"}, species=[SPECIES], assign_germline=True, ncpu=8
    )
    types = []
    for r in res:
        calls = [c.strip() for c in (r.v_call or "").split(",") if c.strip()] if r.domains else []
        found = {gtype.get(c) for c in calls} - {None}
        types.append("none" if not found else found.pop() if len(found) == 1 else "mixed")
    df["germline_type"] = types
    df["library"] = [
        "conventional" if g in CONVENTIONAL else "heavy-chain-only" for g in df["group"]
    ]
    df["score_call"] = ["VHH" if s >= 0.5 else "VH" for s in df["vhh_score"]]
    print(pd.crosstab([df.library, df.score_call], df.germline_type, margins=True).to_string())
    pct = pd.crosstab([df.library, df.score_call], df.germline_type, normalize="index")
    print((100 * pct).round(1).to_string())
    for t, want in (("VH", "VH"), ("VHH", "VHH")):
        sub = df[df.germline_type == t]
        print(
            f"reads from {t}-type genes called {want}: {100 * (sub.score_call == want).mean():.1f}% (n = {len(sub):,})"
        )


if __name__ == "__main__":
    main()
