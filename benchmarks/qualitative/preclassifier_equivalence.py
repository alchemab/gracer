"""Does the chain-class pre-filter ever change what gracer returns?

Before aligning, both backends narrow each sequence's HMM or profile set to
one chain class (heavy, light or TCR) by an ungapped local score
(``predict_chain_types``; rules in ``gracer/numbering/profiles.py``). A
sequence that fails the score floor, the margin or the length cap is aligned
against the full set. This numbers the same sequences with the pre-filter on
and off (off: ``_PRECLASS_MAX_LEN = -1``, so every sequence fails the length
cap and gets the full set) and compares, per sequence, every domain's chain
type, species, span, numbering, V and J calls and bit score. E-values are
reported separately: HMMER scales them by the number of HMMs searched, so
they move whenever the pre-filter narrows the set, without the alignment
changing.

Runs on the installed database with no ``species`` restriction, serially
(``ncpu=1``) so the switch reaches both backends. Datasets match the
original calibration: OAS heavy 50k, kappa 20k, lambda 20k, paired 20k,
PLAbDab-nano VHH (all), OTS paired TCR 10k.

Outputs
-------
- results/preclassifier_equivalence.csv — per dataset and backend: sequences,
  share narrowed, sequences whose output differs, sequences whose e-value differs

Usage (from the repository root)
--------------------------------
    python benchmarks/qualitative/preclassifier_equivalence.py
    python benchmarks/qualitative/preclassifier_equivalence.py --scale 0.1   # quick check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from utils import load_sequences

import gracer
from gracer.numbering import profiles

OUT = Path(__file__).parent / "results" / "preclassifier_equivalence.csv"
DATASETS = {
    "oas_heavy": 50_000,
    "oas_kappa": 20_000,
    "oas_lambda": 20_000,
    "paired": 20_000,
    "plabdab_nano_vhh": None,
    "ots_paired": 10_000,
}


def _signature(result) -> tuple:
    return tuple(
        (
            d.chain_type,
            d.species,
            d.start,
            d.end,
            tuple(d.numbering),
            d.v_call,
            d.j_call,
            round(d.bitscore, 6),
        )
        for d in result.domains
    )


def _evalues(result) -> tuple:
    return tuple(d.evalue for d in result.domains)


def _run(seqs: list[str], backend: str, prefilter: bool):
    saved = profiles._PRECLASS_MAX_LEN
    if not prefilter:
        profiles._PRECLASS_MAX_LEN = -1
    try:
        return gracer.number(seqs, ncpu=1, backend=backend, assign_germline=True)
    finally:
        profiles._PRECLASS_MAX_LEN = saved


def _narrowed(seqs: list[str]) -> float:
    from gracer.numbering.profile_nw import predict_chain_types
    from gracer.numbering.profiles import get_filtered_profiles

    preds = predict_chain_types(seqs, get_filtered_profiles("germline", None, restrict=None), 1)
    return sum(p is not None for p in preds) / len(seqs)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of each dataset size")
    args = ap.parse_args()

    rows = []
    for dataset, n in DATASETS.items():
        seqs = load_sequences(dataset, None if n is None else max(1, int(n * args.scale)))
        if n is None and args.scale < 1:
            seqs = seqs[: max(1, int(len(seqs) * args.scale))]
        narrowed = _narrowed(seqs)
        for backend in ("hmmer", "nw"):
            on, off = _run(seqs, backend, True), _run(seqs, backend, False)
            differ = sum(_signature(a) != _signature(b) for a, b in zip(on, off))
            ediff = sum(_evalues(a) != _evalues(b) for a, b in zip(on, off))
            row = {
                "dataset": dataset,
                "backend": backend,
                "sequences": len(seqs),
                "narrowed": narrowed,
                "output_differs": differ,
                "evalue_differs": ediff,
            }
            rows.append(row)
            print(row, flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))
    print(f"\n{table['sequences'].sum() // 2:,} sequences; → {OUT}")


if __name__ == "__main__":
    main()
