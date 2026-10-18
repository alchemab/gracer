"""How safely can the pre-classifier narrow the HMMER scan by species?

With several species in the database and no ``species`` restriction, every
sequence used to be scanned against every species' HMMs for its chain class:
11 heavy-chain HMMs in an antibody + VHH + VNAR build, ~0.27 ms each. The
ungapped pre-classifier already scores each sequence against every profile, so
the scan keeps only the species whose profile in the predicted bucket scores
within ``_PRECLASS_SPECIES_MARGIN`` bits (``_PRECLASS_VNAR_MARGIN`` for shark
VNAR species) of that bucket's top (rules in
``gracer/numbering/profiles.py``). Dropping a species whose HMM would have
won changes the numbering and the germline species, so this measures two
things per dataset, with no ``species`` restriction:

- the margin: how far below the best ungapped score the profile of the
  species the full scan picks sits (its maximum must stay well inside the
  margin), and how many profiles each margin keeps;
- with ``--identity``, the output: every domain's species, span, numbering,
  V and J calls, bit score and e-value with narrowing on and off (off: the
  margin set to infinity). E-values should not move: Z stays the size of the
  full set.

The 20-bit margin was chosen on OAS heavy/kappa/lambda, Thera-SAbDab and
PLAbDab VHH/VNAR samples; ``--datasets`` takes any dataset ``utils.load_sequences`` reads, so
check it on repertoires outside that set before changing it.

Outputs
-------
- results/species_preclassifier_<backend>.csv — per dataset: sequences, largest and
  99.9th-percentile winner gap, share of winners kept and mean profiles kept
  per margin, and (``--identity``) sequences whose output differs

Usage (from the repository root)
--------------------------------
    python benchmarks/qualitative/species_preclassifier.py
    python benchmarks/qualitative/species_preclassifier.py --identity --n 5000
    python benchmarks/qualitative/species_preclassifier.py --identity --backend nw   # runs serially
    python benchmarks/qualitative/species_preclassifier.py --datasets hiv_bulk_heavy ots_paired
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pandas as pd
from utils import load_sequences

import gracer
import gracer.numbering.profiles as profiles_mod
from gracer.numbering.profile_nw import _ungapped_scores_batch
from gracer.numbering.profiles import _encode, _stack_pssms, get_filtered_profiles

RESULTS = Path(__file__).parent / "results"
MARGINS = (5, 10, 15, 20, 30)
DEFAULT_DATASETS = (
    "oas_heavy",
    "oas_kappa",
    "oas_lambda",
    "paired",
    "therasabdab",
    "plabdab_nano_vhh",
    "oas_camelid_heavy",
    "hiv_bulk_heavy",
    "ots_paired",
)


def _margins(seqs: list[str], results: list) -> dict[str, float]:
    """Winner gap and profiles kept, over single-domain sequences."""
    profiles = get_filtered_profiles("germline", None, None)
    pssms, lengths = _stack_pssms(profiles)
    col = {(p.species, p.chain_type): i for i, p in enumerate(profiles)}
    encs = [_encode(s) for s in seqs]
    offsets = np.zeros(len(encs) + 1, dtype=np.int64)
    np.cumsum([len(e) for e in encs], out=offsets[1:])
    scores = _ungapped_scores_batch(np.concatenate(encs), offsets, pssms, lengths)
    gaps, kept = [], {m: [] for m in MARGINS}
    for r, row in zip(results, scores):
        if len(r.domains) != 1:
            continue
        w = col.get((r.domains[0].species, r.domains[0].chain_type))
        if w is None:
            continue
        gaps.append(float(row.max() - row[w]))
        for m in MARGINS:
            kept[m].append(int((row >= row.max() - m).sum()))
    g = np.array(gaps)
    out: dict[str, float] = {
        "single_domain": len(g),
        "gap_max": g.max(),
        "gap_p999": np.percentile(g, 99.9),
    }
    for m in MARGINS:
        out[f"winner_kept_{m}"] = (g <= m).mean()
        out[f"profiles_kept_{m}"] = np.mean(kept[m])
    return out


def _signature(r) -> tuple:
    return tuple(
        (
            d.species,
            d.chain_type,
            d.start,
            d.end,
            tuple(d.numbering),
            d.v_call,
            d.j_call,
            d.bitscore,
            d.evalue,
        )
        for d in r.domains
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--n", type=int, default=10_000, help="sequences per dataset")
    ap.add_argument("--identity", action="store_true", help="compare output, narrowing on vs off")
    ap.add_argument("--backend", choices=("hmmer", "nw"), default="hmmer")
    args = ap.parse_args()

    margins = profiles_mod._PRECLASS_SPECIES_MARGIN, profiles_mod._PRECLASS_VNAR_MARGIN

    def set_margins(species: float, vnar: float) -> None:
        profiles_mod._PRECLASS_SPECIES_MARGIN = species
        profiles_mod._PRECLASS_VNAR_MARGIN = vnar

    rows = []
    for name in args.datasets:
        seqs = [s for s in load_sequences(name, args.n) if s]
        # hmmer pre-classifies in this process, so the module global switches
        # it for the pool workers' scans too; nw narrows inside the worker, so
        # it runs serially here.
        run = {"assign_germline": True, "backend": args.backend}
        if args.backend == "nw":
            run["ncpu"] = 1
        set_margins(float("inf"), float("inf"))
        full = gracer.number(seqs, **run)
        row = {
            "dataset": name,
            "backend": args.backend,
            "sequences": len(seqs),
            **_margins(seqs, full),
        }
        if args.identity:
            set_margins(*margins)
            narrowed = gracer.number(seqs, **run)
            row["differing"] = sum(_signature(a) != _signature(b) for a, b in zip(full, narrowed))
        set_margins(*margins)
        print(row, flush=True)
        rows.append(row)
    out = RESULTS / f"species_preclassifier_{args.backend}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
