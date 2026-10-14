"""
Shark VNAR numbering on the PLAbDab-nano VNAR release (Supplementary Section S15, Table S18).

Numbers every row of PLAbDab-nano's VNAR download (456 rows; the file repeats
some sequences, and the table counts rows) with GRACER-NW under IMGT and
reports, as counts and shares of the corpus:

  numbered            a domain was found
  non-empty CDR3      cdr3_aa is non-empty
  complete span       the numbering covers IMGT 23 through 118 (both anchors
                      of the V region and the J motif residue)
  absent CDR2         cdr2_aa is empty (VNARs lack CDR2; an unnumbered row
                      counts as absent)
  Cys23 / Cys104      the residue numbered 23 / 104 is C
  Type 1 / Type 2     the residue numbered 40 is C / anything else (incl.
                      unnumbered): the extra Cys that bonds to CDR3

The file is downloaded into benchmarks/data/ on first use. It is kept out of
utils.DATASETS on purpose: compare.py runs every registered dataset through
every tool, and ANARCI, AntPack and immunum reject shark input.

Usage (from the repository root):
    python benchmarks/qualitative/analyze_vnar.py
    python benchmarks/qualitative/analyze_vnar.py --backend hmmer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from utils import DATA_DIR, _download_file

VNAR_CSV = DATA_DIR / "plabdab_nano_vnar.csv.gz"
VNAR_URL = "https://opig.stats.ox.ac.uk/webapps/plabdab-nano/static/downloads/vnar_sequences.csv.gz"


def residues(domain) -> dict[str, str]:
    """IMGT label -> residue, numbered residues only."""
    return {f"{p}{i.strip()}": a for (p, i), a in domain.numbering if a != "-"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backend", default="nw", choices=["nw", "hmmer"])
    parser.add_argument("--ncpu", type=int, default=4)
    args = parser.parse_args()

    from gracer import number

    if not VNAR_CSV.exists():
        _download_file(VNAR_URL, VNAR_CSV)
    seqs = pd.read_csv(VNAR_CSV, usecols=["sequence"])["sequence"].tolist()
    results = number(seqs, scheme="imgt", backend=args.backend, ncpu=args.ncpu)

    counts = dict.fromkeys(
        [
            "Numbered",
            "Non-empty CDR3",
            "Complete V–CDR3–J span",
            "Absent CDR2 (VNAR-consistent)",
            "Cys23 correctly resolved",
            "Cys104 correctly resolved",
            "Type 1 (position 40 = C)",
            "Type 2 (position 40 ≠ C)",
        ],
        0,
    )
    for r in results:
        d = r.domains[0] if r.domains else None
        res = residues(d) if d else {}
        positions = {int("".join(c for c in k if c.isdigit())) for k in res}
        counts["Numbered"] += d is not None
        counts["Non-empty CDR3"] += bool(d and d.cdr3_aa)
        counts["Complete V–CDR3–J span"] += (
            bool(positions) and min(positions) <= 23 and max(positions) >= 118
        )
        counts["Absent CDR2 (VNAR-consistent)"] += not (d and d.cdr2_aa)
        counts["Cys23 correctly resolved"] += res.get("23") == "C"
        counts["Cys104 correctly resolved"] += res.get("104") == "C"
        counts["Type 1 (position 40 = C)"] += res.get("40") == "C"
        counts["Type 2 (position 40 ≠ C)"] += res.get("40") != "C"

    n = len(seqs)
    print(f"GRACER-{args.backend} on PLAbDab-nano VNAR (n = {n})\n")
    print("| Metric | Count | % of corpus |\n| --- | ---: | ---: |")
    for metric, c in counts.items():
        print(f"| {metric} | {c} | {c / n * 100:.1f}% |")


if __name__ == "__main__":
    main()
