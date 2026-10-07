"""How well ``fill_fwr1`` restores the FWR1 residues a read is missing.

Held-out restoration (``paired``)
---------------------------------
The paired single-cell heavy and light chains (OAS 1287171, Jaffe 2022) are
5' RACE libraries, so FWR1 is sequenced in full rather than primed. Each
domain that gracer numbers from IMGT position 1 is cut by k residues at the
N terminus, numbered again with ``fill_fwr1=True``, and the fill is compared
with the residues that were cut. Reported per chain class and cut:

  filled        share of cut domains that got a fill (start still inside FWR1)
  exact         share whose ``domain_aa_filled`` equals the uncut domain
  residue_acc   share of filled residues equal to the cut residue
  ambiguous     share of filled residues flagged in ``fwr1_fill_ambiguous``
  acc_ambig     residue_acc over the flagged residues only
  len_mismatch  share whose fill length differs from k (the cut read was
                numbered from a different position)
  unfilled      share with ``fwr1_unfilled`` > 0

Prevalence (``oas_heavy``)
--------------------------
How often reads of an FR1-primed bulk run (ERR220445) start inside FWR1, and
what the fill does for them: fill lengths, ambiguous and unfilled positions.

Outputs
-------
- results/fwr1_fill_accuracy.csv — the held-out table
- printed summary of both sections

Usage (from the repository root)
--------------------------------
    python benchmarks/qualitative/fwr1_fill_accuracy.py
    python benchmarks/qualitative/fwr1_fill_accuracy.py --n 5000 --bulk-n 50000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gracer import number

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
PAIRED = DATA_DIR / "1287171_1_Paired_All.csv.gz"
BULK = DATA_DIR / "ERR220445_Heavy_Bulk.csv.gz"
OUT = Path(__file__).resolve().parent / "results" / "fwr1_fill_accuracy.csv"

CUTS = (1, 3, 6, 9, 12, 15, 18, 21, 24)
SPECIES = ["Homo sapiens"]


def _chain_class(chain_type: str) -> str:
    return "heavy" if chain_type == "H" else "light"


def held_out(n: int, ncpu: int | None) -> pd.DataFrame:
    """Cut-and-restore table over the first *n* paired heavy/light pairs."""
    df = pd.read_csv(
        PAIRED, skiprows=1, nrows=n,
        usecols=["sequence_alignment_aa_heavy", "sequence_alignment_aa_light"],
    )
    seqs = [s for col in df.columns for s in df[col].dropna()]
    full = number(seqs, ncpu=ncpu, species=SPECIES, assign_germline=True)

    # Truth is the numbered domain of reads that start at IMGT 1.
    truths: list[tuple[str, str]] = []
    for seq, r in zip(seqs, full):
        if len(r.domains) == 1 and r.truncation_nterm == "none" and r.numbering[0][0][0] == 1:
            truths.append((seq[r.start:r.end + 1], _chain_class(r.chain_type)))
    print(f"held-out: {len(truths):,} of {len(seqs):,} domains start at IMGT 1")

    rows = []
    for k in CUTS:
        cut = [t[k:] for t, _ in truths]
        res = number(cut, ncpu=ncpu, species=SPECIES, fill_fwr1=True)
        tally: dict[str, dict[str, int]] = {}
        for (truth, cls), r in zip(truths, res):
            t = tally.setdefault(cls, dict.fromkeys(
                ("n", "filled", "exact", "res", "res_ok", "amb", "amb_ok", "len_mismatch", "unfilled"), 0,
            ))
            t["n"] += 1
            fill = r.fwr1_fill_aa if len(r.domains) == 1 else None
            if fill is None:
                continue
            t["filled"] += 1
            t["exact"] += r.domain_aa_filled == truth
            t["unfilled"] += bool(r.fwr1_unfilled)
            if len(fill) != k:
                t["len_mismatch"] += 1
                continue
            flagged = {int(i) - 1 for i in r.fwr1_fill_ambiguous.split(",") if i}
            for i, (a, b) in enumerate(zip(fill, truth[:k])):
                t["res"] += 1
                t["res_ok"] += a == b
                if i in flagged:
                    t["amb"] += 1
                    t["amb_ok"] += a == b
        for cls, t in sorted(tally.items()):
            rows.append({
                "chain": cls, "cut": k, "n": t["n"],
                "filled": t["filled"] / t["n"],
                "exact": t["exact"] / t["n"],
                "residue_acc": t["res_ok"] / t["res"] if t["res"] else None,
                "ambiguous": t["amb"] / t["res"] if t["res"] else None,
                "acc_ambig": t["amb_ok"] / t["amb"] if t["amb"] else None,
                "len_mismatch": t["len_mismatch"] / t["n"],
                "unfilled": t["unfilled"] / t["n"],
            })
    return pd.DataFrame(rows)


def prevalence(n: int, ncpu: int | None) -> None:
    """Truncation and fill summary over the first *n* reads of the bulk run."""
    seqs = pd.read_csv(BULK, skiprows=1, nrows=n, usecols=["sequence_alignment_aa"])["sequence_alignment_aa"]
    res = number(list(seqs.dropna()), ncpu=ncpu, species=SPECIES, restrict={"H"}, fill_fwr1=True)
    doms = [r for r in res if len(r.domains) == 1]
    trunc = pd.Series([r.truncation_nterm for r in doms]).value_counts(normalize=True)
    print(f"\nprevalence: {len(doms):,} single-domain heavy reads of {BULK.name}")
    print(trunc.round(4).to_string())
    filled = [r for r in doms if r.fwr1_fill_aa]
    if not filled:
        return
    lengths = pd.Series([len(r.fwr1_fill_aa) for r in filled])
    print(f"filled reads: {len(filled):,}; fill length median {lengths.median():.0f}, "
          f"range {lengths.min()}-{lengths.max()}")
    print(f"  with an ambiguous residue: {sum(bool(r.fwr1_fill_ambiguous) for r in filled) / len(filled):.2%}")
    print(f"  with unfilled positions:   {sum(bool(r.fwr1_unfilled) for r in filled) / len(filled):.2%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000, help="paired rows (heavy + light each)")
    ap.add_argument("--bulk-n", type=int, default=20000, help="bulk heavy reads for the prevalence section")
    ap.add_argument("--ncpu", type=int, default=None)
    args = ap.parse_args()

    table = held_out(args.n, args.ncpu)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(table.to_string(index=False))
    print(f"wrote {OUT.relative_to(REPO_ROOT)}")
    prevalence(args.bulk_n, args.ncpu)


if __name__ == "__main__":
    main()
