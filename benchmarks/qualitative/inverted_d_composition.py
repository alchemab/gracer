"""Amino-acid composition of inverted vs forward D calls — and why it cannot
validate them.

Prabakaran et al. (2025, Commun. Biol. 8:133) report that CDR-H3s carrying an
inverted D gene are enriched in histidine, proline and lysine. This script was
written to use that as an orthogonal check on gracer's inverted D calls, one
not resting on the shuffled-junction null in ``d_call_agreement.py``.

**It does not work as a check, and the germline arm shows why.** The skew is a
property of the reference, not of the calls: over the database's own D
translations, reverse-complement rows are enriched in exactly those residues,
log2(inverted/forward) = H 1.98, P 1.58, K 1.28 — the three most
inverted-skewed residues of all twenty. Any window matching an inverted
reference row therefore inherits the signature whether the match is genuine or
a chance hit, so the called arm cannot separate the two. Confirming the skew
confirms the genetic code, not the annotation.

(This is no criticism of the paper, whose evidence is nucleotide-level BLASTn
identity, with composition reported as downstream characterisation of hits
already identified. It only means the composition cannot be borrowed as
independent support.)

gracer no longer calls inverted D (see ``_d_table`` in
``gracer/annotation/germline.py``), so the called arm now finds none; the
germline arm still runs.

What the script is still good for:

- **germline reference**: the orientation skew of the D translations
  themselves, which is the finding above and is worth having recorded.
- **called windows**: ``d_region_seq`` split by the sign of ``d_frame``,
  useful for describing what gracer calls — but read it as description, never
  as evidence that the calls are right.

Specificity for inverted D calls has to come from the null in
``d_call_agreement.py`` (``reverse_frame_n`` real vs shuffled).

Usage (from the repository root):
    python benchmarks/qualitative/inverted_d_composition.py --n 200000 --label x
    python benchmarks/qualitative/inverted_d_composition.py --dataset hiv_bulk_heavy --n 400000 --label y
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, SCHEME, ensure_dataset

RESULTS_DIR = Path(__file__).parent / "results"
# The residues the paper reports as enriched in inverted-D CDR-H3s.
REPORTED = ("H", "P", "K")
_COLS = ["sequence_alignment_aa", "cdr3_aa", "productive"]


def load_sequences(dataset: str, n: int, suffix: str = "") -> list[str]:
    ensure_dataset(dataset)
    paths = DATASETS[dataset]
    paths = paths if isinstance(paths, list) else [paths]
    seqs: list[str] = []
    for p in paths:
        df = pd.read_csv(p, skiprows=1, usecols=[c + suffix for c in _COLS], low_memory=False)
        df = df.rename(columns={c + suffix: c for c in _COLS})
        df = df[df["productive"].astype(str).isin(["T", "True"])]
        seqs.extend(df["sequence_alignment_aa"].dropna().tolist())
        if len(seqs) >= n:
            break
    return list(dict.fromkeys(seqs))[:n]


def composition(windows: list[str]) -> dict[str, float]:
    """Residue frequencies over the concatenation of *windows*."""
    counts = Counter(r for w in windows for r in w)
    total = sum(counts.values())
    return {r: counts[r] / total for r in sorted(counts)} if total else {}


def log2_skew(inv: dict[str, float], fwd: dict[str, float]) -> dict[str, float]:
    """log2(inverted / forward) per residue, over residues seen in either."""
    out = {}
    for r in sorted(set(inv) | set(fwd)):
        a, b = inv.get(r, 0.0), fwd.get(r, 0.0)
        if a > 0 and b > 0:
            out[r] = round(math.log2(a / b), 3)
    return out


def germline_skew() -> dict:
    """Composition skew of the database's own D translations, by orientation."""
    from gracer.annotation import germline as gl

    gl._ensure_loaded()
    inv_rows: list[str] = []
    fwd_rows: list[str] = []
    # Read the database, not the scoring tables: those keep only forward frames.
    for by_species in gl.all_germlines["D"].values():
        for alleles in by_species.values():
            for allele, seq in alleles.items():
                if "_rf" in allele:
                    inv_rows.append(seq.replace("X", ""))
                elif "_f" in allele:
                    fwd_rows.append(seq.replace("X", ""))
    inv, fwd = composition(inv_rows), composition(fwd_rows)
    return {
        "n_inverted_rows": len(inv_rows),
        "n_forward_rows": len(fwd_rows),
        "log2_inverted_over_forward": log2_skew(inv, fwd),
    }


def called_skew(seqs: list[str], chain: str, ncpu: int) -> dict:
    """Composition skew of the D windows gracer calls, by frame sign."""
    from gracer import number

    results = number(
        seqs,
        scheme=SCHEME,
        ncpu=ncpu,
        assign_germline=True,
        assign_d_gene=True,
        restrict={chain},
        species=["Homo sapiens"],
    )
    inv_win: list[str] = []
    fwd_win: list[str] = []
    inv_cdr3: list[str] = []
    fwd_cdr3: list[str] = []
    for r in results:
        d = r.domains[0] if r.domains else None
        if d is None or not d.germlines:
            continue
        window = d.germlines.get("d_region_seq")
        frame = d.germlines.get("d_frame")
        if not window or frame is None:
            continue
        if frame < 0:
            inv_win.append(window)
            inv_cdr3.append(d.cdr3_aa or "")
        else:
            fwd_win.append(window)
            fwd_cdr3.append(d.cdr3_aa or "")
    return {
        "n_inverted_calls": len(inv_win),
        "n_forward_calls": len(fwd_win),
        "window_log2_inverted_over_forward": log2_skew(composition(inv_win), composition(fwd_win)),
        "cdr3_log2_inverted_over_forward": log2_skew(composition(inv_cdr3), composition(fwd_cdr3)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="oas_heavy")
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--suffix", default="", help="Column suffix, e.g. _heavy for paired sets")
    ap.add_argument("--label", required=True)
    ap.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    seqs = load_sequences(args.dataset, args.n, args.suffix)
    print(f"{args.dataset}: {len(seqs):,} unique productive sequences", flush=True)

    summary = {"germline": germline_skew(), "called": called_skew(seqs, "H", args.ncpu)}
    for key, skew in (
        ("germline", summary["germline"]["log2_inverted_over_forward"]),
        ("called", summary["called"]["window_log2_inverted_over_forward"]),
    ):
        hits = {r: skew.get(r) for r in REPORTED}
        print(f"{key}: log2(inv/fwd) for {'/'.join(REPORTED)} = {hits}", flush=True)
    print(json.dumps(summary, indent=2))

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"inverted_d_composition_{args.dataset}.json"
    merged = json.loads(out.read_text()) if out.exists() else {}
    merged[args.label] = summary
    out.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"→ {out} [{args.label}]")


if __name__ == "__main__":
    main()
