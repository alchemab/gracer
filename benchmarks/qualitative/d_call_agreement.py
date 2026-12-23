"""D-gene call agreement with IgBLAST, plus a shuffled-junction null.

gracer calls D genes on amino acids; the OAS files carry IgBLAST's
nucleotide-level ``d_call`` together with where that D sits
(``d_sequence_start``/``d_sequence_end``) and where the CDR3 starts. That is
enough to score both halves of a D call:

- **gene**: does gracer's ``d_call`` (the tied-allele list, compared at gene
  level) contain IgBLAST's gene, and is it *only* that gene?
- **window**: does gracer's D region overlap IgBLAST's D span once that span
  is mapped to CDR3 residues (a residue counts when ≥2 of its codon's nt are
  in the D alignment)?

IgBLAST is a reference, not ground truth: most of its D alignments are short
(median ~11 nt), and a 3-residue D is barely evidence at nucleotide level
either. So every metric is stratified by the reference D alignment, and the
stratum to trust is the evidence bar Prabakaran et al. (2025, Commun. Biol.
8:133) used for D identification: ≥12 nt with at most one mismatch.

Specificity comes from a null: the same sequences with the junction interior
(residues between IgBLAST's V end and J start) shuffled in place. V- and
J-encoded residues stay where they are, so any D or D2 called on the null is
a chance hit on N/D-region composition.

Positional metrics need gracer's CDR3 to equal OAS's ``cdr3_aa``; rows where
they differ are counted and left out of those metrics only.

``--nucleotide`` numbers the reads themselves (OAS's ``sequence``) with
``nucleotide=True``, so gracer calls D on nucleotides
(annotation/nt_alignment.py): the window is then gracer's D alignment in the
read, compared with IgBLAST's directly, and the null shuffles the read's
bases between IgBLAST's V end and J start.

Usage (from the repository root):
    python benchmarks/qualitative/d_call_agreement.py --dataset oas_heavy --n 20000 --label baseline
    python benchmarks/qualitative/d_call_agreement.py --dataset ots_paired --n 20000 --label baseline
    python benchmarks/qualitative/d_call_agreement.py --dataset paired --nucleotide --label nt

Results merge into ``results/d_call_agreement_<dataset>.json`` under
``--label``, so an A/B across revisions is two runs with two labels.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, SCHEME, ensure_dataset

RESULTS_DIR = Path(__file__).parent / "results"

# dataset -> (column suffix, gracer chain type)
_SPECS = {
    "oas_heavy": ("", "H"),
    "paired": ("_heavy", "H"),
    "ots_paired": ("_beta", "B"),
    "hiv_bulk_heavy": ("", "H"),
    "rubelt_naive": ("", "H"),
    "rubelt_memory": ("", "H"),
}
_COLS = [
    "sequence",
    "sequence_alignment_aa",
    "cdr3_aa",
    "productive",
    "d_call",
    "d_sequence_start",
    "d_sequence_end",
    "cdr3_start",
    "v_sequence_end",
    "j_sequence_start",
    "d_identity",
]
# Reference D alignment strata: (name, min nt, max nt exclusive, max mismatches).
# IgBLAST's shortest D hits are 5-11 nt, barely one or two residues of evidence.
_STRATA = [
    ("<12 nt", 0, 12, None),
    ("12-14 nt", 12, 15, None),
    (">=15 nt", 15, 10_000, None),
    (">=12 nt, <=1 mm", 12, 10_000, 1),
]
SEED = 42


def load_reference(dataset: str, n: int) -> pd.DataFrame:
    """First ``n`` unique productive sequences with IgBLAST's D annotation."""
    ensure_dataset(dataset)
    suffix, _ = _SPECS[dataset]
    paths = DATASETS[dataset]
    paths = paths if isinstance(paths, list) else [paths]
    frames = []
    kept = 0
    for p in paths:
        df = pd.read_csv(p, skiprows=1, usecols=[c + suffix for c in _COLS], low_memory=False)
        df = df.rename(columns={c + suffix: c for c in _COLS})
        df = df[df["productive"].astype(str).isin(["T", "True"])]
        df = df.dropna(subset=["sequence_alignment_aa", "cdr3_aa", "cdr3_start"])
        frames.append(df)
        kept += len(df)
        # Filter per file and stop once there is enough, so a many-file dataset
        # (rubelt_2016 is 1 GB over 63 files) is not all held in memory to serve
        # a small --n. The margin covers duplicates removed across files.
        if kept >= n * 1.2:
            break
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("sequence_alignment_aa").head(n).reset_index(drop=True)
    return df


def _aa_span(
    nt_start: float, nt_end: float, cdr3_start: float, cdr3_len: int
) -> tuple[int, int] | None:
    """CDR3 residue span [start, end) whose codons have ≥2 nt inside [nt_start, nt_end]."""
    if pd.isna(nt_start) or pd.isna(nt_end):
        return None
    hit = [
        i
        for i in range(cdr3_len)
        if min(nt_end, cdr3_start + 3 * i + 2) - max(nt_start, cdr3_start + 3 * i) + 1 >= 2
    ]
    return (hit[0], hit[-1] + 1) if hit else None


def _junction_interior(row: pd.Series) -> tuple[int, int]:
    """CDR3 residues [start, end) strictly after the V end and before the J start."""
    cdr3_len = len(row.cdr3_aa)
    lo, hi = 0, cdr3_len
    if not pd.isna(row.v_sequence_end):
        lo = max(0, int((row.v_sequence_end - row.cdr3_start) // 3) + 1)
    if not pd.isna(row.j_sequence_start):
        hi = min(cdr3_len, int((row.j_sequence_start - row.cdr3_start) // 3))
    return lo, max(lo, hi)


def shuffled_sequence(row: pd.Series, rng: random.Random) -> str:
    """The input sequence with its junction interior shuffled in place."""
    seq, cdr3 = row.sequence_alignment_aa, row.cdr3_aa
    at = seq.find(cdr3)
    lo, hi = _junction_interior(row)
    if at < 0 or hi - lo < 2:
        return seq
    mid = list(cdr3[lo:hi])
    rng.shuffle(mid)
    return seq[:at] + cdr3[:lo] + "".join(mid) + cdr3[hi:] + seq[at + len(cdr3) :]


def shuffled_read(row: pd.Series, rng: random.Random) -> str:
    """The read with its bases strictly between IgBLAST's V end and J start
    shuffled in place."""
    seq = row.sequence
    if pd.isna(row.v_sequence_end) or pd.isna(row.j_sequence_start):
        return seq
    lo, hi = int(row.v_sequence_end), int(row.j_sequence_start) - 1  # 0-based [lo, hi)
    if hi - lo < 2:
        return seq
    mid = list(seq[lo:hi])
    rng.shuffle(mid)
    return seq[:lo] + "".join(mid) + seq[hi:]


def _genes(call: object) -> set[str]:
    return {a.split("*")[0] for a in call.split(",")} if isinstance(call, str) and call else set()


def _locate(
    cdr3: str, window: str | None, avoid: tuple[int, int] | None = None
) -> tuple[int, int] | None:
    """Span of *window* in *cdr3*, skipping an occurrence that overlaps *avoid*."""
    if not window:
        return None
    at = cdr3.find(window)
    while at >= 0:
        span = (at, at + len(window))
        if avoid is None or span[1] <= avoid[0] or span[0] >= avoid[1]:
            return span
        at = cdr3.find(window, at + 1)
    return None


def _overlaps(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    return a is not None and b is not None and a[0] < b[1] and b[0] < a[1]


def gracer_d_calls(seqs: list[str], chain: str, ncpu: int, nucleotide: bool = False) -> list[dict]:
    from gracer import number

    results = number(
        seqs,
        scheme=SCHEME,
        ncpu=ncpu,
        assign_germline=True,
        assign_d_gene=True,
        restrict={chain},
        species=["Homo sapiens"],
        nucleotide=nucleotide,
    )
    out = []
    for r in results:
        d = r.domains[0] if r.domains else None
        gl = d.germlines if d is not None and d.germlines else {}
        out.append(
            {
                "g_cdr3": d.cdr3_aa if d is not None else None,
                "g_d_call": d.d_call if d is not None else None,
                "g_d_window": gl.get("d_region_seq") or None,
                "g_d_frame": gl.get("d_frame"),
                "g_d2_call": d.d2_call if d is not None else None,
                "g_d2_window": gl.get("d2_region_seq") or None,
                "g_d2_frame": gl.get("d2_frame"),
                # Nucleotide input: gracer's D alignment in the read (1-based,
                # inclusive), when the read was not reverse-complemented.
                "g_d_nt": (nt["d_sequence_start"], nt["d_sequence_end"])
                if (nt := gl.get("_nt_airr") or {}).get("d_call") and not r.rev_comp
                else None,
            }
        )
    return out


def _pair_has_inverted(df: pd.DataFrame) -> pd.Series:
    """Rows whose D call has an inverted member on either side of the pair."""
    return (df["g_d_frame"].fillna(0) < 0) | (df["g_d2_frame"].fillna(0) < 0)


def score(df: pd.DataFrame) -> dict:
    """Agreement metrics over a frame holding reference and gracer columns."""
    ref = df[df["d_call"].notna()]
    pos = ref[ref["cdr3_match"]]
    summary: dict = {
        "n": int(len(df)),
        "igblast_d_rate": round(float(df["d_call"].notna().mean()), 4),
        "gracer_d_rate": round(float(df["g_d_call"].notna().mean()), 4),
        "gracer_d2_rate": round(float(df["g_d2_call"].notna().mean()), 4),
        "cdr3_match_rate": round(float(df["cdr3_match"].mean()), 4),
        "reverse_frame_rate": round(float((df["g_d_frame"].fillna(0) < 0).mean()), 4),
        "reverse_frame_n": int((df["g_d_frame"].fillna(0) < 0).sum()),
        "inverted_share_of_calls": round(
            float((df["g_d_frame"] < 0).sum() / max(1, df["g_d_call"].notna().sum())),
            4,
        ),
        # A D-D fusion with an inverted member is two rare events at once, so it
        # needs its own null comparison rather than D1's.
        "d2_reverse_frame_n": int((df["g_d2_frame"].fillna(0) < 0).sum()),
        "d2_pair_any_reverse_n": int(
            (df["g_d2_call"].notna() & _pair_has_inverted(df)).sum(),
        ),
        "strata": {},
    }
    for name, lo, hi, max_mm in [("all", 0, 10_000, None), *_STRATA]:
        in_len = (pos["ref_nt_len"] >= lo) & (pos["ref_nt_len"] < hi)
        s = pos[in_len & (pos["ref_mm"] <= max_mm)] if max_mm is not None else pos[in_len]
        if s.empty:
            continue
        called = s["g_d_call"].notna()
        summary["strata"][name] = {
            "n": int(len(s)),
            "called": round(float(called.mean()), 4),
            # IgBLAST's gene is among gracer's D1 tied genes.
            "gene_in_d1": round(float(s["gene_in_d1"].mean()), 4),
            # ... among D1's or D2's tied genes.
            "gene_in_d1_or_d2": round(float(s["gene_in_any"].mean()), 4),
            # D1's tie list is exactly IgBLAST's gene set.
            "gene_exact": round(float(s["gene_exact"].mean()), 4),
            # D1's window overlaps IgBLAST's D span.
            "d1_overlaps_ref": round(float(s["d1_overlap"].mean()), 4),
            # Right gene *and* in the right place.
            "gene_and_window": round(float((s["gene_in_d1"] & s["d1_overlap"]).mean()), 4),
            "mean_d1_genes": round(float(s.loc[called, "n_d1_genes"].mean()), 3)
            if called.any()
            else None,
            "mean_d1_len": round(float(s.loc[called, "d1_len"].mean()), 2)
            if called.any()
            else None,
        }
    return summary


def annotate_rows(df: pd.DataFrame, calls: list[dict]) -> pd.DataFrame:
    g = pd.DataFrame(calls)
    df = pd.concat([df, g], axis=1)
    df["cdr3_match"] = df["g_cdr3"] == df["cdr3_aa"]
    rows = []
    for r in df.itertuples(index=False):
        ref_genes = _genes(r.d_call)
        d1_genes = _genes(r.g_d_call)
        d2_genes = _genes(r.g_d2_call)
        cdr3 = r.cdr3_aa
        ref_span = _aa_span(r.d_sequence_start, r.d_sequence_end, r.cdr3_start, len(cdr3))
        d1_span = (
            _locate(cdr3, r.g_d_window) if r.cdr3_match and isinstance(r.g_d_window, str) else None
        )
        g_nt = getattr(r, "g_d_nt", None)
        ref_nt = (
            None
            if pd.isna(r.d_sequence_start)
            else (int(r.d_sequence_start), int(r.d_sequence_end) + 1)
        )
        rows.append(
            {
                "ref_nt_len": (r.d_sequence_end - r.d_sequence_start + 1) if ref_genes else 0,
                # d_identity is a percentage over the D alignment.
                "ref_mm": round(
                    (r.d_sequence_end - r.d_sequence_start + 1) * (1 - r.d_identity / 100)
                )
                if ref_genes and not pd.isna(r.d_identity)
                else 99,
                "ref_span": ref_span,
                "gene_in_d1": bool(ref_genes & d1_genes),
                "gene_in_any": bool(ref_genes & (d1_genes | d2_genes)),
                "gene_exact": bool(ref_genes) and d1_genes == ref_genes,
                # Nucleotide D: its read span against IgBLAST's.
                "d1_overlap": _overlaps((g_nt[0], g_nt[1] + 1), ref_nt)
                if isinstance(g_nt, tuple)
                else _overlaps(d1_span, ref_span),
                "n_d1_genes": len(d1_genes),
                # Residues on amino-acid input; nucleotides on nucleotide input.
                "d1_len": g_nt[1] - g_nt[0] + 1
                if isinstance(g_nt, tuple)
                else len(r.g_d_window)
                if isinstance(r.g_d_window, str)
                else 0,
            }
        )
    return pd.concat([df, pd.DataFrame(rows)], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="oas_heavy", choices=list(_SPECS))
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--ncpu", type=int, default=8)
    ap.add_argument("--label", required=True, help="Key for this run in the results JSON")
    ap.add_argument("--no-null", action="store_true", help="Skip the shuffled-junction null")
    ap.add_argument(
        "--null-reps",
        type=int,
        default=1,
        help="Shuffled-junction replicates, for a spread on small counts",
    )
    ap.add_argument("--per-seq-out", type=Path, help="Optional TSV of per-sequence calls")
    ap.add_argument(
        "--nucleotide",
        action="store_true",
        help="Number the reads (OAS's sequence) with nucleotide=True: D called on nucleotides",
    )
    ap.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    _, chain = _SPECS[args.dataset]
    df = load_reference(args.dataset, args.n)
    print(f"{args.dataset}: {len(df):,} productive sequences", flush=True)

    column = "sequence" if args.nucleotide else "sequence_alignment_aa"
    real = annotate_rows(df, gracer_d_calls(df[column].tolist(), chain, args.ncpu, args.nucleotide))
    summary = {"real": score(real)}

    if not args.no_null:
        # Inverted and D-D counts are small enough that one shuffle gives no
        # sense of its own spread, so each replicate is reported separately and
        # the summary carries the mean.
        reps = []
        for rep in range(args.null_reps):
            rng = random.Random(SEED + rep)
            shuffle = shuffled_read if args.nucleotide else shuffled_sequence
            shuffled = [shuffle(r, rng) for r in df.itertuples(index=False)]
            null_calls = pd.DataFrame(gracer_d_calls(shuffled, chain, args.ncpu, args.nucleotide))
            reps.append(
                {
                    "gracer_d_rate": round(float(null_calls["g_d_call"].notna().mean()), 4),
                    "gracer_d2_rate": round(float(null_calls["g_d2_call"].notna().mean()), 4),
                    # The chance rate of an inverted call, to compare against the
                    # real data's reverse_frame_rate: an inverted D is only
                    # evidence of anything if it is called more often than on a
                    # shuffled junction.
                    "reverse_frame_rate": round(
                        float((null_calls["g_d_frame"].fillna(0) < 0).mean()), 4
                    ),
                    "reverse_frame_n": int((null_calls["g_d_frame"].fillna(0) < 0).sum()),
                    "d2_reverse_frame_n": int((null_calls["g_d2_frame"].fillna(0) < 0).sum()),
                    "d2_pair_any_reverse_n": int(
                        (null_calls["g_d2_call"].notna() & _pair_has_inverted(null_calls)).sum(),
                    ),
                }
            )
            print(f"  null rep {rep + 1}/{args.null_reps}: {reps[-1]}", flush=True)
        summary["null"] = {k: round(sum(r[k] for r in reps) / len(reps), 4) for k in reps[0]} | {
            "reps": reps
        }

    print(json.dumps(summary, indent=2))

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / f"d_call_agreement_{args.dataset}.json"
    merged = json.loads(out.read_text()) if out.exists() else {}
    merged[args.label] = summary
    out.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"→ {out} [{args.label}]")

    if args.per_seq_out:
        cols = [
            "cdr3_aa",
            "d_call",
            "ref_nt_len",
            "ref_span",
            "g_cdr3",
            "g_d_call",
            "g_d_window",
            "g_d_frame",
            "g_d2_call",
            "g_d2_window",
            "gene_in_d1",
            "gene_exact",
            "d1_overlap",
        ]
        real[cols].to_csv(args.per_seq_out, sep="\t", index=False)
        print(f"→ {args.per_seq_out}")


if __name__ == "__main__":
    main()
