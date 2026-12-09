"""
Qualitative comparison of antibody numbering tools.

Runs each tool on the first N sequences from each dataset and writes a per-tool CSV
with columns: seq_id, sequence, chain_type, v_call, j_call, numbering,
              fwr1_aa, cdr1_aa, fwr2_aa, cdr2_aa, fwr3_aa, cdr3_aa, fwr4_aa

Tools: GRACER-hmmer, GRACER-NW, ANARCI, ANARCII, immunum, antpack

Usage (from benchmarks/):
    python qualitative/compare.py
    python qualitative/compare.py --datasets therasabdab --n 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from utils import (
    DATASETS,
    REGION_COLS,
    SCHEME,
    chain_restrict,
    immunum_pairs,
    immunum_version,
    load_sequences,
    numbering_str,
    region_from_pos_aa,
    silence_fd,
)

RESULTS_DIR = Path(__file__).parent / "results" / "data"

# ── Per-tool runners ──────────────────────────────────────────────────────────


def _null_row(seq_id, seq, error):
    return {
        "seq_id": seq_id,
        "sequence": seq,
        "chain_type": None,
        "v_call": None,
        "j_call": None,
        "numbering": None,
        "error": error,
        **{c: None for c in REGION_COLS},
    }


def number(seqs, backend, restrict, ncpu=4, species=("Homo sapiens",), scheme=SCHEME):
    from gracer import number as _run

    results = _run(
        seqs,
        scheme=scheme,
        ncpu=ncpu,
        backend=backend,
        assign_germline=True,
        restrict=restrict or None,
        species=list(species),
    )
    rows = []
    for i, (seq, r) in enumerate(zip(seqs, results)):
        d = r.domains[0] if r.domains else None
        if d is None:
            rows.append(_null_row(i, seq, "no_domain"))
            continue
        v_call = j_call = None
        if d.germlines:
            v_hit = d.germlines.get("v_gene")
            j_hit = d.germlines.get("j_gene")
            # Use `.call` (AIRR-compliant comma-joined tied set) rather than `.gene`
            # (single argmax pick) so the CSV reflects what a real user sees in the
            # AIRR TSV. When multiple alleles share the top identity, GRACER emits
            # all of them (alphabetically sorted); the concordance metric below must
            # therefore treat v_call as a set of allele labels, not a single string.
            v_call = v_hit.call if v_hit and hasattr(v_hit, "call") else None
            j_call = j_hit.call if j_hit and hasattr(j_hit, "call") else None
        row = {
            "seq_id": i,
            "sequence": seq,
            "chain_type": d.chain_type,
            "v_call": v_call,
            "j_call": j_call,
            "numbering": numbering_str(d.numbering),
            "error": None,
        }
        for col in REGION_COLS:
            row[col] = getattr(d, col, None)
        rows.append(row)
    return pd.DataFrame(rows)


def run_anarci(seqs, allow, ncpu=4, allowed_species=("human",), scheme=SCHEME):
    from anarci import run_anarci as _run

    named = [(f"s{i}", s) for i, s in enumerate(seqs)]
    with silence_fd(1):
        result = _run(
            named,
            scheme=scheme,
            output=False,
            ncpu=ncpu,
            assign_germline=True,
            allow=allow,
            allowed_species=list(allowed_species),
        )
    details_all, germline_all = result[1], result[2]
    rows = []
    for i, (seq, details, germlines) in enumerate(zip(seqs, details_all, germline_all)):
        if not details or not details[0]:
            rows.append(_null_row(i, seq, "no_hit"))
            continue
        numbering_raw, _, _ = details[0]
        pairs = numbering_raw
        # region_from_pos_aa reads IMGT positions; other schemes get no regions.
        regions = (
            region_from_pos_aa([(p[0], aa) for (p, aa) in pairs])
            if scheme == "imgt"
            else dict.fromkeys(REGION_COLS)
        )
        v_call = j_call = chain_type = None
        if germlines and germlines[0]:
            hit = germlines[0]
            chain_type = hit.get("chain_type")
            g = hit.get("germlines", {})
            v_info = g.get("v_gene")
            j_info = g.get("j_gene")
            v_call = v_info[0][1] if v_info else None
            j_call = j_info[0][1] if j_info else None
        rows.append(
            {
                "seq_id": i,
                "sequence": seq,
                "chain_type": chain_type,
                "v_call": v_call,
                "j_call": j_call,
                "numbering": numbering_str(pairs),
                "error": None,
                **regions,
            }
        )
    return pd.DataFrame(rows)


def run_anarcii(seqs, seq_type="antibody"):
    from anarcii import Anarcii

    model = Anarcii(seq_type=seq_type)
    # Keys are zero-padded based on total count: n=20 → "Sequence 01", n=10000 → "Sequence 00001"
    results_dict = model.number(seqs)
    width = len(str(len(seqs)))
    rows = []
    for i, seq in enumerate(seqs):
        key = f"Sequence {i + 1:0{width}d}"
        r = results_dict.get(key)
        if r is None or r.get("error") or not r.get("numbering"):
            rows.append(_null_row(i, seq, (r or {}).get("error", "no_result")))
            continue
        # numbering is a list of ((pos_int, ins_char), aa) tuples. Keep the
        # insertion code in the label (111A, 111B, ...) as the other adapters
        # do: dropping it gives three residues the label 111, which
        # parse_numbering then collapses into one.
        pairs = [(pos, aa) for pos, aa in r["numbering"] if aa != "-"]
        regions = region_from_pos_aa([(p, aa) for (p, _ins), aa in pairs])
        num_str = numbering_str(pairs)
        rows.append(
            {
                "seq_id": i,
                "sequence": seq,
                "chain_type": r.get("chain_type"),
                "v_call": None,
                "j_call": None,
                "numbering": num_str,
                "error": None,
                **regions,
            }
        )
    return pd.DataFrame(rows)


_ANTPACK_REGION_MAP = {
    "fmwk1": "fwr1_aa",
    "cdr1": "cdr1_aa",
    "fmwk2": "fwr2_aa",
    "cdr2": "cdr2_aa",
    "fmwk3": "fwr3_aa",
    "cdr3": "cdr3_aa",
    "fmwk4": "fwr4_aa",
}


def run_antpack(seqs, chains):
    from antpack import SingleChainAnnotator, VJGeneTool

    sc = SingleChainAnnotator(chains, scheme=SCHEME)
    vj = VJGeneTool(scheme=SCHEME)
    rows = []
    for i, seq in enumerate(seqs):
        aln = sc.analyze_seq(seq)
        positions, pident, chain_type, err = aln
        if err or not positions:
            rows.append(_null_row(i, seq, err or "no_result"))
            continue
        pairs = [(pos, aa) for pos, aa in zip(positions, seq) if pos != "-"]
        cdr_labels = sc.assign_cdr_labels(positions, chain_type)
        buckets: dict[str, list[str]] = {v: [] for v in _ANTPACK_REGION_MAP.values()}
        for label, aa in zip(cdr_labels, seq):
            col = _ANTPACK_REGION_MAP.get(label)
            if col:
                buckets[col].append(aa)
        regions = {col: "".join(aas) or None for col, aas in buckets.items()}
        v_call = j_call = None
        try:
            vj_res = vj.assign_vj_genes(aln, seq, "human")
            v_call, j_call = vj_res[0], vj_res[1]
        except Exception:
            pass
        rows.append(
            {
                "seq_id": i,
                "sequence": seq,
                "chain_type": chain_type,
                "v_call": v_call,
                "j_call": j_call,
                "numbering": "|".join(f"{p}:{a}" for p, a in pairs),
                "error": None,
                **regions,
            }
        )
    return pd.DataFrame(rows)


_IMMUNUM_SEG_MAP = {
    "fr1": "fwr1_aa",
    "cdr1": "cdr1_aa",
    "fr2": "fwr2_aa",
    "cdr2": "cdr2_aa",
    "fr3": "fwr3_aa",
    "cdr3": "cdr3_aa",
    "fr4": "fwr4_aa",
}


def run_immunum(seqs, chains):
    import immunum.polars as imp
    import polars as pl

    print(f"  immunum {immunum_version()}, polars {pl.__version__}", flush=True)
    df = pl.DataFrame({"seq_id": list(range(len(seqs))), "sequence": seqs})
    df = df.with_columns(
        imp.number(pl.col("sequence"), chains=chains, scheme=SCHEME).alias("numbered"),
        imp.segment(pl.col("sequence"), chains=chains, scheme=SCHEME).alias("segmented"),
    )

    rows = []
    for row in df.iter_rows(named=True):
        i = row["seq_id"]
        seq = row["sequence"]
        numbered = row["numbered"] or {}
        segmented = row["segmented"] or {}

        pairs = immunum_pairs(numbered) if numbered else []
        if numbered.get("error") or not pairs:
            rows.append(_null_row(i, seq, numbered.get("error", "no_result")))
            continue

        numbering_str = "|".join(f"{p}:{a}" for p, a in pairs)

        regions = {col: None for col in REGION_COLS}
        if not segmented.get("error"):
            for seg_key, col in _IMMUNUM_SEG_MAP.items():
                val = segmented.get(seg_key)
                regions[col] = val or None

        rows.append(
            {
                "seq_id": i,
                "sequence": seq,
                "chain_type": numbered.get("chain"),
                "v_call": None,
                "j_call": None,
                "numbering": numbering_str,
                "error": None,
                **regions,
            }
        )
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    all_tools = ["gracer_hmmer", "gracer_nw", "anarci", "anarcii", "immunum", "antpack"]
    parser.add_argument(
        "--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS), metavar="DATASET"
    )
    parser.add_argument(
        "--n", type=int, default=10_000, help="Number of sequences per dataset (default: 10000)"
    )
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--exclude-tools",
        nargs="+",
        default=[],
        choices=all_tools,
        metavar="TOOL",
        help="Tools to skip (e.g. --exclude-tools antpack)",
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []

    for dataset in args.datasets:
        print(f"\n{'=' * 60}\nDataset: {dataset} — first {args.n:,} sequences\n{'=' * 60}")
        seqs = load_sequences(dataset, args.n)
        print(f"  Loaded {len(seqs):,} sequences")
        restrict = chain_restrict(dataset)

        anarcii_seq_type = "tcr" if dataset == "ots_paired" else "antibody"
        if dataset in ("plabdab_nano_vhh", "oas_camelid_heavy"):
            gracer_species = ("Homo sapiens", "Vicugna pacos")
            anarci_species = ("human", "alpaca")
        else:
            gracer_species = ("Homo sapiens",)
            anarci_species = ("human",)
        tools = [
            (
                "gracer_hmmer",
                lambda s: number(s, "hmmer", restrict["gracer"], args.ncpu, gracer_species),
            ),
            ("gracer_nw", lambda s: number(s, "nw", restrict["gracer"], args.ncpu, gracer_species)),
            ("anarci", lambda s: run_anarci(s, restrict["anarci"], args.ncpu, anarci_species)),
            ("anarcii", lambda s: run_anarcii(s, anarcii_seq_type)),
            ("immunum", lambda s: run_immunum(s, restrict["antpack_immunum"])),
            ("antpack", lambda s: run_antpack(s, restrict["antpack_immunum"])),
        ]
        tools = [(name, fn) for name, fn in tools if name not in args.exclude_tools]

        for name, fn in tools:
            print(f"Running {name}...", flush=True)
            try:
                df = fn(seqs)
            except Exception as exc:
                print(f"  ERROR: {exc}")
                failed.append(f"{name} on {dataset}: {exc}")
                continue
            out_path = args.outdir / f"{name}_{dataset}.csv"
            df.to_csv(out_path, index=False)
            n_ok = df["chain_type"].notna().sum()
            n_err = df["error"].notna().sum()
            print(f"  → {out_path.name}  ({n_ok:,} numbered, {n_err:,} failed)\n")

    if failed:
        # Each failed tool's CSV from an earlier run is still in outdir.
        print("\nFailed; their CSVs were not updated:", file=sys.stderr)
        for line in failed:
            print(f"  {line}", file=sys.stderr)
        sys.exit(1)
    print("Done.")


if __name__ == "__main__":
    main()
