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
from utils import (
    DATASETS,
    REGION_COLS,
    SCHEME,
    chain_restrict,
    ensure_dataset,
    numbering_str,
    region_from_pos_aa,
    silence_fd,
)

import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results" / "data"

# ── Dataset loading (qualitative: load first N, keep order) ──────────────────

def load_sequences_ordered(dataset: str, n: int) -> list[str]:
    """Load first n sequences from a dataset in order (no dedup / shuffle)."""
    ensure_dataset(dataset)
    path = DATASETS[dataset]
    if dataset in ("oas_heavy", "oas_kappa", "oas_lambda"):
        df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"], nrows=n)
        return df["sequence_alignment_aa"].dropna().tolist()[:n]
    elif dataset == "paired":
        rows_needed = (n + 1) // 2
        df = pd.read_csv(
            path,
            skiprows=1,
            usecols=["sequence_alignment_aa_heavy", "sequence_alignment_aa_light"],
            nrows=rows_needed,
        )
        heavy = df["sequence_alignment_aa_heavy"].dropna().tolist()
        light = df["sequence_alignment_aa_light"].dropna().tolist()
        seqs = heavy + light
        return seqs[:n]
    elif dataset == "ots_paired":
        # 5 OTS files aggregated → deterministic subsample of complete TRA/TRB pairs.
        rows_needed = (n + 1) // 2
        dfs = []
        for p in path:  # list of paths
            dfs.append(pd.read_csv(
                p,
                skiprows=1,
                usecols=["sequence_alignment_aa_beta", "sequence_alignment_aa_alpha"],
            ))
        df = pd.concat(dfs, ignore_index=True)
        df = df.dropna(subset=["sequence_alignment_aa_beta", "sequence_alignment_aa_alpha"])
        rows_needed = min(rows_needed, len(df))
        df = df.sample(n=rows_needed, random_state=42).reset_index(drop=True)
        beta = df["sequence_alignment_aa_beta"].tolist()
        alpha = df["sequence_alignment_aa_alpha"].tolist()
        seqs = beta + alpha
        return seqs[:n]
    elif dataset == "plabdab_nano_vhh":
        # Deduplicate by sequence before slicing so we don't waste n on duplicates
        # (PLAbDab-nano has ~4.5k rows, ~2k unique sequences).
        df = pd.read_csv(path, usecols=["sequence"]).dropna()
        seqs = df["sequence"].drop_duplicates().tolist()
        return seqs[:n]
    elif dataset == "oas_camelid_heavy":
        # Concat multiple OAS camelid Heavy_Bulk files, use raw sequence_alignment_aa
        # (ignoring OAS's ANARCI-derived annotations which are re-computed by
        # each tool). Preserve order across files; dedup only by identical raw seq.
        dfs = []
        for p in path:  # list of paths
            dfs.append(pd.read_csv(p, skiprows=1, usecols=["sequence_alignment_aa"]))
        df = pd.concat(dfs, ignore_index=True)
        df = df["sequence_alignment_aa"].dropna().drop_duplicates()
        seqs = df.tolist()
        return seqs[:n]
    elif dataset == "therasabdab":
        df = pd.read_csv(path)
        heavy = df["HeavySequence"].dropna().pipe(lambda s: s[s.str.lower() != "na"]).tolist()
        light = df["LightSequence"].dropna().pipe(lambda s: s[s.str.lower() != "na"]).tolist()
        seqs = heavy + light
        return seqs[:n]
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")


# ── Per-tool runners ──────────────────────────────────────────────────────────

def _null_row(seq_id, seq, error):
    return {"seq_id": seq_id, "sequence": seq, "chain_type": None,
            "v_call": None, "j_call": None, "numbering": None, "error": error,
            **{c: None for c in REGION_COLS}}


def number(seqs, backend, restrict, ncpu=4, species=("Homo sapiens",)):
    from gracer import number as _run
    results = _run(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                   assign_germline=True, restrict=restrict or None,
                   species=list(species))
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
            "seq_id": i, "sequence": seq,
            "chain_type": d.chain_type,
            "v_call": v_call, "j_call": j_call,
            "numbering": numbering_str(d.numbering),
            "error": None,
        }
        for col in REGION_COLS:
            row[col] = getattr(d, col, None)
        rows.append(row)
    return pd.DataFrame(rows)


def run_anarci(seqs, allow, ncpu=4, allowed_species=("human",)):
    from anarci import run_anarci as _run
    named = [(f"s{i}", s) for i, s in enumerate(seqs)]
    with silence_fd(1):
        result = _run(named, scheme=SCHEME, output=False, ncpu=ncpu,
                      assign_germline=True, allow=allow,
                      allowed_species=list(allowed_species))
    details_all, germline_all = result[1], result[2]
    rows = []
    for i, (seq, details, germlines) in enumerate(zip(seqs, details_all, germline_all)):
        if not details or not details[0]:
            rows.append(_null_row(i, seq, "no_hit"))
            continue
        numbering_raw, _, _ = details[0]
        pairs = numbering_raw
        regions = region_from_pos_aa([(p[0], aa) for (p, aa) in pairs])
        v_call = j_call = chain_type = None
        if germlines and germlines[0]:
            hit = germlines[0]
            chain_type = hit.get("chain_type")
            g = hit.get("germlines", {})
            v_info = g.get("v_gene")
            j_info = g.get("j_gene")
            v_call = v_info[0][1] if v_info else None
            j_call = j_info[0][1] if j_info else None
        rows.append({
            "seq_id": i, "sequence": seq, "chain_type": chain_type,
            "v_call": v_call, "j_call": j_call,
            "numbering": numbering_str(pairs), "error": None,
            **regions,
        })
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
        # numbering is list of ((pos_int, ins_char), aa) tuples
        raw_pairs = r["numbering"]
        # Convert to (pos_int, aa) for region_from_pos_aa, skipping gap residues
        pairs = [(pos, aa) for (pos, _ins), aa in raw_pairs if aa != "-"]
        regions = region_from_pos_aa(pairs)
        num_str = "|".join(f"{pos}:{aa}" for pos, aa in pairs)
        rows.append({
            "seq_id": i, "sequence": seq,
            "chain_type": r.get("chain_type"),
            "v_call": None, "j_call": None,
            "numbering": num_str, "error": None,
            **regions,
        })
    return pd.DataFrame(rows)


_ANTPACK_REGION_MAP = {
    "fmwk1": "fwr1_aa",
    "cdr1":  "cdr1_aa",
    "fmwk2": "fwr2_aa",
    "cdr2":  "cdr2_aa",
    "fmwk3": "fwr3_aa",
    "cdr3":  "cdr3_aa",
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
        rows.append({
            "seq_id": i, "sequence": seq, "chain_type": chain_type,
            "v_call": v_call, "j_call": j_call,
            "numbering": "|".join(f"{p}:{a}" for p, a in pairs),
            "error": None,
            **regions,
        })
    return pd.DataFrame(rows)


_IMMUNUM_SEG_MAP = {
    "fr1": "fwr1_aa", "cdr1": "cdr1_aa",
    "fr2": "fwr2_aa", "cdr2": "cdr2_aa",
    "fr3": "fwr3_aa", "cdr3": "cdr3_aa",
    "fr4": "fwr4_aa",
}


def run_immunum(seqs, chains):
    import polars as pl
    import immunum.polars as imp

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

        if numbered.get("error") or not numbered.get("positions"):
            rows.append(_null_row(i, seq, numbered.get("error", "no_result")))
            continue

        numbering_str = "|".join(
            f"{p}:{a}" for p, a in zip(numbered["positions"], numbered["residues"])
        )

        regions = {col: None for col in REGION_COLS}
        if not segmented.get("error"):
            for seg_key, col in _IMMUNUM_SEG_MAP.items():
                val = segmented.get(seg_key)
                regions[col] = val or None

        rows.append({
            "seq_id": i, "sequence": seq,
            "chain_type": numbered.get("chain"),
            "v_call": None, "j_call": None,
            "numbering": numbering_str, "error": None,
            **regions,
        })
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    all_tools = ["gracer_hmmer", "gracer_nw", "anarci", "anarcii", "immunum", "antpack"]
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--n", type=int, default=10_000,
                        help="Number of sequences per dataset (default: 10000)")
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--exclude-tools", nargs="+", default=[],
                        choices=all_tools, metavar="TOOL",
                        help="Tools to skip (e.g. --exclude-tools antpack)")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n{'='*60}\nDataset: {dataset} — first {args.n:,} sequences\n{'='*60}")
        seqs = load_sequences_ordered(dataset, args.n)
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
            ("gracer_hmmer",    lambda s: number(s, "hmmer",      restrict["gracer"], args.ncpu, gracer_species)),
            ("gracer_nw",       lambda s: number(s, "nw", restrict["gracer"], args.ncpu, gracer_species)),
            ("anarci",             lambda s: run_anarci(s, restrict["anarci"], args.ncpu, anarci_species)),
            ("anarcii",            lambda s: run_anarcii(s, anarcii_seq_type)),
            ("immunum",            lambda s: run_immunum(s, restrict["antpack_immunum"])),
            ("antpack",            lambda s: run_antpack(s, restrict["antpack_immunum"])),
        ]
        tools = [(name, fn) for name, fn in tools if name not in args.exclude_tools]

        for name, fn in tools:
            print(f"Running {name}...", flush=True)
            try:
                df = fn(seqs)
            except Exception as exc:
                print(f"  ERROR: {exc}")
                continue
            out_path = args.outdir / f"{name}_{dataset}.csv"
            df.to_csv(out_path, index=False)
            n_ok = df["chain_type"].notna().sum()
            n_err = df["error"].notna().sum()
            print(f"  → {out_path.name}  ({n_ok:,} numbered, {n_err:,} failed)\n")

    print("Done.")


if __name__ == "__main__":
    main()
