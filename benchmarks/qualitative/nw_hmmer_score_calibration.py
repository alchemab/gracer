"""Measure the score-scale offset between the `nw` and `hmmer` backends.

The `--score-threshold` CLI flag operates on two different scoring scales
depending on backend: NW log2-odds (single-profile Viterbi against the
pyhmmer-derived PSSM) or HMMER per-domain bit-scores (log2 likelihood ratio
vs the null model). This script quantifies the offset empirically so that
each backend's default threshold can be set to equivalent stringency (see
docs/score_threshold_calibration.md).

Method:
    1. Load N sequences per dataset (default: OAS heavy / kappa / lambda,
       optionally TCR alpha/beta). Filter to plausible-length AA strings.
    2. Run both backends with `score_threshold` set very low so nothing
       is filtered; extract `d.bitscore` per sequence from `domains[0]`.
    3. Join on (sequence). Keep only pairs where both backends returned a
       domain and agree on chain type (so the compared scores come from the
       same profile family).
    4. Report per-chain-type and overall stats on `delta = hmmer - nw`, plus
       whether `delta` correlates with sequence length.

Output: benchmarks/qualitative/results/nw_hmmer_score_calibration.tsv (one
row per matched sequence) + printed summary table.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from utils import read_plabdab_nano_vhh  # noqa: E402

import gracer  # noqa: E402

DATA_DIR = REPO_ROOT / "benchmarks/data"
RESULTS_DIR = REPO_ROOT / "benchmarks/qualitative/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_TSV = RESULTS_DIR / "nw_hmmer_score_calibration.tsv"

# Any real gracer scan on IG/TCR emits > 40 bits. 20 keeps the filter open
# without letting garbage through and matching different profiles per backend.
LOW_THRESHOLD = 20

DATASETS: dict[str, tuple[Path, str, set[str], list[str]]] = {
    # (path, csv_column, gracer_chain_restrict, gracer_species_hint)
    "oas_heavy": (
        DATA_DIR / "ERR220445_Heavy_Bulk.csv.gz",
        "sequence_alignment_aa",
        {"H"},
        ["Homo sapiens"],
    ),
    "oas_kappa": (
        DATA_DIR / "ERR3004231_1_Light_Bulk.csv.gz",
        "sequence_alignment_aa",
        {"K"},
        ["Homo sapiens"],
    ),
    "oas_lambda": (
        DATA_DIR / "ERR3004232_1_Light_Bulk.csv.gz",
        "sequence_alignment_aa",
        {"L"},
        ["Homo sapiens"],
    ),
    "ots_tra": (
        DATA_DIR / "SRR26157716_1_Paired_All.csv.gz",
        "sequence_alignment_aa_alpha",
        {"A"},
        ["Homo sapiens"],
    ),
    "ots_trb": (
        DATA_DIR / "SRR26157716_1_Paired_All.csv.gz",
        "sequence_alignment_aa_beta",
        {"B"},
        ["Homo sapiens"],
    ),
    "plabdab_nano_vhh": (
        DATA_DIR / "plabdab_nano_vhh.csv.gz",
        "sequence",
        {"H"},
        ["Vicugna pacos", "Homo sapiens"],
    ),
}


def _load(dataset: str, n: int) -> tuple[list[str], set[str], list[str]]:
    path, col, chain_restrict, species = DATASETS[dataset]
    # OAS/OTS files have a JSON metadata line before the header; plabdab is
    # a plain CSV.
    skip = 0 if dataset == "plabdab_nano_vhh" else 1
    open_fn = (
        (lambda p: open(p, "rt")) if str(path).endswith(".csv") else (lambda p: gzip.open(p, "rt"))
    )
    if dataset == "plabdab_nano_vhh":
        df = read_plabdab_nano_vhh([col])
    else:
        with open_fn(path) as fh:
            df = pd.read_csv(fh, skiprows=skip, usecols=[col], low_memory=False)
    seqs = df[col].dropna().astype(str)
    seqs = seqs.str.replace("-", "").str.upper()
    seqs = seqs[seqs.str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$", na=False)]
    seqs = seqs[seqs.str.len().between(80, 250)]
    return seqs.drop_duplicates().head(n).tolist(), chain_restrict, species


def _run_backend(
    seqs: list[str], backend: str, restrict: set[str] | None, species: list[str] | None
) -> list[dict]:
    kwargs: dict = {
        "scheme": "imgt",
        "backend": backend,
        "assign_germline": False,
        "score_threshold": LOW_THRESHOLD,
    }
    if restrict is not None:
        kwargs["restrict"] = frozenset(restrict)
    if species is not None:
        kwargs["species"] = species
    results = gracer.number(seqs, **kwargs)
    rows = []
    for sr in results:
        if not sr.domains:
            rows.append({"bitscore": np.nan, "chain_type": None, "species": None, "n_domains": 0})
            continue
        d = sr.domains[0]
        rows.append(
            {
                "bitscore": float(d.bitscore),
                "chain_type": d.chain_type,
                "species": d.species,
                "n_domains": len(sr.domains),
            }
        )
    return rows


def _summarise(df: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    def _stats(g: pd.DataFrame) -> pd.Series:
        d = g["delta"].to_numpy()
        return pd.Series(
            {
                "n": len(d),
                "median": np.median(d),
                "mean": d.mean(),
                "std": d.std(),
                "q25": np.quantile(d, 0.25),
                "q75": np.quantile(d, 0.75),
                "min": d.min(),
                "max": d.max(),
            }
        )

    if group is None:
        return _stats(df).to_frame(name="overall").T
    return df.groupby(group).apply(_stats).reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["oas_heavy", "oas_kappa", "oas_lambda"],
        choices=list(DATASETS),
        metavar="DATASET",
    )
    parser.add_argument("--n", type=int, default=2000, help="Sequences per dataset (default: 2000)")
    parser.add_argument(
        "--no-restrict",
        action="store_true",
        help="Let both backends pick any profile freely (drop chain restrict + species hint). "
        "Useful when the dataset's expected profile is not the one gracer's classifier "
        "actually picks (e.g. TCR-α often scores best against IGK/L HMMs).",
    )
    args = parser.parse_args()

    per_dataset_frames: list[pd.DataFrame] = []
    for dataset in args.datasets:
        print(f"\n{'=' * 60}\nDataset: {dataset}\n{'=' * 60}")
        seqs, chain_restrict, species = _load(dataset, args.n)
        if args.no_restrict:
            chain_restrict = None
            species = None
        print(
            f"  Loaded {len(seqs):,} unique sequences "
            f"(chain restrict = {chain_restrict}, species = {species})"
        )

        print("  Running NW backend...", flush=True)
        nw_rows = _run_backend(seqs, "nw", chain_restrict, species)
        print("  Running HMMER backend...", flush=True)
        hm_rows = _run_backend(seqs, "hmmer", chain_restrict, species)

        rows = []
        n_disagree_chain = 0
        n_disagree_species = 0
        for seq, nw, hm in zip(seqs, nw_rows, hm_rows):
            if np.isnan(nw["bitscore"]) or np.isnan(hm["bitscore"]):
                continue
            if nw["chain_type"] != hm["chain_type"]:
                n_disagree_chain += 1
                continue
            if nw["species"] != hm["species"]:
                n_disagree_species += 1
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "sequence": seq,
                    "seq_len": len(seq),
                    "chain_type": nw["chain_type"],
                    "species": nw["species"],
                    "hm_n_domains": hm["n_domains"],
                    "nw_bitscore": nw["bitscore"],
                    "hm_bitscore": hm["bitscore"],
                    "delta": hm["bitscore"] - nw["bitscore"],
                }
            )
        df = pd.DataFrame(rows)
        print(
            f"  Matched (both backends returned a domain + agreed on chain+species): {len(df):,}"
            f"  (dropped: {n_disagree_chain} chain-disagree, {n_disagree_species} species-disagree)"
        )
        per_dataset_frames.append(df)

    all_df = pd.concat(per_dataset_frames, ignore_index=True)
    all_df.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"\nPer-sequence data → {OUT_TSV.relative_to(REPO_ROOT)}")

    if all_df.empty:
        print("\nNo matched sequences — cannot compute stats.")
        return

    print("\n" + "=" * 60)
    print("Delta (HMMER bitscore − NW log2-odds), positive = HMMER higher")
    print("=" * 60)

    print("\nOverall:")
    print(_summarise(all_df).to_string(index=False, float_format=lambda x: f"{x:7.2f}"))

    print("\nBy chain type:")
    print(
        _summarise(all_df, "chain_type").to_string(index=False, float_format=lambda x: f"{x:7.2f}")
    )

    print("\nBy (chain_type, species):")
    print(
        _summarise(all_df, ["chain_type", "species"]).to_string(
            index=False, float_format=lambda x: f"{x:7.2f}"
        )
    )

    # Length correlation — a positive slope would mean HMMER's null-model
    # normalization scales with length in a way NW's does not.
    if len(all_df) >= 30:
        r = np.corrcoef(all_df["seq_len"], all_df["delta"])[0, 1]
        slope, intercept = np.polyfit(all_df["seq_len"], all_df["delta"], 1)
        print(
            f"\nDelta vs sequence length: Pearson r = {r:+.3f}, "
            f"slope = {slope:+.3f} bits/residue, intercept = {intercept:+.2f}"
        )

    print("\nCalibration recommendation:")
    print(
        f"  If a single constant works, subtract ~{all_df['delta'].median():.1f} "
        f"from HMMER (or equivalently add to NW) to align scales."
    )


if __name__ == "__main__":
    main()
