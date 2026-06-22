"""
Compare V-gene assignment quality on OAS bulk heavy chains when GRACER is built
from OGRDB-only vs IMGT/GENE-DB-only human germline sources.

Workflow:
  1. Back up the existing gracer/build_database/database/ to a temporary location.
  2. Build OGRDB-only human-IGH database  -> database_ogrdb_human/
  3. Build GENE-DB-only human-IGH database -> database_genedb_human/
  4. Restore the original database/.
  5. For each snapshot, in an isolated subprocess: swap database/ to point at the
     snapshot, run GRACER over the OAS heavy bulk dataset, write per-sequence
     CSV with v_call, v_pident, j_call, j_pident.
  6. Compare the two CSVs: coverage, % identity distribution, high-quality rate,
     gene-level disagreement.

Safety: the user's original database/ is preserved in a backup directory for the
duration of the run and restored in a finally block. The script aborts up front
if a stale backup or stale snapshot directory is present, to avoid clobbering
work from a prior interrupted run.

Usage (from repo root):
    conda run -n better_anarci python benchmarks/qualitative/bench_ogrdb_vs_genedb.py
    conda run -n better_anarci python benchmarks/qualitative/bench_ogrdb_vs_genedb.py --n 5000
    conda run -n better_anarci python benchmarks/qualitative/bench_ogrdb_vs_genedb.py --skip-build
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
CONFIG_DIR = Path(__file__).parent / "configs"
RESULTS_DIR = Path(__file__).parent / "results"
SNAPSHOT_DIR = Path(__file__).parent / "snapshots"

GRACER_PKG_DIR = REPO_ROOT / "gracer"
DB_DIR = GRACER_PKG_DIR / "build_database" / "database"
DB_BACKUP_DIR = GRACER_PKG_DIR / "build_database" / "database.bench_backup"

SOURCES = {
    "ogrdb": {
        "config": CONFIG_DIR / "ogrdb_only_human.yml",
        "snapshot": SNAPSHOT_DIR / "ogrdb_human",
    },
    "genedb": {
        "config": CONFIG_DIR / "genedb_only_human.yml",
        "snapshot": SNAPSHOT_DIR / "genedb_human",
    },
}


def _allele_set(snapshot: Path, chain: str = "H", species: str = "Homo sapiens") -> set[str]:
    """Return the set of V-gene allele names in a snapshot's database.json."""
    db = json.loads((snapshot / "database.json").read_text())
    return set(db["V"][chain][species].keys())


def _split_calls(call: str | None) -> list[str]:
    """Split a comma-joined v_call into individual allele names."""
    if not call:
        return []
    return [a.strip() for a in str(call).split(",") if a.strip()]


# ── Database directory management ────────────────────────────────────────────

def _swap_in(snapshot: Path) -> None:
    """Make database/ a symlink to the given snapshot. Assumes database/ is gone."""
    if DB_DIR.exists() or DB_DIR.is_symlink():
        raise RuntimeError(f"refuse to overwrite {DB_DIR} (caller must clear it first)")
    DB_DIR.symlink_to(snapshot.resolve(), target_is_directory=True)


def _clear_db() -> None:
    """Remove database/ if it is a symlink, directory, or absent."""
    if DB_DIR.is_symlink():
        DB_DIR.unlink()
    elif DB_DIR.exists():
        shutil.rmtree(DB_DIR)


def _backup_db() -> None:
    """Move the user's real database/ aside so build/swap operations are safe."""
    if DB_BACKUP_DIR.exists():
        raise RuntimeError(
            f"stale backup at {DB_BACKUP_DIR} — a prior run was interrupted. "
            f"Inspect, restore manually if needed, then remove the backup directory."
        )
    if DB_DIR.is_symlink():
        # Already a symlink (e.g. a previous run left things mid-swap). Just unlink.
        DB_DIR.unlink()
        return
    if DB_DIR.exists():
        DB_DIR.rename(DB_BACKUP_DIR)


def _restore_db() -> None:
    """Restore the original database/ from backup (idempotent)."""
    _clear_db()
    if DB_BACKUP_DIR.exists():
        DB_BACKUP_DIR.rename(DB_DIR)


# ── Build phase ──────────────────────────────────────────────────────────────

def build_snapshots(force: bool) -> None:
    """Build OGRDB-only and GENE-DB-only human-IG databases and snapshot them."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for name, meta in SOURCES.items():
        if meta["snapshot"].exists():
            if force:
                print(f"[build] removing existing snapshot {meta['snapshot']}")
                shutil.rmtree(meta["snapshot"])
            else:
                print(f"[build] reusing existing snapshot {meta['snapshot']} (use --force-build to rebuild)")

    _backup_db()
    try:
        for name, meta in SOURCES.items():
            if meta["snapshot"].exists():
                continue
            print(f"[build] {name}: building from {meta['config'].name}")
            _clear_db()
            subprocess.run(
                ["gracer", "--build", "--build-config", str(meta["config"]), "--force"],
                check=True,
            )
            if not DB_DIR.exists():
                raise RuntimeError(f"build for {name} did not produce {DB_DIR}")
            shutil.move(str(DB_DIR), str(meta["snapshot"]))
            print(f"[build] {name}: snapshot saved to {meta['snapshot']}")
    finally:
        _restore_db()


# ── Inference phase ──────────────────────────────────────────────────────────

INFERENCE_SCRIPT = """
import json, sys
from pathlib import Path
sys.path.insert(0, {bench_dir!r})
import pandas as pd
from utils import DATASETS
from gracer import run_gracer

dataset = {dataset!r}
n = {n}
out_csv = {out_csv!r}
restrict = {restrict!r}

path = DATASETS[dataset]
if dataset == "paired":
    rows_needed = (n + 1) // 2
    df = pd.read_csv(
        path, skiprows=1,
        usecols=["sequence_alignment_aa_heavy", "sequence_alignment_aa_light"],
        nrows=rows_needed,
    )
    heavy = df["sequence_alignment_aa_heavy"].dropna().tolist()
    light = df["sequence_alignment_aa_light"].dropna().tolist()
    seqs = (heavy + light)[:n]
else:
    df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"], nrows=n)
    seqs = df["sequence_alignment_aa"].dropna().tolist()[:n]
print(f"[infer] loaded {{len(seqs)}} sequences from {{path.name}}", flush=True)

results = run_gracer(
    seqs,
    backend="profile_nw",
    scheme="imgt",
    ncpu={ncpu},
    assign_germline=True,
    restrict=set(restrict) if restrict else None,
    species=["Homo sapiens"],
)

rows = []
for i, (seq, r) in enumerate(zip(seqs, results)):
    d = r.domains[0] if r.domains else None
    if d is None:
        rows.append({{"seq_id": i, "sequence": seq, "chain_type": None,
                      "v_call": None, "v_pident": None,
                      "j_call": None, "j_pident": None, "error": "no_domain"}})
        continue
    v_hit = d.germlines.get("v_gene") if d.germlines else None
    j_hit = d.germlines.get("j_gene") if d.germlines else None
    v_call = v_hit.call if v_hit is not None else None
    v_pident = v_hit.identity if v_hit is not None else None
    j_call = j_hit.call if j_hit is not None else None
    j_pident = j_hit.identity if j_hit is not None else None
    rows.append({{
        "seq_id": i, "sequence": seq, "chain_type": d.chain_type,
        "v_call": v_call, "v_pident": v_pident,
        "j_call": j_call, "j_pident": j_pident,
        "error": None,
    }})

pd.DataFrame(rows).to_csv(out_csv, index=False)
print(f"[infer] wrote {{out_csv}}", flush=True)
"""


def run_inference(source: str, dataset: str, n: int, ncpu: int, out_csv: Path) -> None:
    """Run GRACER over `dataset` using the snapshot for `source`, write CSV."""
    meta = SOURCES[source]
    if not meta["snapshot"].exists():
        raise RuntimeError(f"snapshot for {source} missing at {meta['snapshot']}")

    restrict = {"oas_heavy": ["H"], "paired": ["H", "K", "L"]}.get(dataset)

    _backup_db()
    try:
        _clear_db()
        _swap_in(meta["snapshot"])
        print(f"[infer] {source}: database/ -> {meta['snapshot'].name}")
        script = INFERENCE_SCRIPT.format(
            bench_dir=str(BENCH_DIR),
            dataset=dataset,
            n=n,
            ncpu=ncpu,
            out_csv=str(out_csv),
            restrict=restrict,
        )
        subprocess.run([sys.executable, "-c", script], check=True)
    finally:
        _restore_db()


# ── Comparison ───────────────────────────────────────────────────────────────

def _v_gene(allele_call: str | None) -> str | None:
    """Strip allele suffix (*01) and collapse comma-separated ties to the first one."""
    if not allele_call:
        return None
    first = allele_call.split(",")[0].strip()
    return first.split("*")[0] if "*" in first else first


def _classify(call: str | None, exclusive: set[str], shared_set: set[str]) -> str:
    alleles = _split_calls(call)
    if not alleles:
        return "no_call"
    in_excl = [x for x in alleles if x in exclusive]
    in_shared = [x for x in alleles if x in shared_set]
    if in_excl and not in_shared:
        return "exclusive_only"
    if in_excl and in_shared:
        return "mixed_tie"
    if in_shared and not in_excl:
        return "shared_only"
    return "unknown"


def _compare_one_chain(frames: dict, outdir: Path, chain: str) -> dict:
    """Run the full comparison on sequences of a single chain type. Returns summary."""
    from collections import Counter
    import pandas as pd

    out = outdir / chain
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{'#' * 60}\n# chain = {chain}\n{'#' * 60}")

    summary: dict = {"sources": {}, "head_to_head": {}}
    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]

    for name, df in frames.items():
        n_input = len(df)
        n_numbered = df["chain_type"].notna().sum()
        v_pident = df["v_pident"].dropna()
        s = {
            "n_input": int(n_input),
            "n_numbered": int(n_numbered),
            "n_v_assigned": int(v_pident.shape[0]),
            "coverage_pct": round(100 * n_numbered / n_input, 2) if n_input else 0,
            "v_assigned_pct": round(100 * v_pident.shape[0] / n_input, 2) if n_input else 0,
            "v_pident_mean": round(float(v_pident.mean()), 3) if len(v_pident) else None,
            "v_pident_quantiles": {
                f"p{int(q*100):02d}": round(float(v_pident.quantile(q)), 3)
                for q in quantiles
            } if len(v_pident) else None,
            "v_pident_ge_0_97_pct": round(100 * (v_pident >= 0.97).mean(), 2) if len(v_pident) else None,
            "v_pident_ge_0_99_pct": round(100 * (v_pident >= 0.99).mean(), 2) if len(v_pident) else None,
            "v_pident_eq_1_0_pct": round(100 * (v_pident >= 1.0).mean(), 2) if len(v_pident) else None,
        }
        summary["sources"][name] = s
        print(f"\n── {name} ──────────────────────────────")
        for k, v in s.items():
            print(f"  {k:<28} {v}")

    names = list(frames.keys())
    if len(names) != 2:
        return summary
    a, b = names

    merged = frames[a].merge(
        frames[b], on=["seq_id", "sequence"], suffixes=(f"_{a}", f"_{b}")
    )
    both = merged.dropna(subset=[f"v_call_{a}", f"v_call_{b}"]).copy()
    both[f"v_gene_{a}"] = both[f"v_call_{a}"].map(_v_gene)
    both[f"v_gene_{b}"] = both[f"v_call_{b}"].map(_v_gene)
    gene_agree = (both[f"v_gene_{a}"] == both[f"v_gene_{b}"]).mean() if len(both) else 0
    pident_diff = both[f"v_pident_{a}"] - both[f"v_pident_{b}"]

    h = {
        "n_both_assigned": int(len(both)),
        "v_gene_concordance_pct": round(100 * gene_agree, 2),
        f"mean_pident_{a}_minus_{b}": round(float(pident_diff.mean()), 3) if len(both) else None,
        f"median_pident_{a}_minus_{b}": round(float(pident_diff.median()), 3) if len(both) else None,
        f"n_{a}_higher": int((pident_diff > 0).sum()),
        f"n_{b}_higher": int((pident_diff < 0).sum()),
        f"n_equal": int((pident_diff == 0).sum()),
        f"n_only_{a}_assigned": int((merged[f"v_call_{a}"].notna() & merged[f"v_call_{b}"].isna()).sum()),
        f"n_only_{b}_assigned": int((merged[f"v_call_{a}"].isna() & merged[f"v_call_{b}"].notna()).sum()),
    }
    summary["head_to_head"] = h
    print(f"\n── head-to-head ({a} vs {b}) ──────────────")
    for k, v in h.items():
        print(f"  {k:<28} {v}")

    merged.to_csv(out / "merged_per_sequence.csv", index=False)

    # Allele inventory at this chain
    ogrdb_alleles = _allele_set(SOURCES["ogrdb"]["snapshot"], chain=chain)
    genedb_alleles = _allele_set(SOURCES["genedb"]["snapshot"], chain=chain)
    shared = ogrdb_alleles & genedb_alleles
    ogrdb_only = ogrdb_alleles - genedb_alleles
    genedb_only = genedb_alleles - ogrdb_alleles
    inv = {
        "n_ogrdb_v_alleles": len(ogrdb_alleles),
        "n_genedb_v_alleles": len(genedb_alleles),
        "n_shared": len(shared),
        "n_ogrdb_only": len(ogrdb_only),
        "n_genedb_only": len(genedb_only),
        "ogrdb_only_examples": sorted(ogrdb_only),
        "genedb_only_examples": sorted(genedb_only),
    }
    summary["allele_inventory"] = inv
    print(f"\n── allele inventory (V, {chain}, Homo sapiens) ─────")
    for k in ("n_ogrdb_v_alleles", "n_genedb_v_alleles", "n_shared",
              "n_ogrdb_only", "n_genedb_only"):
        print(f"  {k:<28} {inv[k]}")

    # Classify, for each side, the sequences where that source returned higher V identity
    def _classify_higher_identity(merged_df, winner, loser, exclusive):
        wins = merged_df[
            merged_df[f"v_pident_{winner}"].notna()
            & merged_df[f"v_pident_{loser}"].notna()
            & (merged_df[f"v_pident_{winner}"] > merged_df[f"v_pident_{loser}"])
        ].copy()
        wins[f"v_call_{winner}_class"] = wins[f"v_call_{winner}"].map(
            lambda c: _classify(c, exclusive, shared)
        )
        cls = wins[f"v_call_{winner}_class"].value_counts().to_dict()
        n = len(wins)
        return wins, {
            "n_total": int(n),
            "by_class": {k: int(v) for k, v in cls.items()},
            "by_class_pct": {k: round(100 * int(v) / n, 2) for k, v in cls.items()} if n else {},
        }

    wins_b, wb_sum = _classify_higher_identity(merged, b, a, genedb_only)
    wins_a, wa_sum = _classify_higher_identity(merged, a, b, ogrdb_only)
    summary[f"{b}_higher_identity_classification"] = wb_sum
    summary[f"{a}_higher_identity_classification"] = wa_sum

    print(f"\n── {b} higher V identity: classification of {wb_sum['n_total']} sequences ──")
    for k in ("exclusive_only", "mixed_tie", "shared_only", "no_call", "unknown"):
        if k in wb_sum["by_class"]:
            print(f"  {k:<18} {wb_sum['by_class'][k]:>6}  ({wb_sum['by_class_pct'][k]:5.2f}%)")

    print(f"\n── {a} higher V identity: classification of {wa_sum['n_total']} sequences ──")
    for k in ("exclusive_only", "mixed_tie", "shared_only", "no_call", "unknown"):
        if k in wa_sum["by_class"]:
            print(f"  {k:<18} {wa_sum['by_class'][k]:>6}  ({wa_sum['by_class_pct'][k]:5.2f}%)")

    # Top exclusive-source alleles driving higher-identity calls
    for src, wins, exclusive_set in ((b, wins_b, genedb_only), (a, wins_a, ogrdb_only)):
        bucket = []
        for c in wins[f"v_call_{src}"].dropna():
            for allele in _split_calls(c):
                if allele in exclusive_set:
                    bucket.append(allele)
        top = Counter(bucket).most_common(15)
        summary[f"top15_{src}_only_alleles_with_higher_identity"] = [
            {"allele": al, "n_sequences": n} for al, n in top
        ]
        if top:
            print(f"\n── top {src}-only alleles driving higher V identity ──")
            for allele, n_sequences in top:
                print(f"  {allele:<25} {n_sequences:>5}")

    wins_b.to_csv(out / f"{b}_higher_identity_classified.csv", index=False)
    wins_a.to_csv(out / f"{a}_higher_identity_classified.csv", index=False)

    _plot(frames, out, chain)

    return summary


def compare(csvs: dict[str, Path], outdir: Path) -> None:
    import pandas as pd

    frames_all = {name: pd.read_csv(path) for name, path in csvs.items()}
    # Per-source chain types present (use union to be inclusive)
    chains = sorted({c for df in frames_all.values() for c in df["chain_type"].dropna().unique()})
    print(f"[compare] chain types in data: {chains}")

    summary: dict = {"per_chain": {}}
    for chain in chains:
        frames_chain = {
            name: df[df["chain_type"] == chain].reset_index(drop=True)
            for name, df in frames_all.items()
        }
        # skip empty buckets
        if all(len(df) == 0 for df in frames_chain.values()):
            continue
        summary["per_chain"][chain] = _compare_one_chain(frames_chain, outdir, chain)

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[compare] wrote {outdir / 'summary.json'}")


def _plot(frames: dict, outdir: Path, chain: str = "") -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[compare] matplotlib not available; skipping plot")
        return

    fig, (ax_hist, ax_cdf) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"ogrdb": "#1f77b4", "genedb": "#d62728"}
    for name, df in frames.items():
        v = df["v_pident"].dropna().to_numpy()
        if not len(v):
            continue
        color = colors.get(name, None)
        ax_hist.hist(v, bins=50, range=(0.3, 1.0), alpha=0.55,
                     label=f"{name} (n={len(v)})", color=color)
        sorted_v = sorted(v)
        ys = [(i + 1) / len(sorted_v) for i in range(len(sorted_v))]
        ax_cdf.plot(sorted_v, ys, label=name, color=color, linewidth=1.5)

    ax_hist.set_xlabel("V-gene identity (0-1)")
    ax_hist.set_ylabel("sequence count")
    ax_hist.set_title("V-gene identity distribution")
    ax_hist.legend()

    ax_cdf.set_xlabel("V-gene identity (0-1)")
    ax_cdf.set_ylabel("cumulative fraction")
    title = "CDF (right-shift = better fit to germline)"
    if chain:
        ax_cdf.set_title(f"{title} — chain {chain}")
        ax_hist.set_title(f"V-gene identity distribution — chain {chain}")
    else:
        ax_cdf.set_title(title)
    ax_cdf.set_xlim(0.3, 1.0)
    ax_cdf.grid(alpha=0.3)
    ax_cdf.legend()

    fig.tight_layout()
    plot_path = outdir / "v_pident_ogrdb_vs_genedb.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[compare] wrote {plot_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="oas_heavy",
                        choices=["oas_heavy", "paired"],
                        help="Dataset to evaluate. oas_heavy = 5'-truncated OAS bulk "
                             "heavy chains (~50K). paired = OAS single-cell paired "
                             "data; loads heavy + light columns and lets GRACER "
                             "auto-detect chain type.")
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument("--skip-build", action="store_true",
                        help="Reuse existing snapshot directories; skip the build phase")
    parser.add_argument("--force-build", action="store_true",
                        help="Rebuild snapshots even if they already exist")
    parser.add_argument("--skip-infer", action="store_true",
                        help="Reuse existing per-source CSVs; skip inference")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    dataset_outdir = args.outdir / args.dataset
    dataset_outdir.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        build_snapshots(force=args.force_build)
    else:
        for name, meta in SOURCES.items():
            if not meta["snapshot"].exists():
                print(f"[error] --skip-build but snapshot missing: {meta['snapshot']}",
                      file=sys.stderr)
                sys.exit(1)

    csvs = {
        name: dataset_outdir / f"per_sequence_{name}_{args.dataset}.csv"
        for name in SOURCES
    }
    if not args.skip_infer:
        for name in SOURCES:
            run_inference(name, args.dataset, args.n, args.ncpu, csvs[name])
    else:
        for name, path in csvs.items():
            if not path.exists():
                print(f"[error] --skip-infer but CSV missing: {path}", file=sys.stderr)
                sys.exit(1)

    compare(csvs, dataset_outdir)


if __name__ == "__main__":
    main()
