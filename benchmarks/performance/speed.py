"""
Numbering speed benchmark across tools and datasets.

Tools: AirrNARCI-hmmer, AirrNARCI-NW, AirrNARCI-igblastp, ANARCI, ANARCI-II,
       immunum (vectorized), antpack (batch)
Note:  igblastp inherently includes germline assignment; timed as-is and labelled clearly.
       Species is set to human where configurable.

Usage (from benchmarks/):
    conda run -n better_anarci python performance/speed.py
    conda run -n better_anarci python performance/speed.py --datasets therasabdab --counts 100 --repeats 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import (
    DATASETS,
    SCHEME,
    chain_restrict,
    load_all_sequences,
    sample_sequences,
    silence_fd,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"

# ── Tool availability ─────────────────────────────────────────────────────────

try:
    from airrnarci import run_airrnarci as _run_airrnarci
    HAS_AIRRNARCI = True
except ImportError:
    HAS_AIRRNARCI = False
    print("WARNING: airrnarci not installed; skipping", file=sys.stderr)

try:
    from anarci import run_anarci as _anarci_run
    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False
    print("WARNING: anarci not installed; skipping", file=sys.stderr)

try:
    from anarcii import Anarcii as _Anarcii
    HAS_ANARCII = True
except ImportError:
    HAS_ANARCII = False
    print("WARNING: anarcii not installed; skipping", file=sys.stderr)

try:
    import immunum.polars as _imp
    import polars as _pl
    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False
    print("WARNING: immunum/polars not installed; skipping", file=sys.stderr)

try:
    from antpack import SingleChainAnnotator as _SCA
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)

HAS_IGBLASTP = shutil.which("igblastp") is not None
if not HAS_IGBLASTP:
    print("WARNING: igblastp not in PATH; skipping igblastp backend", file=sys.stderr)

# ── Timing wrappers ───────────────────────────────────────────────────────────

def time_airrnarci(seqs, ncpu, backend, restrict):
    t0 = time.perf_counter()
    _run_airrnarci(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                   restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_airrnarci_igblastp(seqs, ncpu, restrict):
    t0 = time.perf_counter()
    _run_airrnarci(seqs, igblastp=True, ncpu=ncpu,
                   restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_anarci(named, ncpu, allow):
    t0 = time.perf_counter()
    with silence_fd(1):
        _anarci_run(named, scheme=SCHEME, output=False, ncpu=ncpu,
                    allow=allow, allowed_species=["human"])
    return time.perf_counter() - t0


_anarcii_model = None


def _get_anarcii_model():
    global _anarcii_model
    if _anarcii_model is None:
        _anarcii_model = _Anarcii(seq_type="antibody")
    return _anarcii_model


def time_anarcii(seqs):
    model = _get_anarcii_model()
    t0 = time.perf_counter()
    model.number(seqs)
    return time.perf_counter() - t0


def time_immunum_polars(seqs, chains):
    df = _pl.DataFrame({"sequence": seqs})
    t0 = time.perf_counter()
    df.with_columns(
        _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
    )
    return time.perf_counter() - t0


def time_antpack_batch(seqs, chains):
    sc = _SCA(chains, scheme=SCHEME)
    t0 = time.perf_counter()
    sc.analyze_seqs(seqs)
    return time.perf_counter() - t0


# ── Benchmark loop ────────────────────────────────────────────────────────────

def _time_block(label, fn, repeats, results, key):
    times = []
    print(f"  {label}: ", end="", flush=True)
    for _ in range(repeats):
        try:
            t = fn()
        except Exception as exc:
            print(f"\n    SKIPPED ({exc.__class__.__name__}: {exc})")
            return
        times.append(t)
        print(f"{t:7.2f}s", end="  ", flush=True)
    print(f"  median={np.median(times):.2f}s")
    results[key] = times


def run_benchmarks(dataset, all_seqs, counts, repeats, ncpu):
    restrict = chain_restrict(dataset)
    results: dict[int, dict[str, list[float]]] = {}

    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue
        print(f"\n── {count:,} sequences ──────────────────────────────")
        plain, named = sample_sequences(all_seqs, count)
        r: dict[str, list[float]] = {}

        if HAS_AIRRNARCI:
            _time_block(
                f"AirrNARCI-hmmer    (ncpu={ncpu})",
                lambda: time_airrnarci(plain, ncpu, "hmmer", restrict["airrnarci"]),
                repeats, r, "airrnarci_hmmer",
            )
            _time_block(
                f"AirrNARCI-nw       (ncpu={ncpu})",
                lambda: time_airrnarci(plain, ncpu, "profile_nw", restrict["airrnarci"]),
                repeats, r, "airrnarci_nw",
            )

        if HAS_AIRRNARCI and HAS_IGBLASTP:
            _time_block(
                f"AirrNARCI-igblastp (ncpu={ncpu}) [incl. germline]",
                lambda: time_airrnarci_igblastp(plain, ncpu, restrict["airrnarci"]),
                repeats, r, "airrnarci_igblastp",
            )

        if HAS_ANARCI:
            _time_block(
                f"ANARCI             (ncpu={ncpu})",
                lambda: time_anarci(named, ncpu, restrict["anarci"]),
                repeats, r, "anarci",
            )

        if HAS_ANARCII:
            _time_block(
                "ANARCI-II          (CPU)",
                lambda: time_anarcii(plain),
                repeats, r, "anarcii",
            )

        if HAS_IMMUNUM:
            chains = restrict["antpack_immunum"]
            _time_block(
                "immunum vectorized",
                lambda c=chains: time_immunum_polars(plain, c),
                repeats, r, "immunum_polars",
            )

        if HAS_ANTPACK:
            chains = restrict["antpack_immunum"]
            _time_block(
                "antpack batch",
                lambda c=chains: time_antpack_batch(plain, c),
                repeats, r, "antpack_batch",
            )

        results[count] = r

    return results


# ── Plotting ──────────────────────────────────────────────────────────────────

PALETTE = {
    "airrnarci_hmmer":    "#1565C0",
    "airrnarci_nw":       "#42A5F5",
    "airrnarci_igblastp": "#00695C",
    "anarci":             "#E65100",
    "anarcii":            "#7B1FA2",
    "immunum_polars":     "#2E7D32",
    "antpack_batch":      "#AD1457",
}

LABELS = {
    "airrnarci_hmmer":    "AirrNARCI\nHMMER",
    "airrnarci_nw":       "AirrNARCI\nNW",
    "airrnarci_igblastp": "AirrNARCI\nigblastp*",
    "anarci":             "ANARCI",
    "anarcii":            "ANARCI-II",
    "immunum_polars":     "immunum",
    "antpack_batch":      "antpack",
}

KEY_ORDER = [
    "anarci", "anarcii",
    "airrnarci_hmmer", "airrnarci_nw", "airrnarci_igblastp",
    "immunum_polars", "antpack_batch",
]


def plot_results(results, dataset, ncpu, repeats, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = sorted(results.keys())
    present = [k for k in KEY_ORDER if any(k in results[c] for c in counts)]

    fig, axes = plt.subplots(1, len(counts), figsize=(5 * len(counts), 6), sharey=False)
    if len(counts) == 1:
        axes = [axes]

    fig.suptitle(
        f"Numbering speed — {dataset} — IMGT  (parallel ncpu={ncpu}, n={repeats} repeats)\n"
        f"* igblastp includes germline assignment",
        fontsize=11, fontweight="bold", y=1.03,
    )

    for ax, count in zip(axes, counts):
        data_here = results[count]
        keys = [k for k in present if k in data_here]
        data = [data_here[k] for k in keys]
        colors = [PALETTE[k] for k in keys]
        labels = [LABELS[k] for k in keys]

        bp = ax.boxplot(
            data, patch_artist=True, widths=0.55,
            medianprops=dict(color="white", linewidth=2.5),
            whiskerprops=dict(linewidth=1.3),
            capprops=dict(linewidth=1.3),
            showfliers=False,
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.82)

        rng = np.random.default_rng(42)
        for i, (d, color) in enumerate(zip(data, colors), start=1):
            jitter = rng.uniform(-0.15, 0.15, len(d))
            ax.scatter(np.full(len(d), i) + jitter, d, color=color, s=35, zorder=3,
                       alpha=0.95, edgecolors="white", linewidths=0.6)

        ax.set_title(f"{count:,} sequences", fontsize=10, pad=6)
        ax.set_ylabel("Wall-clock time (s)" if ax is axes[0] else "")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlim(0.4, len(labels) + 0.6)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())

    plt.tight_layout()
    out = out_dir / f"speed_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS), metavar="DATASET",
                        help="Datasets to benchmark (default: all)")
    parser.add_argument("--counts", nargs="+", type=int,
                        default=[1_000, 5_000, 10_000, 50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=os.cpu_count())
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    out_dir = args.outdir
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print(f"{'='*60}")
        print(f"Loading sequences...", flush=True)
        all_seqs = load_all_sequences(dataset)
        print(f"  {len(all_seqs):,} sequences available")
        print(f"  ncpu={args.ncpu}, counts={args.counts}, repeats={args.repeats}\n")

        results = run_benchmarks(dataset, all_seqs, args.counts, args.repeats, args.ncpu)

        json_path = out_dir / f"speed_{dataset}.json"
        with open(json_path, "w") as fh:
            json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
        print(f"\nData → {json_path}")

        plot_results(results, dataset, args.ncpu, args.repeats, out_dir)


if __name__ == "__main__":
    main()
