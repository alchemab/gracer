"""
Germline assignment speed benchmark.

Compares the speed of V/J germline assignment across tools that support it:
  - GRACER-hmmer (HMM numbering + pyhmmer germline search)
  - GRACER-nw (profile NW numbering + pyhmmer germline search)
  - GRACER-igblastp (igblastp — numbering + germline in one step)
  - ANARCI (with assign_germline=True, species=human)
  - antpack (SingleChainAnnotator + VJGeneTool)

Species is fixed to human throughout.

Usage (from benchmarks/):
    conda run -n better_anarci python performance/germline_speed.py
    conda run -n better_anarci python performance/germline_speed.py --datasets therasabdab --counts 100 --repeats 1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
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
    from gracer import run_gracer as _run_gracer
    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

try:
    from anarci import run_anarci as _anarci_run
    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False
    print("WARNING: anarci not installed; skipping", file=sys.stderr)

HAS_IGBLASTP = shutil.which("igblastp") is not None
if not HAS_IGBLASTP:
    print("WARNING: igblastp not in PATH; skipping igblastp", file=sys.stderr)

try:
    from antpack import SingleChainAnnotator as _SCA, VJGeneTool as _VJGeneTool
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)

# ── Timing wrappers ───────────────────────────────────────────────────────────

def time_gracer_hmmer_germline(seqs, ncpu, restrict):
    t0 = time.perf_counter()
    _run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, backend="hmmer",
                   assign_germline=True, restrict=restrict or None,
                   species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_gracer_nw_germline(seqs, ncpu, restrict):
    t0 = time.perf_counter()
    _run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, backend="profile_nw",
                   assign_germline=True, restrict=restrict or None,
                   species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_gracer_igblastp(seqs, ncpu, restrict):
    t0 = time.perf_counter()
    _run_gracer(seqs, igblastp=True, ncpu=ncpu,
                   restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_anarci_germline(named, ncpu, allow):
    t0 = time.perf_counter()
    with silence_fd(1):
        _anarci_run(named, scheme=SCHEME, output=False, ncpu=ncpu,
                    assign_germline=True, allow=allow,
                    allowed_species=["human"])
    return time.perf_counter() - t0


def time_antpack_germline(seqs, chains):
    sc = _SCA(chains, scheme=SCHEME)
    vj = _VJGeneTool(scheme=SCHEME)
    t0 = time.perf_counter()
    alns = sc.analyze_seqs(seqs)
    for aln, seq in zip(alns, seqs):
        vj.assign_vj_genes(aln, seq, "human")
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

        if HAS_GRACER:
            _time_block(
                f"GRACER-hmmer+germline (ncpu={ncpu})",
                lambda: time_gracer_hmmer_germline(plain, ncpu, restrict["gracer"]),
                repeats, r, "gracer_hmmer_germline",
            )
            _time_block(
                f"GRACER-nw+germline    (ncpu={ncpu})",
                lambda: time_gracer_nw_germline(plain, ncpu, restrict["gracer"]),
                repeats, r, "gracer_nw_germline",
            )

        if HAS_GRACER and HAS_IGBLASTP:
            _time_block(
                f"GRACER-igblastp       (ncpu={ncpu})",
                lambda: time_gracer_igblastp(plain, ncpu, restrict["gracer"]),
                repeats, r, "gracer_igblastp",
            )

        if HAS_ANARCI:
            _time_block(
                f"ANARCI+germline          (ncpu={ncpu})",
                lambda: time_anarci_germline(named, ncpu, restrict["anarci"]),
                repeats, r, "anarci_germline",
            )

        if HAS_ANTPACK:
            chains = restrict["antpack_immunum"]
            _time_block(
                "antpack+germline",
                lambda c=chains: time_antpack_germline(plain, c),
                repeats, r, "antpack_germline",
            )

        results[count] = r

    return results


# ── Plotting ──────────────────────────────────────────────────────────────────

PALETTE = {
    "gracer_hmmer_germline": "#1565C0",
    "gracer_nw_germline":    "#42A5F5",
    "gracer_igblastp":       "#00695C",
    "anarci_germline":          "#E65100",
    "antpack_germline":         "#AD1457",
}

LABELS = {
    "gracer_hmmer_germline": "GRACER\nHMMER",
    "gracer_nw_germline":    "GRACER\nNW",
    "gracer_igblastp":       "GRACER\nigblastp",
    "anarci_germline":          "ANARCI",
    "antpack_germline":         "antpack",
}

KEY_ORDER = ["anarci_germline", "gracer_hmmer_germline", "gracer_nw_germline", "gracer_igblastp", "antpack_germline"]


def plot_results(results, dataset, ncpu, repeats, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = sorted(results.keys())
    present = [k for k in KEY_ORDER if any(k in results[c] for c in counts)]

    fig, axes = plt.subplots(1, len(counts), figsize=(4 * len(counts), 6), sharey=False)
    if len(counts) == 1:
        axes = [axes]

    fig.suptitle(
        f"Germline assignment speed — {dataset}  (ncpu={ncpu}, n={repeats} repeats)",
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
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlim(0.4, len(labels) + 0.6)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())

    plt.tight_layout()
    out = out_dir / f"germline_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["oas_heavy"],
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--counts", nargs="+", type=int,
                        default=[10_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=os.cpu_count())
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        print(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        all_seqs = load_all_sequences(dataset)
        print(f"  {len(all_seqs):,} sequences available")
        print(f"  ncpu={args.ncpu}, counts={args.counts}, repeats={args.repeats}\n")

        results = run_benchmarks(dataset, all_seqs, args.counts, args.repeats, args.ncpu)

        json_path = args.outdir / f"germline_{dataset}.json"
        with open(json_path, "w") as fh:
            json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
        print(f"\nData → {json_path}")

        plot_results(results, dataset, args.ncpu, args.repeats, args.outdir)


if __name__ == "__main__":
    main()
