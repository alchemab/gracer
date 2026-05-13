"""
Peak RSS memory benchmark during numbering across tools and datasets.

Monitors RSS in a background thread (50 ms sampling) and reports:
  - peak delta (MB) = peak RSS during call minus baseline before call
  - MB per 1k sequences

Tools: AirrNARCI-hmmer, AirrNARCI-NW, AirrNARCI-igblastp, ANARCI, ANARCI-II,
       immunum (vectorized), antpack (batch)

Usage (from benchmarks/):
    conda run -n better_anarci python performance/memory.py
    conda run -n better_anarci python performance/memory.py --datasets therasabdab --n 100
"""
from __future__ import annotations

import argparse
import shutil
import sys
import threading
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
import numpy as np
import pandas as pd
import psutil

RESULTS_DIR = Path(__file__).parent / "results"

# ── Tool availability ─────────────────────────────────────────────────────────

try:
    from airrnarci import run_airrnarci as _run_airrnarci, stream_airrnarci as _stream_airrnarci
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
    _anarcii_model = _Anarcii(seq_type="antibody")
    HAS_ANARCII = True
except ImportError:
    _anarcii_model = None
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

# ── RSS monitor ───────────────────────────────────────────────────────────────

def peak_rss_mb(fn, *args, interval: float = 0.05) -> tuple[float, float]:
    """Run fn(*args), return (peak_delta_mb, wall_seconds). Samples RSS every interval s."""
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    samples = [baseline]
    stop = threading.Event()

    def _sample():
        while not stop.is_set():
            try:
                samples.append(proc.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            time.sleep(interval)

    t = threading.Thread(target=_sample, daemon=True)
    t.start()
    t0 = time.perf_counter()
    fn(*args)
    elapsed = time.perf_counter() - t0
    stop.set()
    t.join()
    return (max(samples) - baseline) / 1024**2, elapsed


# ── Per-tool run functions ────────────────────────────────────────────────────

def _run_stream_airrnarci(seqs, ncpu, backend, restrict):
    for _ in _stream_airrnarci(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                                restrict=restrict, species=["Homo sapiens"]):
        pass


def _run_stream_igblastp(seqs, ncpu, restrict):
    for _ in _stream_airrnarci(seqs, igblastp=True, ncpu=ncpu,
                                restrict=restrict, species=["Homo sapiens"]):
        pass


def _run_anarci(named, ncpu, allow):
    with silence_fd(1):
        _anarci_run(named, scheme=SCHEME, output=False, ncpu=ncpu,
                    allow=allow or None, allowed_species=["human"])


def _run_anarcii(seqs):
    _anarcii_model.number(seqs)


def _run_immunum_polars(seqs, chains):
    df = _pl.DataFrame({"sequence": seqs})
    df.with_columns(_imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n"))


def _run_antpack_batch(seqs, chains):
    sc = _SCA(chains, scheme=SCHEME)
    sc.analyze_seqs(seqs)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_memory_benchmark(dataset, all_seqs, counts, ncpu):
    restrict = chain_restrict(dataset)
    rows = []

    for n in counts:
        if n > len(all_seqs):
            print(f"  Skipping {n:,} — only {len(all_seqs):,} available")
            continue
        plain, named = sample_sequences(all_seqs, n)
        print(f"\n── N = {n:,} ─────────────────────────────────")

        tasks = []
        if HAS_AIRRNARCI:
            tasks += [
                ("airrnarci_hmmer", lambda s=plain, r=restrict["airrnarci"]: _run_stream_airrnarci(s, ncpu, "hmmer", r)),
                ("airrnarci_nw",    lambda s=plain, r=restrict["airrnarci"]: _run_stream_airrnarci(s, ncpu, "profile_nw", r)),
            ]
        if HAS_AIRRNARCI and HAS_IGBLASTP:
            tasks.append(
                ("airrnarci_igblastp", lambda s=plain, r=restrict["airrnarci"]: _run_stream_igblastp(s, ncpu, r))
            )
        if HAS_ANARCI:
            tasks.append(
                ("anarci", lambda nm=named, r=restrict["anarci"]: _run_anarci(nm, ncpu, r))
            )
        if HAS_ANARCII:
            tasks.append(("anarcii", lambda s=plain: _run_anarcii(s)))
        if HAS_IMMUNUM:
            chains = restrict["antpack_immunum"]
            tasks.append(("immunum_polars", lambda s=plain, c=chains: _run_immunum_polars(s, c)))
        if HAS_ANTPACK:
            chains = restrict["antpack_immunum"]
            tasks.append(("antpack_batch", lambda s=plain, c=chains: _run_antpack_batch(s, c)))

        for label, fn in tasks:
            print(f"  {label:<25}  ", end="", flush=True)
            try:
                mem, t = peak_rss_mb(fn)
            except Exception as exc:
                print(f"SKIPPED ({exc.__class__.__name__}: {exc})", flush=True)
                continue
            print(f"{mem:7.1f} MB  {t:.2f}s", flush=True)
            rows.append({"tool": label, "dataset": dataset, "n": n, "peak_mb": mem, "elapsed_s": t})

    return pd.DataFrame(rows)


PALETTE = {
    "airrnarci_hmmer":    "#1565C0",
    "airrnarci_nw":       "#42A5F5",
    "airrnarci_igblastp": "#00695C",
    "anarci":             "#E65100",
    "anarcii":            "#7B1FA2",
    "immunum_polars":     "#2E7D32",
    "antpack_batch":      "#AD1457",
}

DISPLAY_LABELS = {
    "airrnarci_hmmer":    "AirrNARCI HMMER",
    "airrnarci_nw":       "AirrNARCI NW",
    "airrnarci_igblastp": "AirrNARCI igblastp*",
    "anarci":             "ANARCI",
    "anarcii":            "ANARCI-II",
    "immunum_polars":     "immunum",
    "antpack_batch":      "antpack",
}

KEY_ORDER = ["anarci", "anarcii", "airrnarci_hmmer", "airrnarci_nw",
             "airrnarci_igblastp", "immunum_polars", "antpack_batch"]


def plot_results(df, dataset, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    present = [k for k in KEY_ORDER if k in df["tool"].values]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    handles = []

    for ax, (y_col, ylabel, title) in zip(axes, [
        ("peak_mb", "Peak RSS delta (MB)", "Peak memory usage"),
        ("peak_mb", "MB per 1k sequences", "Memory efficiency"),
    ]):
        for tool in present:
            sub = df[df["tool"] == tool].sort_values("n")
            y = sub[y_col].clip(lower=0.01)
            if ax is axes[1]:
                y = y / (sub["n"] / 1000)
            line, = ax.plot(
                sub["n"], y, marker="o",
                label=DISPLAY_LABELS.get(tool, tool),
                color=PALETTE.get(tool, "grey"),
            )
            if ax is axes[0]:
                handles.append(line)
        ax.set_xlabel("Sequences (N)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"Memory benchmark — {dataset}  (* igblastp includes germline assignment)",
        fontsize=11,
    )
    fig.legend(handles=handles, labels=[DISPLAY_LABELS.get(t, t) for t in present],
               loc="center right", bbox_to_anchor=(1.15, 0.5), fontsize=8, frameon=True)
    plt.tight_layout()
    out = out_dir / f"memory_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--counts", nargs="+", type=int,
                        default=[1_000, 5_000, 10_000, 50_000], metavar="N")
    parser.add_argument("--ncpu", type=int, default=10)
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    all_frames = []

    for dataset in args.datasets:
        print(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        all_seqs = load_all_sequences(dataset)
        print(f"  {len(all_seqs):,} sequences available, ncpu={args.ncpu}")

        df = run_memory_benchmark(dataset, all_seqs, args.counts, args.ncpu)
        all_frames.append(df)
        plot_results(df, dataset, args.outdir)

    combined = pd.concat(all_frames, ignore_index=True)
    csv_path = args.outdir / "memory_all.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\nCSV → {csv_path}")


if __name__ == "__main__":
    main()
