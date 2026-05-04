"""
Memory footprint benchmark: peak RSS during execution for each tool.

Monitors RSS in a background thread (50ms sampling) and reports:
  - peak delta (MB) = peak RSS during call - RSS before call
  - MB per 1k sequences
"""
import argparse
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil

BENCHMARK_DIR = Path(__file__).parent
OAS_FILE = BENCHMARK_DIR / "ERR220445_Heavy_Bulk.csv.gz"
AA_COLS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]
SCHEME = "imgt"
NCPU = 10

try:
    from airrnarci import stream_airrnarci
    HAS_AIRRNARCI = True
except ImportError:
    HAS_AIRRNARCI = False

try:
    from anarci import run_anarci as _anarci_run
    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False

try:
    import immunum as _immunum
    import immunum.polars as _imp
    import polars as _pl
    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False

try:
    from antpack import SingleChainAnnotator as _SingleChainAnnotator
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False

import contextlib, os
from multiprocessing import Pool

@contextlib.contextmanager
def _silence_fd(fd: int = 1):
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


# ── Memory monitor ────────────────────────────────────────────────────────────

def _peak_rss_mb(fn, *args, interval: float = 0.05) -> tuple[float, float]:
    """
    Run fn(*args), return (peak_delta_mb, wall_seconds).
    Samples RSS every `interval` seconds in a background thread.
    """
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
    peak_delta = (max(samples) - baseline) / 1024**2
    return peak_delta, elapsed


# ── Per-tool wrappers ─────────────────────────────────────────────────────────

def _run_stream_airrnarci_discard(seqs, ncpu):
    for _ in stream_airrnarci(seqs, scheme=SCHEME, ncpu=ncpu, restrict={"H"}, species=["Homo sapiens"]):
        pass

def _run_anarci(named, ncpu):
    with _silence_fd(1):
        _anarci_run(named, scheme=SCHEME, output=False, ncpu=ncpu, allow={"H"})

def _run_immunum_single(seqs):
    ann = _immunum.Annotator(chains=["H"], scheme=SCHEME)
    for seq in seqs:
        ann.number(seq)

def _run_immunum_polars(seqs):
    df = _pl.DataFrame({"sequence": seqs})
    df.with_columns(_imp.number(_pl.col("sequence"), chains=["H"], scheme=SCHEME).alias("numbered"))

def _run_antpack_batch(seqs):
    sc = _SingleChainAnnotator(["H"], scheme=SCHEME)
    sc.analyze_seqs(seqs)

_antpack_par_sc = None

def _antpack_par_init():
    global _antpack_par_sc
    _antpack_par_sc = _SingleChainAnnotator(["H"], scheme=SCHEME)

def _antpack_par_one(seq):
    return _antpack_par_sc.analyze_seq(seq)

def _run_antpack_parallel(seqs):
    with Pool(NCPU, initializer=_antpack_par_init) as pool:
        pool.map(_antpack_par_one, seqs)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", nargs="+", type=int, default=[1_000, 10_000, 100_000])
    parser.add_argument("--outdir", type=Path, default=BENCHMARK_DIR / "results_v2")
    parser.add_argument("--from-csv", type=Path, default=None, metavar="PATH",
                        help="Skip benchmarking; load existing CSV and regenerate plot")
    args = parser.parse_args()

    results_dir = args.outdir
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        results = pd.read_csv(args.from_csv)
    else:
        print("Loading OAS data...", flush=True)
        df = pd.read_csv(OAS_FILE, skiprows=1, usecols=AA_COLS).dropna()
        all_seqs = df[AA_COLS].apply("".join, axis=1).drop_duplicates().tolist()
        print(f"  {len(all_seqs):,} unique sequences\n", flush=True)

        counts = [c for c in args.counts if c <= len(all_seqs)]
        rows = []

        for n in counts:
            seqs = all_seqs[:n]
            named = [(str(i), s) for i, s in enumerate(seqs)]
            print(f"── N = {n:,} ─────────────────────────────────", flush=True)

            if HAS_AIRRNARCI:
                for ncpu, label in [(1, "stream_single"), (NCPU, "stream_parallel")]:
                    mem, t = _peak_rss_mb(_run_stream_airrnarci_discard, seqs, ncpu)
                    print(f"  {label:<25}  {mem:7.1f} MB  {t:.2f}s", flush=True)
                    rows.append({"tool": label, "n": n, "peak_mb": mem, "elapsed": t})

            if HAS_ANARCI:
                for ncpu, label in [(1, "anarci_single"), (NCPU, "anarci_parallel")]:
                    mem, t = _peak_rss_mb(_run_anarci, named, ncpu)
                    print(f"  {label:<25}  {mem:7.1f} MB  {t:.2f}s", flush=True)
                    rows.append({"tool": label, "n": n, "peak_mb": mem, "elapsed": t})

            if HAS_IMMUNUM:
                mem, t = _peak_rss_mb(_run_immunum_single, seqs)
                print(f"  {'immunum_single':<25}  {mem:7.1f} MB  {t:.2f}s", flush=True)
                rows.append({"tool": "immunum_single", "n": n, "peak_mb": mem, "elapsed": t})

                mem, t = _peak_rss_mb(_run_immunum_polars, seqs)
                print(f"  {'immunum_polars':<25}  {mem:7.1f} MB  {t:.2f}s", flush=True)
                rows.append({"tool": "immunum_polars", "n": n, "peak_mb": mem, "elapsed": t})

            if HAS_ANTPACK:
                mem, t = _peak_rss_mb(_run_antpack_batch, seqs)
                print(f"  {'antpack_batch':<25}  {mem:7.1f} MB  {t:.2f}s", flush=True)
                rows.append({"tool": "antpack_batch", "n": n, "peak_mb": mem, "elapsed": t})

                mem, t = _peak_rss_mb(_run_antpack_parallel, seqs)
                print(f"  {'antpack_parallel':<25}  {mem:7.1f} MB  {t:.2f}s", flush=True)
                rows.append({"tool": "antpack_parallel", "n": n, "peak_mb": mem, "elapsed": t})

            print(flush=True)

        results = pd.DataFrame(rows)
        results.to_csv(results_dir / "memory_benchmark.csv", index=False)

    # ── Plot ──────────────────────────────────────────────────────────────────
    key_order = [
        "anarci_single", "anarci_parallel",
        "stream_single", "stream_parallel",
        "immunum_single", "immunum_polars",
        "antpack_batch", "antpack_parallel",
    ]
    display_labels = {
        "anarci_single": "ANARCI",
        "anarci_parallel": "ANARCI parallel",
        "stream_single": "AirrNARCI",
        "stream_parallel": "AirrNARCI parallel",
        "immunum_single": "immunum",
        "immunum_polars": "immunum vectorized",
        "antpack_batch": "antpack",
        "antpack_parallel": "antpack parallel",
    }
    colors = {
        "anarci_single": "#E65100",
        "anarci_parallel": "#FFAB40",
        "stream_single": "#1565C0",
        "stream_parallel": "#42A5F5",
        "immunum_single": "#2E7D32",
        "immunum_polars": "#66BB6A",
        "antpack_batch": "#AD1457",
        "antpack_parallel": "#F06292",
    }
    linestyles = {k: ("-" if "single" in k or "polars" in k or k == "antpack_batch" else "--") for k in key_order}

    present = [k for k in key_order if k in results["tool"].values]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    handles = []
    for ax, y_col, ylabel in [
        (axes[0], "peak_mb", "Peak RSS delta (MB)"),
        (axes[1], "peak_mb", "MB per 1k sequences"),
    ]:
        for tool in present:
            sub = results[results["tool"] == tool].sort_values("n")
            y = sub[y_col].clip(lower=0.01)  # avoid log(0)
            if ax is axes[1]:
                y = y / (sub["n"] / 1000)
            line, = ax.plot(sub["n"], y, marker="o", label=display_labels.get(tool, tool),
                    color=colors.get(tool, "grey"),
                    linestyle=linestyles.get(tool, "-"))
            if ax is axes[0]:
                handles.append(line)
        ax.set_xlabel("Sequences (N)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Peak memory usage")
    axes[1].set_title("Memory efficiency (MB / 1k sequences)")

    fig.suptitle(f"Memory benchmark — {NCPU} CPUs (parallel), ncpu=1 (single)", fontsize=11)
    fig.legend(handles=handles, labels=[display_labels.get(t, t) for t in present],
               loc="center right", bbox_to_anchor=(1.15, 0.5), fontsize=8, frameon=True)
    plt.tight_layout()
    out = results_dir / "memory_benchmark.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {out}")
    print(f"CSV  saved → {results_dir / 'memory_benchmark.csv'}")
