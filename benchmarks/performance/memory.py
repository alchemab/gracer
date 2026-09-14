"""
Peak RSS memory benchmark coordinator — each tool runs in an isolated subprocess.

Each subprocess starts with a clean memory baseline, eliminating GC carry-over
between tools that caused noisy measurements.

Every tool is sampled over its whole process tree (see ``utils.peak_rss_mb``).
Parent-only sampling used to be the default for everything except anarci,
which made the comparison meaningless: gracer runs its work in a spawned
multiprocessing.Pool, so it was reported at 2-5 MB when the real figure is
near 2 GB.

Usage (from benchmarks/performance/):
    python memory.py
    python memory.py --datasets oas_heavy --counts 1000 5000 10000 50000 100000
    python memory.py --exclude-tools anarci --ncpu 8
    python memory.py --tools gracer_hmmer gracer_nw --repeats 3

``--repeats`` records the median of N runs per point rather than a single
measurement. gracer's peak depends on how many pool workers happen to be
concurrently active, so a point measured while the machine is busy reads
low; a single run of the multiprocessing tools is not reproducible enough
to quote on its own.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results"
TOOLS_DIR = Path(__file__).parent / "tools"

# ── Styling ───────────────────────────────────────────────────────────────────

PALETTE = {
    "gracer_hmmer":   "#1565C0",
    "gracer_nw":      "#42A5F5",
    "immunum_polars": "#2E7D32",
    "antpack_batch":  "#AD1457",
    "anarci":         "#616161",
    "anarci_1cpu":    "#BDBDBD",
}

DISPLAY_LABELS = {
    "gracer_hmmer":   "GRACER HMMER",
    "gracer_nw":      "GRACER NW",
    "immunum_polars": "immunum",
    "antpack_batch":  "antpack",
    "anarci":         "ANARCI (ncpu=10)",
    "anarci_1cpu":    "ANARCI (ncpu=1)",
}

KEY_ORDER = [
    "gracer_hmmer", "gracer_nw", "antpack_batch", "immunum_polars",
    "anarci", "anarci_1cpu",
]

# ── Tool definitions ──────────────────────────────────────────────────────────

# Each entry: (tool_name, script_path, extra_args). extra_args is appended
# after the coordinator's ``--dataset/--n/--ncpu``, so an argparse override
# like ``--ncpu 1`` wins for that variant (last write of a `store` action).
_TOOL_SPECS: list[tuple[str, Path, list[str]]] = [
    # The unsuffixed gracer entries measure stream(); the _number / _annotate
    # variants are opt-in (they are the same pipeline with different result
    # handling, so running all six by default would triple the sweep).
    ("gracer_hmmer",   TOOLS_DIR / "bench_gracer_memory.py",   ["--backend", "hmmer"]),
    ("gracer_nw",      TOOLS_DIR / "bench_gracer_memory.py",   ["--backend", "nw"]),
    ("gracer_hmmer_number",   TOOLS_DIR / "bench_gracer_memory.py",
     ["--backend", "hmmer", "--api", "number"]),
    ("gracer_nw_number",      TOOLS_DIR / "bench_gracer_memory.py",
     ["--backend", "nw", "--api", "number"]),
    ("gracer_hmmer_annotate", TOOLS_DIR / "bench_gracer_memory.py",
     ["--backend", "hmmer", "--api", "annotate"]),
    ("gracer_nw_annotate",    TOOLS_DIR / "bench_gracer_memory.py",
     ["--backend", "nw", "--api", "annotate"]),
    ("antpack_batch",  TOOLS_DIR / "bench_antpack_memory.py",  []),
    ("immunum_polars", TOOLS_DIR / "bench_immunum_memory.py",  []),
    ("anarci",         TOOLS_DIR / "bench_anarci_memory.py",   []),
    ("anarci_1cpu",    TOOLS_DIR / "bench_anarci_memory.py",   ["--ncpu", "1", "--label", "anarci_1cpu"]),
]


# ── Subprocess runner ─────────────────────────────────────────────────────────

def run_tool_subprocess(
    script: Path,
    dataset: str,
    n: int,
    ncpu: int,
    extra_args: list[str],
) -> dict | None:
    """Spawn script in a fresh interpreter, return parsed JSON dict or None on error."""
    cmd = [
        sys.executable, str(script),
        "--dataset", dataset,
        "--n", str(n),
        "--ncpu", str(ncpu),
        *extra_args,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        print(f"FAILED (subprocess error: {exc})", flush=True)
        return None

    if result.returncode != 0:
        stderr_snippet = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "(no stderr)"
        print(f"FAILED (exit {result.returncode}: {stderr_snippet})", flush=True)
        return None

    stdout = result.stdout.strip()
    if not stdout:
        print("FAILED (empty stdout)", flush=True)
        return None

    # Find the last line that looks like JSON (subprocess may print warnings earlier)
    json_line = None
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            json_line = line
            break

    if json_line is None:
        print(f"FAILED (no JSON in output: {stdout!r})", flush=True)
        return None

    try:
        data = json.loads(json_line)
    except json.JSONDecodeError as exc:
        print(f"FAILED (JSON parse error: {exc})", flush=True)
        return None

    if "error" in data:
        print(f"SKIPPED ({data['error']})", flush=True)
        return None

    return data


# ── Benchmark coordinator ─────────────────────────────────────────────────────

def run_memory_benchmark(
    dataset: str,
    counts: list[int],
    ncpu: int,
    exclude_tools: set[str],
    repeats: int = 1,
) -> pd.DataFrame:
    rows = []

    specs = [(name, script, extra) for name, script, extra in _TOOL_SPECS
             if name not in exclude_tools]

    for n in counts:
        print(f"\n── N = {n:,} ─────────────────────────────────")
        for tool_name, script, extra_args in specs:
            label = f"{tool_name} (N={n:,})"
            print(f"  {label:<35}  ", end="", flush=True)
            mems: list[float] = []
            secs: list[float] = []
            for _ in range(repeats):
                data = run_tool_subprocess(script, dataset, n, ncpu, extra_args)
                if data is None:
                    break
                mems.append(data["peak_mb"])
                secs.append(data["elapsed_s"])
            if not mems:
                continue
            mem = statistics.median(mems)
            elapsed = statistics.median(secs)
            if repeats > 1:
                spread = max(mems) - min(mems)
                print(f"{mem:7.1f} MB  {elapsed:.1f}s   "
                      f"(median of {len(mems)}, spread {spread:.0f} MB)", flush=True)
            else:
                print(f"{mem:7.1f} MB  {elapsed:.1f}s", flush=True)
            rows.append({
                "tool": tool_name,
                "dataset": dataset,
                "n": n,
                "peak_mb": mem,
                "elapsed_s": elapsed,
                "repeats": len(mems),
                "spread_mb": max(mems) - min(mems),
            })

    return pd.DataFrame(rows)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(df: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    present = [k for k in KEY_ORDER if k in df["tool"].values]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    handles = []

    for ax, (y_col, ylabel, panel, title) in zip(axes, [
        ("peak_mb", "Peak RSS delta (MB)", "a", "Peak memory usage"),
        ("peak_mb", "MB per 1k sequences", "b", "Memory efficiency"),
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
        # Panel letters rather than a figure title: this goes into the paper,
        # where the caption names the dataset and refers to (a) and (b). The
        # dataset stays identifiable here through the output filename.
        ax.set_title(f"{panel}) {title}", loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)

    fig.legend(
        handles=handles,
        labels=[DISPLAY_LABELS.get(t, t) for t in present],
        loc="center right",
        bbox_to_anchor=(1.15, 0.5),
        fontsize=8,
        frameon=True,
    )
    plt.tight_layout()
    out = out_dir / f"memory_{dataset}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot → {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    all_tool_names = [name for name, _, _ in _TOOL_SPECS]
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--datasets", nargs="+", default=["oas_heavy"],
                        choices=list(DATASETS), metavar="DATASET")
    parser.add_argument("--counts", nargs="+", type=int,
                        default=[1_000, 5_000, 10_000, 50_000, 100_000], metavar="N")
    parser.add_argument("--ncpu", type=int, default=10)
    parser.add_argument("--exclude-tools", nargs="+", default=[],
                        choices=all_tool_names, metavar="TOOL",
                        help="Tools to skip (e.g. --exclude-tools antpack_batch)")
    parser.add_argument("--tools", nargs="+", default=None,
                        choices=all_tool_names, metavar="TOOL",
                        help="Run only these tools (default: everything except the "
                             "gracer _number/_annotate API variants)")
    parser.add_argument("--repeats", type=int, default=1, metavar="N",
                        help="Run each point N times and record the median "
                             "(recommended: 3 for the gracer/anarci pool tools)")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.tools:
        exclude = {n for n in all_tool_names if n not in set(args.tools)}
    else:
        exclude = {n for n in all_tool_names
                   if n.endswith(("_number", "_annotate"))}
    exclude |= set(args.exclude_tools)
    all_frames = []

    for dataset in args.datasets:
        print(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        print(f"  ncpu={args.ncpu}, counts={args.counts}")

        df = run_memory_benchmark(dataset, args.counts, args.ncpu, exclude,
                                  repeats=args.repeats)
        if df.empty:
            print("  No results collected for this dataset.")
            continue
        all_frames.append(df)

    if not all_frames:
        print("\nNo results to save.")
        return

    combined = pd.concat(all_frames, ignore_index=True)
    csv_path = args.outdir / "memory_all.csv"
    # Merge with whatever is already recorded: a run that sweeps new counts, or
    # only some tools, should add to the table rather than silently drop every
    # measurement it did not repeat (anarci at 100k alone costs ~17 minutes).
    if csv_path.exists():
        previous = pd.read_csv(csv_path)
        combined = (
            pd.concat([previous, combined], ignore_index=True)
            .drop_duplicates(subset=["tool", "dataset", "n"], keep="last")
            .sort_values(["dataset", "n", "tool"])
            .reset_index(drop=True)
        )
    combined.to_csv(csv_path, index=False)
    print(f"\nCSV → {csv_path}")

    # Plot from the merged table, not just this run, so a sweep that fills in a
    # few counts still produces a figure covering the whole recorded series.
    for dataset in args.datasets:
        sub = combined[combined["dataset"] == dataset]
        if not sub.empty:
            plot_results(sub, dataset, args.outdir)


if __name__ == "__main__":
    main()
