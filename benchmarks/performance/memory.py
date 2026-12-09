"""
Peak memory benchmark coordinator — each tool runs in an isolated subprocess.

Each subprocess starts with a clean memory baseline, eliminating GC carry-over
between tools that caused noisy measurements.

Every tool is sampled over its whole process tree by a separate sampler
process (see ``utils.peak_memory_mb``). ``peak_mb`` is the absolute peak
physical footprint of the process tree, which counts compressed and
swapped-out pages: the interpreter, the tool's imports and its warmed-up
database or model, plus what the run itself allocates. That run-time part is
``delta_mb``, the rise over ``baseline_mb``, the footprint when sampling began.
The summed RSS delta is kept in ``peak_rss_mb`` for comparison. The ``metric``
column says what ``peak_mb`` holds: ``footprint_abs`` the absolute peak,
``footprint`` (older rows) the delta alone, ``rss`` (oldest rows) the RSS
delta. Only the newest kind present is plotted, so two never share a curve.

Usage (from the repository root; ``python benchmarks/performance/memory.py``
takes the same arguments):
    python -m benchmarks.performance memory
    python -m benchmarks.performance memory --datasets oas_heavy --counts 1000 5000 10000 50000 100000
    python -m benchmarks.performance memory --exclude-tools anarci --ncpu 8
    python -m benchmarks.performance memory --tools gracer_hmmer gracer_nw --repeats 3

``--repeats`` records the median of N runs per point rather than a single
measurement. gracer's peak depends on how many pool workers happen to be
concurrently active, so a point measured while the machine is busy reads
low; a single run of the multiprocessing tools is not reproducible enough
to quote on its own.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import matplotlib
from utils import DATASETS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from plot import PALETTE, colours_for, label_for, ordered_keys, style_for

RESULTS_DIR = Path(__file__).parent / "results"
TOOLS_DIR = Path(__file__).parent / "tools"

# Legend order. Colours and labels are shared with the speed plots (plot.py);
# tools not listed here, such as the opt-in _number/_annotate variants, are
# appended rather than dropped.
LEGEND_ORDER = [
    "gracer_hmmer",
    "gracer_nw",
    "antpack_batch",
    "immunum_polars",
    "immunum_polars_streaming",
    "anarci",
    "anarci_1cpu",
    "anarcii",
]

# ── Tool definitions ──────────────────────────────────────────────────────────

# Each entry: (tool_name, script_path, extra_args). extra_args is appended
# after the coordinator's ``--dataset/--n/--ncpu``, so an argparse override
# like ``--ncpu 1`` wins for that variant (last write of a `store` action).
_TOOL_SPECS: list[tuple[str, Path, list[str]]] = [
    # The unsuffixed gracer entries measure stream(); the _number / _annotate
    # variants are opt-in (they are the same pipeline with different result
    # handling, so running all six by default would triple the sweep).
    ("gracer_hmmer", TOOLS_DIR / "bench_gracer_memory.py", ["--backend", "hmmer"]),
    ("gracer_nw", TOOLS_DIR / "bench_gracer_memory.py", ["--backend", "nw"]),
    (
        "gracer_hmmer_number",
        TOOLS_DIR / "bench_gracer_memory.py",
        ["--backend", "hmmer", "--api", "number"],
    ),
    (
        "gracer_nw_number",
        TOOLS_DIR / "bench_gracer_memory.py",
        ["--backend", "nw", "--api", "number"],
    ),
    (
        "gracer_hmmer_annotate",
        TOOLS_DIR / "bench_gracer_memory.py",
        ["--backend", "hmmer", "--api", "annotate"],
    ),
    (
        "gracer_nw_annotate",
        TOOLS_DIR / "bench_gracer_memory.py",
        ["--backend", "nw", "--api", "annotate"],
    ),
    ("antpack_batch", TOOLS_DIR / "bench_antpack_memory.py", []),
    # Opt-in: AntPack's command-line --offline mode, which reads the FASTA one
    # record at a time; single-threaded, so slow at large N.
    ("antpack_cli", TOOLS_DIR / "bench_antpack_cli_memory.py", []),
    ("immunum_polars", TOOLS_DIR / "bench_immunum_memory.py", []),
    # Same plugin on Polars' streaming engine (scan -> number -> sink), the
    # route immunum's Polars guide recommends for large inputs. It writes its
    # output, so it pairs with gracer's annotate; see the tool's docstring.
    ("immunum_polars_streaming", TOOLS_DIR / "bench_immunum_streaming_memory.py", []),
    ("anarci", TOOLS_DIR / "bench_anarci_memory.py", []),
    (
        "anarci_1cpu",
        TOOLS_DIR / "bench_anarci_memory.py",
        ["--ncpu", "1", "--label", "anarci_1cpu"],
    ),
    # Opt-in: ANARCII on CPU numbers ~38 seq/s, so 50,000 sequences take ~20 min.
    ("anarcii", TOOLS_DIR / "bench_anarcii_memory.py", []),
]


# ── Subprocess runner ─────────────────────────────────────────────────────────


def run_tool_subprocess(
    script: Path,
    dataset: str,
    n: int,
    ncpu: int,
    extra_args: list[str],
) -> dict | None:
    """Spawn script in a fresh interpreter and return its parsed JSON dict:
    the measurement, ``{"error": ...}`` when the script skipped (its package
    is not installed), or None when it failed."""
    cmd = [
        sys.executable,
        str(script),
        "--dataset",
        dataset,
        "--n",
        str(n),
        "--ncpu",
        str(ncpu),
        *extra_args,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        print(f"FAILED (subprocess error: {exc})", flush=True)
        return None

    stdout = result.stdout.strip()
    # The last line that looks like JSON (the script may print warnings first).
    json_line = next(
        (line.strip() for line in reversed(stdout.splitlines()) if line.strip().startswith("{")),
        None,
    )
    data, parse_error = None, None
    if json_line is not None:
        try:
            data = json.loads(json_line)
        except json.JSONDecodeError as exc:
            parse_error = exc

    # Checked before the exit code: a script whose package is missing reports
    # {"error": ...} and exits 1, which used to read "FAILED (no stderr)".
    if isinstance(data, dict) and "error" in data:
        print(f"SKIPPED ({data['error']})", flush=True)
        return data

    if result.returncode != 0:
        stderr_snippet = (
            result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "(no stderr)"
        )
        print(f"FAILED (exit {result.returncode}: {stderr_snippet})", flush=True)
        return None

    if not stdout:
        print("FAILED (empty stdout)", flush=True)
        return None
    if json_line is None:
        print(f"FAILED (no JSON in output: {stdout!r})", flush=True)
        return None
    if data is None:
        print(f"FAILED (JSON parse error: {parse_error})", flush=True)
        return None

    return data


# ── Benchmark coordinator ─────────────────────────────────────────────────────


def run_memory_benchmark(
    dataset: str,
    counts: list[int],
    ncpu: int,
    exclude_tools: set[str],
    repeats: int = 1,
    failed: list[tuple[str, str, int, str]] | None = None,
    skipped: list[tuple[str, str, int, str]] | None = None,
) -> pd.DataFrame:
    """One row per (tool, N) measured. A point some repeat of which failed is
    appended to ``failed`` and a point the tool skipped to ``skipped``, as
    ``(tool, dataset, n, why)``; a point with fewer repeats than asked for is
    still recorded, with its ``repeats``."""
    failed = [] if failed is None else failed
    skipped = [] if skipped is None else skipped
    rows = []

    specs = [
        (name, script, extra) for name, script, extra in _TOOL_SPECS if name not in exclude_tools
    ]

    for n in counts:
        print(f"\n── N = {n:,} ─────────────────────────────────")
        for tool_name, script, extra_args in specs:
            label = f"{tool_name} (N={n:,})"
            print(f"  {label:<35}  ", end="", flush=True)
            mems: list[float] = []
            deltas: list[float] = []
            bases: list[float] = []
            rsss: list[float] = []
            secs: list[float] = []
            for i in range(repeats):
                data = run_tool_subprocess(script, dataset, n, ncpu, extra_args)
                if data is None:
                    failed.append((tool_name, dataset, n, f"repeat {i + 1} of {repeats} failed"))
                    break
                if "error" in data:
                    skipped.append((tool_name, dataset, n, data["error"]))
                    break
                mems.append(data["peak_mb"] + data["baseline_mb"])
                deltas.append(data["peak_mb"])
                bases.append(data["baseline_mb"])
                rsss.append(data["peak_rss_mb"])
                secs.append(data["elapsed_s"])
            if not mems:
                continue
            mem = statistics.median(mems)
            elapsed = statistics.median(secs)
            if repeats > 1:
                spread = max(mems) - min(mems)
                print(
                    f"{mem:7.1f} MB  {elapsed:.1f}s   "
                    f"(median of {len(mems)}, spread {spread:.0f} MB)",
                    flush=True,
                )
            else:
                print(f"{mem:7.1f} MB  {elapsed:.1f}s", flush=True)
            rows.append(
                {
                    "tool": tool_name,
                    "dataset": dataset,
                    "n": n,
                    "peak_mb": mem,
                    "delta_mb": statistics.median(deltas),
                    "baseline_mb": statistics.median(bases),
                    "peak_rss_mb": statistics.median(rsss),
                    "metric": "footprint_abs",
                    "elapsed_s": elapsed,
                    "repeats": len(mems),
                    "spread_mb": max(mems) - min(mems),
                }
            )

    return pd.DataFrame(rows)


# ── Plotting ──────────────────────────────────────────────────────────────────


_PEAK_LABELS = {
    "footprint_abs": "Peak memory (MB)",
    "footprint": "Peak memory delta (MB)",
    "rss": "Peak RSS delta (MB)",
}


def plot_results(df: pd.DataFrame, dataset: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Base tools only: opt-in variants (e.g. *_annotate) track their base tool
    # closely and only crowd the figure; their numbers go in the tables.
    present = [t for t in ordered_keys(df["tool"].unique(), LEGEND_ORDER) if t in PALETTE]
    colour = colours_for(present)

    # Drawn at the size it is printed (a full text width in the paper), so the
    # font sizes below are the printed sizes; a larger canvas scaled down to
    # fit shrinks every label with it.
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), gridspec_kw={"wspace": 0.25})
    handles = []

    for ax, (y_col, ylabel, panel, title) in zip(
        axes,
        [
            ("peak_mb", _PEAK_LABELS[df["metric"].iloc[0]], "a", "Peak memory usage"),
            ("peak_mb", "MB per 1k sequences", "b", "Memory efficiency"),
        ],
    ):
        for tool in present:
            sub = df[df["tool"] == tool].sort_values("n")
            y = sub[y_col].clip(lower=0.01)
            if ax is axes[1]:
                y = y / (sub["n"] / 1000)
            style = style_for(tool)
            for key in ("linewidth", "markersize"):
                style[key] = style[key] * 0.5
            (line,) = ax.plot(
                sub["n"],
                y,
                label=label_for(tool).replace("\n", " "),
                color=colour[tool],
                **style,
            )
            if ax is axes[0]:
                handles.append(line)
        ax.set_xlabel("Sequences (N)", fontsize=7)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.tick_params(labelsize=6.5, pad=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Panel letters rather than a figure title: this goes into the paper,
        # where the caption names the dataset and refers to (a) and (b). The
        # dataset stays identifiable here through the output filename.
        ax.set_title(f"{panel}) {title}", loc="left", fontweight="bold", fontsize=7)
        ax.grid(True, alpha=0.3)

    # Inside panel b's empty lower left, so the panels keep the figure's
    # width and the legend stays smaller than the caption. The lower y limit
    # leaves room for every entry below the lines.
    axes[1].set_ylim(bottom=0.02)
    axes[1].legend(
        handles=handles,
        labels=[label_for(t).replace("\n", " ") for t in present],
        loc="lower left",
        fontsize=6,
        frameon=False,
        handlelength=2.2,
        labelspacing=0.3,
        borderaxespad=0.3,
    )
    out = out_dir / f"memory_{dataset}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    # Submission copy: OUP asks for TIFF at 1200 dpi for line art (350 for
    # colour). RGB, since matplotlib's own TIFF keeps the alpha channel.
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=1200, bbox_inches="tight")
    Image.open(buf).convert("RGB").save(
        out.with_suffix(".tif"), compression="tiff_lzw", dpi=(1200, 1200)
    )
    plt.close(fig)
    print(f"Plot → {out}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    all_tool_names = [name for name, _, _ in _TOOL_SPECS]
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["oas_heavy"], choices=list(DATASETS), metavar="DATASET"
    )
    parser.add_argument(
        "--counts",
        nargs="+",
        type=int,
        default=[1_000, 5_000, 10_000, 50_000, 100_000],
        metavar="N",
    )
    parser.add_argument("--ncpu", type=int, default=10)
    parser.add_argument(
        "--exclude-tools",
        nargs="+",
        default=[],
        choices=all_tool_names,
        metavar="TOOL",
        help="Tools to skip (e.g. --exclude-tools antpack_batch)",
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        default=None,
        choices=all_tool_names,
        metavar="TOOL",
        help="Run only these tools (default: everything except the "
        "gracer _number/_annotate API variants, antpack_cli and anarcii)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        metavar="N",
        help="Run each point N times and record the median "
        "(recommended: 3 for the gracer/anarci pool tools)",
    )
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.tools:
        exclude = {n for n in all_tool_names if n not in set(args.tools)}
    else:
        exclude = {
            n
            for n in all_tool_names
            if n.endswith(("_number", "_annotate")) or n in ("antpack_cli", "anarcii")
        }
    exclude |= set(args.exclude_tools)
    all_frames = []
    failed: list[tuple[str, str, int, str]] = []
    skipped: list[tuple[str, str, int, str]] = []

    for dataset in args.datasets:
        print(f"\n{'=' * 60}\nDataset: {dataset}\n{'=' * 60}")
        print(f"  ncpu={args.ncpu}, counts={args.counts}")

        df = run_memory_benchmark(
            dataset,
            args.counts,
            args.ncpu,
            exclude,
            repeats=args.repeats,
            failed=failed,
            skipped=skipped,
        )
        if df.empty:
            print("  No results collected for this dataset.")
            continue
        all_frames.append(df)

    csv_path = args.outdir / "memory_all.csv"
    # With nothing new, the table changes only if a failed point drops a row.
    if not all_frames and not (failed and csv_path.exists()):
        print("\nNo results to save.")
        _report_incomplete(failed, skipped)
        return

    combined = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    # Merge with whatever is already recorded: a run that sweeps new counts, or
    # only some tools, should add to the table rather than silently drop every
    # measurement it did not repeat (anarci at 100k alone costs ~17 minutes).
    if csv_path.exists():
        previous = pd.read_csv(csv_path)
        if "metric" not in previous:
            previous["metric"] = "rss"
        combined = (
            pd.concat([previous, combined], ignore_index=True)
            .drop_duplicates(subset=["tool", "dataset", "n"], keep="last")
            .sort_values(["dataset", "n", "tool"])
            .reset_index(drop=True)
        )
        combined = _drop_unmeasured(combined, failed, all_frames)
    combined.to_csv(csv_path, index=False)
    print(f"\nCSV → {csv_path}")

    # Plot from the merged table, not just this run, so a sweep that fills in a
    # few counts still produces a figure covering the whole recorded series.
    for dataset in args.datasets:
        sub = combined[combined["dataset"] == dataset]
        newest = next((m for m in _PEAK_LABELS if (sub["metric"] == m).any()), None)
        sub = sub[sub["metric"] == newest]
        if not sub.empty:
            plot_results(sub, dataset, args.outdir)
    _report_incomplete(failed, skipped)


def _drop_unmeasured(
    combined: pd.DataFrame, failed: list[tuple[str, str, int, str]], new: list[pd.DataFrame]
) -> pd.DataFrame:
    """``combined`` without the rows of points that failed in this run and got
    no new row: they would otherwise keep a figure from an earlier run, maybe
    of another revision, as if it had been measured now."""
    fresh = {
        key
        for frame in new
        for key in frame[["tool", "dataset", "n"]].itertuples(index=False, name=None)
    }
    stale = {(t, d, n) for t, d, n, _ in failed} - fresh
    if not stale:
        return combined
    keys = list(combined[["tool", "dataset", "n"]].itertuples(index=False, name=None))
    return combined[[k not in stale for k in keys]].reset_index(drop=True)


def _report_incomplete(
    failed: list[tuple[str, str, int, str]], skipped: list[tuple[str, str, int, str]]
) -> None:
    """List skipped and failed points; exit 1 if any point failed."""
    if skipped:
        print("\nSkipped (earlier rows for these points are kept):", file=sys.stderr)
        for tool, dataset, n, why in skipped:
            print(f"  {tool} {dataset} N={n:,}: {why}", file=sys.stderr)
    if failed:
        print("\nFailed (no earlier row is kept for a point with no new one):", file=sys.stderr)
        for tool, dataset, n, why in failed:
            print(f"  {tool} {dataset} N={n:,}: {why}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
