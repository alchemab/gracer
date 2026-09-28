"""
Unified entry point for the performance benchmark suite.

Usage (from repo root):
    python -m benchmarks.performance speed
    python -m benchmarks.performance speed --counts 1000 5000 --dataset oas_heavy
    python -m benchmarks.performance germline --anarcii
    python -m benchmarks.performance memory --counts 1000 10000 50000
    python -m benchmarks.performance regions
    python -m benchmarks.performance profile --count 500

Each speed/germline/regions subcommand runs the per-tool ``bench_*.py``
scripts in isolated Python subprocesses (so HMM databases, Numba JIT caches,
and worker pools don't leak between tools), then invokes the plotter. The
memory subcommand delegates to ``memory.py`` for the same isolation reason.

Missing OAS files are auto-downloaded into ``benchmarks/data/`` on first use.
Delete files there to reclaim disk space.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, PERFORMANCE_RESULTS_DIR

HERE = Path(__file__).parent
TOOLS = HERE / "tools"

# ── Per-command tool specs ────────────────────────────────────────────────────

# (tool key for --exclude-tools, banner, script). The key is what a caller
# names to skip a tool; skipping does not delete its result JSON, so the plot
# still redraws that tool from the last measurement of it.
_SPEED_SPECS: list[tuple[str, str, Path]] = [
    ("gracer",  "GRACER",    TOOLS / "bench_gracer.py"),
    ("anarci",  "ANARCI",    TOOLS / "bench_anarci.py"),
    ("antpack", "antpack",   TOOLS / "bench_antpack.py"),
    ("immunum", "immunum",   TOOLS / "bench_immunum.py"),
]

_GERMLINE_SPECS: list[tuple[str, str, Path]] = [
    ("gracer",  "GRACER germline",  TOOLS / "bench_gracer_germline.py"),
    ("anarci",  "ANARCI germline",  TOOLS / "bench_anarci_germline.py"),
    ("antpack", "antpack germline", TOOLS / "bench_antpack_germline.py"),
]

_SPEED_TOOL_KEYS = ["gracer", "anarci", "antpack", "immunum", "anarcii"]


def _run_subprocess(cmd: list[str], banner: str) -> int:
    print(f"\n=== {banner} ===", flush=True)
    result = subprocess.run(cmd)
    return result.returncode


def _forwarded_bench_args(args: argparse.Namespace, *, ncpu: bool = True) -> list[str]:
    """Reproduce the shared bench CLI knobs on a downstream command line."""
    out = [
        "--dataset", args.dataset,
        "--counts", *(str(c) for c in args.counts),
        "--repeats", str(args.repeats),
        "--outdir", str(args.outdir),
    ]
    if ncpu:
        out += ["--ncpu", str(args.ncpu)]
    return out


# ── speed / germline / regions ────────────────────────────────────────────────

def _run_tool_sweep(
    args: argparse.Namespace,
    specs: list[tuple[str, str, Path]],
    *,
    per_tool_extra: dict[Path, list[str]] | None = None,
) -> None:
    per_tool_extra = per_tool_extra or {}
    excluded = set(getattr(args, "exclude_tools", ()) or ())
    for key, banner, script in specs:
        if key in excluded:
            print(f"\n=== {banner}: skipped (--exclude-tools) ===", flush=True)
            continue
        cmd = [sys.executable, str(script), *_forwarded_bench_args(args)]
        cmd += per_tool_extra.get(script, [])
        rc = _run_subprocess(cmd, banner)
        if rc != 0:
            print(f"  {banner}: exit {rc} — continuing", file=sys.stderr)


def cmd_speed(args: argparse.Namespace) -> None:
    per_tool_extra = {}
    if args.anarcii:
        per_tool_extra[TOOLS / "bench_anarcii.py"] = []
        specs = _SPEED_SPECS + [("anarcii", "ANARCII", TOOLS / "bench_anarcii.py")]
    else:
        specs = _SPEED_SPECS
    _run_tool_sweep(args, specs, per_tool_extra=per_tool_extra)

    from plot import load_results, plot_results
    results = load_results(args.dataset, args.outdir, germline=False)
    if results:
        plot_results(results, args.dataset, args.outdir, ncpu=args.ncpu, germline=False)
    else:
        print("No result JSON found; skipping plot.", file=sys.stderr)


def cmd_germline(args: argparse.Namespace) -> None:
    _run_tool_sweep(args, _GERMLINE_SPECS)

    from plot import load_results, plot_results
    results = load_results(args.dataset, args.outdir, germline=True)
    if results:
        plot_results(results, args.dataset, args.outdir, ncpu=args.ncpu, germline=True)
    else:
        print("No result JSON found; skipping plot.", file=sys.stderr)


def cmd_regions(args: argparse.Namespace) -> None:
    cmd = [sys.executable, str(TOOLS / "bench_regions.py"), *_forwarded_bench_args(args)]
    if args.anarcii:
        cmd.append("--anarcii")
    _run_subprocess(cmd, "Region annotation benchmark")

    from plot_regions import plot_results
    import json
    path = args.outdir / f"regions_{args.dataset}.json"
    if not path.exists():
        print(f"No results file at {path}; skipping plot.", file=sys.stderr)
        return
    with open(path) as fh:
        raw = json.load(fh)
    plot_results({int(k): v for k, v in raw.items()},
                 args.dataset, args.outdir, ncpu=args.ncpu)


# ── memory / profile — pass-through to existing coordinator modules ───────────

def cmd_memory(args: argparse.Namespace) -> None:
    cmd = [sys.executable, str(HERE / "memory.py"),
           "--datasets", args.dataset,
           "--counts", *(str(c) for c in args.counts),
           "--ncpu", str(args.ncpu),
           "--outdir", str(args.outdir)]
    if args.exclude_tools:
        cmd += ["--exclude-tools", *args.exclude_tools]
    _run_subprocess(cmd, "Peak-RSS memory benchmark")


def cmd_profile(args: argparse.Namespace) -> None:
    cmd = [sys.executable, str(HERE / "profile_pipeline.py"),
           "--dataset", args.dataset, "--count", str(args.count),
           "--ncpu", str(args.ncpu), "--repeats", str(args.repeats),
           "--backend", args.backend]
    if args.no_profile:
        cmd.append("--no-profile")
    if args.hmmer_only:
        cmd += ["--hmmer-only", "--ncpu-sweep", args.ncpu_sweep]
    _run_subprocess(cmd, "Pipeline profile")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _add_bench_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    sp.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    sp.add_argument("--repeats", type=int, default=3)
    sp.add_argument("--ncpu", type=int, default=10)
    sp.add_argument("--outdir", type=Path, default=PERFORMANCE_RESULTS_DIR)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.performance",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, doc in [
        ("speed",    "Numbering speed benchmark (GRACER / ANARCI / antpack / immunum)."),
        ("germline", "Germline assignment speed benchmark."),
        ("regions",  "End-to-end region annotation benchmark."),
    ]:
        sp = sub.add_parser(name, help=doc, description=doc)
        _add_bench_args(sp)
        if name in ("speed", "regions"):
            sp.add_argument("--anarcii", action="store_true",
                            help="Include ANARCII (very slow on CPU)")
        if name in ("speed", "germline"):
            # Not offered for `regions`: that command writes every tool into one
            # JSON in a single process, so there is no per-tool result to keep.
            sp.add_argument("--exclude-tools", nargs="+", default=[],
                            choices=_SPEED_TOOL_KEYS, metavar="TOOL",
                            help="Tools to skip; their existing result JSON is "
                                 "still plotted (e.g. --exclude-tools anarci)")

    sp = sub.add_parser("memory", help="Peak-RSS memory benchmark (subprocess-isolated per tool).")
    _add_bench_args(sp)
    sp.set_defaults(counts=[1_000, 5_000, 10_000, 50_000, 100_000])
    sp.add_argument("--exclude-tools", nargs="+", default=[], metavar="TOOL")

    sp = sub.add_parser("profile", help="cProfile + optional run_hmmer sweep on the pipeline.")
    sp.add_argument("--dataset", default="therasabdab",
                    choices=["oas_heavy", "paired", "therasabdab"])
    sp.add_argument("--count", type=int, default=500)
    sp.add_argument("--ncpu", type=int, default=1)
    sp.add_argument("--repeats", type=int, default=3)
    sp.add_argument("--backend", default="hmmer", choices=["hmmer", "nw"])
    sp.add_argument("--no-profile", action="store_true")
    sp.add_argument("--hmmer-only", action="store_true")
    sp.add_argument("--ncpu-sweep", default="1,4,8")

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    dispatch = {
        "speed":    cmd_speed,
        "germline": cmd_germline,
        "regions":  cmd_regions,
        "memory":   cmd_memory,
        "profile":  cmd_profile,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    # Allow ``from plot import ...`` etc. when invoked as a script.
    sys.path.insert(0, str(HERE))
    main()
