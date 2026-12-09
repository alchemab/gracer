"""
Unified entry point for the performance benchmark suite.

Usage (from repo root):
    python -m benchmarks.performance speed
    python -m benchmarks.performance speed --counts 1000 5000 --dataset oas_heavy
    python -m benchmarks.performance germline --anarcii
    python -m benchmarks.performance memory --counts 1000 10000 50000
    python -m benchmarks.performance memory --datasets hiv_bulk_heavy --repeats 3
    python -m benchmarks.performance regions
    python -m benchmarks.performance profile --count 500
    python -m benchmarks.performance profile-workers --inputs oas_heavy:20000

Each speed/germline/regions subcommand runs the per-tool ``bench_*.py``
scripts in isolated Python subprocesses (so HMM databases, Numba JIT caches,
and worker pools don't leak between tools), then invokes the plotter.

``memory``, ``profile`` and ``profile-workers`` hand every argument after the
subcommand to ``memory.py`` / ``profile_pipeline.py`` / ``profile_workers.py``
unchanged, so their options are
exactly those scripts' options (``memory -h`` prints them). Re-declaring them
here is how ``--datasets``, ``--tools`` and ``--repeats`` once went missing.

Missing OAS files are auto-downloaded into ``benchmarks/data/`` on first use.
Delete files there to reclaim disk space.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import BENCH_NCPU, DATASETS, PERFORMANCE_RESULTS_DIR

HERE = Path(__file__).parent
TOOLS = HERE / "tools"

# ── Per-command tool specs ────────────────────────────────────────────────────

# (tool key for --exclude-tools, banner, script, extra script arguments). The
# key is what a caller names to skip a tool; skipping does not delete its
# result JSON, so the plot still redraws that tool from the last measurement.
_Spec = tuple[str, str, Path, tuple[str, ...]]
_SPEED_SPECS: list[_Spec] = [
    ("gracer", "GRACER", TOOLS / "bench_gracer.py", ()),
    ("anarci", "ANARCI", TOOLS / "bench_anarci.py", ()),
    ("antpack", "antpack", TOOLS / "bench_antpack.py", ()),
    ("immunum", "immunum", TOOLS / "bench_immunum.py", ()),
]

_GERMLINE_SPECS: list[_Spec] = [
    ("gracer", "GRACER germline", TOOLS / "bench_gracer_germline.py", ()),
    ("anarci", "ANARCI germline", TOOLS / "bench_anarci.py", ("--germline",)),
    ("antpack", "antpack germline", TOOLS / "bench_antpack.py", ("--germline",)),
]

_SPEED_TOOL_KEYS = ["gracer", "anarci", "antpack", "immunum", "anarcii"]


def _run_subprocess(cmd: list[str], banner: str) -> int:
    print(f"\n=== {banner} ===", flush=True)
    result = subprocess.run(cmd)
    return result.returncode


def _forwarded_bench_args(args: argparse.Namespace) -> list[str]:
    """Reproduce the shared bench CLI knobs on a downstream command line."""
    return [
        "--dataset",
        args.dataset,
        "--counts",
        *(str(c) for c in args.counts),
        "--repeats",
        str(args.repeats),
        "--ncpu",
        str(args.ncpu),
        "--outdir",
        str(args.outdir),
    ]


# ── speed / germline / regions ────────────────────────────────────────────────


def _run_tool_sweep(args: argparse.Namespace, specs: list[_Spec]) -> list[str]:
    """Run each tool's script; return the banners of those that failed. A
    failed script leaves its result JSON as it was, so the caller must not
    report success."""
    excluded = set(getattr(args, "exclude_tools", ()) or ())
    failed = []
    for key, banner, script, extra in specs:
        if key in excluded:
            print(f"\n=== {banner}: skipped (--exclude-tools) ===", flush=True)
            continue
        cmd = [sys.executable, str(script), *extra, *_forwarded_bench_args(args)]
        rc = _run_subprocess(cmd, banner)
        if rc != 0:
            print(f"  {banner}: exit {rc} — continuing", file=sys.stderr)
            failed.append(f"{banner} (exit {rc})")
    return failed


def _exit_if_failed(failed: list[str]) -> None:
    if failed:
        print("\nFailed; their result JSON was not updated:", file=sys.stderr)
        for banner in failed:
            print(f"  {banner}", file=sys.stderr)
        sys.exit(1)


def _replot(kind: str, args: argparse.Namespace) -> None:
    from plot import replot

    if not replot(kind, args.dataset, args.outdir, ncpu=args.ncpu):
        print(f"No {kind} result JSON found; skipping plot.", file=sys.stderr)


def cmd_speed(args: argparse.Namespace) -> None:
    specs = _SPEED_SPECS
    if args.anarcii:
        specs = specs + [("anarcii", "ANARCII", TOOLS / "bench_anarcii.py", ())]
    failed = _run_tool_sweep(args, specs)
    _replot("speed", args)
    _exit_if_failed(failed)


def cmd_germline(args: argparse.Namespace) -> None:
    failed = _run_tool_sweep(args, _GERMLINE_SPECS)
    _replot("germline", args)
    _exit_if_failed(failed)


def cmd_regions(args: argparse.Namespace) -> None:
    cmd = [sys.executable, str(TOOLS / "bench_regions.py"), *_forwarded_bench_args(args)]
    if args.anarcii:
        cmd.append("--anarcii")
    rc = _run_subprocess(cmd, "Region annotation benchmark")
    _replot("regions", args)
    _exit_if_failed([f"Region annotation benchmark (exit {rc})"] if rc else [])


# ── memory / profile — pass-through to their own scripts ─────────────────────

_PASSTHROUGH = {
    "memory": (HERE / "memory.py", "Peak-RSS memory benchmark"),
    "profile": (HERE / "profile_pipeline.py", "Pipeline profile"),
    "profile-workers": (HERE / "profile_workers.py", "Worker-level pipeline profile"),
}


# ── CLI ───────────────────────────────────────────────────────────────────────


def _add_bench_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    sp.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    sp.add_argument("--repeats", type=int, default=3)
    sp.add_argument("--ncpu", type=int, default=BENCH_NCPU)
    sp.add_argument("--outdir", type=Path, default=PERFORMANCE_RESULTS_DIR)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.performance",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, doc in [
        ("speed", "Numbering speed benchmark (GRACER / ANARCI / antpack / immunum)."),
        ("germline", "Germline assignment speed benchmark."),
        ("regions", "End-to-end region annotation benchmark."),
    ]:
        sp = sub.add_parser(name, help=doc, description=doc)
        _add_bench_args(sp)
        if name in ("speed", "regions"):
            sp.add_argument(
                "--anarcii", action="store_true", help="Include ANARCII (very slow on CPU)"
            )
        if name in ("speed", "germline"):
            # Not offered for `regions`: that command writes every tool into one
            # JSON in a single process, so there is no per-tool result to keep.
            sp.add_argument(
                "--exclude-tools",
                nargs="+",
                default=[],
                choices=_SPEED_TOOL_KEYS,
                metavar="TOOL",
                help="Tools to skip; their existing result JSON is "
                "still plotted (e.g. --exclude-tools anarci)",
            )

    for name, (script, doc) in _PASSTHROUGH.items():
        # add_help=False so -h reaches the script and prints its real options.
        sub.add_parser(name, help=f"{doc} (options: {script.name} -h).", add_help=False)

    return parser


def main() -> None:
    args, rest = _build_parser().parse_known_args()
    if args.cmd in _PASSTHROUGH:
        script, banner = _PASSTHROUGH[args.cmd]
        sys.exit(_run_subprocess([sys.executable, str(script), *rest], banner))
    if rest:
        _build_parser().error(f"unrecognized arguments: {' '.join(rest)}")
    {"speed": cmd_speed, "germline": cmd_germline, "regions": cmd_regions}[args.cmd](args)


if __name__ == "__main__":
    # Allow ``from plot import ...`` etc. when invoked as a script.
    sys.path.insert(0, str(HERE))
    main()
