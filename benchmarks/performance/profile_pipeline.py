"""
Pipeline bottleneck profiler: where does wall time go?

Times ``number()`` on a sample, then runs it under cProfile and prints the
top-40 cumulative entries plus the pipeline functions in ``_TARGETS``.
``--hmmer-only`` instead times ``run_hmmer`` alone across an ncpu sweep.

cProfile sees only this process. Keep ``--ncpu 1`` (the default) so the whole
pipeline runs serially here; with a pool the workers' time is invisible.

Usage (from the repository root, with gracer installed editable):
    python -m benchmarks.performance profile
    python -m benchmarks.performance profile --dataset oas_heavy --count 1000
    python -m benchmarks.performance profile --hmmer-only --ncpu-sweep 1,4,8
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import DATASETS, chain_restrict, load_all_sequences, sample_sequences

from gracer import number
from gracer.numbering.hmm import run_hmmer

SCHEME = "imgt"

# Pipeline functions listed after the top 40, matched by exact name.
_TARGETS = (
    "number",
    "run_hmmer",
    "run_profile_nw",
    "scan_targets",
    "_select_domains",
    "_finish_queries",
    "number_sequences_from_alignment",
    "number_batch",
    "_batch_germline_assignment",
    "_score_d_genes",
)


def _profile_run(seqs, restrict, ncpu, label, backend="hmmer"):
    pr = cProfile.Profile()
    pr.enable()
    number(
        seqs, scheme=SCHEME, ncpu=ncpu, restrict=restrict, species=["Homo sapiens"], backend=backend
    )
    pr.disable()

    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    ps.print_stats(40)
    print(f"\n{'─' * 70}")
    print(f"  cProfile — {label}")
    print(f"{'─' * 70}")
    print(buf.getvalue())

    # A pstats row ends in "(<function name>)"; a substring match on the whole
    # line also caught every gracer/numbering/ path for "number".
    buf = io.StringIO()
    ps.stream = buf
    ps.print_stats(r"\((" + "|".join(_TARGETS) + r")\)$")
    print("\n  ── Target functions ──")
    print(buf.getvalue())

    return pr


def _time_run(seqs, restrict, ncpu, label, repeats=3, backend="hmmer"):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        number(
            seqs,
            scheme=SCHEME,
            ncpu=ncpu,
            restrict=restrict,
            species=["Homo sapiens"],
            backend=backend,
        )
        times.append(time.perf_counter() - t0)
    median = sorted(times)[len(times) // 2]
    print(f"  {label:<50}  median={median:.3f}s  runs={times}")
    return median


def _hmmer_only_sweep(seqs, repeats, ncpu_spec):
    """Time run_hmmer directly on the single-species / single-chain regime.

    Isolates the HMM step from the rest of the pipeline. Sweeps ncpu so the
    hmmsearch (few-HMM) vs hmmscan (many-HMM) branches in run_hmmer are both
    exercised — the branch flips when len(hmms) >= ncpu.
    """
    cpu_list = [int(x) for x in ncpu_spec.split(",") if x.strip()]
    named = [(f"seq{i}", s) for i, s in enumerate(seqs)]

    print(f"\n{'=' * 70}")
    print(f"  run_hmmer sweep  (n={len(seqs)}, species=Homo sapiens, restrict={{H}})")
    print(f"{'=' * 70}")

    # warm the HMM cache (first load reads the .hmm file)
    run_hmmer(named[: min(10, len(named))], ncpu=1, hmmer_species=["Homo sapiens"], restrict={"H"})

    for ncpu in cpu_list:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            run_hmmer(named, ncpu=ncpu, hmmer_species=["Homo sapiens"], restrict={"H"})
            times.append(time.perf_counter() - t0)
        median = sorted(times)[len(times) // 2]
        seqs_per_sec = len(seqs) / median if median > 0 else float("inf")
        print(
            f"  ncpu={ncpu:<3d}  median={median:.3f}s  "
            f"throughput={seqs_per_sec:>8.0f} seqs/s  runs={[f'{t:.3f}' for t in times]}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="therasabdab", choices=list(DATASETS))
    parser.add_argument(
        "--count", type=int, default=500, help="Number of sequences to profile (default: 500)"
    )
    parser.add_argument(
        "--ncpu", type=int, default=1, help="CPU count (default: 1, for cleaner profiling)"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--no-profile", action="store_true", help="Skip cProfile; only run the timing"
    )
    parser.add_argument(
        "--backend",
        default="hmmer",
        choices=["hmmer", "nw"],
        help="Alignment backend to profile (default: hmmer)",
    )
    parser.add_argument(
        "--hmmer-only",
        action="store_true",
        help="Time run_hmmer directly across --ncpu-sweep, single "
        "species / single chain regime. Skips full pipeline.",
    )
    parser.add_argument(
        "--ncpu-sweep",
        default="1,4,8",
        help="Comma-separated CPU counts for --hmmer-only sweep (default: 1,4,8).",
    )
    args = parser.parse_args()

    print(f"Loading {args.dataset}...")
    all_seqs = load_all_sequences(args.dataset)
    seqs, _ = sample_sequences(all_seqs, args.count)
    print(f"  {len(seqs)} sequences sampled")

    if args.hmmer_only:
        _hmmer_only_sweep(seqs, args.repeats, args.ncpu_sweep)
        return

    restrict = chain_restrict(args.dataset)["gracer"]

    # Warmup nw's Numba JIT so first timed run reflects steady-state.
    if args.backend == "nw":
        print("Warming up Numba JIT ...", flush=True)
        number(
            seqs[: min(100, len(seqs))],
            scheme=SCHEME,
            ncpu=args.ncpu,
            restrict=restrict,
            species=["Homo sapiens"],
            backend=args.backend,
        )

    # ── 1. Timing ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  Timing  (backend={args.backend}, ncpu={args.ncpu}, repeats={args.repeats})")
    print(f"{'=' * 70}")
    _time_run(seqs, restrict, args.ncpu, f"restrict={restrict}", args.repeats, backend=args.backend)

    # ── 2. cProfile ───────────────────────────────────────────────────────────
    if not args.no_profile:
        print(f"\n{'=' * 70}")
        print(
            f"  cProfile run  (backend={args.backend}, ncpu={args.ncpu}, {len(seqs)} seqs, restrict={restrict})"
        )
        print(f"{'=' * 70}")
        _profile_run(
            seqs,
            restrict,
            args.ncpu,
            f"{args.dataset} n={len(seqs)} restrict={restrict}",
            backend=args.backend,
        )


if __name__ == "__main__":
    main()
