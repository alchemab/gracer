"""
Pipeline bottleneck profiler.

Answers two questions:
  1. Where does wall time go? (cProfile top-N cumtime)
  2. Does restrict={"H"} vs. no restrict change HMM scan time proportionally?
     (proxy for whether chain-type pre-classification would help)

Usage (from benchmarks/):
    pip install gracer  # or pip install .
    python performance/profile_pipeline.py
    python performance/profile_pipeline.py --dataset oas_heavy --count 1000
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
from utils import chain_restrict, load_all_sequences, sample_sequences

from gracer import run_gracer
from gracer.numbering.hmm import run_hmmer

SCHEME = "imgt"

# Functions we care about most
_TARGETS = {
    "run_hmmer",
    "_parse_hmmer_query",
    "_batch_germline_assignment",
    "number_sequences_from_alignment",
    "number_sequence_from_alignment",
    "_score_germlines",
    "_score_d_genes",
    "run_gracer",
}


def _profile_run(seqs, restrict, ncpu, label, backend="hmmer"):
    pr = cProfile.Profile()
    pr.enable()
    run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, restrict=restrict,
                  species=["Homo sapiens"], backend=backend)
    pr.disable()

    buf = io.StringIO()
    ps = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    ps.print_stats(40)
    raw = buf.getvalue()

    print(f"\n{'─'*70}")
    print(f"  cProfile — {label}")
    print(f"{'─'*70}")

    # Print full top-40 first
    print(raw)

    # Then highlight targets
    print(f"\n  ── Target functions ──")
    for line in raw.splitlines():
        for fn in _TARGETS:
            if fn in line:
                print(f"  {line.strip()}")
                break

    return pr


def _time_run(seqs, restrict, ncpu, label, repeats=3, backend="hmmer"):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, restrict=restrict,
                      species=["Homo sapiens"], backend=backend)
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

    print(f"\n{'='*70}")
    print(f"  run_hmmer sweep  (n={len(seqs)}, species=Homo sapiens, restrict={{H}})")
    print(f"{'='*70}")

    # warm the HMM cache (first load reads the .hmm file)
    run_hmmer(named[:min(10, len(named))], ncpu=1,
              hmmer_species=["Homo sapiens"], restrict={"H"})

    for ncpu in cpu_list:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            run_hmmer(named, ncpu=ncpu,
                      hmmer_species=["Homo sapiens"], restrict={"H"})
            times.append(time.perf_counter() - t0)
        median = sorted(times)[len(times) // 2]
        seqs_per_sec = len(seqs) / median if median > 0 else float("inf")
        print(f"  ncpu={ncpu:<3d}  median={median:.3f}s  "
              f"throughput={seqs_per_sec:>8.0f} seqs/s  runs={[f'{t:.3f}' for t in times]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="therasabdab",
                        choices=["oas_heavy", "paired", "therasabdab"])
    parser.add_argument("--count", type=int, default=500,
                        help="Number of sequences to profile (default: 500)")
    parser.add_argument("--ncpu", type=int, default=1,
                        help="CPU count (default: 1, for cleaner profiling)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-profile", action="store_true",
                        help="Skip cProfile; only run timing comparison")
    parser.add_argument("--backend", default="hmmer",
                        choices=["hmmer", "profile_nw"],
                        help="Alignment backend to profile (default: hmmer)")
    parser.add_argument("--hmmer-only", action="store_true",
                        help="Time run_hmmer directly across --ncpu-sweep, single "
                             "species / single chain regime. Skips full pipeline.")
    parser.add_argument("--ncpu-sweep", default="1,4,8",
                        help="Comma-separated CPU counts for --hmmer-only sweep "
                             "(default: 1,4,8).")
    args = parser.parse_args()

    print(f"Loading {args.dataset}...")
    all_seqs = load_all_sequences(args.dataset)
    seqs, _ = sample_sequences(all_seqs, args.count)
    print(f"  {len(seqs)} sequences sampled")

    if args.hmmer_only:
        _hmmer_only_sweep(seqs, args.repeats, args.ncpu_sweep)
        return

    restrict = chain_restrict(args.dataset)
    full_restrict = restrict["gracer"]  # e.g. {"H"} for oas_heavy, {"H","K","L"} for paired
    heavy_only = {"H"}

    # Warmup profile_nw's Numba JIT so first timed run reflects steady-state.
    if args.backend == "profile_nw":
        print("Warming up Numba JIT ...", flush=True)
        run_gracer(seqs[:min(100, len(seqs))], scheme=SCHEME, ncpu=args.ncpu,
                   restrict=full_restrict, species=["Homo sapiens"],
                   backend=args.backend)

    # ── 1. Timing comparison ──────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  Timing comparison  (backend={args.backend}, ncpu={args.ncpu}, repeats={args.repeats})")
    print(f"{'='*70}")

    t_full = _time_run(seqs, full_restrict, args.ncpu,
                       f"restrict={full_restrict}", args.repeats,
                       backend=args.backend)

    if "H" in full_restrict and len(full_restrict) > 1:
        # Mixed dataset — also run heavy-only to see profile filter effect
        t_heavy = _time_run(seqs, heavy_only, args.ncpu,
                             f"restrict={heavy_only} (heavy only)", args.repeats,
                             backend=args.backend)
        speedup = t_full / t_heavy if t_heavy > 0 else float("inf")
        print(f"\n  Speedup from filtering to H only: {speedup:.2f}x")
        print(f"  (sequences dropped: ~{100*(1-heavy_only.__len__()/full_restrict.__len__()):.0f}% of chains)")
    elif args.dataset == "oas_heavy":
        # Single chain type — compare restrict={"H"} vs. all chains (no restrict)
        all_chains = {"H", "K", "L", "A", "B", "G", "D"}
        t_all = _time_run(seqs, all_chains, args.ncpu,
                          f"restrict=all_chains (no filter)", args.repeats,
                          backend=args.backend)
        speedup = t_all / t_full if t_full > 0 else float("inf")
        print(f"\n  Speedup of restrict={{H}} vs. all profiles: {speedup:.2f}x")
        print(f"  (If >1x, profile filtering saves real time on HMM scan)")

    # ── 2. cProfile ───────────────────────────────────────────────────────────
    if not args.no_profile:
        print(f"\n{'='*70}")
        print(f"  cProfile run  (backend={args.backend}, ncpu={args.ncpu}, {len(seqs)} seqs, restrict={full_restrict})")
        print(f"{'='*70}")
        _profile_run(seqs, full_restrict, args.ncpu,
                     f"{args.dataset} n={len(seqs)} restrict={full_restrict}",
                     backend=args.backend)


if __name__ == "__main__":
    main()
