"""GRACER germline assignment timing benchmark.

Restricted to human by default; ``--species all`` lifts the restriction, the
path where V alleles of every species compete (time it against a
multi-species database via ``GRACER_DB_DIR``)."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME,
    chain_restrict,
    make_bench_parser,
    repeat_time,
    save_bench_results,
    sweep_counts,
)

try:
    from gracer import number as _run_gracer

    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

HAS_IGBLASTP = shutil.which("igblastp") is not None


def time_gracer_germline(
    seqs: list[str], ncpu: int, backend: str, restrict, species: list[str] | None
) -> float:
    t0 = time.perf_counter()
    _run_gracer(
        seqs,
        scheme=SCHEME,
        ncpu=ncpu,
        backend=backend,
        assign_germline=True,
        restrict=restrict or None,
        species=species,
    )
    return time.perf_counter() - t0


def time_gracer_igblastp(seqs: list[str], ncpu: int, restrict) -> float:
    t0 = time.perf_counter()
    _run_gracer(seqs, backend="igblastp", ncpu=ncpu, restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--backends", nargs="+", default=["hmmer", "nw"], choices=["hmmer", "nw"])
    parser.add_argument(
        "--species", nargs="+", default=["Homo sapiens"], help="species filter; 'all' for none"
    )
    parser.add_argument("--no-igblastp", action="store_true", help="skip the igblastp timing")
    args = parser.parse_args()
    species = None if args.species == ["all"] else args.species
    if not HAS_GRACER:
        return

    restrict = chain_restrict(args.dataset)["gracer"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        if "nw" in args.backends:
            time_gracer_germline(plain[: min(100, len(plain))], args.ncpu, "nw", restrict, species)
        out: dict[str, list[float]] = {}
        for backend in args.backends:
            key = f"gracer_{backend}_germline"
            label = f"GRACER-{backend}+germline (ncpu={args.ncpu})"
            out[key] = repeat_time(
                label,
                lambda b=backend: time_gracer_germline(plain, args.ncpu, b, restrict, species),
                args.repeats,
            )
        if HAS_IGBLASTP and not args.no_igblastp:
            try:
                out["gracer_igblastp"] = repeat_time(
                    f"GRACER-igblastp+germline (ncpu={args.ncpu})",
                    lambda: time_gracer_igblastp(plain, args.ncpu, restrict),
                    args.repeats,
                )
            except Exception as exc:
                print(f"  GRACER-igblastp: SKIPPED ({exc})")
        return out

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"germline_gracer_{args.dataset}.json")


if __name__ == "__main__":
    main()
