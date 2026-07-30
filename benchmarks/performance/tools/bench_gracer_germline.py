"""GRACER germline assignment timing benchmark."""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME, chain_restrict, make_bench_parser, repeat_time,
    save_bench_results, sweep_counts,
)

try:
    from gracer import number as _run_gracer
    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

HAS_IGBLASTP = shutil.which("igblastp") is not None


def time_gracer_germline(seqs: list[str], ncpu: int, backend: str, restrict) -> float:
    t0 = time.perf_counter()
    _run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                assign_germline=True, restrict=restrict or None,
                species=["Homo sapiens"])
    return time.perf_counter() - t0


def time_gracer_igblastp(seqs: list[str], ncpu: int, restrict) -> float:
    t0 = time.perf_counter()
    _run_gracer(seqs, backend="igblastp", ncpu=ncpu,
                restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--backends", nargs="+", default=["hmmer", "profile_nw"],
                        choices=["hmmer", "profile_nw"])
    args = parser.parse_args()
    if not HAS_GRACER:
        return

    restrict = chain_restrict(args.dataset)["gracer"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        if "profile_nw" in args.backends:
            time_gracer_germline(plain[:min(100, len(plain))], args.ncpu,
                                 "profile_nw", restrict)
        out: dict[str, list[float]] = {}
        for backend in args.backends:
            key = f"gracer_{backend}_germline"
            label = f"GRACER-{backend}+germline (ncpu={args.ncpu})"
            out[key] = repeat_time(
                label,
                lambda b=backend: time_gracer_germline(plain, args.ncpu, b, restrict),
                args.repeats,
            )
        if HAS_IGBLASTP:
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
