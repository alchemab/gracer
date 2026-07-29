"""GRACER numbering timing benchmark."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME, chain_restrict, make_bench_parser, repeat_time,
    save_bench_results, sweep_counts,
)

try:
    from gracer import run_gracer as _run_gracer
    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)


def time_gracer(seqs: list[str], ncpu: int, backend: str, restrict) -> float:
    t0 = time.perf_counter()
    _run_gracer(seqs, scheme=SCHEME, ncpu=ncpu, backend=backend,
                restrict=restrict, species=["Homo sapiens"])
    return time.perf_counter() - t0


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--backends", nargs="+", default=["hmmer", "nw"],
                        choices=["hmmer", "nw"])
    args = parser.parse_args()
    if not HAS_GRACER:
        return

    restrict = chain_restrict(args.dataset)["gracer"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        # Warmup: nw uses Numba JIT — pay compile cost off the clock.
        if "nw" in args.backends:
            time_gracer(plain[:min(100, len(plain))], args.ncpu, "nw", restrict)
        out: dict[str, list[float]] = {}
        for backend in args.backends:
            key = f"gracer_{backend}"
            label = f"GRACER-{backend} (ncpu={args.ncpu})"
            out[key] = repeat_time(
                label,
                lambda b=backend: time_gracer(plain, args.ncpu, b, restrict),
                args.repeats,
            )
        return out

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"speed_gracer_{args.dataset}.json")


if __name__ == "__main__":
    main()
