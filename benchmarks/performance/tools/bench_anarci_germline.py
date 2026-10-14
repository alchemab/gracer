"""ANARCI germline assignment timing benchmark."""

from __future__ import annotations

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
    silence_fd,
    sweep_counts,
)

try:
    from anarci import run_anarci as _anarci_run

    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False
    print("WARNING: anarci not installed; skipping", file=sys.stderr)


def time_anarci_germline(named: list[tuple[str, str]], ncpu: int, allow) -> float:
    t0 = time.perf_counter()
    with silence_fd(1):
        _anarci_run(
            named,
            scheme=SCHEME,
            output=False,
            ncpu=ncpu,
            assign_germline=True,
            allow=allow,
            allowed_species=["human"],
        )
    return time.perf_counter() - t0


def main() -> None:
    args = make_bench_parser(__doc__ or "").parse_args()
    if not HAS_ANARCI:
        return

    allow = chain_restrict(args.dataset)["anarci"]

    def per_count(_plain, named: list[tuple[str, str]]) -> dict[str, list[float]]:
        return {
            "anarci_germline": repeat_time(
                f"ANARCI+germline (ncpu={args.ncpu})",
                lambda: time_anarci_germline(named, args.ncpu, allow),
                args.repeats,
            )
        }

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"germline_anarci_{args.dataset}.json")


if __name__ == "__main__":
    main()
