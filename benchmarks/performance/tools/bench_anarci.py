"""ANARCI numbering timing benchmark; with --germline, numbering plus germline
assignment."""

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


def time_anarci(named: list[tuple[str, str]], ncpu: int, allow, germline: bool = False) -> float:
    t0 = time.perf_counter()
    with silence_fd(1):
        _anarci_run(
            named,
            scheme=SCHEME,
            output=False,
            ncpu=ncpu,
            assign_germline=germline,
            allow=allow,
            allowed_species=["human"],
        )
    return time.perf_counter() - t0


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--germline", action="store_true", help="also assign germlines")
    args = parser.parse_args()
    if not HAS_ANARCI:
        return

    allow = chain_restrict(args.dataset)["anarci"]

    def per_count(_plain, named: list[tuple[str, str]]) -> dict[str, list[float]]:
        return {
            ("anarci_germline" if args.germline else "anarci"): repeat_time(
                f"ANARCI{'+germline' if args.germline else ''} (ncpu={args.ncpu})",
                lambda: time_anarci(named, args.ncpu, allow, args.germline),
                args.repeats,
            )
        }

    results = sweep_counts(args.dataset, args.counts, per_count)
    kind = "germline" if args.germline else "speed"
    save_bench_results(results, args.outdir, f"{kind}_anarci_{args.dataset}.json")


if __name__ == "__main__":
    main()
