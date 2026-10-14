"""antpack numbering timing benchmark."""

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
    sweep_counts,
)

try:
    from antpack import SingleChainAnnotator as _SCA

    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)


def time_antpack(seqs: list[str], chains: list[str]) -> float:
    sc = _SCA(chains, scheme=SCHEME)
    t0 = time.perf_counter()
    sc.analyze_seqs(seqs)
    return time.perf_counter() - t0


def main() -> None:
    args = make_bench_parser(__doc__ or "").parse_args()
    if not HAS_ANTPACK:
        return

    chains = chain_restrict(args.dataset)["antpack_immunum"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        return {
            "antpack_batch": repeat_time(
                "antpack batch",
                lambda: time_antpack(plain, chains),
                args.repeats,
            )
        }

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"speed_antpack_{args.dataset}.json")


if __name__ == "__main__":
    main()
