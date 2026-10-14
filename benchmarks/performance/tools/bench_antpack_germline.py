"""antpack germline assignment timing benchmark."""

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
    from antpack import VJGeneTool as _VJGeneTool

    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)


def time_antpack_germline(seqs: list[str], chains: list[str]) -> float:
    sc = _SCA(chains, scheme=SCHEME)
    vj = _VJGeneTool(scheme=SCHEME)
    t0 = time.perf_counter()
    alns = sc.analyze_seqs(seqs)
    for aln, seq in zip(alns, seqs):
        vj.assign_vj_genes(aln, seq, "human")
    return time.perf_counter() - t0


def main() -> None:
    args = make_bench_parser(__doc__ or "").parse_args()
    if not HAS_ANTPACK:
        return

    chains = chain_restrict(args.dataset)["antpack_immunum"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        return {
            "antpack_germline": repeat_time(
                "antpack+germline",
                lambda: time_antpack_germline(plain, chains),
                args.repeats,
            )
        }

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"germline_antpack_{args.dataset}.json")


if __name__ == "__main__":
    main()
