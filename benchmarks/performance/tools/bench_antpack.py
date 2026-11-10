"""antpack numbering timing benchmark; with --germline, numbering plus V/J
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
    sweep_counts,
)

try:
    from antpack import SingleChainAnnotator as _SCA

    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)


def time_antpack(seqs: list[str], chains: list[str], germline: bool = False) -> float:
    sc = _SCA(chains, scheme=SCHEME)
    if germline:
        from antpack import VJGeneTool

        vj = VJGeneTool(scheme=SCHEME)
    t0 = time.perf_counter()
    alns = sc.analyze_seqs(seqs)
    if germline:
        for aln, seq in zip(alns, seqs):
            vj.assign_vj_genes(aln, seq, "human")
    return time.perf_counter() - t0


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--germline", action="store_true", help="also assign V/J genes")
    args = parser.parse_args()
    if not HAS_ANTPACK:
        return

    chains = chain_restrict(args.dataset)["antpack_immunum"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        return {
            ("antpack_germline" if args.germline else "antpack_batch"): repeat_time(
                "antpack+germline" if args.germline else "antpack batch",
                lambda: time_antpack(plain, chains, args.germline),
                args.repeats,
            )
        }

    results = sweep_counts(args.dataset, args.counts, per_count)
    kind = "germline" if args.germline else "speed"
    save_bench_results(results, args.outdir, f"{kind}_antpack_{args.dataset}.json")


if __name__ == "__main__":
    main()
