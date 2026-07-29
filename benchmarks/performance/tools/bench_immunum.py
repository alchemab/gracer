"""immunum (vectorized Polars) numbering timing benchmark."""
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
    import immunum.polars as _imp
    import polars as _pl
    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False
    print("WARNING: immunum/polars not installed; skipping", file=sys.stderr)


def time_immunum(seqs: list[str], chains: list[str]) -> float:
    df = _pl.DataFrame({"sequence": seqs})
    t0 = time.perf_counter()
    df.with_columns(
        _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
    )
    return time.perf_counter() - t0


def main() -> None:
    args = make_bench_parser(__doc__ or "").parse_args()
    if not HAS_IMMUNUM:
        return

    chains = chain_restrict(args.dataset)["antpack_immunum"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        return {"immunum_polars": repeat_time(
            "immunum vectorized", lambda: time_immunum(plain, chains), args.repeats,
        )}

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"speed_immunum_{args.dataset}.json")


if __name__ == "__main__":
    main()
