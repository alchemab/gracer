"""ANARCII numbering timing benchmark (very slow on CPU)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import make_bench_parser, repeat_time, save_bench_results, sweep_counts

try:
    from anarcii import Anarcii as _Anarcii

    HAS_ANARCII = True
except ImportError:
    HAS_ANARCII = False
    print("WARNING: anarcii not installed; skipping", file=sys.stderr)

_model = None


def time_anarcii(seqs: list[str]) -> float:
    global _model
    if _model is None:
        _model = _Anarcii(seq_type="antibody")
    t0 = time.perf_counter()
    _model.number(seqs)
    return time.perf_counter() - t0


def main() -> None:
    args = make_bench_parser(__doc__ or "").parse_args()
    if not HAS_ANARCII:
        return

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        return {
            "anarcii": repeat_time(
                "ANARCII (CPU)",
                lambda: time_anarcii(plain),
                args.repeats,
            )
        }

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"speed_anarcii_{args.dataset}.json")


if __name__ == "__main__":
    main()
