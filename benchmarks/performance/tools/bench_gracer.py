"""GRACER numbering timing benchmark.

``--api`` picks the entry point: ``number`` returns everything in memory,
``stream`` yields per sequence and is what a memory-bounded caller uses, and
``annotate`` adds writing the AIRR file (what the CLI runs). They share the
alignment and numbering phases, so timing all three shows what the result
handling on top of that costs.
"""

from __future__ import annotations

import sys
import tempfile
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
    import gracer

    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

APIS = ("number", "stream", "annotate")


def time_gracer(
    seqs: list[str], ncpu: int, backend: str, restrict, api: str = "number", scheme: str = SCHEME
) -> float:
    """Wall time for one gracer call. ``annotate`` writes to a temp file that
    is discarded, so the measurement includes output formatting and IO.

    ``scheme`` defaults to IMGT. Every scheme runs the same interpreter, but
    the tables exercise different rules (FromStart, Anchored, and AHo's
    ``extend_to`` for its extra C-terminal position), so measure the others
    when the engine changes."""
    kw = dict(
        scheme=scheme, ncpu=ncpu, backend=backend, restrict=restrict, species=["Homo sapiens"]
    )
    if api == "annotate":
        with tempfile.TemporaryDirectory(prefix="gracer_speed_") as td:
            out = str(Path(td) / "out.tsv")
            t0 = time.perf_counter()
            gracer.annotate(seqs, out, **kw)
            return time.perf_counter() - t0
    t0 = time.perf_counter()
    if api == "stream":
        for _ in gracer.stream(seqs, **kw):
            pass
    else:
        gracer.number(seqs, **kw)
    return time.perf_counter() - t0


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--backends", nargs="+", default=["hmmer", "nw"], choices=["hmmer", "nw"])
    parser.add_argument(
        "--apis",
        nargs="+",
        default=["number"],
        choices=APIS,
        help="Entry points to time (default: number)",
    )
    parser.add_argument(
        "--schemes",
        nargs="+",
        default=[SCHEME],
        choices=["imgt", "chothia", "kabat", "martin", "aho"],
        help="Numbering schemes to time (default: imgt). Non-IMGT "
        "schemes use a different numbering path.",
    )
    args = parser.parse_args()
    if not HAS_GRACER:
        return

    restrict = chain_restrict(args.dataset)["gracer"]

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        # Warmup: nw uses Numba JIT — pay compile cost off the clock.
        if "nw" in args.backends:
            time_gracer(plain[: min(100, len(plain))], args.ncpu, "nw", restrict)
        out: dict[str, list[float]] = {}
        for backend in args.backends:
            for api in args.apis:
                for scheme in args.schemes:
                    # "gracer_hmmer" stays the key for number() under imgt, so
                    # existing result files and plots keep working; other APIs
                    # and schemes get a suffix.
                    key = (
                        f"gracer_{backend}"
                        + ("" if api == "number" else f"_{api}")
                        + ("" if scheme == SCHEME else f"_{scheme}")
                    )
                    label = f"GRACER-{backend} {api}() [{scheme}] (ncpu={args.ncpu})"
                    out[key] = repeat_time(
                        label,
                        lambda b=backend, a=api, s=scheme: time_gracer(
                            plain, args.ncpu, b, restrict, a, s
                        ),
                        args.repeats,
                    )
        return out

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"speed_gracer_{args.dataset}.json")


if __name__ == "__main__":
    main()
