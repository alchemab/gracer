"""
End-to-end region annotation timing benchmark.

Measures wall-clock time from raw sequences → CDR/FWR strings for each tool.
ANARCI is excluded (no region extraction API).
ANARCII is opt-in via --anarcii (very slow on CPU).

Usage:
    python bench_regions.py --dataset oas_heavy --counts 50000 --ncpu 10
    python bench_regions.py --dataset oas_heavy --counts 1000 10000 50000 --anarcii
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME,
    chain_restrict,
    make_bench_parser,
    pin_polars_threads,
    region_from_pos_aa,
    repeat_time,
    save_bench_results,
    sweep_counts,
)

# ── GRACER ────────────────────────────────────────────────────────────────────

try:
    from gracer import number as _run_gracer

    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False
    print("WARNING: gracer not installed; skipping", file=sys.stderr)

HAS_IGBLASTP = shutil.which("igblastp") is not None


def _extract_all_regions(results) -> None:
    for r in results:
        for d in r.domains:
            d._regions()


def time_gracer(seqs: list[str], ncpu: int, backend: str, restrict) -> float:
    t0 = time.perf_counter()
    results = _run_gracer(
        seqs, scheme=SCHEME, ncpu=ncpu, backend=backend, restrict=restrict, species=["Homo sapiens"]
    )
    _extract_all_regions(results)
    return time.perf_counter() - t0


def time_gracer_igblastp(seqs: list[str], ncpu: int, restrict) -> float:
    t0 = time.perf_counter()
    results = _run_gracer(
        seqs, backend="igblastp", ncpu=ncpu, restrict=restrict, species=["Homo sapiens"]
    )
    _extract_all_regions(results)
    return time.perf_counter() - t0


# ── antpack ───────────────────────────────────────────────────────────────────

try:
    from antpack import SingleChainAnnotator as _SCA

    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False
    print("WARNING: antpack not installed; skipping", file=sys.stderr)


def time_antpack(seqs: list[str], chains: list[str]) -> float:
    sc = _SCA(chains, scheme=SCHEME)
    t0 = time.perf_counter()
    batch = sc.analyze_seqs(seqs)
    for result_tuple, seq in zip(batch, seqs):
        positions, _pident, _chain_type, err = result_tuple
        if not err and positions:
            pairs = [(pos, aa) for pos, aa in zip(positions, seq) if pos != "-"]
            region_from_pos_aa(pairs)
    return time.perf_counter() - t0


# ── immunum ───────────────────────────────────────────────────────────────────

pin_polars_threads()  # before polars is imported

try:
    import immunum.polars as _imp
    import polars as _pl

    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False
    print("WARNING: immunum/polars not installed; skipping", file=sys.stderr)


def time_immunum(seqs: list[str], chains: list[str]) -> float:
    # Numbering and regions, as GRACER returns: immunum has no call returning
    # both, and segment() numbers each sequence again before splitting it.
    df = _pl.DataFrame({"sequence": seqs})
    t0 = time.perf_counter()
    df.with_columns(
        _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("numbered"),
        _imp.segment(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("segmented"),
    )
    return time.perf_counter() - t0


def time_immunum_segment(seqs: list[str], chains: list[str]) -> float:
    # segment() alone: it numbers each sequence but returns only regions, so
    # this is immunum's region time without paying for numbering twice.
    df = _pl.DataFrame({"sequence": seqs})
    t0 = time.perf_counter()
    df.with_columns(
        _imp.segment(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("segmented"),
    )
    return time.perf_counter() - t0


# ── ANARCII ─────────────────────────────────────────────────────────────────

try:
    from anarcii import Anarcii as _Anarcii

    HAS_ANARCII = True
except ImportError:
    HAS_ANARCII = False


def time_anarcii(seqs: list[str]) -> float:
    model = _Anarcii(seq_type="antibody")
    width = len(str(len(seqs)))
    t0 = time.perf_counter()
    results = model.number(seqs)
    for i in range(len(seqs)):
        key = f"Sequence {i + 1:0{width}d}"
        r = results.get(key)
        if r and not r.get("error") and r.get("numbering"):
            pairs = [(pos, aa) for (pos, _ins), aa in r["numbering"] if aa != "-"]
            region_from_pos_aa(pairs)
    return time.perf_counter() - t0


# ── Runner ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = make_bench_parser(__doc__ or "")
    parser.add_argument("--backends", nargs="+", default=["hmmer", "nw"], choices=["hmmer", "nw"])
    parser.add_argument("--anarcii", action="store_true", help="Include ANARCII (very slow on CPU)")
    args = parser.parse_args()

    restrict = chain_restrict(args.dataset)

    def per_count(plain: list[str], _named) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        if HAS_GRACER:
            if "nw" in args.backends:
                time_gracer(plain[: min(100, len(plain))], args.ncpu, "nw", restrict["gracer"])
            for backend in args.backends:
                key = f"gracer_{backend}"
                out[key] = repeat_time(
                    f"GRACER-{backend} (ncpu={args.ncpu})",
                    lambda b=backend: time_gracer(plain, args.ncpu, b, restrict["gracer"]),
                    args.repeats,
                )
            if HAS_IGBLASTP:
                try:
                    out["gracer_igblastp"] = repeat_time(
                        f"GRACER-igblastp (ncpu={args.ncpu})",
                        lambda: time_gracer_igblastp(plain, args.ncpu, restrict["gracer"]),
                        args.repeats,
                    )
                except Exception as exc:
                    print(f"  GRACER-igblastp: SKIPPED ({exc})")

        if HAS_ANTPACK:
            out["antpack"] = repeat_time(
                "antpack",
                lambda: time_antpack(plain, restrict["antpack_immunum"]),
                args.repeats,
            )

        if HAS_IMMUNUM:
            out["immunum"] = repeat_time(
                "immunum",
                lambda: time_immunum(plain, restrict["antpack_immunum"]),
                args.repeats,
            )
            out["immunum_segment"] = repeat_time(
                "immunum segment() only",
                lambda: time_immunum_segment(plain, restrict["antpack_immunum"]),
                args.repeats,
            )

        if args.anarcii:
            if HAS_ANARCII:
                out["anarcii"] = repeat_time(
                    "ANARCII",
                    lambda: time_anarcii(plain),
                    args.repeats,
                )
            else:
                print("  WARNING: anarcii not installed; skipping", file=sys.stderr)
        return out

    results = sweep_counts(args.dataset, args.counts, per_count)
    save_bench_results(results, args.outdir, f"regions_{args.dataset}.json")


if __name__ == "__main__":
    main()
