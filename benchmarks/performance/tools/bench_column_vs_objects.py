"""Isolate the column-output vs per-row Python-object cost.

The prior bench compared:
  - immunum polars   (Struct column, no per-row Python objects)  ~1.0s / 50k
  - immunum py-loop  (NumberingResult dataclass per seq)         ~8.1s / 50k
  - gracer.number    (SequenceResult dataclass per seq)          ~2.0s / 50k (nw)

We couldn't tell how much of the immunum polars advantage was:
  (a) rayon parallelism, and
  (b) not building Python per-row objects.

Bench (a) is answered elsewhere (RAYON=1 → ~7.8s). This measures (b): what
does it cost to materialise the immunum polars struct into Python objects
after the fact.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import load_all_sequences, sample_sequences  # noqa: E402

import polars as pl
import immunum
import immunum.polars as imp


def bench(label: str, fn, repeats: int = 3) -> None:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    runs = " ".join(f"{t:.3f}s" for t in ts)
    print(f"  {label:52s}  {runs}   median={median(ts):.3f}s")


def run(seqs: list[str], repeats: int = 3) -> None:
    ann = immunum.Annotator(chains=["H"], scheme="imgt", min_confidence=0.0)
    print(f"\nN = {len(seqs):,}")

    df = pl.DataFrame({"sequence": seqs})

    # A: polars struct column, discard result
    bench("A. polars → Struct column (discard)",
          lambda: df.with_columns(imp.number(pl.col("sequence"),
                                             chains=["H"], scheme="imgt",
                                             min_confidence=0.0).alias("n")),
          repeats)

    # B: polars struct column + unnest into flat columns (still columnar, no py objects)
    bench("B. A + .unnest() (flat columns, no py objs)",
          lambda: df.with_columns(imp.number(pl.col("sequence"),
                                             chains=["H"], scheme="imgt",
                                             min_confidence=0.0).alias("n"))
                    .unnest("n"),
          repeats)

    # C: polars → to_dicts (fully materialise every row to a Python dict)
    bench("C. A + .to_dicts()  (list[dict] per row)",
          lambda: df.with_columns(imp.number(pl.col("sequence"),
                                             chains=["H"], scheme="imgt",
                                             min_confidence=0.0).alias("n"))
                    ["n"].to_list(),
          repeats)

    # D: polars → iter_rows and wrap into NumberingResult (matches Python-loop output)
    from immunum import NumberingResult

    def polars_to_numbering_results():
        out_df = df.with_columns(
            imp.number(pl.col("sequence"), chains=["H"], scheme="imgt",
                       min_confidence=0.0).alias("n")
        ).unnest("n")
        # struct fields: chain, scheme, positions, residues, error
        # (NumberingResult wants: chain, scheme, confidence, numbering, query_start,
        #  query_end, error — approximation; we only build a dict of positions→residues.)
        return [
            NumberingResult(
                chain=c, scheme=sc, confidence=None,
                numbering=dict(zip(pos, res)) if pos is not None else None,
                query_start=None, query_end=None, error=err,
            )
            for c, sc, pos, res, err in zip(
                out_df["chain"].to_list(), out_df["scheme"].to_list(),
                out_df["positions"].to_list(), out_df["residues"].to_list(),
                out_df["error"].to_list(),
            )
        ]
    bench("D. polars → wrap into NumberingResult objs", polars_to_numbering_results, repeats)

    # E: Python loop over Rust engine — baseline
    bench("E. python loop [ann.number(s)]  (baseline)",
          lambda: [ann.number(s) for s in seqs], repeats)

    # F: python loop, extract only 'numbering' dict (skip dataclass ctor cost?)
    #    Actually ann.number ALWAYS returns NumberingResult, we can't skip.
    #    Instead do minimal work: sum of len(numbering) — same amount of dict-build.
    bench("F. python loop + build dict manually only",
          lambda: [dict(zip(r.numbering.keys(), r.numbering.values()))
                   if (r := ann.number(s)).numbering else None
                   for s in seqs], repeats)


if __name__ == "__main__":
    all_seqs = load_all_sequences("oas_heavy")
    for n in (50_000,):
        seqs, _ = sample_sequences(all_seqs, n)
        run(seqs, repeats=3)
