"""Ad-hoc: compare immunum polars-vectorised vs Python-loop paths.

Both use the same Rust `_Annotator` engine — the polars path additionally
crosses the polars plugin FFI and (per rayon) parallelises across the column,
whereas the loop path is single-threaded Python-driven.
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


def run(seqs: list[str], repeats: int = 3):
    ann = immunum.Annotator(chains=["H"], scheme="imgt", min_confidence=0.0)

    def bench(label, fn):
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        print(f"  {label:38s}  runs={['%.3f'%t for t in ts]}  median={median(ts):.3f}s")
        return ts

    print(f"\nN = {len(seqs):,}")

    # 1) polars plugin, builds annotator per call from kwargs
    df = pl.DataFrame({"sequence": seqs})
    bench("polars imp.number (kwargs init)",
          lambda: df.with_columns(imp.number(pl.col("sequence"),
                                             chains=["H"], scheme="imgt",
                                             min_confidence=0.0).alias("n")))

    # 2) polars plugin, reuse prebuilt annotator (numbering_method) — currently
    # broken in this immunum version (dtype mismatch) but we still try.
    try:
        bench("polars imp.numbering_method (reuse)",
              lambda: df.with_columns(imp.numbering_method(pl.col("sequence"),
                                                           annotator=ann).alias("n")))
    except Exception as e:
        print(f"  polars imp.numbering_method            SKIPPED — {type(e).__name__}: {str(e)[:80]}")

    # 3) Python loop over prebuilt annotator
    bench("python loop  [ann.number(s) for s]",
          lambda: [ann.number(s) for s in seqs])

    # 4) Python loop — segmentation (regions only) for comparison
    bench("python loop  [ann.segment(s) for s]",
          lambda: [ann.segment(s) for s in seqs])

    # 5) polars segment vectorised
    bench("polars imp.segment (kwargs init)",
          lambda: df.with_columns(imp.segment(pl.col("sequence"),
                                              chains=["H"], scheme="imgt",
                                              min_confidence=0.0).alias("s")))


if __name__ == "__main__":
    all_seqs = load_all_sequences("oas_heavy")
    for n in (5_000, 50_000):
        seqs, _ = sample_sequences(all_seqs, n)
        run(seqs, repeats=3)
