"""immunum (Polars streaming engine) peak-memory benchmark — isolated subprocess.

Same sample, warm-up and measurement as bench_immunum_memory.py, but the input
is scanned lazily and numbered on Polars' streaming engine, the route that
keeps immunum's memory bounded. immunum registers its expressions as
element-wise, so the engine can apply them batch by batch. The sample is
written to a temp CSV before the measurement window (the streaming engine
cannot scan FASTA), and the measured ``run()`` scans it and sinks the result
to Parquet. Unlike GRACER's ``stream()`` series, the peak therefore includes
writing the output.

Usage:
    python tools/bench_immunum_streaming_memory.py --n 50000
Outputs a single JSON line: {"tool": "immunum_polars_streaming", "peak_mb": ..., "elapsed_s": ...}
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME,
    chain_restrict,
    load_all_sequences,
    peak_memory_mb,
    sample_sequences,
)

try:
    import immunum.polars as _imp
    import polars as _pl

    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False


def main():
    if not HAS_IMMUNUM:
        print(json.dumps({"error": "immunum not installed"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)
    args = parser.parse_args()

    chains = chain_restrict(args.dataset)["antpack_immunum"]
    all_seqs = load_all_sequences(args.dataset)
    plain, _ = sample_sequences(all_seqs, args.n)

    with tempfile.TemporaryDirectory(prefix="immunum_stream_mem_") as tmpdir:
        csv_path = Path(tmpdir) / "input.csv"
        out_path = Path(tmpdir) / "output.parquet"
        with open(csv_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sequence"])
            writer.writerows([s] for s in plain)

        # Warmup: run a small batch before the measurement window.
        df_warm = _pl.DataFrame({"sequence": plain[: min(100, len(plain))]})
        df_warm.with_columns(
            _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
        )

        del all_seqs, plain, df_warm
        gc.collect()

        def run():
            (
                _pl.scan_csv(csv_path)
                .with_columns(
                    _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
                )
                .sink_parquet(out_path, engine="streaming")
            )

        peak = peak_memory_mb(run)

    print(
        json.dumps(
            {
                "tool": "immunum_polars_streaming",
                "peak_mb": peak.footprint_mb,
                "peak_rss_mb": peak.rss_mb,
                "elapsed_s": peak.elapsed_s,
                "samples": peak.samples,
            }
        )
    )


if __name__ == "__main__":
    main()
