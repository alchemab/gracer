"""immunum (Polars streaming engine) peak-memory benchmark — isolated subprocess.

Same sample, warm-up and measurement as bench_immunum_memory.py, but the input
is scanned lazily and numbered on Polars' streaming engine, the route immunum's
Polars guide recommends for large inputs ("For hundreds of thousands of
sequences or more, this is the interface to use"; "Use ``pl.scan_*`` and
``.collect(engine="streaming")`` for data larger than memory",
https://immunum.enpicom.com/usage/polars/). immunum registers its expressions
as element-wise, so the engine can apply them batch by batch.

The sample is written to a temp CSV before the measurement window (the
streaming engine cannot scan FASTA). The measured ``run()`` scans it, numbers
every sequence and keeps nothing, as GRACER's ``stream()`` and the other
tools' in-memory runs write no output: it reduces the numbering column to its
null count, which needs every result, so the engine cannot skip numbering. The
guide's examples scan Parquet instead; with the output written to Parquet,
that peaked higher here from 250K sequences up (14.7 GB against 5.6 GB at 2M,
Polars 2.1.0, immunum 2.1.0), so the CSV scan is the more favourable of the
two for immunum.

``--sink parquet`` writes the full numbering to Parquet instead
(``sink_parquet``, the out-of-core form of the guide's ``collect``), the route
measured before December 2026. Polars' Parquet writer buffers whole row groups,
so that peak includes much more than numbering (2.8 GB without output against
6.3 GB with it at 2M); it is reported as "immunum_polars_parquet" so the two
never share a results row.

Usage:
    python tools/bench_immunum_streaming_memory.py --n 50000 [--sink parquet]
Outputs a single JSON line (utils.emit_memory_result) for
"immunum_polars_streaming", or "immunum_polars_parquet" with ``--sink parquet``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME,
    chain_restrict,
    emit_memory_result,
    memory_inputs,
    peak_memory_mb,
    pin_polars_threads,
)

pin_polars_threads()  # before polars is imported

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
    parser.add_argument(
        "--sink",
        choices=["none", "parquet"],
        default="none",
        help="none (default): number and keep nothing; parquet: write the numbering",
    )
    args = parser.parse_args()

    chains = chain_restrict(args.dataset)["antpack_immunum"]
    with tempfile.TemporaryDirectory(prefix="immunum_stream_mem_") as tmpdir:
        _, warm = memory_inputs(args.dataset, args.n, Path(tmpdir))
        csv_path = Path(tmpdir) / "input.csv"
        out_path = Path(tmpdir) / "output.parquet"

        # Warmup: run a small batch before the measurement window.
        df_warm = _pl.DataFrame({"sequence": warm})
        df_warm.with_columns(
            _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
        )

        del warm, df_warm

        def run():
            numbered = _pl.scan_csv(csv_path).with_columns(
                _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
            )
            if args.sink == "parquet":
                numbered.sink_parquet(out_path, engine="streaming")
            else:
                numbered.select(_pl.col("n").is_null().sum()).collect(engine="streaming")

        peak = peak_memory_mb(run)

    name = "immunum_polars_parquet" if args.sink == "parquet" else "immunum_polars_streaming"
    emit_memory_result(name, peak)


if __name__ == "__main__":
    main()
