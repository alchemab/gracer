"""immunum (Polars streaming engine) peak-memory benchmark — isolated subprocess.

Same sample, warm-up and measurement as bench_immunum_memory.py, but the input
is scanned lazily and numbered on Polars' streaming engine, the route immunum's
Polars guide recommends for large inputs ("For hundreds of thousands of
sequences or more, this is the interface to use"; "Use ``pl.scan_*`` and
``.collect(engine="streaming")`` for data larger than memory",
https://immunum.enpicom.com/usage/polars/). immunum registers its expressions
as element-wise, so the engine can apply them batch by batch.

The sample is written to a temp CSV before the measurement window (the
streaming engine cannot scan FASTA), and the measured ``run()`` scans it and
sinks the result to Parquet. The guide's examples scan Parquet instead; that
peaked higher here from 250K sequences up (14.7 GB against 5.6 GB at 2M,
Polars 2.1.0, immunum 2.1.0), so the CSV scan is the more favourable of the
two for immunum. The guide ends with ``collect``, which holds every result in
memory; with the full numbering kept, the out-of-core form of the same query
is ``sink_parquet``, so the peak includes writing the output. Its GRACER
counterpart is therefore ``annotate``, which also writes its output, not
``stream()``.

Usage:
    python tools/bench_immunum_streaming_memory.py --n 50000
Outputs a single JSON line (utils.emit_memory_result) for "immunum_polars_streaming".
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
            (
                _pl.scan_csv(csv_path)
                .with_columns(
                    _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
                )
                .sink_parquet(out_path, engine="streaming")
            )

        peak = peak_memory_mb(run)

    emit_memory_result("immunum_polars_streaming", peak)


if __name__ == "__main__":
    main()
