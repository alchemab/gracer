"""immunum (vectorized Polars) peak-memory benchmark — isolated subprocess.

The sample is written to a temp FASTA before the measurement window and the
in-memory list is dropped. The measured ``run()`` re-reads the FASTA and
constructs a Polars DataFrame, so peak includes the input allocation an
immunum caller would incur when starting from a file on disk.

Usage:
    python tools/bench_immunum_memory.py --n 50000
Outputs a single JSON line (utils.emit_memory_result) for "immunum_polars".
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
    read_fasta_seqs,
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
    with tempfile.TemporaryDirectory(prefix="immunum_mem_") as tmpdir:
        fasta_path, warm = memory_inputs(args.dataset, args.n, Path(tmpdir))

        # Warmup: run a small batch before the measurement window.
        df_warm = _pl.DataFrame({"sequence": warm})
        df_warm.with_columns(
            _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
        )

        del warm, df_warm

        def run():
            seqs = read_fasta_seqs(fasta_path)
            df = _pl.DataFrame({"sequence": seqs})
            df.with_columns(
                _imp.number(_pl.col("sequence"), chains=chains, scheme=SCHEME).alias("n")
            )

        peak = peak_memory_mb(run)

    emit_memory_result("immunum_polars", peak)


if __name__ == "__main__":
    main()
