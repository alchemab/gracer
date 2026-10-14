"""AntPack peak-memory benchmark — runs in an isolated subprocess.

The sample is written to a temp FASTA before the measurement window and the
in-memory list is dropped. The measured ``run()`` re-reads the FASTA into a
plain list before calling ``analyze_seqs``, so peak includes the input
allocation an antpack caller would incur when starting from a file on disk.

Usage:
    python tools/bench_antpack_memory.py --n 50000
Outputs a single JSON line: {"tool": "antpack_batch", "peak_mb": ..., "elapsed_s": ...}
"""

from __future__ import annotations

import argparse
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
    read_fasta_seqs,
    sample_sequences,
    write_fasta_sample,
)

try:
    from antpack import SingleChainAnnotator as _SCA

    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False


def main():
    if not HAS_ANTPACK:
        print(json.dumps({"error": "antpack not installed"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)
    args = parser.parse_args()

    chains = chain_restrict(args.dataset)["antpack_immunum"]
    all_seqs = load_all_sequences(args.dataset)
    plain, _ = sample_sequences(all_seqs, args.n)

    with tempfile.TemporaryDirectory(prefix="antpack_mem_") as tmpdir:
        fasta_path = write_fasta_sample(plain, Path(tmpdir) / "input.fasta")

        # Warmup: initialise the annotator and run a small batch before the
        # measurement window.
        sc_warm = _SCA(chains, scheme=SCHEME)
        sc_warm.analyze_seqs(plain[: min(100, len(plain))])

        del all_seqs, plain, sc_warm
        gc.collect()

        def run():
            seqs = read_fasta_seqs(fasta_path)
            sc = _SCA(chains, scheme=SCHEME)
            sc.analyze_seqs(seqs)

        peak = peak_memory_mb(run)

    print(
        json.dumps(
            {
                "tool": "antpack_batch",
                "peak_mb": peak.footprint_mb,
                "peak_rss_mb": peak.rss_mb,
                "elapsed_s": peak.elapsed_s,
                "samples": peak.samples,
            }
        )
    )


if __name__ == "__main__":
    main()
