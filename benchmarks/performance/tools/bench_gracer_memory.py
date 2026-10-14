"""GRACER peak-memory benchmark — runs in an isolated subprocess.

Sequences are written to a temp FASTA before the measurement window and the
in-memory sample list is dropped, so the baseline captures only whatever
gracer itself needs to allocate as it streams the file. This reflects
gracer's real advantage: it can process inputs larger than RAM.

Usage:
    python tools/bench_gracer_memory.py --n 50000 --backend nw
Outputs a single JSON line: {"tool": "gracer_nw", "peak_mb": ..., "elapsed_s": ...}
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
    sample_sequences,
    write_fasta_sample,
)

try:
    import gracer

    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False


def main():
    if not HAS_GRACER:
        print(json.dumps({"error": "gracer not installed"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)
    parser.add_argument("--backend", default="hmmer", choices=["hmmer", "nw"])
    parser.add_argument(
        "--api",
        default="stream",
        choices=["number", "stream", "annotate"],
        help="Entry point to measure. stream() is the memory-bounded "
        "one; number() holds every result; annotate() also writes "
        "the AIRR file.",
    )
    args = parser.parse_args()

    restrict = chain_restrict(args.dataset)["gracer"]
    all_seqs = load_all_sequences(args.dataset)
    plain, _ = sample_sequences(all_seqs, args.n)

    with tempfile.TemporaryDirectory(prefix="gracer_mem_") as tmpdir:
        fasta_path = write_fasta_sample(plain, Path(tmpdir) / "input.fasta")

        # Warmup: load HMMs/PSSMs and JIT-compile NW kernel before the
        # measurement window. Uses a small in-memory slice so the warmup
        # itself does not touch the FASTA.
        warmup = plain[: min(100, len(plain))]
        for _ in gracer.stream(
            warmup,
            scheme=SCHEME,
            ncpu=args.ncpu,
            backend=args.backend,
            restrict=restrict,
            species=["Homo sapiens"],
        ):
            pass

        # Drop the in-memory sample so the baseline reflects a caller who
        # only has the file on disk. peak_memory_mb also runs gc.collect().
        del all_seqs, plain, warmup
        gc.collect()

        kw = dict(
            scheme=SCHEME,
            ncpu=args.ncpu,
            backend=args.backend,
            restrict=restrict,
            species=["Homo sapiens"],
        )

        def run():
            if args.api == "annotate":
                gracer.annotate(fasta_path, str(Path(tmpdir) / "out.tsv"), **kw)
            elif args.api == "number":
                gracer.number(fasta_path, **kw)
            else:
                for _ in gracer.stream(fasta_path, **kw):
                    pass

        peak = peak_memory_mb(run)

    # "gracer_hmmer"/"gracer_nw" stay the names for the stream() measurement so
    # existing result files and plots keep working; other APIs get a suffix.
    tool_name = "gracer_hmmer" if args.backend == "hmmer" else "gracer_nw"
    if args.api != "stream":
        tool_name = f"{tool_name}_{args.api}"
    print(
        json.dumps(
            {
                "tool": tool_name,
                "peak_mb": peak.footprint_mb,
                "peak_rss_mb": peak.rss_mb,
                "elapsed_s": peak.elapsed_s,
                "samples": peak.samples,
            }
        )
    )


if __name__ == "__main__":
    main()
