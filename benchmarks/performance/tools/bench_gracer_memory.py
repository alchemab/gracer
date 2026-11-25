"""GRACER peak-memory benchmark — runs in an isolated subprocess.

A child process writes the sample to a temp FASTA before the measurement
window (``utils.memory_inputs``), so this process never holds the input and
the measurement captures only what gracer itself allocates as it streams the
file. This reflects
gracer's real advantage: it can process inputs larger than RAM.

Usage:
    python tools/bench_gracer_memory.py --n 50000 --backend nw
Outputs a single JSON line (utils.emit_memory_result) for "gracer_nw".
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
    with tempfile.TemporaryDirectory(prefix="gracer_mem_") as tmpdir:
        fasta_path, warm = memory_inputs(args.dataset, args.n, Path(tmpdir))

        # Warmup: load HMMs/PSSMs and JIT-compile NW kernel before the
        # measurement window, on a small in-memory slice of the sample.
        for _ in gracer.stream(
            warm,
            scheme=SCHEME,
            ncpu=args.ncpu,
            backend=args.backend,
            restrict=restrict,
            species=["Homo sapiens"],
        ):
            pass

        # The baseline reflects a caller who only has the file on disk; the
        # sample was written by a child process. peak_memory_mb runs gc.collect().
        del warm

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
    emit_memory_result(tool_name, peak)


if __name__ == "__main__":
    main()
