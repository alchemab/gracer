"""ANARCII peak-memory benchmark — runs in an isolated subprocess.

The sample is written to a temp FASTA before the measurement window and the
in-memory list is dropped. The measured ``run()`` re-reads the FASTA into a
plain list and calls ``Anarcii.number`` on it, as the speed benchmark does
(accuracy model, CPU). The model is loaded and warmed up before the window, so
the peak covers numbering the input, not the first weight load.

ANARCII is designed for GPU inference and numbers ~38 sequences per second on
CPU, so this tool is opt-in: 50,000 sequences take ~20 minutes.

Usage:
    python tools/bench_anarcii_memory.py --n 10000
Outputs a single JSON line (utils.emit_memory_result) for "anarcii".
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import emit_memory_result, memory_inputs, peak_memory_mb, read_fasta_seqs

try:
    from anarcii import Anarcii as _Anarcii

    HAS_ANARCII = True
except ImportError:
    HAS_ANARCII = False


def main():
    if not HAS_ANARCII:
        print(json.dumps({"error": "anarcii not installed"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="anarcii_mem_") as tmpdir:
        fasta_path, warm = memory_inputs(args.dataset, args.n, Path(tmpdir))

        # Load the model and run a small batch before the measurement window.
        model = _Anarcii(seq_type="antibody", cpu=True, ncpu=args.ncpu)
        model.number(warm)
        del warm

        def run():
            seqs = read_fasta_seqs(fasta_path)
            model.number(seqs)

        peak = peak_memory_mb(run)

    emit_memory_result("anarcii", peak)


if __name__ == "__main__":
    main()
