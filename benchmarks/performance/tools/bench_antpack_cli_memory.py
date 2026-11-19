"""AntPack command-line (``AntPack-CLI --offline``) peak-memory benchmark.

AntPack's Python API takes an in-memory list (bench_antpack_memory.py). Its
command-line tool also has an ``--offline`` mode that reads the FASTA one
record at a time and keeps results in temporary files, which it documents as
having "minimal memory usage". This measures that mode on the same sample.

``--fasta`` skips V/J assignment, so like bench_antpack_memory.py this times
numbering only. The CLI writes its temporary files to the working directory,
so it runs in a temp directory. Peak is sampled over the whole process tree,
which includes the CLI subprocess.

Usage:
    python tools/bench_antpack_cli_memory.py --n 50000
Outputs a single JSON line (utils.emit_memory_result) for "antpack_cli".
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME,
    emit_memory_result,
    load_all_sequences,
    peak_memory_mb,
    sample_sequences,
    write_fasta_sample,
)


def _cli() -> str | None:
    beside = Path(sys.executable).parent / "AntPack-CLI"
    return str(beside) if beside.exists() else shutil.which("AntPack-CLI")


def main():
    cli = _cli()
    if cli is None:
        print(json.dumps({"error": "AntPack-CLI not found"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)  # unused: the CLI is single-threaded
    args = parser.parse_args()

    all_seqs = load_all_sequences(args.dataset)
    plain, _ = sample_sequences(all_seqs, args.n)

    with tempfile.TemporaryDirectory(prefix="antpack_cli_mem_") as tmpdir:
        fasta_path = write_fasta_sample(plain, Path(tmpdir) / "input.fasta")
        del all_seqs, plain
        gc.collect()

        def run():
            subprocess.run(
                [cli, str(fasta_path), str(Path(tmpdir) / "out"), "human", SCHEME]
                + ["--offline", "--fasta"],
                cwd=tmpdir,
                check=True,
                stdout=subprocess.DEVNULL,
            )

        peak = peak_memory_mb(run)

    emit_memory_result("antpack_cli", peak)


if __name__ == "__main__":
    main()
