"""Attribute one pool worker's memory to what it loads.

gracer's peak memory below the pool-sizing crossover is the per-worker cost
times the worker count, so "why is gracer heavier than AntPack at 10k
sequences" is really "what is in a worker". This walks the load in the order a
worker hits it, sampling physical footprint (as ``memory.py`` reports; see
``benchmarks/mem_sampler.py``) and RSS after each step, then scans one sequence
and a thousand more to separate the fixed first-use allocation from the
marginal per-sequence cost. Footprint excludes clean shared pages such as
mapped library code, which RSS counts in every worker.

Two things are deliberate. Load order is significant, because whatever imports
numpy first is charged for it. And the sample FASTA is written by a *separate*
process and re-read here with a minimal parser, because ``benchmarks.utils``
imports pandas: pulling that into this interpreter would put ~90 MB into the
baseline and leave the "+ numpy" row reading 0.0 MB.

Usage (from the repository root):
    python -m benchmarks.performance.tools.bench_worker_footprint --backend hmmer
    python -m benchmarks.performance.tools.bench_worker_footprint --backend nw
    python -m benchmarks.performance.tools.bench_worker_footprint --fasta my.fasta
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import psutil

_PROC = psutil.Process(os.getpid())
_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "benchmarks"))
from mem_sampler import footprint_bytes  # noqa: E402  (psutil + ctypes only)


def _mem_mb() -> tuple[float, float]:
    """(footprint, rss) of this process, in MB."""
    return footprint_bytes(_PROC) / 2**20, _PROC.memory_info().rss / 2**20


def _read_fasta(path: Path) -> list[str]:
    """Minimal parser — avoids importing Bio or pandas into this process."""
    seqs, cur = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return seqs


def _write_sample(dataset: str, n: int, dest: Path) -> None:
    """Materialise the sample in a subprocess, so pandas stays out of here."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from utils import load_all_sequences, sample_sequences\n"
        "seqs, _ = sample_sequences(load_all_sequences(%r), %d)\n"
        "open(%r, 'w').write(''.join('>s%%d\\n%%s\\n' %% (i, s) for i, s in enumerate(seqs)))\n"
        % (str(_REPO / "benchmarks"), dataset, n, str(dest))
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="hmmer", choices=["hmmer", "nw"])
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument(
        "--fasta",
        type=Path,
        default=None,
        help="Sequences to scan; sampled from --dataset if omitted",
    )
    args = parser.parse_args()

    fasta = args.fasta
    if fasta is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fasta = Path(tmpdir) / "sample.fasta"
            _write_sample(args.dataset, 1_001, fasta)
            seqs = _read_fasta(fasta)
    else:
        seqs = _read_fasta(fasta)
    if len(seqs) < 2:
        sys.exit(f"{fasta} has {len(seqs)} sequences; need at least 2")

    rows: list[tuple[str, tuple[float, float]]] = [("bare interpreter", _mem_mb())]

    def step(label: str, fn) -> None:
        fn()
        rows.append((label, _mem_mb()))

    def _numpy() -> None:
        import numpy  # noqa: F401

    def _pyhmmer() -> None:
        import pyhmmer  # noqa: F401

    def _runner() -> None:
        import gracer.runner.core  # noqa: F401

    def _numba() -> None:
        import numba  # noqa: F401

    def _profiles() -> None:
        from gracer.numbering.profiles import get_filtered_profiles

        get_filtered_profiles(None, None)

    def _hmms() -> None:
        from gracer.loci import IG_CHAINS
        from gracer.runner.workers import _hmm_pool_init

        _hmm_pool_init(IG_CHAINS, None)

    def _germline() -> None:
        from gracer.annotation import germline

        germline._ensure_loaded()

    step("+ numpy", _numpy)
    step("+ pyhmmer", _pyhmmer)
    step("+ gracer.runner.core", _runner)
    # Before the backend step: the hmmer initializer loads the germline
    # tables too (pool._freeze_worker_heap), so loading them after it put
    # them in the "+ HMMs" row and left this one reading ~0.
    step("+ germline database", _germline)
    if args.backend == "nw":
        step("+ numba", _numba)
        step("+ NW profiles", _profiles)
    else:
        step("+ HMMs", _hmms)

    import gracer

    def _scan(subset: list[str]):
        return lambda: list(gracer.stream(subset, backend=args.backend, ncpu=1))

    step("+ first sequence scanned", _scan(seqs[:1]))
    step(f"+ {len(seqs) - 1:,} more sequences", _scan(seqs[1:]))

    print(f"\n=== {args.backend} worker footprint ({len(seqs):,} sequences) ===")
    print(f"{'step':<30} {'fp delta':>9} {'fp total':>9} {'rss delta':>10} {'rss total':>10}")
    for i, (label, (fp, rss)) in enumerate(rows):
        dfp, drss = (fp, rss) if i == 0 else (fp - rows[i - 1][1][0], rss - rows[i - 1][1][1])
        print(f"{label:<30} {dfp:>9.1f} {fp:>9.1f} {drss:>10.1f} {rss:>10.1f}")


if __name__ == "__main__":
    main()
