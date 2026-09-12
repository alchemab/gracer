"""ANARCI peak-RSS memory benchmark — isolated subprocess.

The sample is written to a temp FASTA before the measurement window and the
in-memory list is dropped. The measured ``run()`` re-reads the FASTA into a
named ``[(id, seq), ...]`` list, then calls ``run_anarci`` which internally
forks ``ncpu`` Python workers and each Popens ``hmmscan``.

RSS is sampled over the whole process tree (peak_rss_mb's default) so the hmmscan
processes and forked Pool workers are captured. Note: on macOS this
over-counts fork-shared pages (no PSS available), so the reported number is
an upper bound on true residency.

Usage:
    python tools/bench_anarci_memory.py --n 50000
Outputs a single JSON line: {"tool": "anarci", "peak_mb": ..., "elapsed_s": ...}
"""
from __future__ import annotations
import argparse, gc, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import (
    SCHEME, chain_restrict, load_all_sequences, peak_rss_mb,
    read_fasta_named, sample_sequences, silence_fd, write_fasta_sample,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"

try:
    from anarci import run_anarci as _anarci_run
    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False


def main():
    if not HAS_ANARCI:
        print(json.dumps({"error": "anarci not installed"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)
    parser.add_argument("--label", default="anarci",
                        help="Tool name emitted in JSON — lets memory.py "
                             "distinguish anarci variants (e.g. anarci_1cpu).")
    args = parser.parse_args()

    allow = chain_restrict(args.dataset)["anarci"]
    all_seqs = load_all_sequences(args.dataset)
    plain, _ = sample_sequences(all_seqs, args.n)

    with tempfile.TemporaryDirectory(prefix="anarci_mem_") as tmpdir:
        fasta_path = write_fasta_sample(plain, Path(tmpdir) / "input.fasta")

        # Warmup: pay the HMM-load + Pool-startup cost outside the measurement
        # window so peak reflects steady-state behaviour on the real input.
        warm_named = [(f"seq_{i}", s) for i, s in enumerate(plain[:min(100, len(plain))])]
        with silence_fd(1):
            _anarci_run(warm_named, scheme=SCHEME, output=False, ncpu=args.ncpu,
                        allow=allow, allowed_species=["human"])

        del all_seqs, plain, warm_named
        gc.collect()

        def run():
            named = read_fasta_named(fasta_path)
            with silence_fd(1):
                _anarci_run(named, scheme=SCHEME, output=False, ncpu=args.ncpu,
                            allow=allow, allowed_species=["human"])

        mem, elapsed = peak_rss_mb(run)  # whole tree (the default)

    print(json.dumps({"tool": args.label, "peak_mb": mem, "elapsed_s": elapsed}))


if __name__ == "__main__":
    main()
