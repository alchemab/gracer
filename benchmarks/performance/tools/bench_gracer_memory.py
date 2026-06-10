"""GRACER peak-RSS memory benchmark — runs in an isolated subprocess.

Usage:
    python tools/bench_gracer_memory.py --n 50000 --backend profile_nw
Outputs a single JSON line: {"tool": "gracer_nw", "peak_mb": ..., "elapsed_s": ...}
"""
from __future__ import annotations
import argparse, json, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import SCHEME, chain_restrict, load_all_sequences, sample_sequences
import psutil

RESULTS_DIR = Path(__file__).parent.parent / "results"

try:
    from gracer import stream_gracer as _stream_gracer
    HAS_GRACER = True
except ImportError:
    HAS_GRACER = False

def peak_rss_mb(fn, interval=0.05):
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    samples = [baseline]
    stop = threading.Event()
    def _sample():
        while not stop.is_set():
            try: samples.append(proc.memory_info().rss)
            except: break
            time.sleep(interval)
    t = threading.Thread(target=_sample, daemon=True)
    t.start()
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    stop.set(); t.join()
    return (max(samples) - baseline) / 1024**2, elapsed

def main():
    if not HAS_GRACER:
        print(json.dumps({"error": "gracer not installed"}))
        sys.exit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="oas_heavy")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--ncpu", type=int, default=10)
    parser.add_argument("--backend", default="hmmer", choices=["hmmer", "profile_nw"])
    args = parser.parse_args()

    restrict = chain_restrict(args.dataset)["gracer"]
    all_seqs = load_all_sequences(args.dataset)
    plain, _ = sample_sequences(all_seqs, args.n)

    # Warmup: load HMMs/PSSMs and JIT-compile NW kernel before the measurement window.
    for _ in _stream_gracer(plain[:min(100, len(plain))], scheme=SCHEME, ncpu=args.ncpu,
                            backend=args.backend, restrict=restrict, species=["Homo sapiens"]):
        pass

    def run():
        for _ in _stream_gracer(plain, scheme=SCHEME, ncpu=args.ncpu,
                                backend=args.backend, restrict=restrict,
                                species=["Homo sapiens"]):
            pass

    mem, elapsed = peak_rss_mb(run)
    tool_name = "gracer_hmmer" if args.backend == "hmmer" else "gracer_nw"
    print(json.dumps({"tool": tool_name, "peak_mb": mem, "elapsed_s": elapsed}))

if __name__ == "__main__":
    main()
