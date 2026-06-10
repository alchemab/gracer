"""AntPack peak-RSS memory benchmark — runs in an isolated subprocess.

Usage:
    python tools/bench_antpack_memory.py --n 50000
Outputs a single JSON line: {"tool": "antpack_batch", "peak_mb": ..., "elapsed_s": ...}
"""
from __future__ import annotations
import argparse, json, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import SCHEME, chain_restrict, load_all_sequences, sample_sequences
import psutil

RESULTS_DIR = Path(__file__).parent.parent / "results"

try:
    from antpack import SingleChainAnnotator as _SCA
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False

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

    # Warmup: initialise the annotator and run a small batch before the measurement window.
    sc_warm = _SCA(chains, scheme=SCHEME)
    sc_warm.analyze_seqs(plain[:min(100, len(plain))])

    def run():
        sc = _SCA(chains, scheme=SCHEME)
        sc.analyze_seqs(plain)

    mem, elapsed = peak_rss_mb(run)
    print(json.dumps({"tool": "antpack_batch", "peak_mb": mem, "elapsed_s": elapsed}))

if __name__ == "__main__":
    main()
