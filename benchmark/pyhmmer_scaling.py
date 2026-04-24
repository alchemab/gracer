"""
Profile pyhmmer scaling: how does hmmscan throughput change with ncpu?
Separates raw C scan time from Python post-processing overhead.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyhmmer

from airrnarci.hmm import _get_hmms, _parse_hmmer_query, HMM_path

# ── Load OAS data ─────────────────────────────────────────────────────────────
AA_COLS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]
df = pd.read_csv("ERR220445_Heavy_Bulk.csv.gz", skiprows=1, usecols=AA_COLS).dropna()
all_seqs = (
    df[AA_COLS].apply("".join, axis=1).drop_duplicates().tolist()
)
print(f"Loaded {len(all_seqs):,} unique sequences\n")

N = 10_000
seqs = all_seqs[:N]

alphabet = pyhmmer.easel.Alphabet.amino()
digital_seqs = [
    pyhmmer.easel.TextSequence(name=str(i).encode(), sequence=s).digitize(alphabet)
    for i, s in enumerate(seqs)
]
hmms = _get_hmms("germline")

print(f"HMM database: {len(hmms)} profiles, lengths {[h.M for h in hmms]}")
print(f"Sequences: {N:,}")
print()

# ── Helper: time one hmmscan call ─────────────────────────────────────────────
def run_scan(ncpu: int, repeats: int = 3) -> list[float]:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        list(pyhmmer.hmmer.hmmscan(digital_seqs, hmms, cpus=ncpu, E=1e5, domE=1e5))
        times.append(time.perf_counter() - t0)
    return times


def run_scan_plus_parse(ncpu: int, repeats: int = 3) -> list[float]:
    """Time full run_hmmer: scan + Python parse."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        all_tophits = list(
            pyhmmer.hmmer.hmmscan(digital_seqs, hmms, cpus=ncpu, E=1e5, domE=1e5)
        )
        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(_parse_hmmer_query, th, len(seqs[i]), 80, None)
                for i, th in enumerate(all_tophits)
            ]
        [f.result() for f in futures]
        times.append(time.perf_counter() - t0)
    return times


# ── Measure Python parse overhead at ncpu=1 ──────────────────────────────────
print("Measuring parse overhead (scan result already available)...")
all_tophits_cached = list(
    pyhmmer.hmmer.hmmscan(digital_seqs, hmms, cpus=1, E=1e5, domE=1e5)
)

parse_times = []
for _ in range(3):
    t0 = time.perf_counter()
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(_parse_hmmer_query, th, len(seqs[i]), 80, None)
            for i, th in enumerate(all_tophits_cached)
        ]
    [f.result() for f in futures]
    parse_times.append(time.perf_counter() - t0)
print(f"  Parse only (ThreadPoolExecutor, N={N:,}): {min(parse_times):.3f}s\n")

# ── Scaling table ─────────────────────────────────────────────────────────────
cpu_counts = [1, 2, 4, 6, 8, 10]
baseline = None

print(f"{'ncpu':>6}  {'scan_min':>9}  {'total_min':>10}  {'speedup_scan':>13}  {'parse_frac':>11}")
print("-" * 60)

for ncpu in cpu_counts:
    scan_ts = run_scan(ncpu)
    total_ts = run_scan_plus_parse(ncpu)

    scan_min = min(scan_ts)
    total_min = min(total_ts)

    if baseline is None:
        baseline = scan_min

    speedup = baseline / scan_min
    parse_frac = (total_min - scan_min) / total_min * 100

    print(
        f"{ncpu:>6}  {scan_min:>8.3f}s  {total_min:>9.3f}s  {speedup:>12.2f}x  {parse_frac:>10.1f}%"
    )
