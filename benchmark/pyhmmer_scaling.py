"""
Profile pyhmmer scaling: hmmscan vs hmmsearch, varying ncpu.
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

# ── hmmsearch comparison ──────────────────────────────────────────────────────
print()
print("── hmmsearch (query=HMM, target=sequences) ──────────────────────────────")
print(f"{'ncpu':>6}  {'search_min':>11}  {'speedup':>8}  {'vs_scan_1cpu':>13}")
print("-" * 50)

scan_baseline = None
search_baseline = None

# get hmmscan ncpu=1 baseline from above
scan_1cpu = run_scan(1, repeats=3)
scan_baseline = min(scan_1cpu)

for ncpu in cpu_counts:
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        list(pyhmmer.hmmer.hmmsearch(hmms, digital_seqs, cpus=ncpu, E=1e5, domE=1e5))
        ts.append(time.perf_counter() - t0)

    t_min = min(ts)
    if search_baseline is None:
        search_baseline = t_min

    speedup_vs_self = search_baseline / t_min
    speedup_vs_scan = scan_baseline / t_min

    print(
        f"{ncpu:>6}  {t_min:>10.3f}s  {speedup_vs_self:>7.2f}x  {speedup_vs_scan:>12.2f}x"
    )

print()
print(f"hmmscan  ncpu=1 baseline: {scan_baseline:.3f}s")
print(f"hmmsearch ncpu=1 baseline: {search_baseline:.3f}s")

# ── heavy-chain-only hmmscan ──────────────────────────────────────────────────
print()
print("── hmmscan, heavy-chain HMM only ────────────────────────────────────────")
hmms_h_only = [h for h in hmms if h.name.endswith("_H")]
print(f"HMMs used: {[h.name for h in hmms_h_only]}")
print(f"{'ncpu':>6}  {'scan_min':>9}  {'speedup_vs_3hmm':>16}")
print("-" * 40)

h_baseline = None
for ncpu in cpu_counts:
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        list(pyhmmer.hmmer.hmmscan(digital_seqs, hmms_h_only, cpus=ncpu, E=1e5, domE=1e5))
        ts.append(time.perf_counter() - t0)
    t_min = min(ts)
    if h_baseline is None:
        h_baseline = t_min
    # compare against 3-HMM hmmscan at same ncpu
    ts_3hmm = run_scan(ncpu, repeats=2)
    speedup = min(ts_3hmm) / t_min
    print(f"{ncpu:>6}  {t_min:>8.3f}s  {speedup:>15.2f}x")
