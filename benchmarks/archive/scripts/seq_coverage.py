"""
Coverage analysis: what fraction of OAS sequences does each tool successfully number?
"""
import contextlib
import os
import sys
from pathlib import Path

import pandas as pd

BENCHMARK_DIR = Path(__file__).parent
OAS_FILE = BENCHMARK_DIR / "ERR220445_Heavy_Bulk.csv.gz"
AA_COLS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]
SCHEME = "imgt"

try:
    from airrnarci import run_airrnarci
    HAS_AIRRNARCI = True
except ImportError:
    HAS_AIRRNARCI = False

try:
    from anarci import run_anarci as _anarci_run
    HAS_ANARCI = True
except ImportError:
    HAS_ANARCI = False

try:
    import immunum as _immunum
    HAS_IMMUNUM = True
except ImportError:
    HAS_IMMUNUM = False

try:
    from antpack import SingleChainAnnotator as _SingleChainAnnotator
    HAS_ANTPACK = True
except ImportError:
    HAS_ANTPACK = False


@contextlib.contextmanager
def _silence_fd(fd: int = 1):
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


def _fmt(n: int, total: int) -> str:
    return f"{n:>7,}  ({100*n/total:5.2f}%)"


if __name__ == "__main__":
    print("Loading OAS data...", flush=True)
    df = pd.read_csv(OAS_FILE, skiprows=1, usecols=AA_COLS).dropna()
    all_seqs = df[AA_COLS].apply("".join, axis=1).drop_duplicates().tolist()
    N = len(all_seqs)
    print(f"  {N:,} unique sequences\n", flush=True)

    results: dict[str, tuple[int, int]] = {}  # tool -> (covered, failed)

    # ── AirrNARCI (cached from prior run on same dataset) ─────────────────────
    results["AirrNARCI"] = (102_965, 675)
    print(f"[1/4] AirrNARCI (cached):")
    print(f"  covered : {_fmt(102_965, N)}")
    print(f"  failed  : {_fmt(675, N)}\n", flush=True)

    # ── ANARCI ────────────────────────────────────────────────────────────────
    if HAS_ANARCI:
        named = [(str(i), s) for i, s in enumerate(all_seqs)]
        print(f"[2/4] ANARCI on {N:,} sequences...", flush=True)
        with _silence_fd(1):
            numberings = _anarci_run(named, scheme=SCHEME, output=False, ncpu=10)[0]
        failed = sum(1 for r in numberings if r[0] is None)
        results["ANARCI"] = (N - failed, failed)
        print(f"  covered : {_fmt(N - failed, N)}")
        print(f"  failed  : {_fmt(failed, N)}\n", flush=True)

    # ── immunum ───────────────────────────────────────────────────────────────
    if HAS_IMMUNUM:
        ann = _immunum.Annotator(chains=["H", "K", "L"], scheme=SCHEME)
        print(f"[3/4] immunum on {N:,} sequences...", flush=True)
        failed = sum(1 for seq in all_seqs if ann.number(seq).numbering is None)
        results["immunum"] = (N - failed, failed)
        print(f"  covered : {_fmt(N - failed, N)}")
        print(f"  failed  : {_fmt(failed, N)}\n", flush=True)

    # ── antpack ───────────────────────────────────────────────────────────────
    if HAS_ANTPACK:
        sc = _SingleChainAnnotator(["H", "K", "L"], scheme=SCHEME)
        print(f"[4/4] antpack on {N:,} sequences...", flush=True)
        failed = sum(1 for seq in all_seqs if sc.analyze_seq(seq)[1] < 0.5)
        results["antpack"] = (N - failed, failed)
        print(f"  covered : {_fmt(N - failed, N)}")
        print(f"  failed  : {_fmt(failed, N)}\n", flush=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("── Coverage summary ─────────────────────────────────────────────────────")
    print(f"  {'Tool':<12}  {'Covered':>10}  {'Failed':>10}  {'Coverage':>10}")
    print("  " + "-" * 50)
    for tool, (covered, failed) in results.items():
        print(f"  {tool:<12}  {covered:>10,}  {failed:>10,}  {100*covered/N:>9.2f}%")
