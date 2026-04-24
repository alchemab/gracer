"""
Collect failing sequences from each tool and save for manual inspection.

AirrNARCI is processed in batches to avoid memory pressure on large datasets.
ANARCI results are tagged with the species used (human vs fallback).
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
BATCH = 10_000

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


if __name__ == "__main__":
    print("Loading OAS data...", flush=True)
    df = pd.read_csv(OAS_FILE, skiprows=1, usecols=AA_COLS).dropna()
    all_seqs = df[AA_COLS].apply("".join, axis=1).drop_duplicates().tolist()
    N = len(all_seqs)
    print(f"  {N:,} unique sequences\n", flush=True)

    records = pd.DataFrame({"sequence": all_seqs})
    records["length"] = records["sequence"].str.len()

    # ── AirrNARCI (batched to limit memory) ───────────────────────────────────
    if HAS_AIRRNARCI:
        print(f"[1/4] AirrNARCI in batches of {BATCH:,}...", flush=True)
        failed_mask = []
        for start in range(0, N, BATCH):
            batch = all_seqs[start : start + BATCH]
            results = run_airrnarci(batch, scheme=SCHEME, ncpu=10)
            failed_mask.extend(not r.domains for r in results)
            print(f"  batch {start//BATCH + 1}/{-(-N//BATCH)}: {start+len(batch):,} done", flush=True)
        records["fail_airrnarci"] = failed_mask
        n_fail = sum(failed_mask)
        print(f"  failed: {n_fail:,} / {N:,} ({100*n_fail/N:.2f}%)\n", flush=True)
    else:
        records["fail_airrnarci"] = False

    # ── ANARCI (with species tracking) ────────────────────────────────────────
    if HAS_ANARCI:
        named = [(str(i), s) for i, s in enumerate(all_seqs)]
        print(f"[2/4] ANARCI on {N:,} sequences...", flush=True)
        with _silence_fd(1):
            numberings, _, hit_tables, _ = _anarci_run(named, scheme=SCHEME, output=False, ncpu=10)

        failed_anarci = []
        species_anarci = []
        for num, hits in zip(numberings, hit_tables):
            if num[0] is None:
                failed_anarci.append(True)
                species_anarci.append(None)
            else:
                failed_anarci.append(False)
                # hits[0] is the top hit; extract species
                top_species = hits[0]["species"] if hits else None
                species_anarci.append(top_species)

        records["fail_anarci"] = failed_anarci
        records["anarci_species"] = species_anarci
        n_fail = sum(failed_anarci)
        n_nonhuman = sum(1 for s in species_anarci if s is not None and s != "human")
        print(f"  failed   : {n_fail:,} / {N:,} ({100*n_fail/N:.2f}%)")
        print(f"  non-human: {n_nonhuman:,} / {N:,} ({100*n_nonhuman/N:.2f}%)\n", flush=True)
    else:
        records["fail_anarci"] = False
        records["anarci_species"] = None

    # ── immunum ───────────────────────────────────────────────────────────────
    if HAS_IMMUNUM:
        ann = _immunum.Annotator(chains=["H", "K", "L"], scheme=SCHEME)
        print(f"[3/4] immunum on {N:,} sequences...", flush=True)
        failed_immunum = [ann.number(seq).numbering is None for seq in all_seqs]
        records["fail_immunum"] = failed_immunum
        n_fail = sum(failed_immunum)
        print(f"  failed: {n_fail:,} / {N:,} ({100*n_fail/N:.2f}%)\n", flush=True)
    else:
        records["fail_immunum"] = False

    # ── antpack ───────────────────────────────────────────────────────────────
    if HAS_ANTPACK:
        sc = _SingleChainAnnotator(["H", "K", "L"], scheme=SCHEME)
        print(f"[4/4] antpack on {N:,} sequences...", flush=True)
        failed_antpack = [sc.analyze_seq(seq)[1] < 0.5 for seq in all_seqs]
        records["fail_antpack"] = failed_antpack
        n_fail = sum(failed_antpack)
        print(f"  failed: {n_fail:,} / {N:,} ({100*n_fail/N:.2f}%)\n", flush=True)
    else:
        records["fail_antpack"] = False

    # ── Save results ──────────────────────────────────────────────────────────
    out_dir = BENCHMARK_DIR / "results"
    out_dir.mkdir(exist_ok=True)

    # All failures combined
    fail_cols = [c for c in ["fail_airrnarci", "fail_anarci", "fail_immunum", "fail_antpack"] if c in records]
    any_fail = records[fail_cols].any(axis=1)
    failures_df = records[any_fail].copy()
    failures_df.to_csv(out_dir / "failures_all.csv", index=False)
    print(f"Saved {len(failures_df):,} sequences failing at least one tool → results/failures_all.csv")

    # ANARCI non-human fallbacks specifically
    if HAS_ANARCI:
        nonhuman_df = records[records["anarci_species"].notna() & (records["anarci_species"] != "human")]
        nonhuman_df.to_csv(out_dir / "anarci_nonhuman.csv", index=False)
        print(f"Saved {len(nonhuman_df):,} ANARCI non-human assignments → results/anarci_nonhuman.csv")

    # Per-tool failure subsets
    for col, label in [("fail_airrnarci", "airrnarci"), ("fail_anarci", "anarci"),
                       ("fail_immunum", "immunum"), ("fail_antpack", "antpack")]:
        if col in records:
            sub = records[records[col]][["sequence", "length"]]
            sub.to_csv(out_dir / f"failures_{label}.csv", index=False)
            print(f"Saved {len(sub):,} {label} failures → results/failures_{label}.csv")

    print("\nDone.")
