"""Shared utilities for benchmark scripts."""
from __future__ import annotations

import contextlib
import gc
import os
import threading
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

BENCHMARKS_DIR = Path(__file__).parent
DATA_DIR = BENCHMARKS_DIR / "data"

DATASETS = {
    "oas_heavy": DATA_DIR / "ERR220445_Heavy_Bulk.csv.gz",
    "oas_kappa": DATA_DIR / "ERR3004231_1_Light_Bulk.csv.gz",
    "oas_lambda": DATA_DIR / "ERR3004232_1_Light_Bulk.csv.gz",
    "paired": DATA_DIR / "1287171_1_Paired_All.csv.gz",
    "therasabdab": DATA_DIR / "therasabdab.csv",
    # OTS paired TCR — Wang et al. 2024 (HIV cohort, 5 subjects: p1, p2, p3, p5, p7)
    "ots_paired": [
        DATA_DIR / "SRR26157716_1_Paired_All.csv.gz",
        DATA_DIR / "SRR26157719_1_Paired_All.csv.gz",
        DATA_DIR / "SRR26157723_1_Paired_All.csv.gz",
        DATA_DIR / "SRR26157747_1_Paired_All.csv.gz",
        DATA_DIR / "SRR26157783_1_Paired_All.csv.gz",
    ],
    # PLAbDab-nano VHH — 4,457 sequences with structure-linked provenance
    # and pre-annotated CDR loops from OPIG's SabDab-nano curation pipeline.
    "plabdab_nano_vhh": DATA_DIR / "plabdab_nano_vhh.csv.gz",
    # OAS bactrian camel heavy bulk (Li et al. 2017) — raw sequences used to
    # measure the §2.7 long-CDR3 rescue rate on VHH.
    "oas_camelid_heavy": [
        DATA_DIR / "SRR3544217_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544218_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544219_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544220_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544222_1_Heavy_Bulk.csv.gz",
    ],
    # HIV donor bulk heavy — used for large-N memory scaling tests (§3.2).
    # Concatenation of 3 donor samples yielding ~2.6M unique sequences.
    "hiv_bulk_heavy": [
        DATA_DIR / "hiv_bulk" / "SRR4417619_Z258_Heavy_Bulk.csv.gz",
        DATA_DIR / "hiv_bulk" / "SRR6206386_CAP351_Heavy_Bulk.csv.gz",
        DATA_DIR / "hiv_bulk" / "SRR6266461_CAP256_Heavy_Bulk.csv.gz",
    ],
}

SCHEME = "imgt"

IMGT_REGIONS = {
    "fwr1_aa": (1, 26),
    "cdr1_aa": (27, 38),
    "fwr2_aa": (39, 55),
    "cdr2_aa": (56, 65),
    "fwr3_aa": (66, 104),
    "cdr3_aa": (105, 117),
    "fwr4_aa": (118, 128),
}
REGION_COLS = list(IMGT_REGIONS.keys())


def load_all_sequences(dataset: str) -> list[str]:
    """Load all amino acid sequences from a dataset as a flat list."""
    path = DATASETS[dataset]
    if dataset in ("oas_heavy", "oas_kappa", "oas_lambda"):
        df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"])
        return df["sequence_alignment_aa"].dropna().drop_duplicates().tolist()
    elif dataset == "paired":
        df = pd.read_csv(
            path,
            skiprows=1,
            usecols=["sequence_alignment_aa_heavy", "sequence_alignment_aa_light"],
        )
        heavy = df["sequence_alignment_aa_heavy"].dropna().tolist()
        light = df["sequence_alignment_aa_light"].dropna().tolist()
        return heavy + light
    elif dataset == "therasabdab":
        df = pd.read_csv(path)
        heavy = df["HeavySequence"].dropna().tolist()
        light = df["LightSequence"].dropna().tolist()
        return (heavy + light)
    elif dataset == "hiv_bulk_heavy":
        all_seqs: list[str] = []
        for p in path:
            df = pd.read_csv(p, skiprows=1, usecols=["sequence_alignment_aa"])
            all_seqs.extend(df["sequence_alignment_aa"].dropna().tolist())
        # De-dup across files
        return list(dict.fromkeys(all_seqs))
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}. Choose from: {list(DATASETS)}")


def sample_sequences(
    seqs: list[str], n: int, seed: int = 42
) -> tuple[list[str], list[tuple[str, str]]]:
    """Sample n sequences; return (plain_list, named_tuples_for_anarci)."""
    n = min(n, len(seqs))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(seqs), size=n, replace=False)
    plain = [seqs[i] for i in idx]
    named = [(f"seq_{i}", seqs[i]) for i in idx]
    return plain, named


def chain_restrict(dataset: str) -> dict:
    """Return per-tool chain type restrictions based on dataset."""
    if dataset == "oas_heavy":
        return {"gracer": {"H"}, "anarci": {"H"}, "antpack_immunum": ["H"]}
    if dataset == "oas_kappa":
        return {"gracer": {"K"}, "anarci": {"K"}, "antpack_immunum": ["K"]}
    if dataset == "oas_lambda":
        return {"gracer": {"L"}, "anarci": {"L"}, "antpack_immunum": ["L"]}
    if dataset == "ots_paired":
        return {"gracer": {"A", "B"}, "anarci": {"A", "B"}, "antpack_immunum": ["A", "B"]}
    if dataset == "plabdab_nano_vhh":
        return {"gracer": {"H"}, "anarci": {"H"}, "antpack_immunum": ["H"]}
    if dataset == "oas_camelid_heavy":
        return {"gracer": {"H"}, "anarci": {"H"}, "antpack_immunum": ["H"]}
    if dataset == "hiv_bulk_heavy":
        return {"gracer": {"H"}, "anarci": {"H"}, "antpack_immunum": ["H"]}
    # For mixed-chain datasets, explicitly allow all chain types (never pass None/empty)
    return {"gracer": {"H", "K", "L"}, "anarci": {"H", "K", "L"}, "antpack_immunum": ["H", "K", "L"]}


def region_from_pos_aa(pairs: list[tuple]) -> dict[str, str | None]:
    """Extract CDR/FWR AA strings from (imgt_pos, aa) pairs."""
    buckets: dict[str, list[str]] = {r: [] for r in REGION_COLS}
    for pos, aa in pairs:
        if aa == "-":
            continue
        ipos = pos if isinstance(pos, int) else int("".join(c for c in str(pos) if c.isdigit()))
        for r, (lo, hi) in IMGT_REGIONS.items():
            if lo <= ipos <= hi:
                buckets[r].append(aa)
                break
    return {r: "".join(v) or None for r, v in buckets.items()}


def numbering_str(pairs: list[tuple]) -> str:
    """Format numbering as 'pos:aa|pos:aa|...' string."""
    parts = []
    for pos, aa in pairs:
        if isinstance(pos, tuple):
            p, ins = pos
            label = f"{p}{ins.strip()}"
        else:
            label = str(pos)
        parts.append(f"{label}:{aa}")
    return "|".join(parts)


def write_fasta_sample(seqs: Iterable[str], path: Path) -> Path:
    """Write ``seqs`` to ``path`` as FASTA with ``seq_{i}`` ids. Returns ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">seq_{i}\n{s}\n")
    return path


def read_fasta_seqs(path: Path) -> list[str]:
    """Read a FASTA file into a plain sequence list."""
    seqs: list[str] = []
    current: list[str] = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
            else:
                current.append(line.strip())
        if current:
            seqs.append("".join(current))
    return seqs


def read_fasta_named(path: Path) -> list[tuple[str, str]]:
    """Read a FASTA file into an ``[(id, seq), ...]`` list (for anarci)."""
    named: list[tuple[str, str]] = []
    cur_id: str | None = None
    cur_seq: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if cur_id is not None:
                    named.append((cur_id, "".join(cur_seq)))
                cur_id = line[1:].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line.strip())
        if cur_id is not None:
            named.append((cur_id, "".join(cur_seq)))
    return named


def peak_rss_mb(
    fn: Callable[[], None],
    interval: float = 0.05,
    include_children: bool = False,
) -> tuple[float, float]:
    """Run ``fn()`` while sampling RSS in a background thread. Returns
    ``(peak_delta_mb, elapsed_s)``. Baseline is captured after a ``gc.collect()``
    so caller-held state does not leak into the measurement.

    If ``include_children`` is True, each sample sums parent RSS with the RSS
    of every recursive child process alive at that instant — needed for tools
    like anarci that Popen ``hmmscan`` and fork worker processes. This
    over-counts fork-shared pages on macOS (no PSS available), so the number
    is an upper bound.
    """
    import psutil

    proc = psutil.Process()
    gc.collect()

    def _snapshot() -> int:
        rss = proc.memory_info().rss
        if include_children:
            try:
                for child in proc.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
                        pass
            except psutil.NoSuchProcess:
                pass
        return rss

    baseline = _snapshot()
    samples = [baseline]
    stop = threading.Event()

    def _sample() -> None:
        while not stop.is_set():
            try:
                samples.append(_snapshot())
            except Exception:
                break
            time.sleep(interval)

    t = threading.Thread(target=_sample, daemon=True)
    t.start()
    t0 = time.perf_counter()
    try:
        fn()
    finally:
        elapsed = time.perf_counter() - t0
        stop.set()
        t.join()
    return (max(samples) - baseline) / 1024 ** 2, elapsed


@contextlib.contextmanager
def silence_fd(fd: int = 1):
    """Redirect a file descriptor to /dev/null (affects child processes too)."""
    saved = os.dup(fd)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, fd)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)
