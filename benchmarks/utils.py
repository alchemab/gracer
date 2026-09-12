"""Shared utilities for benchmark scripts."""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

BENCHMARKS_DIR = Path(__file__).parent
DATA_DIR = BENCHMARKS_DIR / "data"
PERFORMANCE_RESULTS_DIR = BENCHMARKS_DIR / "performance" / "results"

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

# ── Download registry ─────────────────────────────────────────────────────────
#
# Missing dataset files are auto-downloaded into ``DATA_DIR`` on first
# ``load_all_sequences(name)`` call. Files persist until deleted.
#
# OAS bulk/paired URLs follow ``{OAS_BASE}/{kind}/{Study}/csv/{file}``. Study
# slug conventions vary; if a download 404s, look up the actual slug at
# https://opig.stats.ox.ac.uk/webapps/oas/ and update the entry.

_OAS_BASE = "https://opig.stats.ox.ac.uk/webapps/ngsdb"

DOWNLOAD_URLS: dict[str, str] = {
    # Bashford-Rogers 2013 — human heavy bulk
    "ERR220445_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Bashford-Rogers_2013/csv/ERR220445_Heavy_Bulk.csv.gz",
    # Corcoran 2016 — human light bulk (kappa / lambda)
    "ERR3004231_1_Light_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Corcoran_2016/csv/ERR3004231_1_Light_Bulk.csv.gz",
    "ERR3004232_1_Light_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Corcoran_2016/csv/ERR3004232_1_Light_Bulk.csv.gz",
    # Jaffe 2022 — human paired B-cell (single donor sample used by `paired`)
    "1287171_1_Paired_All.csv.gz":
        f"{_OAS_BASE}/paired/Jaffe_2022/csv/1287171_1_Paired_All.csv.gz",
    # Li 2017 — bactrian camel heavy bulk (VHH long-CDR3 rescue benchmark)
    "SRR3544217_1_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544217_1_Heavy_Bulk.csv.gz",
    "SRR3544218_1_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544218_1_Heavy_Bulk.csv.gz",
    "SRR3544219_1_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544219_1_Heavy_Bulk.csv.gz",
    "SRR3544220_1_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544220_1_Heavy_Bulk.csv.gz",
    "SRR3544222_1_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544222_1_Heavy_Bulk.csv.gz",
    # HIV donor heavy bulk (used by analyze_hiv_rescue.py long-CDR3 benchmark).
    # Study slugs are best-guess; if a download 404s, verify at OAS.
    "SRR4417619_Z258_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Huang_2016/csv/SRR4417619_Z258_Heavy_Bulk.csv.gz",
    "SRR6206386_CAP351_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Setliff_2018/csv/SRR6206386_CAP351_Heavy_Bulk.csv.gz",
    "SRR6266461_CAP256_Heavy_Bulk.csv.gz":
        f"{_OAS_BASE}/unpaired/Johnson_2018/csv/SRR6266461_CAP256_Heavy_Bulk.csv.gz",
    # OTS paired TCR — Wang 2024 HIV cohort (5 subjects). OTS lives under a
    # different webapp than OAS; slug best-guess, verify if download 404s.
    "SRR26157716_1_Paired_All.csv.gz":
        "https://opig.stats.ox.ac.uk/webapps/ots/paired/Wang_2024/csv/SRR26157716_1_Paired_All.csv.gz",
    "SRR26157719_1_Paired_All.csv.gz":
        "https://opig.stats.ox.ac.uk/webapps/ots/paired/Wang_2024/csv/SRR26157719_1_Paired_All.csv.gz",
    "SRR26157723_1_Paired_All.csv.gz":
        "https://opig.stats.ox.ac.uk/webapps/ots/paired/Wang_2024/csv/SRR26157723_1_Paired_All.csv.gz",
    "SRR26157747_1_Paired_All.csv.gz":
        "https://opig.stats.ox.ac.uk/webapps/ots/paired/Wang_2024/csv/SRR26157747_1_Paired_All.csv.gz",
    "SRR26157783_1_Paired_All.csv.gz":
        "https://opig.stats.ox.ac.uk/webapps/ots/paired/Wang_2024/csv/SRR26157783_1_Paired_All.csv.gz",
    # TheraSAbDab — therapeutic mAb sequences (heavy/light).
    "therasabdab.csv":
        "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/static/downloads/"
        "TheraSAbDab_SeqStruc_OnlineDownload.csv",
    # PLAbDab-nano — nanobody sequences with structure-linked provenance and
    # published CDR loops (the release archive is the full nanobody set).
    "plabdab_nano_vhh.csv.gz":
        "https://opig.stats.ox.ac.uk/webapps/plabdab-nano/static/downloads/all_sequences.csv.gz",
}


def ensure_dataset(dataset: str) -> None:
    """Download any missing files for ``dataset`` into ``DATA_DIR``.

    No-op if the file already exists. Raises ``FileNotFoundError`` with an
    actionable message when a URL is not registered.
    """
    paths = DATASETS.get(dataset)
    if paths is None:
        raise ValueError(f"Unknown dataset: {dataset!r}. Choose from: {list(DATASETS)}")
    for p in [paths] if isinstance(paths, Path) else paths:
        if p.exists() and p.stat().st_size > 0:
            continue
        url = DOWNLOAD_URLS.get(p.name)
        if url is None:
            raise FileNotFoundError(
                f"Missing dataset file: {p}\n"
                f"  No download URL registered for {p.name!r}.\n"
                f"  Fetch manually (OAS: https://opig.stats.ox.ac.uk/webapps/oas/) "
                f"and place at the path above, or add a URL to DOWNLOAD_URLS in "
                f"{Path(__file__).relative_to(BENCHMARKS_DIR.parent)}."
            )
        _download_file(url, p)


def _download_file(url: str, path: Path) -> None:
    """Stream ``url`` to ``path`` with an atomic rename on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"  Downloading {path.name} ← {url}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
            total = int(r.headers.get("Content-Length", 0) or 0)
            got = 0
            while True:
                buf = r.read(1 << 16)
                if not buf:
                    break
                fh.write(buf)
                got += len(buf)
                if total:
                    print(f"\r    {got/1e6:>6.1f} / {total/1e6:.1f} MB",
                          end="", flush=True)
        print(flush=True)
        tmp.rename(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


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
    """Load all amino acid sequences from a dataset as a flat list.

    Auto-downloads any missing files listed in ``DATASETS[dataset]`` (see
    ``ensure_dataset``). Existing files are left untouched.
    """
    ensure_dataset(dataset)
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
    include_children: bool = True,
) -> tuple[float, float]:
    """Run ``fn()`` while sampling RSS in a background thread. Returns
    ``(peak_delta_mb, elapsed_s)``. Baseline is captured after a ``gc.collect()``
    so caller-held state does not leak into the measurement.

    Each sample sums parent RSS with the RSS of every recursive child process
    alive at that instant. **This must stay on for any cross-tool comparison.**
    gracer does its work in a spawned ``multiprocessing.Pool``, so parent-only
    sampling attributes almost none of its footprint to it — it reported 2-5 MB
    at 100k sequences, against a real figure near 2 GB — and anarci likewise
    forks workers and Popens ``hmmscan``. Parent-only numbers are only
    meaningful for a single-process tool.

    Caveat: summing RSS over a process tree over-counts pages shared by fork on
    macOS, where psutil exposes no PSS, so a forking tool's number is an upper
    bound. gracer spawns rather than forks, so little is shared for it.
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


# ── Shared bench-script runner helpers ────────────────────────────────────────
#
# The speed and germline per-tool ``bench_*.py`` scripts share an identical
# "for each count, sample, warmup, repeat, report" loop. These helpers keep
# each per-tool script down to just its imports and a single ``time_*`` fn.

def repeat_time(label: str, fn: Callable[[], float], repeats: int) -> list[float]:
    """Call ``fn()`` ``repeats`` times, printing per-run and median seconds."""
    times: list[float] = []
    print(f"  {label}: ", end="", flush=True)
    for _ in range(repeats):
        t = fn()
        times.append(t)
        print(f"{t:7.2f}s", end="  ", flush=True)
    print(f"  median={np.median(times):.2f}s")
    return times


def sweep_counts(
    dataset: str,
    counts: Iterable[int],
    per_count: Callable[[list[str], list[tuple[str, str]]], dict[str, list[float]]],
) -> dict[int, dict[str, list[float]]]:
    """For each ``count``, sample the dataset and invoke ``per_count(plain, named)``.

    Handles the shared "load once, skip counts larger than the corpus"
    boilerplate so per-tool scripts only supply the timing calls.
    """
    all_seqs = load_all_sequences(dataset)
    print(f"  {len(all_seqs):,} sequences available")
    results: dict[int, dict[str, list[float]]] = {}
    for count in counts:
        if count > len(all_seqs):
            print(f"  Skipping {count:,} — only {len(all_seqs):,} sequences available")
            continue
        plain, named = sample_sequences(all_seqs, count)
        results[count] = per_count(plain, named)
    return results


def save_bench_results(
    results: dict[int, dict[str, list[float]]], out_dir: Path, filename: str,
) -> Path:
    """Serialize per-count timings to JSON under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / filename
    with open(out, "w") as fh:
        json.dump({str(k): v for k, v in results.items()}, fh, indent=2)
    print(f"\nData → {out}")
    return out


def make_bench_parser(description: str) -> argparse.ArgumentParser:
    """Return an argparse parser preloaded with the common bench-CLI knobs."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    parser.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=os.cpu_count())
    parser.add_argument("--outdir", type=Path, default=PERFORMANCE_RESULTS_DIR)
    return parser
