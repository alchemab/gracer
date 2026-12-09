"""Shared utilities for benchmark scripts."""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import multiprocessing
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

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
    # OTS paired mouse TCR: Ke et al. 2023 (C57BL/6 lymph-node CD4+ Tfh, all 4
    # runs) and Larrayoz et al. 2023 (bone-marrow CD3+, its two largest runs),
    # the two mouse studies in OTS; species of the TCR call
    # (qualitative/species_call_accuracy.py --db tcr).
    "ots_mouse_paired": [
        DATA_DIR / "SRR21989196_1_Paired_All.csv.gz",
        DATA_DIR / "SRR21989198_1_Paired_All.csv.gz",
        DATA_DIR / "SRR21989200_1_Paired_All.csv.gz",
        DATA_DIR / "SRR21989202_1_Paired_All.csv.gz",
        DATA_DIR / "SRR22742027_1_Paired_All.csv.gz",
        DATA_DIR / "SRR22742036_1_Paired_All.csv.gz",
    ],
    # PLAbDab-nano VHH — 4,457 sequences with structure-linked provenance
    # and pre-annotated CDR loops from OPIG's SabDab-nano curation pipeline.
    "plabdab_nano_vhh": DATA_DIR / "plabdab_nano_vhh.csv.gz",
    # OAS bactrian camel heavy bulk (Li et al. 2017) — raw sequences used to
    # measure the long-CDR3 rescue rate on VHH; camel repertoire in Supplementary Section S13.
    "oas_camelid_heavy": [
        DATA_DIR / "SRR3544217_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544218_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544219_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544220_1_Heavy_Bulk.csv.gz",
        DATA_DIR / "SRR3544222_1_Heavy_Bulk.csv.gz",
    ],
    # HIV donor bulk heavy — used for large-N memory scaling tests (Supplementary Section S10).
    # Concatenation of 3 donor samples yielding ~2.6M unique sequences.
    "hiv_bulk_heavy": [
        DATA_DIR / "hiv_bulk" / "SRR4417619_Z258_Heavy_Bulk.csv.gz",
        DATA_DIR / "hiv_bulk" / "SRR6206386_CAP351_Heavy_Bulk.csv.gz",
        DATA_DIR / "hiv_bulk" / "SRR6266461_CAP256_Heavy_Bulk.csv.gz",
    ],
    # Nucleotide-input checks (qualitative/nucleotide_input_eval.py). Held-out
    # human IG: the frame rule and J-tail trim were set on Jaffe 1279049,
    # Rubelt SRR2905655 and ERR220445; these three were held out.
    "nt_ig_heldout": [
        DATA_DIR / "jaffe_2022" / "1279053_1_Paired_All.csv.gz",
        DATA_DIR / "rubelt_2016" / "SRR2905697_Heavy_IGHG.csv.gz",
        DATA_DIR / "ERR3004231_1_Light_Bulk.csv.gz",
    ],
    # Greiff et al. 2017, C57BL/6 mouse heavy bulk: the mouse IGHV2 family
    # carries a J-like W-G-x-G in CDR2.
    "greiff_mouse_heavy": [
        DATA_DIR / "greiff_2017" / f"ERR17596{k}_Heavy_Bulk.csv.gz" for k in range(28, 37)
    ],
    # Rubelt et al. 2016 twin-cohort heavy chains, already split by isotype in
    # OAS. IGHM/IGHD approximate the naive compartment and the class-switched
    # isotypes the memory one, which is what lets a reported naive-vs-memory
    # difference be checked without needing per-cell annotation.
    "rubelt_naive": sorted((DATA_DIR / "rubelt_2016").glob("*_Heavy_IGH[MD].csv.gz")),
    "rubelt_memory": sorted((DATA_DIR / "rubelt_2016").glob("*_Heavy_IGH[GAE].csv.gz")),
}

SCHEME = "imgt"

# ── Download registry ─────────────────────────────────────────────────────────
#
# Missing dataset files are auto-downloaded into ``DATA_DIR`` on first
# ``load_all_sequences(name)`` call. Files persist until deleted.
#
# OAS bulk/paired URLs follow ``{OAS_BASE}/{kind}/{Study}/csv/{file}``, OTS
# ones ``{OTS_BASE}/{Study}/csv_paired/{file}``. OAS renames studies and files
# now and then (Bashford-Rogers_2013 became Bashford_2013, donor tags in file
# names became ``_1``). If a download 404s, look the run up in
# ``{OAS_BASE}/oas_metadata_map.json``, then check the study's directory
# listing, which is the current one; update the URL and keep the local name.

_OAS_BASE = "https://opig.stats.ox.ac.uk/webapps/ngsdb"
_OTS_BASE = "https://opig.stats.ox.ac.uk/webapps/ots-ngsdb"

DOWNLOAD_URLS: dict[str, str] = {
    # Bashford-Rogers 2013 — human heavy bulk
    "ERR220445_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Bashford_2013/csv/ERR220445_Heavy_Bulk.csv.gz",
    # Bernat 2019 — human light bulk (kappa / lambda)
    "ERR3004231_1_Light_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Bernat_2019_1/csv/ERR3004231_1_Light_Bulk.csv.gz",
    "ERR3004232_1_Light_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Bernat_2019_1/csv/ERR3004232_1_Light_Bulk.csv.gz",
    # Jaffe 2022 — human paired B-cell (single donor sample used by `paired`)
    "1287171_1_Paired_All.csv.gz": f"{_OAS_BASE}/paired/Jaffe_2022/csv/1287171_1_Paired_All.csv.gz",
    # Li 2017 — bactrian camel heavy bulk (VHH long-CDR3 rescue benchmark)
    "SRR3544217_1_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544217_1_Heavy_Bulk.csv.gz",
    "SRR3544218_1_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544218_1_Heavy_Bulk.csv.gz",
    "SRR3544219_1_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544219_1_Heavy_Bulk.csv.gz",
    "SRR3544220_1_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544220_1_Heavy_Bulk.csv.gz",
    "SRR3544222_1_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Li_2017/csv/SRR3544222_1_Heavy_Bulk.csv.gz",
    # HIV donor heavy bulk (used by analyze_hiv_rescue.py long-CDR3 benchmark).
    # Study slugs are best-guess; if a download 404s, verify at OAS.
    "SRR4417619_Z258_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Huang_2016/csv/SRR4417619_1_Heavy_Bulk.csv.gz",
    "SRR6206386_CAP351_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Setliff_2018/csv/SRR6206386_1_Heavy_Bulk.csv.gz",
    "SRR6266461_CAP256_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Johnson_2018/csv/SRR6266461_Heavy_Bulk.csv.gz",
    # OTS paired TCR — Wang 2024 HIV cohort (5 subjects). OTS lives under a
    # different webapp than OAS; slug best-guess, verify if download 404s.
    "SRR26157716_1_Paired_All.csv.gz": f"{_OTS_BASE}/Wang_2024/csv_paired/SRR26157716_1_Paired_All.csv.gz",
    "SRR26157719_1_Paired_All.csv.gz": f"{_OTS_BASE}/Wang_2024/csv_paired/SRR26157719_1_Paired_All.csv.gz",
    "SRR26157723_1_Paired_All.csv.gz": f"{_OTS_BASE}/Wang_2024/csv_paired/SRR26157723_1_Paired_All.csv.gz",
    "SRR26157747_1_Paired_All.csv.gz": f"{_OTS_BASE}/Wang_2024/csv_paired/SRR26157747_1_Paired_All.csv.gz",
    "SRR26157783_1_Paired_All.csv.gz": f"{_OTS_BASE}/Wang_2024/csv_paired/SRR26157783_1_Paired_All.csv.gz",
    # OTS paired mouse TCR: Ke 2023 and Larrayoz 2023.
    "SRR21989196_1_Paired_All.csv.gz": f"{_OTS_BASE}/Ke_2023/csv_paired/SRR21989196_1_Paired_All.csv.gz",
    "SRR21989198_1_Paired_All.csv.gz": f"{_OTS_BASE}/Ke_2023/csv_paired/SRR21989198_1_Paired_All.csv.gz",
    "SRR21989200_1_Paired_All.csv.gz": f"{_OTS_BASE}/Ke_2023/csv_paired/SRR21989200_1_Paired_All.csv.gz",
    "SRR21989202_1_Paired_All.csv.gz": f"{_OTS_BASE}/Ke_2023/csv_paired/SRR21989202_1_Paired_All.csv.gz",
    "SRR22742027_1_Paired_All.csv.gz": f"{_OTS_BASE}/Larrayoz_2023/csv_paired/SRR22742027_1_Paired_All.csv.gz",
    "SRR22742036_1_Paired_All.csv.gz": f"{_OTS_BASE}/Larrayoz_2023/csv_paired/SRR22742036_1_Paired_All.csv.gz",
    # Nucleotide-input held-out units (Jaffe 2022, Rubelt 2016) and Greiff 2017 mouse.
    "1279053_1_Paired_All.csv.gz": f"{_OAS_BASE}/paired/Jaffe_2022/csv/1279053_1_Paired_All.csv.gz",
    "SRR2905697_Heavy_IGHG.csv.gz": f"{_OAS_BASE}/unpaired/Rubelt_2016/csv/SRR2905697_Heavy_IGHG.csv.gz",
    **{
        f"ERR17596{k}_Heavy_Bulk.csv.gz": f"{_OAS_BASE}/unpaired/Greiff_2017/csv/ERR17596{k}_Heavy_Bulk.csv.gz"
        for k in range(28, 37)
    },
    # TheraSAbDab — therapeutic mAb sequences (heavy/light).
    "therasabdab.csv": "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/static/downloads/"
    "TheraSAbDab_SeqStruc_OnlineDownload.csv",
    # PLAbDab-nano — nanobody sequences with structure-linked provenance and
    # published CDR loops (the release archive is the full nanobody set).
    "plabdab_nano_vhh.csv.gz": "https://opig.stats.ox.ac.uk/webapps/plabdab-nano/static/downloads/all_sequences.csv.gz",
}


def ensure_dataset(dataset: str) -> None:
    """Download any missing files for ``dataset`` into ``DATA_DIR``.

    No-op if the file already exists. Raises ``FileNotFoundError`` with an
    actionable message when a URL is not registered.
    """
    paths = DATASETS.get(dataset)
    if paths is None:
        raise ValueError(f"Unknown dataset: {dataset!r}. Choose from: {list(DATASETS)}")
    if not paths:
        # A glob-defined dataset (rubelt_*) matched nothing: its files come
        # from the dd_fusion manifest, not DOWNLOAD_URLS.
        raise FileNotFoundError(
            f"No files for dataset {dataset!r} under {DATA_DIR}.\n"
            f"  Fetch them with: python benchmarks/qualitative/dd_fusion/download.py"
        )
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
                    print(f"\r    {got / 1e6:>6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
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


def read_plabdab_nano_vhh(usecols: list[str] | None = None) -> pd.DataFrame:
    """PLAbDab-nano's all-sequences download without its VNARs.

    The paper's copy (downloaded 2026-07-03) holds VHHs only. PLAbDab-nano has
    since appended its 456 VNARs (``type == "VNAR"``) to the same download, so
    a fresh copy would otherwise mix them into every VHH benchmark. VNARs have
    their own dataset (``analyze_vnar.py``). On the paper's copy this drops
    nothing.
    """
    cols = None if usecols is None else list(dict.fromkeys([*usecols, "type"]))
    df = pd.read_csv(DATASETS["plabdab_nano_vhh"], usecols=cols)
    df = df[df["type"] != "VNAR"].reset_index(drop=True)
    return df if usecols is None else df[usecols]


def load_sequences(dataset: str, n: int | None = None) -> list[str]:
    """Load up to ``n`` amino acid sequences from a dataset (all when ``None``).

    The qualitative scripts compare tools row by row on the first ``n``
    sequences, so the order and composition returned here for a given ``n``
    is part of every result CSV they write:

    - ``paired`` / ``ots_paired`` return all heavy (beta) chains, then all
      light (alpha) chains, from the same ``(n + 1) // 2`` pairs.
    - ``ots_paired`` keeps only complete pairs and, when ``n`` is given, takes
      a seeded random sample of them rather than the first rows.
    - ``plabdab_nano_vhh`` and the multi-file bulk datasets deduplicate
      before slicing, so ``n`` is not spent on repeats.

    Auto-downloads any missing files listed in ``DATASETS[dataset]`` (see
    ``ensure_dataset``). Existing files are left untouched.
    """
    ensure_dataset(dataset)
    path = DATASETS[dataset]
    rows = None if n is None else (n + 1) // 2
    if dataset in ("oas_heavy", "oas_kappa", "oas_lambda"):
        df = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"], nrows=n)
        seqs = df["sequence_alignment_aa"].dropna().tolist()
    elif dataset == "paired":
        df = pd.read_csv(
            path,
            skiprows=1,
            usecols=["sequence_alignment_aa_heavy", "sequence_alignment_aa_light"],
            nrows=rows,
        )
        seqs = (
            df["sequence_alignment_aa_heavy"].dropna().tolist()
            + df["sequence_alignment_aa_light"].dropna().tolist()
        )
    elif dataset == "ots_paired":
        cols = ["sequence_alignment_aa_beta", "sequence_alignment_aa_alpha"]
        df = pd.concat(
            [pd.read_csv(p, skiprows=1, usecols=cols) for p in path], ignore_index=True
        ).dropna(subset=cols)
        if rows is not None:
            df = df.sample(n=min(rows, len(df)), random_state=42).reset_index(drop=True)
        seqs = (
            df["sequence_alignment_aa_beta"].tolist() + df["sequence_alignment_aa_alpha"].tolist()
        )
    elif dataset == "plabdab_nano_vhh":
        # ~4.5k rows but only ~2k unique sequences.
        df = read_plabdab_nano_vhh(["sequence"]).dropna()
        seqs = df["sequence"].drop_duplicates().tolist()
    elif dataset in ("oas_camelid_heavy", "hiv_bulk_heavy", "rubelt_naive", "rubelt_memory"):
        # Raw sequence_alignment_aa only: OAS's own ANARCI-derived annotations
        # are what each tool recomputes. Files are read in order until n unique
        # sequences are in hand, which returns the same first n as reading
        # them all (rubelt is ~1 GB over its files).
        unique: dict[str, None] = {}
        for p in path:
            df = pd.read_csv(p, skiprows=1, usecols=["sequence_alignment_aa"])
            unique.update(dict.fromkeys(df["sequence_alignment_aa"].dropna()))
            if n is not None and len(unique) >= n:
                break
        seqs = list(unique)
    elif dataset == "therasabdab":
        df = pd.read_csv(path)
        # Single-chain entries carry a literal "na" in the missing chain's column.
        seqs = [
            s
            for col in ("HeavySequence", "LightSequence")
            for s in df[col].dropna()
            if s.lower() != "na"
        ]
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}. Choose from: {list(DATASETS)}")
    return seqs if n is None else seqs[:n]


def load_all_sequences(dataset: str) -> list[str]:
    """Every unique sequence in a dataset, in file order.

    Deduplicated for every dataset: gracer's ``number()`` deduplicates its
    input and the other tools do not, so repeats in a speed sample would
    flatter gracer.
    """
    return list(dict.fromkeys(load_sequences(dataset)))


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


# Chain types each dataset holds; any other dataset is mixed heavy/light.
_DATASET_CHAINS = {
    "oas_heavy": "H",
    "oas_kappa": "K",
    "oas_lambda": "L",
    "ots_paired": "AB",
    "plabdab_nano_vhh": "H",
    "oas_camelid_heavy": "H",
    "hiv_bulk_heavy": "H",
    "rubelt_naive": "H",
    "rubelt_memory": "H",
}


def chain_restrict(dataset: str) -> dict:
    """Return per-tool chain type restrictions based on dataset (never
    None/empty: a mixed dataset lists H, K and L explicitly)."""
    chains = list(_DATASET_CHAINS.get(dataset, "HKL"))
    return {"gracer": set(chains), "anarci": set(chains), "antpack_immunum": chains}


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


def immunum_pairs(result: dict) -> list[tuple[str, str]]:
    """(position, residue) pairs from one immunum ``number()`` result.

    immunum 2.x returns a ``numbering`` list of ``{position, residue}`` structs,
    1.x parallel ``positions`` / ``residues`` lists. Any other shape raises
    KeyError rather than reading as an unnumbered sequence.
    """
    if "numbering" in result:
        return [(x["position"], x["residue"]) for x in result["numbering"] or []]
    return list(zip(result["positions"] or [], result["residues"] or []))


def immunum_version() -> str:
    from importlib.metadata import version

    return version("immunum")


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


def parse_numbering(s) -> dict[str, str]:
    """Inverse of ``numbering_str``: 'pos:aa|pos:aa|...' → ``{pos: aa}``.

    NaN or empty (a tool that numbered nothing) gives ``{}``.
    """
    if pd.isna(s) or not s:
        return {}
    out: dict[str, str] = {}
    for tok in str(s).split("|"):
        if ":" in tok:
            pos, aa = tok.split(":", 1)
            out[pos] = aa
    return out


def len_nogap(s) -> int:
    """Residues in a region string, not counting '-' or '.' gap characters.

    NaN or empty gives 0. The HIV rescue table and its figure both bucket by
    this, so they must count the same way.
    """
    if pd.isna(s) or not s:
        return 0
    return len(str(s).replace("-", "").replace(".", ""))


def write_fasta_sample(seqs: Iterable[str], path: Path) -> Path:
    """Write ``seqs`` to ``path`` as FASTA with ``seq_{i}`` ids. Returns ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">seq_{i}\n{s}\n")
    return path


WARMUP_N = 100  # sequences a memory benchmark warms its tool up on


def _write_memory_inputs(dataset: str, n: int, out_dir: str) -> None:
    plain, _ = sample_sequences(load_all_sequences(dataset), n)
    out = Path(out_dir)
    write_fasta_sample(plain, out / "input.fasta")
    write_fasta_sample(plain[:WARMUP_N], out / "warmup.fasta")
    with open(out / "input.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence"])
        writer.writerows([s] for s in plain)


def memory_inputs(dataset: str, n: int, out_dir: Path) -> tuple[Path, list[str]]:
    """Write a memory benchmark's input; return its FASTA and the warm-up sequences.

    ``out_dir`` gets ``input.fasta`` and ``input.csv`` (the same ``n``-sequence
    sample, seeded as in ``sample_sequences``) and ``warmup.fasta`` (its first
    ``WARMUP_N``). The whole dataset is loaded and sampled in a spawned child
    process, so the measuring process never holds it: memory a process frees
    is not always returned to the OS, and the 2.6M-sequence HIV set left
    behind in the measuring process would count towards its absolute peak.
    """
    child = multiprocessing.get_context("spawn").Process(
        target=_write_memory_inputs, args=(dataset, n, str(out_dir))
    )
    child.start()
    child.join()
    if child.exitcode != 0:
        raise RuntimeError(f"writing the {dataset} sample failed (exit {child.exitcode})")
    return Path(out_dir) / "input.fasta", read_fasta_seqs(Path(out_dir) / "warmup.fasta")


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


class MemoryPeak(NamedTuple):
    footprint_mb: float  # peak delta of physical footprint over the process tree
    baseline_mb: float  # physical footprint of the process tree when sampling began
    rss_mb: float  # peak delta of summed RSS, for comparison with old results
    elapsed_s: float
    samples: int


def emit_memory_result(tool: str, peak: MemoryPeak) -> None:
    """Print a memory tool script's result: the one JSON line memory.py reads,
    ``{"tool", "peak_mb", "baseline_mb", "peak_rss_mb", "elapsed_s", "samples"}``.
    ``peak_mb`` is the delta over ``baseline_mb``; their sum is the absolute peak."""
    print(
        json.dumps(
            {
                "tool": tool,
                "peak_mb": peak.footprint_mb,
                "baseline_mb": peak.baseline_mb,
                "peak_rss_mb": peak.rss_mb,
                "elapsed_s": peak.elapsed_s,
                "samples": peak.samples,
            }
        )
    )


def peak_memory_mb(fn: Callable[[], None], interval: float = 0.05) -> MemoryPeak:
    """Run ``fn()`` while an out-of-process sampler watches this process tree.

    Returns peak deltas over a baseline taken after ``gc.collect()``, so
    caller-held state does not leak into the measurement, and the footprint
    baseline itself, so that ``footprint_mb + baseline_mb`` is the absolute
    peak of the process tree. Each sample sums
    every recursive child alive at that instant: gracer works in a spawned
    pool and anarci forks workers, so parent-only sampling would miss nearly
    all of their memory.

    ``footprint_mb`` is the figure to quote. It counts pages the OS has
    compressed or swapped out, which RSS drops, and counts a shared page once
    rather than once per process (see ``mem_sampler.py``). The sampler runs in
    its own process because a thread in this one starves while a tool holds
    the GIL: AntPack's peak was being read from about four samples per run.
    """
    gc.collect()
    sampler = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).parent / "mem_sampler.py"),
            str(os.getpid()),
            str(interval),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert sampler.stdin is not None and sampler.stdout is not None
    if sampler.stdout.readline().strip() != "ready":
        sampler.kill()
        raise RuntimeError("memory sampler failed to start")
    t0 = time.perf_counter()
    try:
        fn()
    finally:
        elapsed = time.perf_counter() - t0
        out, _ = sampler.communicate("stop\n", timeout=60)
    peaks = json.loads(out.strip().splitlines()[-1])
    mb = 1024**2
    return MemoryPeak(
        footprint_mb=(peaks["peak_footprint"] - peaks["baseline_footprint"]) / mb,
        baseline_mb=peaks["baseline_footprint"] / mb,
        rss_mb=(peaks["peak_rss"] - peaks["baseline_rss"]) / mb,
        elapsed_s=elapsed,
        samples=peaks["samples"],
    )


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
    results: dict[int, dict[str, list[float]]],
    out_dir: Path,
    filename: str,
) -> Path:
    """Merge per-count timings into the JSON under ``out_dir``.

    Merged rather than overwritten, the same policy as memory.py: a run over a
    new count or a subset of backends adds to what is recorded instead of
    dropping every measurement it did not repeat (a ``--counts 1000`` run used
    to wipe the 100k timings behind the published table).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / filename
    merged: dict[str, dict[str, list[float]]] = json.loads(out.read_text()) if out.exists() else {}
    for count, timings in results.items():
        merged.setdefault(str(count), {}).update(timings)
    with open(out, "w") as fh:
        json.dump(dict(sorted(merged.items(), key=lambda kv: int(kv[0]))), fh, indent=2)
    print(f"\nData → {out}")
    return out


# The --ncpu default of every bench parser. Results merge into one JSON per
# tool and dataset, keyed only by count, so a direct tool-script run (which
# defaulted to os.cpu_count()) mixed its timings with the suite's 10-CPU ones.
BENCH_NCPU = 10


def pin_polars_threads() -> int:
    """Cap Polars' thread pool at the script's ``--ncpu`` and return it.

    Polars uses every core by default and reads ``POLARS_MAX_THREADS`` once,
    at import, so this must run before ``import polars``; it pre-parses
    ``--ncpu`` from ``sys.argv`` because argparse runs later. Without it the
    immunum runs used all cores while every other tool ran at ``--ncpu``.
    """
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--ncpu", type=int, default=BENCH_NCPU)
    ncpu = pre.parse_known_args()[0].ncpu
    os.environ["POLARS_MAX_THREADS"] = str(ncpu)
    return ncpu


def make_bench_parser(description: str) -> argparse.ArgumentParser:
    """Return an argparse parser preloaded with the common bench-CLI knobs."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", default="oas_heavy", choices=list(DATASETS))
    parser.add_argument("--counts", nargs="+", type=int, default=[50_000], metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ncpu", type=int, default=BENCH_NCPU)
    parser.add_argument("--outdir", type=Path, default=PERFORMANCE_RESULTS_DIR)
    return parser
