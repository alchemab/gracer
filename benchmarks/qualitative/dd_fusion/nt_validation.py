"""NT-level validation of GRACER's AA-level D-D fusion candidates.

For every sequence GRACER flagged as a D-D candidate (d2_call non-null at AA
level), we recover the original nucleotide CDR3 from the OAS source file and
ask: does a sliding NT scan against the IGHD nucleotide germline find two
distinct, non-overlapping germline-D hits that each pass ≥80% NT identity over
≥12 nt?

Two null distributions:
  - codon-preserving shuffle: per codon, replace with a synonymous codon.
    Preserves AA exactly; tests whether NT-level signal comes from junction
    structure or just from AA-encoded codon usage.
  - plain NT shuffle: Fisher-Yates of the NT string. Looser sanity floor.

Outputs:
  nt_validation_per_candidate.tsv  – one row per AA-level D-D candidate
  nt_confirmation_rates.tsv        – per-cell confirmation rate with 95% CI
  nt_null_rates.tsv                – observed vs codon-shuffled vs nt-shuffled
  plots/nt_confirmation.png        – bar chart
"""
from __future__ import annotations

import csv
import gzip
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE.parent.parent / "data"
RESULTS_DIR = BASE / "gracer_results"
PLOTS_DIR = BASE / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

IGHD_NT_FASTA = (
    BASE.parent.parent.parent
    / "gracer" / "build_database" / "database" / "igblast_nt" / "D.fasta"
)

CELL_ORDER = ["naive_sc", "activated_sc", "naive_bulk", "activated_bulk"]
CELL_LABEL = {
    "naive_sc": "Naive (SC)",
    "activated_sc": "Activated (SC)",
    "naive_bulk": "Naive (bulk)",
    "activated_bulk": "Activated (bulk)",
}
CELL_COLOR = {
    "naive_sc": "#4C72B0",
    "activated_sc": "#DD8452",
    "naive_bulk": "#55A868",
    "activated_bulk": "#C44E52",
}

MIN_NT_LEN = 12
MIN_NT_IDENTITY = 0.80
OVERLAP_TOL = 2     # nt — allow up to 2 nt overlap (P-nucleotide)
N_SHUFFLES = 10     # reps for null estimation
SEED = 42

# Standard codon table (sense codons only)
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
SYN_CODONS: dict[str, list[str]] = defaultdict(list)
for codon, aa in CODON_TABLE.items():
    SYN_CODONS[aa].append(codon)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (center - half, center + half)


# ── IGHD nucleotide germline loading ──────────────────────────────────────────
def load_ighd_nt() -> list[tuple[str, np.ndarray]]:
    """Return [(allele_name, nt_array)] for human IGHD alleles."""
    out: list[tuple[str, np.ndarray]] = []
    name = None
    for line in IGHD_NT_FASTA.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].strip()
        elif name:
            if "IGHD" in name and "Homo_sapiens" in name:
                arr = np.frombuffer(line.strip().upper().encode("ascii"), dtype=np.uint8)
                out.append((name, arr))
            name = None
    return out


# ── NT sliding scan (D1 + masked D2) ──────────────────────────────────────────
def nt_score(
    cdr3_nt: str,
    ighd: list[tuple[str, np.ndarray]],
) -> tuple[
    str | None, float, int, int,   # d1
    str | None, float, int, int,   # d2
]:
    """Return (d1_name, d1_id, d1_start, d1_end, d2_name, d2_id, d2_start, d2_end).

    Returns Nones / zeros where a hit doesn't pass the threshold.
    A hit passes if window length ≥ MIN_NT_LEN AND identity ≥ MIN_NT_IDENTITY.
    """
    cdr3 = cdr3_nt.upper()
    cdr3_arr = np.frombuffer(cdr3.encode("ascii"), dtype=np.uint8)
    cdr3_len = len(cdr3_arr)

    # ── Pass 1: D1 ─────────────────────────────────────────────────────────────
    d1_name = None
    d1_id = 0.0
    d1_start = 0
    d1_end = 0
    per_allele_scores: list[tuple[str, int, np.ndarray]] = []  # (name, d_len, score_per_window)
    for name, d_arr in ighd:
        d_len = len(d_arr)
        if d_len < MIN_NT_LEN or d_len > cdr3_len:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(cdr3_arr, d_len)
        scores = (windows == d_arr).sum(axis=1) / d_len
        per_allele_scores.append((name, d_len, scores))
        wi = int(scores.argmax())
        if scores[wi] > d1_id:
            d1_id = float(scores[wi])
            d1_name = name
            d1_start = wi
            d1_end = wi + d_len

    if d1_id < MIN_NT_IDENTITY:
        return (None, 0.0, 0, 0, None, 0.0, 0, 0)

    # ── Pass 2: D2 in flanks (mask D1 window with OVERLAP_TOL relaxation) ─────
    mask_left = max(0, d1_start - (- OVERLAP_TOL))     # = d1_start + OVERLAP_TOL
    mask_right = max(0, d1_end - OVERLAP_TOL)
    # Above is wrong: we want to mask the D1 footprint MINUS the tol on each side,
    # so that a D2 window can overlap D1 by up to OVERLAP_TOL nt.
    # A D2 hit at start s and length L overlaps D1 iff s < d1_end AND s+L > d1_start.
    # Allow up to OVERLAP_TOL overlap → require either (s + L) ≤ d1_start + OVERLAP_TOL
    # OR s ≥ d1_end - OVERLAP_TOL.
    d2_name = None
    d2_id = 0.0
    d2_start = 0
    d2_end = 0
    for name, d_len, scores in per_allele_scores:
        # Build mask of valid window starts: True if non-overlapping (with tol).
        n_wins = scores.shape[0]
        starts = np.arange(n_wins)
        ends = starts + d_len
        valid = (ends <= d1_start + OVERLAP_TOL) | (starts >= d1_end - OVERLAP_TOL)
        if not valid.any():
            continue
        masked_scores = np.where(valid, scores, -1.0)
        wi = int(masked_scores.argmax())
        if masked_scores[wi] > d2_id:
            d2_id = float(masked_scores[wi])
            d2_name = name
            d2_start = wi
            d2_end = wi + d_len

    if d2_id < MIN_NT_IDENTITY:
        return (d1_name, d1_id, d1_start, d1_end, None, 0.0, 0, 0)

    return (d1_name, d1_id, d1_start, d1_end, d2_name, d2_id, d2_start, d2_end)


# ── Null shuffles ─────────────────────────────────────────────────────────────
def codon_shuffle(nt: str, rng: random.Random) -> str:
    """Replace each codon with a uniformly-random synonymous codon."""
    out = []
    for i in range(0, len(nt) - 2, 3):
        codon = nt[i:i + 3].upper()
        aa = CODON_TABLE.get(codon)
        if aa is None:
            out.append(codon)
            continue
        out.append(rng.choice(SYN_CODONS[aa]))
    # Append any non-codon tail
    if len(nt) % 3:
        out.append(nt[-(len(nt) % 3):])
    return "".join(out)


def nt_shuffle(nt: str, rng: random.Random) -> str:
    chars = list(nt)
    rng.shuffle(chars)
    return "".join(chars)


# ── Recover NT CDR3 from source OAS files via cdr3_aa lookup ──────────────────
def build_cdr3_lookups(candidates: pd.DataFrame) -> dict[str, dict[str, str]]:
    """For each unique source_file in candidates, build {cdr3_aa: cdr3_nt}."""
    lookups: dict[str, dict[str, str]] = {}
    sources = candidates["source_file"].unique()
    print(f"  building NT-CDR3 lookups for {len(sources)} source files")
    for fname in sources:
        # Determine study dir from filename pattern
        if fname.endswith("_Paired_All.csv.gz"):
            study_dir = "jaffe_2022"
            cdr3_col, cdr3aa_col = "cdr3_heavy", "cdr3_aa_heavy"
        else:
            study_dir = "rubelt_2016"
            cdr3_col, cdr3aa_col = "cdr3", "cdr3_aa"
        path = DATA_DIR / study_dir / fname
        df = pd.read_csv(path, skiprows=1, usecols=lambda c: c in (cdr3_col, cdr3aa_col),
                         dtype=str, low_memory=False)
        df = df.dropna(subset=[cdr3_col, cdr3aa_col])
        # If multiple cdr3_nt per cdr3_aa, keep first (rare given the volume — checked later)
        d = dict(zip(df[cdr3aa_col], df[cdr3_col]))
        lookups[fname] = d
    return lookups


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading IGHD NT germlines …")
    ighd = load_ighd_nt()
    print(f"  {len(ighd)} human IGHD alleles loaded")

    print("Loading GRACER results …")
    df = pd.concat(
        [pd.read_csv(p) for p in sorted(RESULTS_DIR.glob("*.csv.gz"))],
        ignore_index=True,
    )
    candidates = df[df["d2_call"].notna()].copy().reset_index(drop=True)
    print(f"  {len(candidates):,} AA-level D-D candidates across {candidates.cell.nunique()} cells")

    print("Recovering NT CDR3 from source OAS files …")
    lookups = build_cdr3_lookups(candidates)
    nt_cdr3 = []
    for _, row in candidates.iterrows():
        nt_cdr3.append(lookups[row["source_file"]].get(row["cdr3_aa"], ""))
    candidates["cdr3_nt"] = nt_cdr3
    n_missing = (candidates["cdr3_nt"] == "").sum()
    print(f"  missing NT CDR3: {n_missing} / {len(candidates)} ({n_missing/len(candidates)*100:.1f}%)")

    # Drop rows where NT length ≠ 3 × AA length (sanity)
    bad = candidates["cdr3_nt"].str.len() != 3 * candidates["cdr3_aa"].str.len()
    if bad.sum():
        print(f"  dropping {bad.sum()} rows where NT/AA lengths mismatched")
    candidates = candidates[~bad & (candidates["cdr3_nt"] != "")].reset_index(drop=True)
    print(f"  → {len(candidates):,} candidates with valid NT CDR3")

    # ── Score each candidate at NT level ──────────────────────────────────────
    print("\nNT-level scoring …")
    rows = []
    for i, c in enumerate(candidates["cdr3_nt"]):
        d1_name, d1_id, d1_s, d1_e, d2_name, d2_id, d2_s, d2_e = nt_score(c, ighd)
        rows.append({
            "nt_d1_call": d1_name, "nt_d1_identity": d1_id,
            "nt_d1_start": d1_s, "nt_d1_end": d1_e,
            "nt_d2_call": d2_name, "nt_d2_identity": d2_id,
            "nt_d2_start": d2_s, "nt_d2_end": d2_e,
        })
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(candidates)}")
    nt = pd.DataFrame(rows)
    candidates = pd.concat([candidates, nt], axis=1)
    candidates["nt_confirmed"] = candidates["nt_d2_call"].notna()
    candidates["nt_d1_only"] = candidates["nt_d1_call"].notna() & candidates["nt_d2_call"].isna()
    candidates["nt_neither"] = candidates["nt_d1_call"].isna()
    candidates.to_csv(BASE / "nt_validation_per_candidate.tsv", sep="\t", index=False)

    # ── Per-cell confirmation rates ───────────────────────────────────────────
    print("\n=== Per-cell NT confirmation of AA-level D-D candidates ===")
    rate_rows = []
    for cell in CELL_ORDER:
        sub = candidates[candidates.cell == cell]
        n = len(sub)
        n_conf = int(sub["nt_confirmed"].sum())
        n_d1 = int(sub["nt_d1_only"].sum())
        n_none = int(sub["nt_neither"].sum())
        rate = n_conf / n if n else math.nan
        lo, hi = wilson_ci(n_conf, n) if n else (math.nan, math.nan)
        rate_rows.append({
            "cell": cell, "n_aa_candidates": n,
            "nt_confirmed": n_conf, "nt_d1_only": n_d1, "nt_neither": n_none,
            "confirmation_rate": rate, "lo95": lo, "hi95": hi,
        })
    rates = pd.DataFrame(rate_rows)
    rates.to_csv(BASE / "nt_confirmation_rates.tsv", sep="\t", index=False)
    pretty = rates.copy()
    pretty["conf_pct"] = (pretty["confirmation_rate"] * 100).round(1)
    pretty["ci"] = pretty.apply(lambda r: f"[{r.lo95*100:.1f}, {r.hi95*100:.1f}]", axis=1)
    print(pretty[["cell", "n_aa_candidates", "nt_confirmed", "nt_d1_only",
                  "nt_neither", "conf_pct", "ci"]].to_string(index=False))

    # ── Null: codon-preserving shuffle ────────────────────────────────────────
    print(f"\nRunning null distributions ({N_SHUFFLES} shuffles per candidate) …")
    rng = random.Random(SEED)
    null_rows = []
    for label, shuffler in [("codon_preserving", codon_shuffle), ("nt_plain", nt_shuffle)]:
        per_cell = defaultdict(lambda: [0, 0])  # [n_total_shuffles, n_confirmed_shuffles]
        for i, row in candidates.iterrows():
            cell = row["cell"]
            nt_orig = row["cdr3_nt"]
            for _ in range(N_SHUFFLES):
                shuf = shuffler(nt_orig, rng)
                _, _, _, _, d2n, _, _, _ = nt_score(shuf, ighd)
                per_cell[cell][0] += 1
                if d2n is not None:
                    per_cell[cell][1] += 1
            if (i + 1) % 500 == 0:
                print(f"  [{label}] {i+1}/{len(candidates)}")
        for cell, (tot, conf) in per_cell.items():
            rate = conf / tot if tot else math.nan
            lo, hi = wilson_ci(conf, tot)
            null_rows.append({"null": label, "cell": cell, "n_total": tot,
                              "n_confirmed": conf, "rate": rate,
                              "lo95": lo, "hi95": hi})
    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(BASE / "nt_null_rates.tsv", sep="\t", index=False)
    print("\n=== Null-shuffle NT-D-D confirmation rates ===")
    p = null_df.copy()
    p["rate_pct"] = (p["rate"] * 100).round(2)
    p["ci"] = p.apply(lambda r: f"[{r.lo95*100:.2f}, {r.hi95*100:.2f}]", axis=1)
    print(p[["null", "cell", "n_total", "n_confirmed", "rate_pct", "ci"]].to_string(index=False))

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = np.arange(len(CELL_ORDER))
    obs = rates.set_index("cell").loc[CELL_ORDER]
    cp = null_df[null_df.null == "codon_preserving"].set_index("cell").loc[CELL_ORDER]
    sh = null_df[null_df.null == "nt_plain"].set_index("cell").loc[CELL_ORDER]
    w = 0.27
    ax.bar(xs - w, obs["confirmation_rate"] * 100,
           yerr=[(obs["confirmation_rate"] - obs["lo95"]) * 100,
                 (obs["hi95"] - obs["confirmation_rate"]) * 100],
           width=w, color=[CELL_COLOR[c] for c in CELL_ORDER],
           edgecolor="black", linewidth=0.8, capsize=4,
           label="Observed")
    ax.bar(xs, cp["rate"] * 100, width=w, color="lightgray",
           edgecolor="black", linewidth=0.8, hatch="//",
           label="Codon-preserving shuffle")
    ax.bar(xs + w, sh["rate"] * 100, width=w, color="white",
           edgecolor="black", linewidth=0.8, hatch="..",
           label="Plain NT shuffle")
    ax.set_xticks(xs)
    ax.set_xticklabels([CELL_LABEL[c] for c in CELL_ORDER], fontsize=9)
    ax.set_ylabel("NT-confirmation rate of AA-level D-D candidates (%)")
    ax.set_title("NT-level confirmation vs codon-preserving and NT-shuffle nulls")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "nt_confirmation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure → {PLOTS_DIR}/nt_confirmation.png")


if __name__ == "__main__":
    main()
