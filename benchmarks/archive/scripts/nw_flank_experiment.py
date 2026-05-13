"""
Experiment: compare NW flank-strictness modes against HMMER and ANARCI.

Four modes tested:
  original   – current profile_nw (sequence-global, no clipping)
  clip       – post-processing flank clip (threshold=0.0)
  free_n     – free N-terminal insertions in the JIT
  clip_free_n – both together

Key metrics (from findings.md):
  - FWR1 count  (HMMER: 5,787  ANARCI: 5,789)
  - FWR4 count  (HMMER: 9,458  ANARCI: 9,506)
  - Total numbered
  - False FWR4 vs HMMER (NW assigns, HMMER withholds)
  - False FWR1 vs HMMER (NW assigns, HMMER withholds)

FWR1/FWR4 presence is determined directly from the NW state vectors using
IMGT position boundaries (FWR1: 1-26, FWR4: 118-128), bypassing the full
numbering pipeline so we don't need to monkey-patch run_airrnarci.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

OAS   = ROOT / "benchmark" / "ERR220445_Heavy_Bulk.csv.gz"
QUAL  = ROOT / "benchmark" / "qualitative"
N = 10_000

# IMGT position ranges
FWR1_LO, FWR1_HI = 1,   26
FWR4_LO, FWR4_HI = 118, 128


def _has_region(state_vectors: list, lo: int, hi: int) -> bool:
    """Return True if any match state in state_vectors falls in [lo, hi]."""
    for sv in state_vectors:
        for (pos, stype), si in sv:
            if stype == 'm' and si is not None and lo <= pos <= hi:
                return True
    return False


def run_mode(
    seqs: list[str],
    local_c: bool,
    species: list[str],
) -> pd.DataFrame:
    from airrnarci.profile_nw import run_profile_nw

    seq_pairs = [(f"s{i}", s) for i, s in enumerate(seqs)]
    results = run_profile_nw(
        seq_pairs,
        hmm_database="germline",
        ncpu=6,
        bit_score_threshold=80,
        hmmer_species=species,
        restrict={"H"},
        local_c=local_c,
    )

    rows = []
    for i, (hit_table, state_vectors, top_descs, top_score) in enumerate(results):
        numbered = bool(hit_table)
        has_fwr1 = _has_region(state_vectors, FWR1_LO, FWR1_HI) if numbered else False
        has_fwr4 = _has_region(state_vectors, FWR4_LO, FWR4_HI) if numbered else False
        rows.append({"seq_id": i, "numbered": numbered,
                     "has_fwr1": has_fwr1, "has_fwr4": has_fwr4})
    return pd.DataFrame(rows)


def metrics(
    df: pd.DataFrame,
    ref_hmmer: pd.DataFrame,
    ref_anarci: pd.DataFrame,
    label: str,
) -> None:
    n = len(df)
    numbered  = int(df["numbered"].sum())
    fwr1      = int(df["has_fwr1"].sum())
    fwr4      = int(df["has_fwr4"].sum())

    hmmer_no_fwr4 = ref_hmmer["fwr4_aa"].isna()
    nw_has_fwr4   = df["has_fwr4"]
    false_fwr4    = int((hmmer_no_fwr4 & nw_has_fwr4).sum())

    both_numbered = df["numbered"] & ref_hmmer["chain_type"].notna()
    hmmer_no_fwr1 = ref_hmmer["fwr1_aa"].isna()
    nw_has_fwr1   = df["has_fwr1"]
    false_fwr1    = int((both_numbered & hmmer_no_fwr1 & nw_has_fwr1).sum())

    anarci_has_fwr4 = ref_anarci["fwr4_aa"].notna()
    agree_fwr4      = int((nw_has_fwr4 == anarci_has_fwr4).sum())

    # HMMER agrees with ANARCI on FWR4 (reference point)
    hmmer_has_fwr4    = ref_hmmer["fwr4_aa"].notna()
    hmmer_agree_fwr4  = int((hmmer_has_fwr4 == anarci_has_fwr4).sum())

    print(f"\n{'='*60}")
    print(f"  Mode: {label}")
    print(f"{'='*60}")
    print(f"  Total numbered      : {numbered:>6,}  (HMMER: 9,954  ANARCI: 9,984)")
    print(f"  FWR1 present        : {fwr1:>6,}  (HMMER: 5,787  ANARCI: 5,789)")
    print(f"  FWR4 present        : {fwr4:>6,}  (HMMER: 9,458  ANARCI: 9,506)")
    print(f"  False FWR4 vs HMMER : {false_fwr4:>6,}  (target: 0)")
    print(f"  False FWR1 vs HMMER : {false_fwr1:>6,}  (target: 0)")
    print(f"  FWR4 agree ANARCI   : {agree_fwr4:>6,} / {n:,}  (HMMER: {hmmer_agree_fwr4:,})")


def main() -> None:
    print(f"Loading {N:,} sequences from {OAS.name}...")
    oas = pd.read_csv(OAS, skiprows=1, usecols=["sequence_alignment_aa"], nrows=N)
    oas = oas.dropna(subset=["sequence_alignment_aa"])
    seqs = oas["sequence_alignment_aa"].tolist()
    print(f"  {len(seqs):,} sequences loaded")

    ref_hmmer  = pd.read_csv(QUAL / "airrnarci_hmmer.csv")
    ref_anarci = pd.read_csv(QUAL / "anarci.csv")

    species = ["Homo sapiens"]

    modes: list[tuple[str, bool]] = [
        ("original (local_c=False)", False),
        ("local_c  (local_c=True)",  True),
    ]

    for label, local_c in modes:
        print(f"\nRunning mode '{label}'...", flush=True)
        df = run_mode(seqs, local_c=local_c, species=species)
        metrics(df, ref_hmmer, ref_anarci, label)

    print("\n\nDone.")


if __name__ == "__main__":
    main()
