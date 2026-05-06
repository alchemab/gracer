"""Compare hmmer vs profile_nw region annotations against ANARCI (from OAS pre-annotation)."""
import ast
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from airrnarci import run_airrnarci

OAS_DEFAULT = ROOT / "benchmark" / "ERR220445_Heavy_Bulk.csv.gz"
SCHEME = "imgt"
N = 5000
RANDOM_STATE = 42

ANARCI_REGION_MAP = {
    "fwh1": "fwr1_aa", "cdrh1": "cdr1_aa",
    "fwh2": "fwr2_aa", "cdrh2": "cdr2_aa",
    "fwh3": "fwr3_aa", "cdrh3": "cdr3_aa",
    "fwh4": "fwr4_aa",
}
REGIONS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]


def anarci_region_seq(numbering_dict: dict, region_key: str) -> str | None:
    """Extract AA string for a region from ANARCI numbering dict."""
    sub = numbering_dict.get(region_key, {})
    if not sub:
        return None
    # Keys are like '41 ' or '111A'; sort by (int_pos, suffix)
    def sort_key(k):
        k = k.strip()
        digits = "".join(c for c in k if c.isdigit())
        suffix = "".join(c for c in k if not c.isdigit())
        return (int(digits), suffix)
    return "".join(sub[k] for k in sorted(sub, key=sort_key)) or None


def verdict(h, n, ref):
    hm = ref == h
    nm = ref == n
    if hm and not nm: return "HMMER"
    if nm and not hm: return "NW"
    if hm and nm:     return "BOTH"
    return "???"


def main():
    df = pd.read_csv(OAS_DEFAULT, skiprows=1,
                     usecols=["sequence_alignment_aa", "ANARCI_numbering", "ANARCI_status"])
    df = df.dropna(subset=["sequence_alignment_aa", "ANARCI_numbering"])
    # Only use sequences ANARCI numbered successfully (no FAIL status)
    df = df[~df["ANARCI_status"].str.contains("FAIL", na=False)]
    if N < len(df):
        df = df.sample(n=N, random_state=RANDOM_STATE)

    seqs = df["sequence_alignment_aa"].tolist()
    anarci_raw = df["ANARCI_numbering"].tolist()
    print(f"Running {len(seqs)} sequences through both backends...", flush=True)

    results_h = run_airrnarci(seqs, scheme=SCHEME, ncpu=4, backend="hmmer")
    print("  hmmer done", flush=True)
    results_n = run_airrnarci(seqs, scheme=SCHEME, ncpu=4, backend="profile_nw")
    print("  profile_nw done", flush=True)

    rows = []
    skipped = 0
    for i, (seq, raw, rh, rn) in enumerate(zip(seqs, anarci_raw, results_h, results_n)):
        dh = rh.domains[0] if rh.domains else None
        dn = rn.domains[0] if rn.domains else None
        if dh is None or dn is None:
            skipped += 1
            continue

        # Only examine sequences where the two backends disagree on at least one region
        if not any(getattr(dh, r) != getattr(dn, r) for r in REGIONS):
            continue

        try:
            anarci_num = ast.literal_eval(raw)
        except Exception:
            continue

        for r in REGIONS:
            vh = getattr(dh, r)
            vn = getattr(dn, r)
            if vh == vn:
                continue
            anarci_key = next(k for k, v in ANARCI_REGION_MAP.items() if v == r)
            va = anarci_region_seq(anarci_num, anarci_key)
            rows.append({
                "seq_idx": i,
                "region": r.replace("_aa", ""),
                "hmmer": vh,
                "nw": vn,
                "anarci": va,
                "verdict": verdict(vh, vn, va),
            })

    out = pd.DataFrame(rows)
    print(f"\nSkipped (one backend failed): {skipped}")
    print(f"Region disagreements examined: {len(out)}")
    print(f"Sequences with >=1 disagreement: {out['seq_idx'].nunique()}")

    print("\nVerdict tally (per region comparison):")
    print(out["verdict"].value_counts().to_string())

    print("\nVerdict by region:")
    print(out.groupby("region")["verdict"].value_counts().unstack(fill_value=0).to_string())

    # Spotlight the ANARCI=None cases (both backends produced something, ANARCI produced nothing)
    none_anarci = out[out["anarci"].isna()]
    print(f"\nCases where ANARCI returned empty/None for that region: {len(none_anarci)}")
    print(none_anarci["region"].value_counts().to_string())

    csv_out = Path(__file__).parent / "results" / f"anarci_comparison_oas_{len(seqs)}.csv"
    csv_out.parent.mkdir(exist_ok=True)
    out.to_csv(csv_out, index=False)
    print(f"\nSaved → {csv_out}")


if __name__ == "__main__":
    main()
