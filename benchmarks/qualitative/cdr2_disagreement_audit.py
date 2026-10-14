"""Test B-hard — CDR2 numbering on cross-tool disagreement subset.

Reproduces the methodology of the ANARCII paper's "no-truth" set (their §Results):
identify sequences where numbering tools disagree with each other on CDR2, then
ask which tool's numbering matches the germline-canonical CDR2 gap pattern.

Method:
    1. Load OAS bulk heavy sequences (ERR220445) — higher SHM and more
       challenging patterns than paired single-cell data.
    2. Number with GRACER-NW, GRACER-HMMER, ANARCI, and ANARCII.
    3. Compare all four tools' CDR2 gap patterns pairwise.
    4. Filter to the *disagreement subset*: sequences where at least two tools
       produce different CDR2 gap patterns.
    5. For each disagreement-set sequence, look up the germline-canonical CDR2
       gap pattern from the V-gene call and score each tool against it.
    6. Report the fraction of disagreement-set sequences where each tool
       matches the germline canonical.

Ground truth: canonical IMGT gap pattern of the called V-germline.

Output: tsv (per-sequence per-tool) + printed summary.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

import gracer  # noqa: E402
from gracer.annotation.germline import _ensure_loaded, _germline_np  # noqa: E402

DATA_FILE = REPO_ROOT / "benchmarks/data/ERR220445_Heavy_Bulk.csv.gz"
RESULTS_DIR = REPO_ROOT / "benchmarks/qualitative/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_TSV = RESULTS_DIR / "cdr2_disagreement_audit.tsv"

CDR2_START = 56
CDR2_END = 65


def _load_bulk_heavy(n: int) -> list[str]:
    with gzip.open(DATA_FILE, "rt") as fh:
        df = pd.read_csv(fh, skiprows=1, low_memory=False)
    seq_col = (
        "sequence_alignment_aa"
        if "sequence_alignment_aa" in df
        else [c for c in df.columns if "sequence_alignment_aa" in c][0]
    )
    heavy = df[df[seq_col].notna()].copy()
    heavy["seq"] = heavy[seq_col].str.replace("-", "").str.upper()
    heavy = heavy[heavy["seq"].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$", na=False)]
    heavy = heavy[heavy["seq"].str.len().between(90, 200)]
    return heavy["seq"].head(n).tolist()


def _numbering_to_map(numbering) -> dict[int, str]:
    out = {}
    for (pos, ic), res in numbering:
        if ic == " " or ic == "":
            if res != "-":
                out[int(pos)] = res
    return out


def _cdr2_pattern(numbering_map: dict[int, str] | None) -> str | None:
    if numbering_map is None:
        return None
    return "".join("1" if numbering_map.get(p) else "0" for p in range(CDR2_START, CDR2_END + 1))


def _germline_cdr2_pattern(chain: str, gene_call: str) -> str | None:
    _ensure_loaded()
    entry = _germline_np.get(("V", chain))
    if entry is None:
        return None
    base_call = gene_call.split(",")[0].strip()
    for idx, (sp, gene_name) in enumerate(entry["names"]):
        if gene_name == base_call:
            row = bytes(entry["matrix"][idx]).decode("ascii")
            return "".join(
                "1" if row[p - 1] != "-" else "0" for p in range(CDR2_START, CDR2_END + 1)
            )
    return None


def _run_gracer(seqs: list[str], backend: str) -> list[dict]:
    result = gracer.number(
        seqs,
        scheme="imgt",
        backend=backend,
        assign_germline=True,
        species=["Homo sapiens"],
        restrict={"H"},
    )
    out = []
    for sr in result:
        if sr is None or not sr.domains:
            out.append({"nmap": None, "v_gene": None, "v_identity": None})
            continue
        d = sr.domains[0]
        gs = d.germlines or {}
        v_hit = gs.get("v_gene")
        out.append(
            {
                "nmap": _numbering_to_map(d.numbering),
                "v_gene": v_hit.gene if v_hit else None,
                "v_identity": float(v_hit.identity) if v_hit else None,
            }
        )
    return out


def _run_anarci(seqs: list[str]) -> list[dict]:
    from anarci import anarci as anarci_fn

    named = [(f"seq_{i}", s) for i, s in enumerate(seqs)]
    numbering, alignment_details, _ = anarci_fn(
        named,
        scheme="imgt",
        allow={"H"},
        assign_germline=True,
        allowed_species=["human"],
    )
    out = []
    for nums, dets in zip(numbering, alignment_details):
        if not nums or not dets:
            out.append({"nmap": None, "v_gene": None, "v_identity": None})
            continue
        first_hit = nums[0]
        nlist = first_hit[0]
        det = dets[0]
        germlines = det.get("germlines", {})
        v_pair = germlines.get("v_gene", [None, None])
        v_gene = v_pair[0][1] if v_pair[0] else None
        v_ident = v_pair[1]
        out.append(
            {
                "nmap": _numbering_to_map(nlist),
                "v_gene": v_gene,
                "v_identity": v_ident,
            }
        )
    return out


def _run_anarcii(seqs: list[str]) -> list[dict]:
    from anarcii import Anarcii

    m = Anarcii(seq_type="antibody", cpu=True, verbose=False)
    result = m.number(seqs)
    keys = sorted(result.keys(), key=lambda k: int(k.split()[-1]))
    out = []
    for k in keys:
        entry = result[k]
        if entry.get("error") or not entry.get("numbering"):
            out.append({"nmap": None, "v_gene": None, "v_identity": None})
            continue
        out.append(
            {
                "nmap": _numbering_to_map(entry["numbering"]),
                "v_gene": None,
                "v_identity": None,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    args = ap.parse_args()

    print(f"Loading {args.n} bulk heavy-chain sequences from OAS ERR220445 …")
    seqs = _load_bulk_heavy(args.n)
    print(f"  loaded {len(seqs)} sequences")

    print("Running GRACER-NW …")
    gr_nw = _run_gracer(seqs, "nw")
    print("Running GRACER-HMMER …")
    gr_hmmer = _run_gracer(seqs, "hmmer")
    print("Running ANARCI …")
    an = _run_anarci(seqs)
    print("Running ANARCII (CPU) …")
    an2 = _run_anarcii(seqs)

    # Compute per-tool CDR2 patterns and identify disagreement set.
    rows = []
    for i in range(len(seqs)):
        patterns = {
            "gracer-nw": _cdr2_pattern(gr_nw[i]["nmap"]),
            "gracer-hmmer": _cdr2_pattern(gr_hmmer[i]["nmap"]),
            "anarci": _cdr2_pattern(an[i]["nmap"]),
            "anarcii": _cdr2_pattern(an2[i]["nmap"]),
        }
        non_null = [p for p in patterns.values() if p is not None]
        if len(non_null) < 2:
            continue

        # Use GRACER-NW's called germline as the reference for germline lookup.
        # If ANARCI's germline call differs, fall back to it.
        v_gene = gr_nw[i]["v_gene"] or an[i]["v_gene"]
        v_ident = gr_nw[i]["v_identity"] or an[i]["v_identity"]
        ref_pattern = _germline_cdr2_pattern("H", v_gene) if v_gene else None

        unique_patterns = set(non_null)
        is_disagreement = len(unique_patterns) > 1

        for tool_name, tp in patterns.items():
            rows.append(
                {
                    "seq_idx": i,
                    "tool": tool_name,
                    "tool_pattern": tp,
                    "ref_pattern": ref_pattern,
                    "v_gene": v_gene,
                    "v_identity": v_ident,
                    "is_disagreement": is_disagreement,
                    "n_unique_patterns_across_tools": len(unique_patterns),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TSV, sep="\t", index=False)

    n_seqs_total = df["seq_idx"].nunique()
    disagree = df[df["is_disagreement"]]
    n_disagree = disagree["seq_idx"].nunique()

    print("\n=== Cross-tool CDR2 disagreement on bulk heavy ===")
    print(f"  Total sequences processed: {n_seqs_total}")
    print(
        f"  Sequences with any cross-tool CDR2 disagreement: "
        f"{n_disagree} ({n_disagree / n_seqs_total * 100:.2f}%)"
    )

    # Break down: how many tools disagreed?
    if n_disagree > 0:
        by_n_unique = (
            disagree.drop_duplicates("seq_idx").groupby("n_unique_patterns_across_tools").size()
        )
        print("\n  Breakdown of disagreement complexity:")
        for k, v in by_n_unique.items():
            print(f"    {k} distinct CDR2 patterns across the 4 tools: {v} sequences")

    # On the disagreement subset, compare each tool to germline canonical.
    if n_disagree == 0:
        print("\n  No cross-tool disagreements to score against germline canonical.")
        return

    print("\n=== On the disagreement subset — which tool matches germline canonical? ===\n")
    disagree_with_ref = disagree[disagree["ref_pattern"].notna()]
    n_with_ref = disagree_with_ref["seq_idx"].nunique()
    print(
        f"  {n_with_ref} disagreement-set sequences have a resolvable V-germline "
        f"(subset scored below)\n"
    )

    for tool, sub in disagree_with_ref.groupby("tool"):
        n = len(sub)
        matches = 0
        perfect = 0
        total = 0
        for _, r in sub.iterrows():
            tp = r["tool_pattern"]
            rp = r["ref_pattern"]
            if tp is None or not isinstance(tp, str):
                continue
            total += len(rp)
            m = sum(1 for a, b in zip(tp, rp) if a == b)
            matches += m
            if m == len(rp):
                perfect += 1
        if total == 0:
            continue
        print(
            f"  {tool:>15s}: {matches / total * 100:6.3f}% per-pos ({matches}/{total}); "
            f"matches canonical: {perfect}/{n} sequences ({perfect / n * 100:.2f}%)"
        )

    # Bucket by V-identity too.
    print("\n=== Disagreement-set breakdown by SHM ===")
    buckets = [
        ("≥95% V-ident", 0.95, 1.01),
        ("85–95% V-ident", 0.85, 0.95),
        ("<85% V-ident", 0.0, 0.85),
    ]
    for label, lo, hi in buckets:
        sub_all = disagree_with_ref[
            (disagree_with_ref["v_identity"] >= lo) & (disagree_with_ref["v_identity"] < hi)
        ]
        n_seqs = sub_all["seq_idx"].nunique()
        if n_seqs == 0:
            continue
        print(f"\n--- {label}: n = {n_seqs} sequences ---")
        for tool, sub in sub_all.groupby("tool"):
            n = len(sub)
            perfect = 0
            for _, r in sub.iterrows():
                if r["tool_pattern"] == r["ref_pattern"]:
                    perfect += 1
            print(f"  {tool:>15s}: matches canonical {perfect}/{n} ({perfect / n * 100:.2f}%)")


if __name__ == "__main__":
    main()
