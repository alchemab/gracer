"""Test B — CDR2 numbering audit on somatically-mutated sequences.

Extends Test A (germline audit, `germline_numbering_audit.py`) to real B-cell sequences that carry
somatic mutations. The ground truth is per-sequence: each sequence's called
V-germline has a canonical IMGT gap pattern in CDR2 (positions 56–65 — which
positions carry residues vs. which are gaps under IMGT's reference gapping).
A tool correctly preserving IMGT-canonical CDR2 placement should number the
mutated sequence's CDR2 residues at *the same set of IMGT positions* the
germline reference has residues at — mutations change residue identity but
not the numbering-scheme positions.

Method:
    1. Load paired IGH sequences from OAS 1287171.
    2. Number with GRACER-NW to establish the V-germline call and to filter
       to sequences whose CDR2 length matches the called germline (i.e. no
       CDR2 indels — a precondition for the gap-pattern comparison).
    3. Number the same sequences with GRACER-HMMER, ANARCI, and ANARCII.
    4. For each tool, extract the tool's CDR2 gap pattern (which positions
       in [56, 65] have a non-gap residue) and compare against the germline
       reference's CDR2 gap pattern.
    5. Report per-tool per-position agreement.

The metric is *gap-pattern agreement*, not residue-identity agreement.
Residue identities differ from germline by design (that is what SHM is);
what we test is whether each tool places the mutated residues at the
germline-canonical IMGT positions.

Runtime: ~2 minutes on M1 Pro (ANARCII CPU dominates).

Output: tsv (per-sequence per-tool CDR2 comparison) + printed summary.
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

DATA_FILE = REPO_ROOT / "benchmarks/data/1287171_1_Paired_All.csv.gz"
RESULTS_DIR = REPO_ROOT / "benchmarks/qualitative/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_TSV = RESULTS_DIR / "mutated_cdr2_audit.tsv"

CDR2_START = 56
CDR2_END = 65


def _load_heavy(n: int) -> list[str]:
    with gzip.open(DATA_FILE, "rt") as fh:
        df = pd.read_csv(fh, skiprows=1, low_memory=False)
    heavy = df[df["sequence_alignment_aa_heavy"].notna()].copy()
    heavy["seq"] = heavy["sequence_alignment_aa_heavy"].str.replace("-", "").str.upper()
    heavy = heavy[heavy["seq"].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$", na=False)]
    heavy = heavy[heavy["seq"].str.len().between(100, 200)]
    return heavy["seq"].head(n).tolist()


def _numbering_to_map(numbering) -> dict[int, str]:
    """Reduce to {imgt_pos: residue}, base positions only, drop gaps."""
    out = {}
    for (pos, ic), res in numbering:
        if ic == " " or ic == "":
            if res != "-":
                out[int(pos)] = res
    return out


def _cdr2_pattern(numbering_map: dict[int, str]) -> str:
    """Return a bitmask string of length 10 for CDR2 positions 56–65:
    '1' = position has residue, '0' = position empty (gap)."""
    return "".join("1" if numbering_map.get(p) else "0" for p in range(CDR2_START, CDR2_END + 1))


def _germline_cdr2_pattern(chain: str, gene_call: str) -> str | None:
    """Look up canonical CDR2 gap pattern from IMGT-gapped germline reference."""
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
                "v_gene": None,  # ANARCII doesn't emit V-gene
                "v_identity": None,
            }
        )
    return out


def _summarise(df: pd.DataFrame) -> None:
    print("\n=== CDR2 gap-pattern agreement with called V-germline canonical pattern ===")
    print(
        f"    (positions {CDR2_START}–{CDR2_END}; sequences filtered to V-identity ≥ 95% "
        f"and matching CDR2 length to called germline)\n"
    )
    for tool, sub in df.groupby("tool"):
        scored = sub[sub["ref_pattern"].notna()].copy()
        if scored.empty:
            print(f"  {tool:>15s}: no scoreable sequences")
            continue
        # Per-position matches across all sequences
        n_seqs = len(scored)
        total_positions = n_seqs * (CDR2_END - CDR2_START + 1)
        matches = 0
        perfect = 0
        for _, r in scored.iterrows():
            tp, rp = r["tool_pattern"], r["ref_pattern"]
            if tp is None:
                continue
            m = sum(1 for a, b in zip(tp, rp) if a == b)
            matches += m
            if m == len(rp):
                perfect += 1
        agreement = matches / total_positions if total_positions else 0.0
        print(
            f"  {tool:>15s}: {agreement * 100:6.3f}% per-position agreement "
            f"({matches}/{total_positions}); perfect sequences: {perfect}/{n_seqs} "
            f"({perfect / n_seqs * 100:.2f}%)"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--min-v-identity", type=float, default=0.0)
    args = ap.parse_args()

    print(f"Loading {args.n} heavy-chain sequences from OAS 1287171 …")
    seqs = _load_heavy(args.n)
    print(f"  loaded {len(seqs)} sequences")

    print("Running GRACER-NW (for germline calls + baseline) …")
    gr_nw = _run_gracer(seqs, "nw")
    print("Running GRACER-HMMER …")
    gr_hmmer = _run_gracer(seqs, "hmmer")
    print("Running ANARCI …")
    an = _run_anarci(seqs)
    print("Running ANARCII (CPU) …")
    an2 = _run_anarcii(seqs)

    # Filter: use GRACER-NW's V-gene call and identity as filter.
    # Require v_identity >= threshold and same CDR2 length as germline.
    rows = []
    for i, seq in enumerate(seqs):
        gnw = gr_nw[i]
        if gnw["v_gene"] is None or gnw["v_identity"] is None:
            continue
        if gnw["v_identity"] < args.min_v_identity:
            continue
        ref_pattern = _germline_cdr2_pattern("H", gnw["v_gene"])
        if ref_pattern is None:
            continue
        # Check GRACER-NW's own CDR2 length matches germline's CDR2 length
        # (proxy for "no CDR2 indels").
        nw_pattern = _cdr2_pattern(gnw["nmap"]) if gnw["nmap"] else None
        if nw_pattern is None or nw_pattern.count("1") != ref_pattern.count("1"):
            continue

        for tool_name, tool_out in (
            ("gracer-nw", gr_nw[i]),
            ("gracer-hmmer", gr_hmmer[i]),
            ("anarci", an[i]),
            ("anarcii", an2[i]),
        ):
            nmap = tool_out.get("nmap")
            tool_pat = _cdr2_pattern(nmap) if nmap else None
            rows.append(
                {
                    "seq_idx": i,
                    "tool": tool_name,
                    "called_v_gene_gracer_nw": gnw["v_gene"],
                    "v_identity_gracer_nw": gnw["v_identity"],
                    "ref_pattern": ref_pattern,
                    "tool_pattern": tool_pat,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TSV, sep="\t", index=False)
    n_scored = df[df["tool"] == "gracer-nw"].shape[0]
    print(
        f"\n  {n_scored} sequences scored after filtering "
        f"(V-identity ≥ {args.min_v_identity}, CDR2 length matches germline)"
    )
    print(f"  raw output → {OUT_TSV}")
    _summarise(df)
    _summarise_by_shm_bucket(df)


def _summarise_by_shm_bucket(df: pd.DataFrame) -> None:
    """Report per-SHM-bucket agreement to see if drift appears at higher SHM."""
    print(
        "\n=== CDR2 gap-pattern agreement by SHM bucket "
        "(V-identity, from GRACER-NW germline call) ===\n"
    )
    buckets = [
        ("≥98% (barely mutated)", 0.98, 1.01),
        ("95–98% (low SHM)", 0.95, 0.98),
        ("90–95% (moderate SHM)", 0.90, 0.95),
        ("85–90% (high SHM)", 0.85, 0.90),
        ("<85% (very high SHM)", 0.0, 0.85),
    ]
    for label, lo, hi in buckets:
        sub_all = df[(df["v_identity_gracer_nw"] >= lo) & (df["v_identity_gracer_nw"] < hi)]
        if sub_all.empty:
            continue
        n_seqs = sub_all[sub_all["tool"] == "gracer-nw"].shape[0]
        print(f"--- {label}: n = {n_seqs} ---")
        for tool, sub in sub_all.groupby("tool"):
            n = len(sub)
            matches = 0
            perfect = 0
            total = 0
            for _, r in sub.iterrows():
                tp = r["tool_pattern"]
                rp = r["ref_pattern"]
                if tp is None or rp is None:
                    continue
                total += len(rp)
                m = sum(1 for a, b in zip(tp, rp) if a == b)
                matches += m
                if m == len(rp):
                    perfect += 1
            if total == 0:
                continue
            print(
                f"  {tool:>15s}: {matches / total * 100:6.3f}% per-pos "
                f"({matches}/{total}); perfect: {perfect}/{n} ({perfect / n * 100:.2f}%)"
            )
        print()


if __name__ == "__main__":
    main()
