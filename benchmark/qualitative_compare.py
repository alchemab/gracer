"""
Process first 10K sequences from OAS ERR220445_Heavy_Bulk.csv.gz through
5 tools and write per-tool CSVs to benchmark/qualitative/.

Tools: ANARCI, AirrNARCI-hmmer, AirrNARCI-nw, antpack, immunum
Scheme: IMGT, restricted to human heavy chain where supported.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

OAS = ROOT / "benchmark" / "ERR220445_Heavy_Bulk.csv.gz"
OUT = ROOT / "benchmark" / "qualitative"
SCHEME = "imgt"
N = 10_000

# IMGT heavy chain region boundaries (inclusive)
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


# ── helpers ──────────────────────────────────────────────────────────────────

def _region_from_pos_aa(pairs: list[tuple[str | int, str]]) -> dict[str, str]:
    """Extract region AA strings from (imgt_pos, aa) pairs. pos may be int or str like '111A'."""
    buckets: dict[str, list[str]] = {r: [] for r in REGION_COLS}
    for pos, aa in pairs:
        if aa == "-":
            continue
        if isinstance(pos, int):
            ipos = pos
        else:
            ipos = int("".join(c for c in str(pos) if c.isdigit()))
        for r, (lo, hi) in IMGT_REGIONS.items():
            if lo <= ipos <= hi:
                buckets[r].append(aa)
                break
    return {r: "".join(v) or None for r, v in buckets.items()}


def _numbering_str(pairs: list[tuple]) -> str:
    """Compact numbering string: pos:aa|pos:aa..."""
    parts = []
    for pos, aa in pairs:
        if isinstance(pos, tuple):
            p, ins = pos
            label = f"{p}{ins.strip()}"
        else:
            label = str(pos)
        parts.append(f"{label}:{aa}")
    return "|".join(parts)


# ── per-tool runners ──────────────────────────────────────────────────────────

def run_airrnarci(seqs: list[str], backend: str) -> pd.DataFrame:
    from airrnarci import run_airrnarci as _run
    results = _run(seqs, scheme=SCHEME, ncpu=4, backend=backend,
                   assign_germline=True, restrict={"H"}, species=["Homo sapiens"])
    rows = []
    for i, (seq, r) in enumerate(zip(seqs, results)):
        d = r.domains[0] if r.domains else None
        v_call = j_call = v_call_score = None
        if d and d.germlines:
            v_info = d.germlines.get("v_gene")
            j_info = d.germlines.get("j_gene")
            v_call = v_info[0][1] if v_info else None
            j_call = j_info[0][1] if j_info else None
            v_call_score = v_info[1] if v_info else None
        row = {"seq_id": i, "sequence": seq,
               "chain_type": d.chain_type if d else None,
               "v_call": v_call,
               "v_call_score": v_call_score,
               "j_call": j_call,
               "percent_identity": None,
               "error": None if d else "no_domain"}
        for col in REGION_COLS:
            row[col] = getattr(d, col, None) if d else None
        if d:
            row["numbering"] = _numbering_str(d.numbering)
        else:
            row["numbering"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def run_anarci(seqs: list[str]) -> pd.DataFrame:
    from anarci import run_anarci as _run
    named = [(f"s{i}", s) for i, s in enumerate(seqs)]
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        result = _run(named, scheme=SCHEME, output=False, ncpu=4,
                      assign_germline=True, allow={"H"}, allowed_species=["human"])
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout

    # result = (input_seqs, details_per_seq, germline_per_seq, hit_tables)
    details_all = result[1]
    germline_all = result[2]

    rows = []
    for i, (seq, details, germlines) in enumerate(zip(seqs, details_all, germline_all)):
        if not details or not details[0]:
            rows.append({"seq_id": i, "sequence": seq, "chain_type": None,
                         "v_call": None, "v_call_score": None, "j_call": None,
                         "percent_identity": None, "error": "no_hit",
                         "numbering": None, **{c: None for c in REGION_COLS}})
            continue

        domain = details[0]  # first domain: [numbering, start, end]
        numbering, start, end = domain
        pairs = numbering  # [((int_pos, ins), aa), ...]
        regions = _region_from_pos_aa([(p[0], aa) for (p, aa) in pairs])

        v_call = j_call = chain_type = v_call_score = None
        if germlines and germlines[0]:
            hit = germlines[0]  # first hit dict
            chain_type = hit.get("chain_type")
            g = hit.get("germlines", {})
            v_info = g.get("v_gene")  # [(species, gene), identity]
            j_info = g.get("j_gene")
            v_call = v_info[0][1] if v_info else None
            j_call = j_info[0][1] if j_info else None
            v_call_score = v_info[1] if v_info else None

        rows.append({"seq_id": i, "sequence": seq, "chain_type": chain_type,
                     "v_call": v_call, "v_call_score": v_call_score,
                     "j_call": j_call, "percent_identity": None,
                     "error": None, "numbering": _numbering_str(pairs),
                     **regions})
    return pd.DataFrame(rows)


def run_antpack(seqs: list[str]) -> pd.DataFrame:
    from antpack import SingleChainAnnotator, VJGeneTool
    sc = SingleChainAnnotator(["H"], scheme=SCHEME)
    vj = VJGeneTool(scheme=SCHEME)
    rows = []
    for i, seq in enumerate(seqs):
        aln = sc.analyze_seq(seq)          # (positions, pident, chain, err)
        positions, pident, chain_type, err = aln
        if err or not positions:
            rows.append({"seq_id": i, "sequence": seq, "chain_type": chain_type,
                         "v_call": None, "v_call_score": None, "j_call": None,
                         "percent_identity": pident, "error": err or "no_result",
                         "numbering": None, **{c: None for c in REGION_COLS}})
            continue

        pairs = [(pos, aa) for pos, aa in zip(positions, seq) if pos != "-"]
        regions = _region_from_pos_aa(pairs)
        num_str = "|".join(f"{p}:{a}" for p, a in zip(positions, seq) if p != "-")

        v_call = j_call = v_call_score = None
        try:
            vj_res = vj.assign_vj_genes(aln, seq, "human")
            v_call, j_call, v_call_score = vj_res[0], vj_res[1], vj_res[2]
        except Exception:
            pass

        rows.append({"seq_id": i, "sequence": seq, "chain_type": chain_type,
                     "v_call": v_call, "v_call_score": v_call_score,
                     "j_call": j_call,
                     "percent_identity": pident, "error": err or None,
                     "numbering": num_str, **regions})
    return pd.DataFrame(rows)


def run_immunum(seqs: list[str]) -> pd.DataFrame:
    import immunum
    ann = immunum.Annotator(chains=["H"], scheme=SCHEME)
    rows = []
    for i, seq in enumerate(seqs):
        r = ann.number(seq)
        if r is None or r.error or not r.numbering:
            rows.append({"seq_id": i, "sequence": seq, "chain_type": None,
                         "v_call": None, "v_call_score": None, "j_call": None,
                         "confidence": None, "error": getattr(r, "error", "no_result"),
                         "numbering": None, **{c: None for c in REGION_COLS}})
            continue

        pairs = list(r.numbering.items())  # [(pos_str, aa), ...]
        regions = _region_from_pos_aa(pairs)
        num_str = "|".join(f"{p}:{a}" for p, a in pairs)

        rows.append({"seq_id": i, "sequence": seq,
                     "chain_type": r.chain, "v_call": None, "v_call_score": None,
                     "j_call": None, "confidence": r.confidence, "error": None,
                     "numbering": num_str, **regions})
    return pd.DataFrame(rows)


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT.mkdir(exist_ok=True)

    print(f"Loading first {N:,} sequences from {OAS.name}...", flush=True)
    df = pd.read_csv(OAS, skiprows=1, usecols=["sequence_alignment_aa"], nrows=N)
    df = df.dropna(subset=["sequence_alignment_aa"])
    seqs = df["sequence_alignment_aa"].tolist()
    print(f"  {len(seqs):,} sequences loaded\n")

    tools = [
        ("airrnarci_hmmer", lambda s: run_airrnarci(s, "hmmer")),
        ("airrnarci_nw",    lambda s: run_airrnarci(s, "profile_nw")),
        ("anarci",          run_anarci),
        ("antpack",         run_antpack),
        ("immunum",         run_immunum),
    ]

    for name, fn in tools:
        print(f"Running {name}...", flush=True)
        result_df = fn(seqs)
        out_path = OUT / f"{name}.csv"
        result_df.to_csv(out_path, index=False)
        numbered = result_df["chain_type"].notna().sum()
        failed = result_df["error"].notna().sum()
        print(f"  → {out_path.name}  ({numbered:,} numbered, {failed:,} failed)\n")

    print("Done.")


if __name__ == "__main__":
    main()
