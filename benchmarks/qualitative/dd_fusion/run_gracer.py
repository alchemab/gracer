"""Run GRACER-NW on each (cell, donor) pool and extract per-sequence
V/D/D2/J calls plus identity/length features needed for the D-D fusion
prevalence analysis.

Output: dd_fusion/gracer_results/<cell>__<donor>.csv.gz
        columns: cell, donor, isotype, source_file, sequence,
                 chain_type, v_call, j_call, d_call, d_call_identity,
                 d2_call, d2_call_identity, cdr3_aa, cdr3_aa_len

D-D fusion detection uses GRACER's compiled-in defaults (_D2_MIN_SCORE and
_D_MIN_SCORE in gracer/annotation/germline.py). Outputs that already exist
are skipped, so delete gracer_results/ after changing the caller.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from gracer import number

BASE = Path(__file__).resolve().parent
POOLS_DIR = BASE / "pools"
RESULTS_DIR = BASE / "gracer_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCHEME = "imgt"
BACKEND = "nw"
NCPU = 4
RESTRICT = {"H"}
SPECIES = ["Homo sapiens"]


def process_pool(pool_path: Path) -> dict:
    cell, donor = pool_path.stem.removesuffix(".csv").split("__", 1)
    out_path = RESULTS_DIR / f"{cell}__{donor}.csv.gz"
    if out_path.exists():
        return {"cell": cell, "donor": donor, "status": "skipped", "out": str(out_path)}

    df_in = pd.read_csv(pool_path)
    seqs = df_in["sequence"].tolist()
    t0 = time.time()
    results = number(
        seqs,
        scheme=SCHEME,
        ncpu=NCPU,
        backend=BACKEND,
        assign_germline=True,
        assign_d_gene=True,
        restrict=RESTRICT,
        species=SPECIES,
    )
    elapsed = time.time() - t0

    rows = []
    for in_row, r in zip(df_in.itertuples(index=False), results):
        d = r.domains[0] if r.domains else None
        rows.append(
            {
                "cell": cell,
                "donor": donor,
                "isotype": in_row.isotype,
                "source_file": in_row.source_file,
                "sequence": in_row.sequence,
                "chain_type": d.chain_type if d else None,
                "v_call": _hit(d, "v_gene"),
                "j_call": _hit(d, "j_gene"),
                "d_call": _hit(d, "d_gene"),
                "d_call_identity": _hit_id(d, "d_gene"),
                "d2_call": _hit(d, "d2_gene"),
                "d2_call_identity": _hit_id(d, "d2_gene"),
                "cdr3_aa": d.cdr3_aa if d else None,
                "cdr3_aa_len": len(d.cdr3_aa) if (d and d.cdr3_aa) else None,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False, compression="gzip")
    return {
        "cell": cell,
        "donor": donor,
        "status": "ok",
        "n": len(rows),
        "elapsed_s": round(elapsed, 1),
        "out": str(out_path),
    }


def _hit(d, key: str):
    if not d or not d.germlines:
        return None
    h = d.germlines.get(key)
    return h.gene if h and hasattr(h, "gene") else None


def _hit_id(d, key: str):
    if not d or not d.germlines:
        return None
    h = d.germlines.get(key)
    return h.identity if h and hasattr(h, "identity") else None


def main():
    pools = sorted(POOLS_DIR.glob("*.csv.gz"))
    print(f"Processing {len(pools)} pools\n")
    for p in pools:
        cell, donor = p.stem.removesuffix(".csv").split("__", 1)
        print(f"[{cell:16s} {donor:20s}] ", end="", flush=True)
        s = process_pool(p)
        if s.get("status") == "skipped":
            print("skipped (output exists)")
        else:
            print(f"n={s['n']} elapsed={s['elapsed_s']}s")
    print("\nDone")


if __name__ == "__main__":
    main()
