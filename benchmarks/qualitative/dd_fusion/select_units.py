"""Select OAS unit files for the D-D fusion prevalence study (2x2 design).

Inputs: oas_Jaffe_2022_inventory.json, oas_Rubelt_2016_inventory.json
       (one row per OAS unit CSV, metadata fields from OAS header).

Outputs:
    download_manifest.tsv: tab-separated list of files to download
        columns: cell, donor, study, kind (paired|unpaired), btype, isotype,
                 unique_n, url, local_path (relative to benchmarks/data/)

Cells of the 2x2 design:
    naive_sc       — Jaffe BType=Naive-B-Cells, all isotypes (cell sorted)
    naive_bulk     — Rubelt BType=Naive-B-Cells, isotype in {IGHM, IGHD}
    activated_sc   — Jaffe BType in {Memory-B-Cells, Plasmablast}, all isotypes
    activated_bulk — Rubelt BType=Memory-B-Cells, isotypes (skip "Bulk")
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE.parent.parent / "data"
URL = "https://opig.stats.ox.ac.uk/webapps/ngsdb/{kind}/{study}/csv/{file}"


def load_inventory(name: str) -> list[dict]:
    with open(BASE / f"oas_{name}_inventory.json") as fh:
        return json.load(fh)


def select() -> list[dict]:
    jaffe = load_inventory("Jaffe_2022")
    rubelt = load_inventory("Rubelt_2016")
    out: list[dict] = []

    # --- Cell 1: Naive single-cell (Jaffe Naive-B-Cells) ---
    for m in jaffe:
        if m.get("BType") != "Naive-B-Cells":
            continue
        out.append(
            dict(
                cell="naive_sc",
                study="Jaffe_2022",
                kind="paired",
                donor=m["Subject"],
                btype=m["BType"],
                isotype=m.get("Isotype", "All"),
                disease=m.get("Disease", ""),
                age=m.get("Age", ""),
                unique_n=int(m.get("Unique sequences") or 0),
                file=m["file"],
            )
        )

    # --- Cell 3: Activated single-cell (Jaffe Memory + Plasmablast) ---
    for m in jaffe:
        if m.get("BType") not in ("Memory-B-Cells", "Plasmablast"):
            continue
        out.append(
            dict(
                cell="activated_sc",
                study="Jaffe_2022",
                kind="paired",
                donor=m["Subject"],
                btype=m["BType"],
                isotype=m.get("Isotype", "All"),
                disease=m.get("Disease", ""),
                age=m.get("Age", ""),
                unique_n=int(m.get("Unique sequences") or 0),
                file=m["file"],
            )
        )

    # --- Cell 2: Naive bulk (Rubelt Naive, IGHM+IGHD only) ---
    for m in rubelt:
        if m.get("BType") != "Naive-B-Cells":
            continue
        if m.get("Isotype") not in ("IGHM", "IGHD"):
            continue
        out.append(
            dict(
                cell="naive_bulk",
                study="Rubelt_2016",
                kind="unpaired",
                donor=m["Subject"],
                btype=m["BType"],
                isotype=m["Isotype"],
                disease=m.get("Disease", ""),
                age=m.get("Age", ""),
                unique_n=int(m.get("Unique sequences") or 0),
                file=m["file"],
            )
        )

    # --- Cell 4: Activated bulk (Rubelt Memory, all isotypes excl. "Bulk") ---
    for m in rubelt:
        if m.get("BType") != "Memory-B-Cells":
            continue
        if m.get("Isotype") == "Bulk":
            continue
        out.append(
            dict(
                cell="activated_bulk",
                study="Rubelt_2016",
                kind="unpaired",
                donor=m["Subject"],
                btype=m["BType"],
                isotype=m.get("Isotype", ""),
                disease=m.get("Disease", ""),
                age=m.get("Age", ""),
                unique_n=int(m.get("Unique sequences") or 0),
                file=m["file"],
            )
        )

    # Attach URLs and local paths
    for r in out:
        study_dir = "jaffe_2022" if r["study"] == "Jaffe_2022" else "rubelt_2016"
        r["url"] = URL.format(kind=r["kind"], study=r["study"], file=r["file"])
        # Relative to benchmarks/data/ so the committed manifest works on any checkout.
        r["local_path"] = f"{study_dir}/{r['file']}"
    return out


def main():
    rows = select()
    out_path = BASE / "download_manifest.tsv"
    cols = [
        "cell",
        "donor",
        "disease",
        "age",
        "study",
        "kind",
        "btype",
        "isotype",
        "unique_n",
        "file",
        "url",
        "local_path",
    ]
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    # Print summary
    from collections import defaultdict

    by_cell_donor: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_cell_donor[(r["cell"], r["donor"])].append(r)
    print(f"\nWrote {out_path} ({len(rows)} files)")
    print()
    print(f"{'cell':16s} {'donor':20s} {'n_files':>8s} {'sum_unique':>11s}")
    print("-" * 60)
    cur_cell = None
    for (cell, donor), group in sorted(by_cell_donor.items()):
        if cell != cur_cell:
            print()
            cur_cell = cell
        total = sum(r["unique_n"] for r in group)
        print(f"{cell:16s} {donor:20s} {len(group):>8d} {total:>11d}")
    print()
    by_cell_files = defaultdict(int)
    for r in rows:
        by_cell_files[r["cell"]] += 1
    print("Total files per cell:")
    for cell, n in by_cell_files.items():
        print(f"  {cell:16s} {n}")
    print(f"\nGrand total: {len(rows)} files")


if __name__ == "__main__":
    main()
