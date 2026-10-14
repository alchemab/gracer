"""Test A — germline numbering audit against IMGT reference.

For every human IGHV germline that GRACER ships (sourced from IMGT/GENE-DB,
128-column IMGT-gapped), we:

    1. Ungap the reference to reconstruct the raw amino-acid input a tool
       would see.
    2. Number that raw sequence with GRACER-NW, GRACER-HMMER, ANARCI, and
       ANARCII.
    3. Compare each tool's numbering to the IMGT reference gapping at every
       position — the reference IS the definitional truth for germlines,
       because IMGT's own gapping defines the canonical numbering.

We focus on the CDR2 region (IMGT positions 56–65) since that is where the
ANARCII paper reports systematic ANARCI-vs-ANARCII disagreement and concludes
"no consistent choice for how to number the CDR2 to DE-loop region."

Output: tsv (per-germline per-tool per-position) + printed summary.

Run:
    python benchmarks/qualitative/germline_numbering_audit.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

import gracer  # noqa: E402
from gracer.annotation.germline import _ensure_loaded, _germline_np  # noqa: E402

RESULTS_DIR = REPO_ROOT / "benchmarks/qualitative/results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_TSV = RESULTS_DIR / "germline_numbering_audit.tsv"

# CDR2 span in IMGT (inclusive, 1-based).
CDR2_START = 56
CDR2_END = 65
# For context: framework spans.
FR1_START, FR1_END = 1, 26
CDR1_START, CDR1_END = 27, 38
FR2_START, FR2_END = 39, 55
FR3_START, FR3_END = 66, 104
CDR3_START, CDR3_END = 105, 108  # V-gene CDR3 tail only


def _load_ighv_germlines(species: str = "human", chain: str = "H") -> list[dict]:
    """Return list of {name, gapped, ungapped} for every V-germline of chain."""
    _ensure_loaded()
    entry = _germline_np.get(("V", chain))
    if entry is None:
        return []
    out = []
    species_full = "Homo sapiens" if species == "human" else "Mus musculus"
    for (sp, gene_name), row in zip(entry["names"], entry["matrix"]):
        if sp != species_full:
            continue
        gapped = bytes(row).decode("ascii")
        ungapped = gapped.replace("-", "")
        if not ungapped or len(ungapped) < 80:
            continue
        out.append({"species": sp, "gene": gene_name, "gapped": gapped, "ungapped": ungapped})
    return out


def _numbering_to_map(numbering) -> dict[int, str]:
    """Reduce a tool's numbering to {imgt_int_pos: residue}, keeping only
    base positions (no insertion codes) and skipping tool-reported gaps.
    """
    out = {}
    for (pos, ic), res in numbering:
        if ic == " " or ic == "":
            if res != "-":
                out[int(pos)] = res
    return out


def _reference_map(gapped_128: str) -> dict[int, str]:
    """Reference: {imgt_pos: residue} from a 128-col gapped germline."""
    return {i + 1: c for i, c in enumerate(gapped_128) if c != "-"}


def _gracer_run(seqs: list[str], backend: str) -> list[dict[int, str] | None]:
    result = gracer.number(
        seqs,
        scheme="imgt",
        backend=backend,
        assign_germline=False,
        species=["Homo sapiens"],
        restrict={"H"},
    )
    out = []
    for sr in result:
        if sr is None or not sr.domains:
            out.append(None)
            continue
        out.append(_numbering_to_map(sr.domains[0].numbering))
    return out


def _anarci_run(seqs: list[str]) -> list[dict[int, str] | None]:
    from anarci import anarci as anarci_fn

    named = [(f"seq_{i}", s) for i, s in enumerate(seqs)]
    numbering, alignment_details, _ = anarci_fn(
        named,
        scheme="imgt",
        allow={"H"},
        allowed_species=["human"],
    )
    out = []
    for nums in numbering:
        # ANARCI: numbering[i] = list of hits, each hit is (numbering_list, start, end)
        if not nums:
            out.append(None)
            continue
        first_hit = nums[0]
        nlist = first_hit[0]  # first element of the 3-tuple is the numbering list
        out.append(_numbering_to_map(nlist))
    return out


def _anarcii_run(seqs: list[str]) -> list[dict[int, str] | None]:
    from anarcii import Anarcii

    m = Anarcii(seq_type="antibody", cpu=True, verbose=False)
    result = m.number(seqs)
    # result is {"Sequence N": {"numbering": [...], ...}, ...}
    out = []
    keys = sorted(result.keys(), key=lambda k: int(k.split()[-1]))
    for k in keys:
        entry = result[k]
        if entry.get("error") or not entry.get("numbering"):
            out.append(None)
            continue
        out.append(_numbering_to_map(entry["numbering"]))
    return out


def _score_position(
    ref_map: dict[int, str], tool_map: dict[int, str] | None, pos_start: int, pos_end: int
) -> tuple[int, int]:
    """Count (matches, total_positions_scored) over [pos_start, pos_end]."""
    if tool_map is None:
        return 0, 0
    matches = 0
    total = 0
    for pos in range(pos_start, pos_end + 1):
        ref_res = ref_map.get(pos)  # None if reference has gap
        tool_res = tool_map.get(pos)  # None if tool didn't place residue
        # Case 1: reference has residue
        if ref_res is not None:
            total += 1
            if tool_res == ref_res:
                matches += 1
        else:
            # Case 2: reference has gap. Correct tool behaviour = no residue there.
            total += 1
            if tool_res is None:
                matches += 1
    return matches, total


def _summarise(df: pd.DataFrame) -> None:
    print("\n=== Per-tool agreement with IMGT reference gapping ===\n")
    regions = [
        ("FR1", FR1_START, FR1_END),
        ("CDR1", CDR1_START, CDR1_END),
        ("FR2", FR2_START, FR2_END),
        ("CDR2", CDR2_START, CDR2_END),
        ("FR3", FR3_START, FR3_END),
        ("V-CDR3 tail (105-108)", CDR3_START, CDR3_END),
    ]
    for region, start, end in regions:
        print(f"--- {region} (positions {start}-{end}) ---")
        for tool, sub in df.groupby("tool"):
            total_matches = sub[f"matches_{region}"].sum()
            total_positions = sub[f"total_{region}"].sum()
            n_germlines = len(sub)
            n_perfect = (sub[f"matches_{region}"] == sub[f"total_{region}"]).sum()
            n_failed = sub[f"total_{region}"].isna().sum() + (sub[f"total_{region}"] == 0).sum()
            agreement = total_matches / total_positions if total_positions > 0 else float("nan")
            print(
                f"  {tool:>18s}: {agreement * 100:6.2f}% per-position agreement "
                f"({total_matches}/{total_positions}); "
                f"perfect germlines: {n_perfect}/{n_germlines - n_failed} scored "
                f"(failed to number: {n_failed})"
            )
        print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="human", choices=["human", "mouse"])
    ap.add_argument(
        "--tools", nargs="+", default=["gracer-nw", "gracer-hmmer", "anarci", "anarcii"]
    )
    args = ap.parse_args()

    print(f"Loading {args.species} IGHV germlines from GRACER's IMGT/GENE-DB build …")
    germlines = _load_ighv_germlines(args.species, "H")
    print(f"  {len(germlines)} germlines loaded")

    ungapped = [g["ungapped"] for g in germlines]
    references = [_reference_map(g["gapped"]) for g in germlines]

    tool_maps: dict[str, list] = {}
    if "gracer-nw" in args.tools:
        print("Running GRACER-NW …")
        tool_maps["gracer-nw"] = _gracer_run(ungapped, "nw")
    if "gracer-hmmer" in args.tools:
        print("Running GRACER-HMMER …")
        tool_maps["gracer-hmmer"] = _gracer_run(ungapped, "hmmer")
    if "anarci" in args.tools:
        print("Running ANARCI …")
        tool_maps["anarci"] = _anarci_run(ungapped)
    if "anarcii" in args.tools:
        print("Running ANARCII (CPU — may take a few minutes) …")
        tool_maps["anarcii"] = _anarcii_run(ungapped)

    rows = []
    regions = [
        ("FR1", FR1_START, FR1_END),
        ("CDR1", CDR1_START, CDR1_END),
        ("FR2", FR2_START, FR2_END),
        ("CDR2", CDR2_START, CDR2_END),
        ("FR3", FR3_START, FR3_END),
        ("V-CDR3 tail (105-108)", CDR3_START, CDR3_END),
    ]
    for i, g in enumerate(germlines):
        ref_map = references[i]
        for tool, maps in tool_maps.items():
            tool_map = maps[i]
            row = {"germline": g["gene"], "tool": tool}
            for region, start, end in regions:
                m, t = _score_position(ref_map, tool_map, start, end)
                row[f"matches_{region}"] = m
                row[f"total_{region}"] = t
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"\nRaw output → {OUT_TSV}")
    _summarise(df)


if __name__ == "__main__":
    main()
