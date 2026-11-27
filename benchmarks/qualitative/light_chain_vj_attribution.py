"""Compare V/J-gene identity attribution rules on light chains (not in the paper).

Runs GRACER (`nw` backend), AntPack VJGeneTool, and — if `igblastp`
is on PATH — GRACER's `igblastp` backend on the paired IGK/IGL sequences
from OAS 1287171, and compares the reported `v_identity` / `j_identity`
per sequence per tool.

Also computes GRACER's V/J identity two ways to isolate the germline-CDR3-
flank attribution effect:

    * `v_identity_full`   — GRACER's default: identity over the full V-germline
                            template (positions 1–108, including CDR3 tail).
    * `v_identity_trunc`  — restricted to positions 1–104 (FR1–CDR2–FR3, no CDR3).
    * `j_identity_full`   — GRACER's default: identity over positions 109–128.
    * `j_identity_trunc`  — restricted to positions 118–128 (FR4 only, no CDR3).

Output: benchmarks/qualitative/results/light_chain_vj_attribution.tsv (one
row per sequence per tool) and a printed summary table.

Run (from repo root, gracer conda env):
    python benchmarks/qualitative/light_chain_vj_attribution.py --n 2000
"""

from __future__ import annotations

import argparse
import gzip
import shutil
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
OUT_TSV = RESULTS_DIR / "light_chain_vj_attribution.tsv"


def _load_paired_light(n: int) -> pd.DataFrame:
    with gzip.open(DATA_FILE, "rt") as fh:
        df = pd.read_csv(fh, skiprows=1, low_memory=False)
    light = df[df["sequence_alignment_aa_light"].notna()].copy()
    light["seq"] = light["sequence_alignment_aa_light"].str.replace("-", "").str.upper()
    light["locus"] = light["locus_light"].astype(str)  # 'K' or 'L'
    light = light[light["seq"].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]+$", na=False)]
    light = light[light["seq"].str.len().between(90, 130)]
    light = light[light["locus"].isin(["K", "L"])]
    return light.head(n).reset_index(drop=True)


def _numbering_dict(numbering) -> dict[int, str]:
    """Return {imgt_int_pos: residue} for base positions (skip insertions, skip gaps)."""
    out = {}
    for (pos, ic), res in numbering:
        if ic == " " or ic == "":
            if res != "-":
                out[int(pos)] = res
    return out


def _germline_template_row(chain_type: str, kind: str, base_call: str) -> str | None:
    """Return the 128-char IMGT-gapped germline row for a given V or J allele."""
    _ensure_loaded()
    entry = _germline_np.get((kind, chain_type))
    if entry is None:
        return None
    names = entry["names"]  # list of (species, gene_name)
    matrix = entry["matrix"]
    for idx, (sp, gene_name) in enumerate(names):
        if gene_name == base_call:
            return bytes(matrix[idx]).decode("ascii")
    return None


def _identity_over_span(
    numbering_map: dict[int, str], template: str, span: tuple[int, int]
) -> float | None:
    """Position-wise identity on template positions [start, end] that are non-gap."""
    matches = 0
    total = 0
    for pos in range(span[0], span[1] + 1):
        template_res = template[pos - 1] if pos - 1 < len(template) else "-"
        if template_res == "-":
            continue
        total += 1
        if numbering_map.get(pos, "-") == template_res:
            matches += 1
    return matches / total if total > 0 else None


def _gracer_identities(seqs: list[str], backend: str, label: str) -> list[dict]:
    """Run GRACER, capture full and truncated V/J identity per sequence."""
    kwargs = dict(
        scheme="imgt", assign_germline=True, species=["Homo sapiens"], restrict={"K", "L"}
    )
    if backend == "igblastp":
        # igblastp expects restrict as a set (not list); different call signature
        kwargs = dict(assign_germline=True, species=["Homo sapiens"], restrict={"K", "L"})
        kwargs["backend"] = "igblastp"
    else:
        kwargs["backend"] = backend

    result = gracer.number(seqs, **kwargs)
    out = []
    for i, sr in enumerate(result):
        if sr is None or not sr.domains:
            out.append(
                {
                    "seq_idx": i,
                    "tool": label,
                    "chain": None,
                    "v_gene": None,
                    "j_gene": None,
                    "v_identity_full": None,
                    "j_identity_full": None,
                    "v_identity_trunc": None,
                    "j_identity_trunc": None,
                }
            )
            continue
        d = sr.domains[0]
        germlines = d.germlines or {}
        v_hit = germlines.get("v_gene")
        j_hit = germlines.get("j_gene")
        v_gene = v_hit.gene if v_hit else None
        j_gene = j_hit.gene if j_hit else None
        v_ident_full = float(v_hit.identity) if v_hit else None
        j_ident_full = float(j_hit.identity) if j_hit else None

        v_ident_trunc = None
        j_ident_trunc = None
        if backend != "igblastp" and v_gene is not None:
            nmap = _numbering_dict(d.numbering)
            v_template = _germline_template_row(d.chain_type, "V", v_gene.split(",")[0].strip())
            if v_template:
                v_ident_trunc = _identity_over_span(nmap, v_template, (1, 104))
            if j_gene is not None:
                j_template = _germline_template_row(d.chain_type, "J", j_gene.split(",")[0].strip())
                if j_template:
                    j_ident_trunc = _identity_over_span(nmap, j_template, (118, 128))

        out.append(
            {
                "seq_idx": i,
                "tool": label,
                "chain": d.chain_type,
                "v_gene": v_gene,
                "j_gene": j_gene,
                "v_identity_full": v_ident_full,
                "j_identity_full": j_ident_full,
                "v_identity_trunc": v_ident_trunc,
                "j_identity_trunc": j_ident_trunc,
            }
        )
    return out


def _anarci_identities(seqs: list[str]) -> list[dict]:
    try:
        from anarci import anarci as anarci_fn
    except ImportError:
        return []
    named = [(f"seq_{i}", s) for i, s in enumerate(seqs)]
    numbering, alignment_details, _ = anarci_fn(
        named,
        scheme="imgt",
        assign_germline=True,
        allowed_species=["human"],
    )
    out = []
    for i, (nums, dets) in enumerate(zip(numbering, alignment_details)):
        if not nums or not dets:
            out.append(
                {
                    "seq_idx": i,
                    "tool": "anarci",
                    "chain": None,
                    "v_gene": None,
                    "j_gene": None,
                    "v_identity_full": None,
                    "j_identity_full": None,
                    "v_identity_trunc": None,
                    "j_identity_trunc": None,
                }
            )
            continue
        det = dets[0]
        germlines = det.get("germlines", {})
        v_pair = germlines.get("v_gene", [None, None])
        j_pair = germlines.get("j_gene", [None, None])
        v_gene = v_pair[0][1] if v_pair[0] else None
        j_gene = j_pair[0][1] if j_pair[0] else None
        v_ident = v_pair[1]
        j_ident = j_pair[1]
        out.append(
            {
                "seq_idx": i,
                "tool": "anarci",
                "chain": det.get("chain_type"),
                "v_gene": v_gene,
                "j_gene": j_gene,
                "v_identity_full": v_ident,
                "j_identity_full": j_ident,
                "v_identity_trunc": None,
                "j_identity_trunc": None,
            }
        )
    return out


def _antpack_identities(seqs: list[str]) -> list[dict]:
    try:
        from antpack import SingleChainAnnotator, VJGeneTool
    except ImportError:
        return []
    sca = SingleChainAnnotator(["K", "L"], scheme="imgt")
    vjt = VJGeneTool()
    out = []
    for i, seq in enumerate(seqs):
        try:
            alignment = sca.analyze_seq(seq)
            chain = alignment[2]
            v_gene, j_gene, v_pident, j_pident, err = vjt.assign_vj_genes(
                alignment,
                seq,
                "human",
                mode="identity",
            )
            out.append(
                {
                    "seq_idx": i,
                    "tool": "antpack",
                    "chain": chain,
                    "v_gene": v_gene,
                    "j_gene": j_gene,
                    "v_identity_full": v_pident,
                    "j_identity_full": j_pident,
                    "v_identity_trunc": None,
                    "j_identity_trunc": None,
                }
            )
        except Exception:
            out.append(
                {
                    "seq_idx": i,
                    "tool": "antpack",
                    "chain": None,
                    "v_gene": None,
                    "j_gene": None,
                    "v_identity_full": None,
                    "j_identity_full": None,
                    "v_identity_trunc": None,
                    "j_identity_trunc": None,
                }
            )
    return out


def _summary(df: pd.DataFrame) -> None:
    print("\n=== Per-tool coverage and mean V/J identity ===")
    for tool, sub in df.groupby("tool"):
        n_v = sub["v_identity_full"].notna().sum()
        n_j = sub["j_identity_full"].notna().sum()
        mean_v = sub["v_identity_full"].mean()
        mean_j = sub["j_identity_full"].mean()
        print(
            f"  {tool}: n_v={n_v}, n_j={n_j}, mean_v_ident={mean_v:.4f}, mean_j_ident={mean_j:.4f}"
        )

    gracer_df = df[df["tool"] == "gracer-nw"].copy()
    if not gracer_df.empty:
        delta_v = (gracer_df["v_identity_full"] - gracer_df["v_identity_trunc"]).dropna()
        delta_j = (gracer_df["j_identity_full"] - gracer_df["j_identity_trunc"]).dropna()
        print(
            "\n=== GRACER-NW attribution rule: full vs truncated (positive delta = full > truncated) ==="
        )
        print(
            f"  V-identity: mean delta = {delta_v.mean():+.4f}, "
            f"median = {delta_v.median():+.4f}, "
            f"# > 0: {(delta_v > 0).sum()}, # < 0: {(delta_v < 0).sum()}, "
            f"# == 0: {(delta_v == 0).sum()}"
        )
        print(
            f"  J-identity: mean delta = {delta_j.mean():+.4f}, "
            f"median = {delta_j.median():+.4f}, "
            f"# > 0: {(delta_j > 0).sum()}, # < 0: {(delta_j < 0).sum()}, "
            f"# == 0: {(delta_j == 0).sum()}"
        )

    print("\n=== Cross-tool V/J-identity agreement (delta = gracer-nw − other) ===")
    for metric in ("v_identity_full", "j_identity_full"):
        wide = df.pivot_table(index="seq_idx", columns="tool", values=metric)
        if "gracer-nw" not in wide.columns:
            continue
        for other in [c for c in wide.columns if c != "gracer-nw"]:
            joint = wide[["gracer-nw", other]].dropna()
            if len(joint) == 0:
                continue
            delta = joint["gracer-nw"] - joint[other]
            print(
                f"  {metric:>18s}  vs {other:>18s}: n={len(joint)}, "
                f"mean delta = {delta.mean():+.4f}, "
                f"median = {delta.median():+.4f}, "
                f"mean |delta| = {delta.abs().mean():.4f}, "
                f"# exact = {(delta.abs() < 1e-6).sum()}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument(
        "--tools",
        nargs="+",
        default=["gracer", "antpack", "igblastp", "anarci"],
        choices=["gracer", "antpack", "igblastp", "anarci"],
    )
    args = ap.parse_args()

    print(f"Loading {args.n} light-chain sequences from paired OAS 1287171 …")
    df_seqs = _load_paired_light(args.n)
    seqs = df_seqs["seq"].tolist()
    print(
        f"  loaded {len(seqs)} sequences "
        f"(kappa: {(df_seqs['locus'] == 'K').sum()}, "
        f"lambda: {(df_seqs['locus'] == 'L').sum()})"
    )

    rows = []
    if "gracer" in args.tools:
        print("Running GRACER-NW …")
        rows.extend(_gracer_identities(seqs, "nw", "gracer-nw"))
    if "antpack" in args.tools:
        print("Running AntPack …")
        rows.extend(_antpack_identities(seqs))
    if "anarci" in args.tools:
        print("Running ANARCI …")
        rows.extend(_anarci_identities(seqs))
    if "igblastp" in args.tools and shutil.which("igblastp"):
        print("Running GRACER-igblastp …")
        rows.extend(_gracer_identities(seqs, "igblastp", "gracer-igblastp"))
    elif "igblastp" in args.tools:
        print("  igblastp not on PATH — skipping")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"\nRaw per-sequence output → {OUT_TSV}")
    _summary(df)


if __name__ == "__main__":
    main()
