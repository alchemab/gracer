"""
Compute the OAS bulk camel heavy-chain numbers (Table 2; Supplementary Section S13, Table S13).

Produces the numbers for:
  - Per-tool coverage and numbering concordance vs GRACER-NW
  - CDR/FWR annotation availability
  - VHH/VH separation via the FR2-tetrad vhh_score (Supplementary Section S13)
  - AntPack rejection rate on the VHH subset (vhh_score >= 0.5)
  - CDR3 length distribution on the strong-VHH subset: GRACER-HMMER vs ANARCI

The vhh_score is derived from GRACER-NW's numbering (its numbering is
the reference throughout Supplementary Section S13). Because vhh_score is a per-sequence property
of the tetrad residues, other tools' coverage/annotation is evaluated on
the same VHH subset regardless of whether they emit a score themselves.

Usage (from benchmarks/):
    python qualitative/analyze_camelid_bulk.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd  # noqa: E402
from utils import REGION_COLS, parse_numbering  # noqa: E402

from gracer.annotation.vhh_score import compute_vhh_score  # noqa: E402

DATA_DIR = Path(__file__).parent / "results" / "data"
DATASET = "oas_camelid_heavy"
TOOLS = ["gracer_hmmer", "gracer_nw", "anarci", "anarcii", "antpack", "immunum"]
REFERENCE = "gracer_nw"
STRONG_VHH_THRESHOLD = 0.5


def numbering_str_to_tuples(s):
    """Convert 'pos:aa|...' string to the ((pos, ' '), aa) tuple form vhh_score expects."""
    if pd.isna(s) or not s:
        return []
    out = []
    for tok in str(s).split("|"):
        if ":" not in tok:
            continue
        pos_str, aa = tok.split(":", 1)
        try:
            pos = int(pos_str)
        except ValueError:
            continue
        out.append(((pos, " "), aa))
    return out


def load_tool(tool: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{tool}_{DATASET}.csv")


def _region_populated(row) -> bool:
    return any(pd.notna(row.get(c)) and row.get(c) for c in REGION_COLS)


def _fmt(v, na="—"):
    if isinstance(v, str):
        return v
    if v != v:
        return na
    return f"{v:.1f}%"


def compute_vhh_score_series(df: pd.DataFrame) -> pd.Series:
    """Compute vhh_score for each row from its numbering column."""
    probs = []
    for _, r in df.iterrows():
        if pd.isna(r["chain_type"]) or pd.isna(r["numbering"]):
            probs.append(None)
            continue
        numbering = numbering_str_to_tuples(r["numbering"])
        p = compute_vhh_score(numbering, scheme="imgt", chain_type=r["chain_type"])
        probs.append(p)
    return pd.Series(probs, index=df.index)


def main():
    frames = {t: load_tool(t) for t in TOOLS}
    ref = frames[REFERENCE]
    n_total = len(ref)

    # Derive vhh_score from GRACER-NW numbering — the reference throughout Supplementary Section S13
    print("Computing vhh_score from GRACER-NW numbering...", flush=True)
    ref = ref.copy()
    ref["vhh_score"] = compute_vhh_score_series(ref)

    # ── vhh_score distribution ────────────────────────────────────────────────
    scored = ref["vhh_score"].dropna()
    n_scored = len(scored)
    print(f"\n### VHH/VH separation via vhh_score (n_scored={n_scored} of {n_total})\n")
    thresholds = [
        ("p ≥ 0.95 (near-perfect VHH)", (scored >= 0.95).sum()),
        ("p ≥ 0.75 (strong VHH)", (scored >= 0.75).sum()),
        ("p ≥ 0.50 (VHH call)", (scored >= 0.50).sum()),
        ("0.40 ≤ p ≤ 0.60 (ambiguous)", ((scored >= 0.40) & (scored <= 0.60)).sum()),
        ("p ≤ 0.25 (strong VH)", (scored <= 0.25).sum()),
        ("p ≤ 0.05 (near-perfect VH)", (scored <= 0.05).sum()),
    ]
    print("| bucket | n | % |")
    print("| --- | ---: | ---: |")
    for label, n in thresholds:
        print(f"| {label} | {n:,} | {100 * n / n_scored:.1f}% |")
    print(f"\nmean vhh_score = {scored.mean():.3f}   median = {scored.median():.3f}")

    strong_vhh_ids = set(ref.loc[ref["vhh_score"] >= STRONG_VHH_THRESHOLD, "seq_id"])
    print(
        f"\nStrong-VHH subset size (vhh_score >= {STRONG_VHH_THRESHOLD}): {len(strong_vhh_ids):,}"
    )

    # ── Per-tool table ───────────────────────────────────────────────────────
    print(
        f"\n### Per-tool coverage / concordance / annotation on OAS bulk camelid heavy (n={n_total:,})\n"
    )
    print(
        "| Tool | Coverage (all) | Coverage (strong VHH) | Numbering concordance vs GRACER-NW | CDR/FWR annotation |"
    )
    print("| --- | --- | --- | --- | --- |")

    for tool in TOOLS:
        df = frames[tool]
        cov_all = df["chain_type"].notna().mean() * 100

        # Coverage on strong-VHH subset
        vhh_subset = df[df["seq_id"].isin(strong_vhh_ids)]
        cov_vhh = vhh_subset["chain_type"].notna().mean() * 100 if len(vhh_subset) else float("nan")

        # Numbering concordance vs GRACER-NW
        if tool == REFERENCE:
            num_conc = 100.0
        else:
            merged = (
                ref[["seq_id", "numbering"]]
                .merge(
                    df[["seq_id", "numbering"]].rename(columns={"numbering": "num_t"}),
                    on="seq_id",
                    how="inner",
                )
                .dropna(subset=["numbering", "num_t"])
            )
            if len(merged):
                agree_sum, n_seq = 0.0, 0
                for _, r in merged.iterrows():
                    rd = parse_numbering(r["numbering"])
                    td = parse_numbering(r["num_t"])
                    common = set(rd) & set(td)
                    if common:
                        n_seq += 1
                        agree_sum += sum(rd[p] == td[p] for p in common) / len(common)
                num_conc = 100.0 * agree_sum / n_seq if n_seq else float("nan")
            else:
                num_conc = float("nan")

        # CDR/FWR annotation availability
        numbered = df[df["chain_type"].notna()]
        if len(numbered):
            pop = numbered.apply(_region_populated, axis=1)
            pop_frac = pop.mean() * 100
            region_ann = "N/A" if pop_frac == 0.0 else pop_frac
        else:
            region_ann = float("nan")

        per_pos = "\\*" if tool in ("anarcii", "antpack", "immunum") else ""
        print(
            f"| {tool} | {_fmt(cov_all)} | {_fmt(cov_vhh)} | {_fmt(num_conc)}{per_pos} | {_fmt(region_ann)} |"
        )

    # ── AntPack rejection detail ─────────────────────────────────────────────
    ap = frames["antpack"]
    ap_failed = ap[ap["chain_type"].isna()]
    ap_failed_ids = set(ap_failed["seq_id"])
    scored_all = ref.dropna(subset=["vhh_score"])
    scored_failed = scored_all[scored_all["seq_id"].isin(ap_failed_ids)]
    scored_ok = scored_all[~scored_all["seq_id"].isin(ap_failed_ids)]
    print("\n### AntPack rejection breakdown\n")
    print(f"Total AntPack failures: {len(ap_failed):,} ({100 * len(ap_failed) / n_total:.1f}%)")
    if len(scored_failed):
        print(
            f"Mean vhh_score (rejected by AntPack)  = {scored_failed['vhh_score'].mean():.3f}   "
            f"n = {len(scored_failed):,}"
        )
    if len(scored_ok):
        print(
            f"Mean vhh_score (accepted by AntPack)  = {scored_ok['vhh_score'].mean():.3f}   "
            f"n = {len(scored_ok):,}"
        )
    print()
    print(
        "| AntPack outcome | strong VHH (p ≥ 0.75) | ambiguous (0.4–0.6) | strong VH (p ≤ 0.25) |"
    )
    print("| --- | ---: | ---: | ---: |")
    for label, sub in (("rejected", scored_failed), ("accepted", scored_ok)):
        n_svhh = (sub["vhh_score"] >= 0.75).sum()
        n_amb = ((sub["vhh_score"] >= 0.4) & (sub["vhh_score"] <= 0.6)).sum()
        n_svh = (sub["vhh_score"] <= 0.25).sum()
        total = len(sub)
        if total:
            print(
                f"| {label} | {n_svhh:,} ({100 * n_svhh / total:.1f}%) | "
                f"{n_amb:,} ({100 * n_amb / total:.1f}%) | "
                f"{n_svh:,} ({100 * n_svh / total:.1f}%) |"
            )

    # ── CDR3 length distribution on strong-VHH subset ────────────────────────
    print(
        f"\n### CDR3 length distribution on strong-VHH subset (vhh_score ≥ {STRONG_VHH_THRESHOLD})\n"
    )
    ref_hmmer = frames["gracer_hmmer"].copy()
    ref_hmmer["vhh_score"] = ref["vhh_score"]  # transfer scores (same seq_id order)
    ref_hmmer = ref_hmmer[ref_hmmer["seq_id"].isin(strong_vhh_ids)]
    anarci_svhh = frames["anarci"][frames["anarci"]["seq_id"].isin(strong_vhh_ids)]

    def _len_series(df):
        return df["cdr3_aa"].dropna().str.replace("-", "").str.len()

    hmmer_len = _len_series(ref_hmmer)
    anarci_len = _len_series(anarci_svhh)
    buckets = [
        ("≤10", (0, 10)),
        ("11–15", (11, 15)),
        ("16–20", (16, 20)),
        ("21–25", (21, 25)),
        ("26–30", (26, 30)),
        ("31–35", (31, 35)),
        ("36–40", (36, 40)),
        ("41+", (41, 999)),
    ]
    print("| CDR3 length | GRACER-HMMER n | GRACER-HMMER % | ANARCI n | ANARCI % |")
    print("| --- | ---: | ---: | ---: | ---: |")
    n_h = len(hmmer_len)
    n_a = len(anarci_len)
    for label, (lo, hi) in buckets:
        h = ((hmmer_len >= lo) & (hmmer_len <= hi)).sum()
        a = ((anarci_len >= lo) & (anarci_len <= hi)).sum()
        print(f"| {label} | {h:,} | {100 * h / n_h:.2f}% | {a:,} | {100 * a / n_a:.2f}% |")
    print(f"| **total** | **{n_h:,}** | | **{n_a:,}** |  |")
    print(
        f"\nGRACER-HMMER on strong-VHH subset: median={hmmer_len.median():.0f}, "
        f"max={hmmer_len.max()}, mean={hmmer_len.mean():.1f}"
    )
    print(
        f"ANARCI       on strong-VHH subset: median={anarci_len.median():.0f}, "
        f"max={anarci_len.max()}, mean={anarci_len.mean():.1f}"
    )


if __name__ == "__main__":
    main()
