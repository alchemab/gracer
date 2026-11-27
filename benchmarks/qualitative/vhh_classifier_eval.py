"""
Labelled evaluation of GRACER's `vhh_score` FR2-tetrad score (Supplementary Section S13).

Positives: unique VHH sequences from PLAbDab-nano (natural, humanised and
synthetic). Negatives: human VH (OAS paired single-cell, 1287171), mouse VH
(streamed from OAS bulk mouse heavy-chain units) and conventional therapeutic
heavy chains from TheraSAbDab (human, humanised, chimeric and murine).

`vhh_score` is compared with two baselines read from the same IMGT numbering:
  - hard rule: every hallmark matches GRACER's canonical VHH residue
    (42 = F, 49 = E, 50 = R, 52 in {G, L, F});
  - hallmark count: how many of the four positions match (0-4), as a ranked
    score.
Reports ROC AUC, sensitivity and specificity at the 0.5 threshold (or the
hard rule), sensitivity by PLAbDab-nano source organism, and a reliability
table of `vhh_score` bins against the observed VHH fraction.

A second, harder test uses camelid reads whose label comes from library
construction rather than sequence: Li et al. 2016 (PRJNA321369) gel-separated
the 1,000-bp (conventional, with CH1) and 750-bp (heavy-chain-only, no CH1)
PCR products of three Bactrian camels and sequenced them separately. Runs were
matched to libraries by ENA read count against the paper's Table 1. Library
labels are imperfect: the VHH libraries contain "non-classical" VHHs that lack
the FR2 hallmarks, which no hallmark-based method can recover.

Usage (from benchmarks/; needs network access to OAS for the mouse set):
    python qualitative/vhh_classifier_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from utils import DATASETS, read_plabdab_nano_vhh  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = RESULTS_DIR / "data" / "vhh_classifier_eval"
OAS_UNITS = RESULTS_DIR / "data" / "oas_frameshift_prevalence" / "oas_units.csv"

TETRAD = (42, 49, 50, 52)
VHH_RES = ({"F"}, {"E"}, {"R"}, {"G", "L", "F"})
N_HUMAN = 5_000
N_MOUSE_UNITS, N_MOUSE_PER_UNIT = 5, 1_000
SEED = 0
CAMELID_LIBRARIES = {  # run -> 1 for the heavy-chain-only (VHH) library
    "SRR3544217": 0,
    "SRR3544219": 0,
    "SRR3544221": 0,
    "SRR3544218": 1,
    "SRR3544220": 1,
    "SRR3544222": 1,
}


def load_sets() -> pd.DataFrame:
    cache = CACHE_DIR / "labelled_sequences.csv"
    if cache.exists():
        return pd.read_csv(cache)
    parts = []
    nano = read_plabdab_nano_vhh()
    nano = nano.drop_duplicates("sequence")
    parts.append(
        pd.DataFrame(
            {
                "sequence": nano["sequence"],
                "label": 1,
                "group": "PLAbDab-nano VHH",
                "organism": nano["organism"].str.rstrip(".").str.capitalize(),
            }
        )
    )
    paired = pd.read_csv(
        DATASETS["paired"], skiprows=1, nrows=N_HUMAN * 2, usecols=["sequence_alignment_aa_heavy"]
    ).dropna()
    human = paired["sequence_alignment_aa_heavy"].drop_duplicates().head(N_HUMAN)
    parts.append(pd.DataFrame({"sequence": human, "label": 0, "group": "human VH (OAS)"}))
    thera = pd.read_csv(DATASETS["therasabdab"])
    conv = thera[thera["Format"].str.contains("mAb", na=False)]["HeavySequence"].dropna()
    parts.append(
        pd.DataFrame(
            {
                "sequence": conv.drop_duplicates(),
                "label": 0,
                "group": "therapeutic VH (TheraSAbDab)",
            }
        )
    )
    from oas_frameshift_prevalence import list_units, stream_rows

    units = pd.read_csv(OAS_UNITS) if OAS_UNITS.exists() else list_units()
    mouse = units[(units["organism"] == "mouse") & (units["chain"] == "Heavy")]
    mouse = mouse.sort_values("unique", ascending=False).drop_duplicates("study")
    pick = mouse.sample(min(N_MOUSE_UNITS, len(mouse)), random_state=SEED)
    seqs = []
    for url in pick["url"]:
        rows = stream_rows(url, N_MOUSE_PER_UNIT)
        seqs.extend(rows["sequence_alignment_aa"].replace("", np.nan).dropna().tolist())
    parts.append(
        pd.DataFrame(
            {"sequence": pd.Series(seqs).drop_duplicates(), "label": 0, "group": "mouse VH (OAS)"}
        )
    )
    df = pd.concat(parts, ignore_index=True)
    df = df[df["sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")].reset_index(drop=True)
    df.to_csv(cache, index=False)
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    cache = CACHE_DIR / "scores.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from gracer import number

    results = number(
        df["sequence"].tolist(),
        scheme="imgt",
        backend="hmmer",
        restrict={"H"},
        ncpu=8,
        assign_germline=False,
    )
    rows = []
    for r in results:
        d = r.domains[0] if r.domains else None
        if d is None:
            rows.append({"vhh_score": np.nan, "tetrad": None})
            continue
        res = {
            pos: aa
            for (pos, ins), aa in d.numbering
            if pos in TETRAD and ins.strip() == "" and aa != "-"
        }
        tetrad = "".join(res.get(p, "-") for p in TETRAD)
        rows.append({"vhh_score": d.vhh_score, "tetrad": tetrad})
    out = pd.concat([df, pd.DataFrame(rows)], axis=1)
    out.to_csv(cache, index=False)
    return out


def camelid_sets() -> pd.DataFrame:
    cache = CACHE_DIR / "camelid_scores.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from oas_frameshift_prevalence import list_units, stream_rows

    units = pd.read_csv(OAS_UNITS) if OAS_UNITS.exists() else list_units()
    parts = []
    for run, label in CAMELID_LIBRARIES.items():
        unit = units[(units["run"] == run) & (units["chain"] == "Heavy")]
        unit = unit.sort_values(
            "unique", ascending=False
        )  # the Bulk unit, not a tiny isotype split
        rows = stream_rows(unit.iloc[0]["url"], 10**7)
        seqs = rows["sequence_alignment_aa"].replace("", np.nan).dropna().drop_duplicates()
        parts.append(pd.DataFrame({"sequence": seqs, "label": label, "group": run}))
    df = pd.concat(parts, ignore_index=True)
    df = df[df["sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")].reset_index(drop=True)
    scored = score_frame(df)
    scored.to_csv(cache, index=False)
    return scored


def score_frame(df: pd.DataFrame) -> pd.DataFrame:
    from gracer import number

    results = number(
        df["sequence"].tolist(),
        scheme="imgt",
        backend="hmmer",
        restrict={"H"},
        ncpu=8,
        assign_germline=False,
    )
    rows = []
    for r in results:
        d = r.domains[0] if r.domains else None
        if d is None:
            rows.append({"vhh_score": np.nan, "tetrad": None})
            continue
        res = {
            pos: aa
            for (pos, ins), aa in d.numbering
            if pos in TETRAD and ins.strip() == "" and aa != "-"
        }
        rows.append({"vhh_score": d.vhh_score, "tetrad": "".join(res.get(p, "-") for p in TETRAD)})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def report(scored: pd.DataFrame, title: str) -> pd.DataFrame:
    scored = scored[
        scored["vhh_score"].notna() & ~scored["tetrad"].fillna("-").str.contains("-")
    ].copy()
    hits = np.stack([scored["tetrad"].str[i].isin(VHH_RES[i]) for i in range(4)], axis=1)
    scored["hallmarks"] = hits.sum(axis=1)
    scored["hard_rule"] = hits.all(axis=1)
    pos = scored["label"] == 1
    print(f"\n=== {title}: {int(pos.sum()):,} VHH, {int((~pos).sum()):,} VH ===")
    for col in ("vhh_score", "hallmarks", "hard_rule"):
        a = auc(
            scored.loc[pos, col].astype(float).to_numpy(),
            scored.loc[~pos, col].astype(float).to_numpy(),
        )
        print(f"  AUC {col:10s} {a:.4f}")
    call = scored["vhh_score"] >= 0.5
    print(
        f"  vhh_score >= 0.5: sensitivity {100 * call[pos].mean():.1f}%, "
        f"specificity {100 * (~call[~pos]).mean():.1f}%"
    )
    print(
        f"  hard rule:       sensitivity {100 * scored.loc[pos, 'hard_rule'].mean():.1f}%, "
        f"specificity {100 * (~scored.loc[~pos, 'hard_rule']).mean():.1f}%"
    )
    return scored


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted as half."""
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = score(load_sets())
    scored = df[df["vhh_score"].notna() & ~df["tetrad"].fillna("-").str.contains("-")].copy()
    print("Scored / total by group:")
    print(
        pd.concat(
            [df.groupby("group").size(), scored.groupby("group").size()],
            axis=1,
            keys=["total", "scored"],
        ).to_string()
    )

    hits = np.stack([scored["tetrad"].str[i].isin(VHH_RES[i]) for i in range(4)], axis=1)
    scored["hallmarks"] = hits.sum(axis=1)
    scored["hard_rule"] = hits.all(axis=1)
    pos = scored["label"] == 1

    print("\nROC AUC (VHH vs all negatives)")
    for col in ("vhh_score", "hallmarks", "hard_rule"):
        print(
            f"  {col:10s} {auc(scored.loc[pos, col].astype(float).to_numpy(), scored.loc[~pos, col].astype(float).to_numpy()):.4f}"
        )

    print("\nSensitivity on VHH, by PLAbDab-nano source organism")
    vhh = scored[pos]
    tab = vhh.groupby("organism").agg(
        n=("label", "size"),
        vhh_score=("vhh_score", lambda s: 100 * (s >= 0.5).mean()),
        hard_rule=("hard_rule", lambda s: 100 * s.mean()),
    )
    tab.loc["All"] = [
        len(vhh),
        100 * (vhh["vhh_score"] >= 0.5).mean(),
        100 * vhh["hard_rule"].mean(),
    ]
    print(tab.round(1).to_string())

    print("\nSpecificity on conventional VH (fraction correctly called VH)")
    neg = scored[~pos]
    spec = neg.groupby("group").agg(
        n=("label", "size"),
        vhh_score=("vhh_score", lambda s: 100 * (s < 0.5).mean()),
        hard_rule=("hard_rule", lambda s: 100 * (~s).mean()),
    )
    print(spec.round(2).to_string())

    print("\nReliability: observed VHH fraction per vhh_score bin (depends on the class mix)")
    bins = [0, 0.25, 0.5, 0.75, 0.9, 1.0001]
    scored["bin"] = pd.cut(scored["vhh_score"], bins=bins, right=False)
    rel = scored.groupby("bin", observed=True).agg(
        n=("label", "size"), vhh_fraction=("label", "mean")
    )
    print(rel.round(3).to_string())

    print("\nMost common tetrads among VHH the hard rule misses")
    print(vhh[~vhh["hard_rule"]]["tetrad"].value_counts().head(8).to_string())
    scored.to_csv(RESULTS_DIR / "vhh_classifier_eval.csv", index=False)

    camel = report(camelid_sets(), "Camelid libraries (Li et al. 2016), label from PCR band size")
    print(
        camel.groupby("group")
        .agg(
            label=("label", "first"),
            n=("label", "size"),
            called_vhh=("vhh_score", lambda s: 100 * (s >= 0.5).mean()),
        )
        .round(1)
        .to_string()
    )
    camel.to_csv(RESULTS_DIR / "vhh_classifier_eval_camelid.csv", index=False)


if __name__ == "__main__":
    main()
