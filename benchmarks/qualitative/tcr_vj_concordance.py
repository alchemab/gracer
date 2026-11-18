"""
TCR V/J germline calls vs the V/J calls distributed with the OTS data (IgBLAST,
from nucleotide sequence), on the 10,000-chain sample compare.py numbers
(5,000 TRB then 5,000 TRA, seeded). A call matches when any of its tied genes
is the reference gene (alleles dropped). Reads compare.py's output, so run
`python qualitative/compare.py --datasets ots_paired --n 10000` first.

Usage (from benchmarks/):
    python qualitative/tcr_vj_concordance.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from utils import DATASETS

B = Path(__file__).resolve().parent.parent

N = 10_000
cols = [
    "sequence_alignment_aa_beta",
    "sequence_alignment_aa_alpha",
    "v_call_beta",
    "j_call_beta",
    "v_call_alpha",
    "j_call_alpha",
]
df = pd.concat(
    [pd.read_csv(p, skiprows=1, usecols=cols) for p in DATASETS["ots_paired"]], ignore_index=True
).dropna(subset=cols[:2])
df = df.sample(n=(N + 1) // 2, random_state=42).reset_index(drop=True)
ref = pd.DataFrame(
    {
        "seq": list(df.sequence_alignment_aa_beta) + list(df.sequence_alignment_aa_alpha),
        "v_ref": list(df.v_call_beta) + list(df.v_call_alpha),
        "j_ref": list(df.j_call_beta) + list(df.j_call_alpha),
        "chain": ["TRB"] * len(df) + ["TRA"] * len(df),
    }
)


def genes(s):
    if not isinstance(s, str) or not s:
        return set()
    return {c.split("*")[0].strip() for c in s.replace(";", ",").split(",") if c.strip()}


for tool in ("gracer_hmmer", "gracer_nw"):
    g = pd.read_csv(B / f"qualitative/results/data/{tool}_ots_paired.csv")
    g = g.drop_duplicates("seq_id").set_index("seq_id").sort_index()
    assert len(g) == len(ref), (len(g), len(ref))
    assert (g["sequence"].values == ref["seq"].values).all(), "sample order mismatch"
    m = ref.join(g[["v_call", "j_call"]].reset_index(drop=True))
    for seg in ("v", "j"):
        rg = m[f"{seg}_ref"].map(genes)
        tg = m[f"{seg}_call"].map(genes)
        has = (rg.map(len) > 0) & (tg.map(len) > 0)
        any_ = [bool(a & b) for a, b in zip(rg, tg)]
        exact = [a == b for a, b in zip(rg, tg)]
        m[f"{seg}_has"], m[f"{seg}_any"], m[f"{seg}_exact"] = has, any_, exact
    for ch, sub in m.groupby("chain"):
        print(
            tool,
            ch,
            "n",
            len(sub),
            "| V called %.2f%% any-gene-match %.2f%% (of both called) exact-set %.2f%%"
            % (
                100 * sub.v_call.notna().mean(),
                100 * sub[sub.v_has].v_any.mean(),
                100 * sub[sub.v_has].v_exact.mean(),
            ),
            "| J called %.2f%% any-gene-match %.2f%% exact-set %.2f%%"
            % (
                100 * sub.j_call.notna().mean(),
                100 * sub[sub.j_has].j_any.mean(),
                100 * sub[sub.j_has].j_exact.mean(),
            ),
        )
    if tool == "gracer_hmmer":
        bad = m[m.v_has & ~pd.Series([bool(x) for x in m.v_any])]
        print("V disagreements (ref -> gracer), top:")
        print(
            (
                bad.v_ref.map(lambda s: ",".join(sorted(genes(s))))
                + " -> "
                + bad.v_call.map(lambda s: ",".join(sorted(genes(s))))
            )
            .value_counts()
            .head(12)
            .to_string()
        )
        badj = m[m.j_has & ~pd.Series([bool(x) for x in m.j_any])]
        print("J disagreements top:")
        print(
            (
                badj.j_ref.map(lambda s: ",".join(sorted(genes(s))))
                + " -> "
                + badj.j_call.map(lambda s: ",".join(sorted(genes(s))))
            )
            .value_counts()
            .head(8)
            .to_string()
        )
