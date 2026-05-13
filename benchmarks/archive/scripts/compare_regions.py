"""Compare hmmer vs profile_nw FWR/CDR annotations against immunum and antpack."""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from airrnarci import run_airrnarci
import immunum
from antpack import SingleChainAnnotator

THERASABDAB = ROOT / "TheraSAbDab_SeqStruc_OnlineDownload-copy.csv"
SCHEME = "imgt"

IMGT_REGIONS = {
    "fwr1": set(range(1, 27)),
    "cdr1": set(range(27, 39)),
    "fwr2": set(range(39, 56)),
    "cdr2": set(range(56, 66)),
    "fwr3": set(range(66, 105)),
    "cdr3": set(range(105, 118)),
    "fwr4": set(range(118, 129)),
}
REGIONS = ["fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa"]


def _imm_region(numbering, rname):
    if not numbering:
        return None
    pos_set = IMGT_REGIONS[rname]
    # Keys may include insertion codes like '111A'; extract integer prefix for region check
    items = []
    for k, v in numbering.items():
        prefix = "".join(c for c in k if c.isdigit())
        if prefix and int(prefix) in pos_set:
            items.append((k, v))
    # Sort by (int_pos, suffix) for correct order
    items.sort(key=lambda x: (int("".join(c for c in x[0] if c.isdigit())), x[0]))
    return "".join(aa for _, aa in items) or None


def _ant_region(positions, seq, rname):
    pos_set = IMGT_REGIONS[rname]
    return "".join(aa for p, aa in zip(positions, seq) if p != "-" and p.isdigit() and int(p) in pos_set) or None


def _verdict(h, n, i, a):
    hm = i == h or a == h
    nm = i == n or a == n
    if hm and not nm:
        return "HMMER"
    if nm and not hm:
        return "NW"
    if hm and nm:
        return "BOTH"
    return "???"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oas", type=Path, help="Path to OAS csv.gz file")
    parser.add_argument("--n", type=int, default=5000, help="Sequences to sample from OAS")
    args = parser.parse_args()

    if args.oas:
        df = pd.read_csv(args.oas, skiprows=1, usecols=["sequence_alignment_aa"]).dropna()
        if args.n < len(df):
            df = df.sample(n=args.n, random_state=42)
        seqs = df["sequence_alignment_aa"].tolist()
        names = [f"oas_{i}" for i in range(len(seqs))]
        chains = ["H"]
    else:
        df = pd.read_csv(THERASABDAB)
        heavy = df[["Therapeutic", "sequence"]].dropna().drop_duplicates("sequence")
        light = df[["Therapeutic", "LightSequence"]].dropna().drop_duplicates("LightSequence")
        seqs = heavy["sequence"].tolist() + light["LightSequence"].tolist()
        names = heavy["Therapeutic"].tolist() + [n + "_L" for n in light["Therapeutic"].tolist()]
        chains = ["H", "K", "L"]

    print(f"Running {len(seqs)} sequences...", flush=True)
    results_h = run_airrnarci(seqs, scheme=SCHEME, ncpu=4, backend="hmmer")
    results_n = run_airrnarci(seqs, scheme=SCHEME, ncpu=4, backend="profile_nw")

    ann_imm = immunum.Annotator(chains=chains, scheme=SCHEME)
    ann_ant = SingleChainAnnotator(chains, scheme=SCHEME)

    rows = []
    for name, seq, rh, rn in zip(names, seqs, results_h, results_n):
        dh = rh.domains[0] if rh.domains else None
        dn = rn.domains[0] if rn.domains else None
        if dh is None or dn is None:
            continue
        if not any(getattr(dh, r) != getattr(dn, r) for r in REGIONS):
            continue

        ri = ann_imm.number(seq)
        imm_num = ri.numbering if ri else None
        ant_pos = ann_ant.analyze_seq(seq)[0]

        for r in REGIONS:
            vh = getattr(dh, r)
            vn = getattr(dn, r)
            if vh == vn:
                continue
            rkey = r.replace("_aa", "")
            vi = _imm_region(imm_num, rkey)
            va = _ant_region(ant_pos, seq, rkey)
            rows.append({"name": name, "region": rkey, "hmmer": vh, "nw": vn, "immunum": vi, "antpack": va,
                         "verdict": _verdict(vh, vn, vi, va)})

    out = pd.DataFrame(rows)
    pd.set_option("display.max_colwidth", 40)
    pd.set_option("display.width", 200)

    print(f"\nTotal region disagreements: {len(out)}")
    print("\nVerdict tally (per region comparison):")
    print(out["verdict"].value_counts().to_string())
    print("\nVerdict by region:")
    print(out.groupby("region")["verdict"].value_counts().to_string())

    if args.oas:
        suffix = f"_oas_{len(seqs)}"
        csv_out = Path(__file__).parent / "results" / f"region_comparison{suffix}.csv"
        csv_out.parent.mkdir(exist_ok=True)
        out.to_csv(csv_out, index=False)
        print(f"\nSaved → {csv_out}")
    else:
        print(out[["name", "region", "hmmer", "nw", "immunum", "antpack", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
