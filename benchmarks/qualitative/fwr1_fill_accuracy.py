"""How well ``fill_fwr1`` restores the FWR1 residues a read is missing.

Held-out restoration (``paired``)
---------------------------------
The paired single-cell heavy and light chains (OAS 1287171, Jaffe 2022) are
5' RACE libraries, so FWR1 is sequenced in full rather than primed. Each
pair whose two domains gracer numbers from IMGT position 1 has one chain cut
by k residues at the N terminus, numbered again with ``fill_fwr1=True``, and
the fill is compared with the residues that were cut. Reported per chain
class and cut:

  filled        share of cut domains that got a fill (start still inside FWR1)
  exact         share where the fill followed by the observed domain equals
                the uncut domain
  residue_acc   share of filled residues equal to the cut residue
  ambiguous     share of filled residues flagged in ``fwr1_fill_ambiguous``
  acc_ambig     residue_acc over the flagged residues only
  len_mismatch  share whose fill length differs from k (the cut read was
                numbered from a different position)
  unfilled      share with ``fwr1_unfilled`` > 0

Comparison with AbLang2 (``--ablang``)
--------------------------------------
The same cuts restored by AbLang2 (``ablang2-paired``, restore mode), with
the k cut positions masked: alone (``ablang2``) and next to the uncut partner
chain (``ablang2+partner``). AbLang2 is told k, which the germline fill
works out from the numbering. Every method is scored on the k cut residues:

  residue_acc   residues restored correctly / k; a position left unfilled,
                or a domain left without a fill, counts as wrong
  prefix_exact  share of domains whose k cut residues all come back right

Needs ``pip install ablang2`` (pulls in torch; downloads the weights on
first use).

By V mutation count (``--by-mutation``)
----------------------------------------
The same comparison split two ways: by whether each removed residue is
somatically mutated (fwr1_fill_vs_ablang_by_mutation.csv), and by the number
of V mutations in the uncut chain (fwr1_fill_by_v_mutations.csv), to show how
the germline fill degrades as a repertoire matures. ``--paired`` points the
held-out sections at another OAS paired unit, e.g. the unsorted (partly
memory) 1287156 instead of the naive 1287171.

Prevalence (``oas_heavy``)
--------------------------
How often reads of an FR1-primed bulk run (ERR220445) start inside FWR1, and
what the fill does for them: fill lengths, ambiguous and unfilled positions.

Outputs
-------
- results/fwr1_fill_accuracy.csv — the held-out table
- results/fwr1_fill_vs_ablang.csv — the comparison table (``--ablang``)
- printed summary of each section

Usage (from the repository root)
--------------------------------
    python benchmarks/qualitative/fwr1_fill_accuracy.py
    python benchmarks/qualitative/fwr1_fill_accuracy.py --n 5000 --bulk-n 50000
    python benchmarks/qualitative/fwr1_fill_accuracy.py --ablang --n 1000 --cuts 3 9 15 21
    python benchmarks/qualitative/fwr1_fill_accuracy.py --by-mutation --n 20000 \
        --paired benchmarks/data/1287156_1_Paired_All.csv.gz --outdir /tmp/fwr1_1287156
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gracer import number

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
PAIRED = DATA_DIR / "1287171_1_Paired_All.csv.gz"
BULK = DATA_DIR / "ERR220445_Heavy_Bulk.csv.gz"
RESULTS = Path(__file__).resolve().parent / "results"

CUTS = (1, 3, 6, 9, 12, 15, 18, 21, 24)
SPECIES = ["Homo sapiens"]
CHAINS = ("heavy", "light")


def load_pairs(n: int, ncpu: int | None, paired: Path = PAIRED) -> list[dict[str, str]]:
    """The first *n* paired rows whose heavy and light domains both number
    from IMGT 1, as {"heavy": domain, "light": domain}."""
    df = pd.read_csv(
        paired,
        skiprows=1,
        nrows=n,
        usecols=["sequence_alignment_aa_heavy", "sequence_alignment_aa_light"],
    ).dropna()
    pairs = []
    for h, l in zip(df.iloc[:, 0], df.iloc[:, 1]):
        pairs.append({"heavy": h, "light": l})
    flat = [p[c] for p in pairs for c in CHAINS]
    res = number(flat, ncpu=ncpu, species=SPECIES)
    kept = []
    for i, p in enumerate(pairs):
        domains = {}
        for j, c in enumerate(CHAINS):
            r = res[2 * i + j]
            if len(r.domains) != 1 or r.truncation_nterm != "none" or r.numbering[0][0][0] != 1:
                break
            if (r.chain_type == "H") != (c == "heavy"):
                break
            domains[c] = p[c][r.start : r.end + 1]
        else:
            kept.append(domains)
    print(f"held-out: {len(kept):,} of {len(pairs):,} pairs number from IMGT 1 on both chains")
    return kept


def gracer_fill(pairs: list[dict[str, str]], k: int, ncpu: int | None) -> dict[str, list]:
    """SequenceResults for every chain of *pairs* cut by *k*."""
    out = {}
    for c in CHAINS:
        out[c] = list(number([p[c][k:] for p in pairs], ncpu=ncpu, species=SPECIES, fill_fwr1=True))
    return out


def held_out(pairs: list[dict[str, str]], cuts: tuple[int, ...], filled: dict) -> pd.DataFrame:
    """The gracer-only table: fill coverage, accuracy and ambiguity flags."""
    rows = []
    for k in cuts:
        for c in CHAINS:
            t = dict.fromkeys(
                (
                    "n",
                    "filled",
                    "exact",
                    "res",
                    "res_ok",
                    "amb",
                    "amb_ok",
                    "len_mismatch",
                    "unfilled",
                ),
                0,
            )
            for p, r in zip(pairs, filled[k][c]):
                truth = p[c]
                t["n"] += 1
                fill = r.fwr1_fill_aa if len(r.domains) == 1 else None
                if fill is None:
                    continue
                t["filled"] += 1
                t["exact"] += fill + r.sequence[r.start : r.end + 1] == truth
                t["unfilled"] += bool(r.fwr1_unfilled)
                if len(fill) != k:
                    t["len_mismatch"] += 1
                    continue
                flagged = {int(i) - 1 for i in r.fwr1_fill_ambiguous.split(",") if i}
                for i, (a, b) in enumerate(zip(fill, truth[:k])):
                    t["res"] += 1
                    t["res_ok"] += a == b
                    if i in flagged:
                        t["amb"] += 1
                        t["amb_ok"] += a == b
            rows.append(
                {
                    "chain": c,
                    "cut": k,
                    "n": t["n"],
                    "filled": t["filled"] / t["n"],
                    "exact": t["exact"] / t["n"],
                    "residue_acc": t["res_ok"] / t["res"] if t["res"] else None,
                    "ambiguous": t["amb"] / t["res"] if t["res"] else None,
                    "acc_ambig": t["amb_ok"] / t["amb"] if t["amb"] else None,
                    "len_mismatch": t["len_mismatch"] / t["n"],
                    "unfilled": t["unfilled"] / t["n"],
                }
            )
    return pd.DataFrame(rows)


def _score(prefixes: list[str | None], truths: list[str], k: int) -> tuple[float, float]:
    """(residue_acc, prefix_exact) of restored k-residue prefixes. A prefix
    shorter than k is right-aligned to the observed start, so the positions
    it lacks count as wrong; None (no restoration) is all wrong."""
    ok = exact = 0
    for got, truth in zip(prefixes, truths):
        want = truth[:k]
        if got is None:
            continue
        got = got[-k:].rjust(k, "\0")
        ok += sum(a == b for a, b in zip(got, want))
        exact += got == want
    return ok / (k * len(truths)), exact / len(truths)


def _ablang_restore(model, inputs: list[list[str]], which: int) -> list[str]:
    """Chain *which* (0 heavy, 1 light) of each restored [heavy, light] pair."""
    out = model(inputs, mode="restore", batch_size=64)
    restored = []
    for s in out:
        parts = s.replace("<", "").replace(">", "").split("|")
        restored.append(parts[which] if len(parts) > which else "")
    return restored


def compare(
    pairs: list[dict[str, str]], cuts: tuple[int, ...], filled: dict, ncpu: int | None
) -> pd.DataFrame:
    """Germline fill vs AbLang2, alone and with the partner chain."""
    import ablang2
    import torch

    torch.set_num_threads(ncpu or torch.get_num_threads())
    model = ablang2.pretrained("ablang2-paired", ncpu=ncpu or 1)
    rows = []
    for k in cuts:
        for which, c in enumerate(CHAINS):
            other = CHAINS[1 - which]
            truths = [p[c] for p in pairs]
            prefixes: list[str | None] = [
                r.fwr1_fill_aa if len(r.domains) == 1 else None for r in filled[k][c]
            ]
            methods: dict[str, list[str | None]] = {"gracer fill": prefixes}
            masked = ["*" * k + t[k:] for t in truths]
            for name, partner in (("ablang2", False), ("ablang2+partner", True)):
                inputs = []
                for p, m in zip(pairs, masked):
                    pair = ["", ""]
                    pair[which] = m
                    if partner:
                        pair[1 - which] = p[other]
                    inputs.append(pair)
                restored = _ablang_restore(model, inputs, which)
                methods[name] = [r[:k] for r in restored]
            for name, got in methods.items():
                acc, exact = _score(got, truths, k)
                rows.append(
                    {
                        "chain": c,
                        "cut": k,
                        "method": name,
                        "n": len(truths),
                        "residue_acc": acc,
                        "prefix_exact": exact,
                    }
                )
            print(f"  cut {k:>2} {c}: done")
    return pd.DataFrame(rows)


def mutated_flags(pairs: list[dict[str, str]], ncpu: int | None) -> dict[str, list[list[bool]]]:
    """Per chain, per residue of the uncut domain: True where the residue
    differs from the V germline the uncut domain is called to (a somatic
    mutation, or an allele the database lacks). Positions where a tied
    allele carries the read's residue count as germline."""
    out = {}
    for c in CHAINS:
        res = number([p[c] for p in pairs], ncpu=ncpu, species=SPECIES, mutations=True)
        flags = []
        for r in res:
            muts = {pos for pos, _, _ in r.v_mutations} - set(r.v_mutations_ambiguous)
            flags.append([str(int(p)) in muts for p in r.domains[0]._real_positions()])
        out[c] = flags
    return out


# Bins of the uncut chain's V mutation count (mutated_flags), inclusive.
V_MUT_BINS = (
    ("0", 0, 0),
    ("1-2", 1, 2),
    ("3-5", 3, 5),
    ("6-10", 6, 10),
    ("11-15", 11, 15),
    ("16+", 16, 10**6),
)


def _v_mut_bin(count: int) -> str:
    return next(lab for lab, lo, hi in V_MUT_BINS if lo <= count <= hi)


def by_mutation(
    pairs: list[dict[str, str]],
    cuts: tuple[int, ...],
    filled: dict,
    ncpu: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AbLang2 vs the germline fill on the k removed residues, split by
    whether the read's residue is somatically mutated. ``ablang2_lead`` is
    AbLang2's correct residues minus the fill's, as a share of all k * n
    removed residues, so the two rows of a cut sum to the overall gap."""
    import ablang2
    import torch

    torch.set_num_threads(ncpu or torch.get_num_threads())
    model = ablang2.pretrained("ablang2-paired", ncpu=ncpu or 1)
    flags = mutated_flags(pairs, ncpu)
    rows = []
    bin_rows = []
    for k in cuts:
        for which, c in enumerate(CHAINS):
            truths = [p[c] for p in pairs]
            fills = [r.fwr1_fill_aa if len(r.domains) == 1 else None for r in filled[k][c]]
            inputs = []
            for t in truths:
                pair = ["", ""]
                pair[which] = "*" * k + t[k:]
                inputs.append(pair)
            ab = [r[:k] for r in _ablang_restore(model, inputs, which)]
            t = {g: dict.fromkeys(("n", "ab", "gr"), 0) for g in ("mutated", "germline")}
            b = {lab: dict.fromkeys(("chains", "n", "ab", "gr"), 0) for lab, _, _ in V_MUT_BINS}
            for truth, f, a, fl in zip(truths, fills, ab, flags[c]):
                f = (f or "")[-k:].rjust(k, "\0")
                a = a[-k:].rjust(k, "\0")
                vb = b[_v_mut_bin(sum(fl))]
                vb["chains"] += 1
                for i in range(k):
                    g = t["mutated" if fl[i] else "germline"]
                    g["n"] += 1
                    g["ab"] += a[i] == truth[i]
                    g["gr"] += f[i] == truth[i]
                    vb["n"] += 1
                    vb["ab"] += a[i] == truth[i]
                    vb["gr"] += f[i] == truth[i]
            for lab, v in b.items():
                bin_rows.append(
                    {
                        "chain": c,
                        "cut": k,
                        "v_mutations": lab,
                        "chains": v["chains"],
                        "ablang2_acc": v["ab"] / v["n"] if v["n"] else None,
                        "gracer_acc": v["gr"] / v["n"] if v["n"] else None,
                    }
                )
            total = k * len(truths)
            for g, v in t.items():
                rows.append(
                    {
                        "chain": c,
                        "cut": k,
                        "residues": g,
                        "n": v["n"],
                        "ablang2_acc": v["ab"] / v["n"] if v["n"] else None,
                        "gracer_acc": v["gr"] / v["n"] if v["n"] else None,
                        "ablang2_lead": (v["ab"] - v["gr"]) / total,
                    }
                )
            print(f"  cut {k:>2} {c}: done")
    return pd.DataFrame(rows), pd.DataFrame(bin_rows)


def prevalence(n: int, ncpu: int | None) -> None:
    """Truncation and fill summary over the first *n* reads of the bulk run."""
    seqs = pd.read_csv(BULK, skiprows=1, nrows=n, usecols=["sequence_alignment_aa"])[
        "sequence_alignment_aa"
    ]
    res = number(list(seqs.dropna()), ncpu=ncpu, species=SPECIES, restrict={"H"}, fill_fwr1=True)
    doms = [r for r in res if len(r.domains) == 1]
    trunc = pd.Series([r.truncation_nterm for r in doms]).value_counts(normalize=True)
    print(f"\nprevalence: {len(doms):,} single-domain heavy reads of {BULK.name}")
    print(trunc.round(4).to_string())
    filled = [r for r in doms if r.fwr1_fill_aa]
    if not filled:
        return
    lengths = pd.Series([len(r.fwr1_fill_aa) for r in filled])
    print(
        f"filled reads: {len(filled):,}; fill length median {lengths.median():.0f}, "
        f"range {lengths.min()}-{lengths.max()}"
    )
    print(
        f"  with an ambiguous residue: {sum(bool(r.fwr1_fill_ambiguous) for r in filled) / len(filled):.2%}"
    )
    print(
        f"  with unfilled positions:   {sum(bool(r.fwr1_unfilled) for r in filled) / len(filled):.2%}"
    )


def _show(table: pd.DataFrame, name: str, outdir: Path = RESULTS) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    table.to_csv(path, index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 140):
        print(table.to_string(index=False))
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=2000, help="paired rows read")
    ap.add_argument(
        "--cuts", type=int, nargs="+", default=list(CUTS), help="residues cut from the N terminus"
    )
    ap.add_argument(
        "--bulk-n", type=int, default=20000, help="bulk heavy reads for the prevalence section"
    )
    ap.add_argument("--ablang", action="store_true", help="also compare with AbLang2 restore")
    ap.add_argument(
        "--by-mutation",
        action="store_true",
        help="split the AbLang2 comparison by somatically mutated vs germline residues",
    )
    ap.add_argument("--ncpu", type=int, default=None)
    ap.add_argument(
        "--paired", type=Path, default=PAIRED, help="OAS paired unit for the held-out sections"
    )
    ap.add_argument("--outdir", type=Path, default=RESULTS, help="where the CSVs are written")
    ap.add_argument("--no-prevalence", action="store_true", help="skip the bulk prevalence section")
    args = ap.parse_args()

    cuts = tuple(args.cuts)
    pairs = load_pairs(args.n, args.ncpu, args.paired)
    filled = {k: gracer_fill(pairs, k, args.ncpu) for k in cuts}
    _show(held_out(pairs, cuts, filled), "fwr1_fill_accuracy.csv", args.outdir)
    if args.ablang:
        print("\nAbLang2 comparison")
        table = compare(pairs, cuts, filled, args.ncpu)
        _show(
            table.pivot_table(
                index=["chain", "cut"], columns="method", values=["residue_acc", "prefix_exact"]
            ).reset_index(),
            "fwr1_fill_vs_ablang.csv",
            args.outdir,
        )
    if args.by_mutation:
        print("\nAbLang2 comparison by mutated vs germline residues")
        by_residue, by_v = by_mutation(pairs, cuts, filled, args.ncpu)
        _show(by_residue, "fwr1_fill_vs_ablang_by_mutation.csv", args.outdir)
        print("\nBy V mutation count of the uncut chain")
        _show(by_v, "fwr1_fill_by_v_mutations.csv", args.outdir)
    if not args.no_prevalence:
        prevalence(args.bulk_n, args.ncpu)


if __name__ == "__main__":
    main()
