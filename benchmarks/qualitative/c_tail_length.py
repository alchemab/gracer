"""How short a C-region tail can be and still give a right C call, and where
the identity floor (``germline._C_MIN_IDENTITY``) should sit.

gracer calls C by ungapped identity over the tail's prefix against every C
reference (``germline._score_c_gene``), with no call under 20 residues or
below the floor. This script scores tails of each length with the same rule,
minimum aside, against the C references of the installed database
(``GRACER_DB_DIR``), and reports per length:

  real          the references' own prefixes, unmutated and with k random
                substitutions (k = 1, 2, or 10% / 20% of the length): the
                lowest identity and the 1st percentile, and how often the
                call names the right isotype, uniquely the right subclass,
                or a wrong isotype
  missing       each isotype (and each IgG subclass) scored against the
                references with that gene removed: what a read of an isotype
                the database lacks scores, as a wrong call
  non_c         tails that are not a C region: every V allele alone (an
                scFv's or tandem's next domain), behind a (G4S)3 linker or a
                tag, each C allele shuffled, and another chain's C region
  register      a real C region read one or two residues out of register:
                its first residues missing (the domain called too late) or
                one or two residues in front of it (called too early)

A floor separates a length when it sits above every missing-isotype, non_c
and register score and below the real ones; the summary prints that margin.
A missing IgG subclass scores near 1 against its siblings (they share their
first dozen or more residues), a wrong subclass but the right isotype, so it
is reported apart and left out of the margin. A missing isotype only matters
for a database that lacks it; the human OGRDB IGHC set has all five.

These numbers come from the references themselves, with synthetic
substitutions. ``--reads`` checks them on real reads instead: OAS paired
files (10x, so each heavy read runs ~24 residues into CH1, with 10x's own
nucleotide isotype call in ``Isotype_heavy``). Each read is translated from
its V start, numbered with gracer, and its tail after gracer's domain end cut
to each length and scored; it is also scored with its own isotype removed
from the references (the missing-isotype case on real tails). Reported per
length and candidate floor: the share of reads called, called the right
isotype, called a wrong isotype, and called (wrongly) with their isotype
missing.

Outputs
-------
- results/c_tail_length.csv — every score, one row per tail
- results/c_tail_length_reads.csv — with ``--reads``, one row per read and length
- printed summary per length

Usage (from the repository root)
--------------------------------
    GRACER_DB_DIR=<dir with C genes> python benchmarks/qualitative/c_tail_length.py
    ... --species "Homo sapiens" --chain H --lengths 5 8 10 12 15 20 40 --draws 20
    ... --reads <OAS>/paired/Jaffe_2022/csv/1279050_1_Paired_All.csv.gz ...
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

from gracer.annotation import germline

RESULTS = Path(__file__).parent / "results"
_AA = "ACDEFGHIKLMNPQRSTVWY"
_LINKER = "GGGGSGGGGSGGGGS"
_TAGS = ("GSHHHHHH", "AAAEQKLISEEDLNGAA", "GSGSHHHHHHHH")
# Human constant regions of other chains, as non-C decoys for a heavy chain
# (UniProt P01834 IGKC, P0DOY2 IGLC2, P01848 TRAC, P01850 TRBC1).
_OTHER_C = {
    "IGKC": "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC",
    "IGLC2": "GQPKAAPSVTLFPPSSEELQANKATLVCLISDFYPGAVTVAWKADSSPVKAGVETTTPSKQSNNKYAASSYLSLTPEQWKSHRSYSCQVTHEGSTVEKTVAPTECS",
    "TRAC": "IQNPDPAVYQLRDSKSSDKSVCLFTDFDSQTNVSQSKDSDVYITDKTVLDMRSMDFKSNSAVAWSNKSDFACANAFNNSIIPEDTFFPS",
    "TRBC1": "EDLNKVFPPEVAVFEPSEAEISHTQKATLVCLATGFFPDHVELSWWVNGKEVHSGVSTDPQPLKEQPALNDSRYCLSSRLRVSATFWQNPRNHFRCQVQFYGLSENDEWTQDRAKPVTQIVSAEAWGRAD",
}


def _references(chain: str, species: str) -> dict[str, str]:
    groups = germline._dc_germlines_np.get(("C", chain, species))
    if not groups:
        raise SystemExit(f"No {chain} C references for {species!r} in the installed database.")
    return {
        name: bytes(row).decode()
        for group in groups
        for name, row in zip(group["alleles"], group["c_matrix"], strict=True)
    }


def _gene(allele: str) -> str:
    return allele.split("*")[0]


def _isotype(allele: str) -> str:
    """IGHG1 -> IGHG; a light or TCR C gene is its own isotype."""
    return re.sub(r"\d+[A-Z]?$", "", _gene(allele))


class _Scorer:
    """``_score_c_gene``'s rule without its 20-residue minimum: identity over
    the shorter of tail and reference, best over every reference, ties kept."""

    def __init__(self, refs: dict[str, str]) -> None:
        self.names = list(refs)
        width = max(map(len, refs.values()))
        self.lens = np.array([len(s) for s in refs.values()])
        self.matrix = np.zeros((len(refs), width), dtype=np.uint8)
        for i, s in enumerate(refs.values()):
            self.matrix[i, : len(s)] = np.frombuffer(s.encode(), np.uint8)

    def __call__(self, tail: str) -> tuple[float, list[str]]:
        # Past the longest reference, no residue is compared.
        t = np.frombuffer(tail.encode(), np.uint8)[: self.matrix.shape[1]]
        n = np.minimum(self.lens, len(t))
        hits = self.matrix[:, : len(t)] == t
        # Only the first n of each row count; past a reference's end, nothing.
        mask = np.arange(len(t)) < n[:, None]
        identity = (hits & mask).sum(1) / n
        best = float(identity.max())
        return best, [self.names[i] for i in np.flatnonzero(identity == best)]


def _mutate(seq: str, k: int, rng: random.Random) -> str:
    out = list(seq)
    for i in rng.sample(range(len(seq)), k):
        out[i] = rng.choice([a for a in _AA if a != out[i]])
    return "".join(out)


def _v_alleles(species: str) -> list[str]:
    return [
        s.replace("-", "").replace(".", "")
        for chains in germline.all_germlines.get("V", {}).values()
        for name, s in chains.get(species, {}).items()
    ]


def run(chain: str, species: str, lengths: list[int], draws: int, seed: int) -> pd.DataFrame:
    germline._ensure_loaded()
    refs = _references(chain, species)
    score = _Scorer(refs)
    rng = random.Random(seed)
    distinct = {s: n for n, s in refs.items()}  # one allele per distinct sequence
    v_alleles = _v_alleles(species)
    other_c = {k: v for k, v in _OTHER_C.items() if not any(_gene(n) == k for n in refs)}
    shuffled = []
    for seq in distinct:
        for _ in range(5):
            s = list(seq)
            rng.shuffle(s)
            shuffled.append("".join(s))
    # Removing a gene, or a whole isotype, leaves what a read of it would hit
    # in a database without it.
    held_out: dict[str, _Scorer] = {}
    for key in {_gene(n) for n in refs} | {_isotype(n) for n in refs}:
        rest = {n: s for n, s in refs.items() if key not in (_gene(n), _isotype(n))}
        if rest:
            held_out[key] = _Scorer(rest)

    rows = []

    def add(L, kind, case, tail, truth=None, scorer=score, source=None):
        identity, tied = scorer(tail[:L])
        row = {
            "length": L,
            "kind": kind,
            "case": case,
            "source": source or truth,
            "identity": identity,
            "call": ",".join(sorted({_gene(t) for t in tied})),
        }
        if truth is not None:
            isotypes = {_isotype(t) for t in tied}
            row["right_isotype"] = isotypes == {_isotype(truth)}
            row["wrong_isotype"] = _isotype(truth) not in isotypes
            row["unique_subclass"] = {_gene(t) for t in tied} == {_gene(truth)}
        rows.append(row)

    for L in lengths:
        for seq, name in distinct.items():
            if len(seq) < L:
                continue
            add(L, "real", "0", seq, name)
            for case, k in (("1", 1), ("2", 2), ("10%", round(0.1 * L)), ("20%", round(0.2 * L))):
                for _ in range(draws if k else 0):
                    add(L, "real", case, _mutate(seq[:L], k, rng), name)
            for key in (_gene(name), _isotype(name)):
                if key in held_out:
                    level = "subclass" if key == _gene(name) != _isotype(name) else "isotype"
                    add(L, "missing", level, seq, scorer=held_out[key], source=name)
            for d in (1, 2):
                add(L, "register", f"-{d}", seq[d:])
                for _ in range(draws):
                    add(L, "register", f"+{d}", "".join(rng.choices(_AA, k=d)) + seq)
        for v in v_alleles:
            add(L, "non_c", "V", v)
            add(L, "non_c", "linker+V", _LINKER + v)
            for tag in _TAGS:
                add(L, "non_c", "tag+V", tag + v)
        for s in shuffled:
            add(L, "non_c", "shuffled C", s)
        for name, s in other_c.items():
            add(L, "non_c", f"other C ({name})", s, source=name)
    return pd.DataFrame(rows)


_FLOORS = (0.5, 0.6, 0.7, 0.8)


def run_reads(
    paths: list[Path], chain: str, species: str, lengths: list[int], max_reads: int | None
) -> pd.DataFrame:
    """Score the C tails of real heavy-chain reads, cut to each length."""
    import gracer
    from gracer.germline_db.translate import _translate

    germline._ensure_loaded()
    refs = _references(chain, species)
    score = _Scorer(refs)
    held_out = {
        iso: _Scorer({n: s for n, s in refs.items() if _isotype(n) != iso})
        for iso in {_isotype(n) for n in refs}
    }
    cols = ["sequence_heavy", "v_sequence_start_heavy", "Isotype_heavy"]
    frames = []
    for path in paths:
        df = pd.read_csv(path, skiprows=1, usecols=cols, nrows=max_reads)
        frames.append(df.assign(run=Path(path).name.split("_")[0]))
    reads = pd.concat(frames, ignore_index=True)
    # Isotype-level labels only; "Bulk" and missing are 10x's no-call.
    reads = reads[reads.Isotype_heavy.isin({_isotype(n) for n in refs})]
    aa = [
        _translate(nt, int(start) - 1)
        for nt, start in zip(reads.sequence_heavy, reads.v_sequence_start_heavy, strict=True)
    ]
    results = gracer.number(aa, assign_c_gene=True)
    rows = []
    for seq, res, label, run in zip(aa, results, reads.Isotype_heavy, reads.run, strict=True):
        if not res.domains:
            continue
        d = res.domains[0]
        tail = seq[d.end + 1 :]
        gracer_call = d.germlines.get("c_gene")
        for L in lengths:
            if len(tail) < L:
                continue
            identity, tied = score(tail[:L])
            isotypes = {_isotype(t) for t in tied}
            missing, _ = held_out[label](tail[:L])
            rows.append(
                {
                    "run": run,
                    "label": label,
                    "length": L,
                    "identity": identity,
                    "call": ",".join(sorted({_gene(t) for t in tied})),
                    "right_isotype": isotypes == {label},
                    "wrong_isotype": label not in isotypes,
                    "missing_identity": missing,
                    "gracer_c_call": gracer_call.gene if gracer_call else "",
                }
            )
    return pd.DataFrame(rows)


def summarise_reads(df: pd.DataFrame) -> pd.DataFrame:
    out: dict[int, dict[str, float]] = {}
    for L, d in df.groupby("length"):
        row: dict[str, float] = {"reads": len(d)}
        for iso, k in d.groupby("label"):
            row[f"reads {iso}"] = len(k)
        row["identity p1"] = d.identity.quantile(0.01)
        row["identity p5"] = d.identity.quantile(0.05)
        row["best right isotype"] = d.right_isotype.mean()
        row["best wrong isotype"] = d.wrong_isotype.mean()
        row["missing-isotype identity max"] = d.missing_identity.max()
        row["missing-isotype identity p99"] = d.missing_identity.quantile(0.99)
        for f in _FLOORS:
            called = d.identity >= f
            row[f"floor {f}: called"] = called.mean()
            row[f"floor {f}: called right"] = (called & d.right_isotype).mean()
            row[f"floor {f}: called wrong"] = (called & d.wrong_isotype).mean()
            row[f"floor {f}: wrong if isotype missing"] = (d.missing_identity >= f).mean()
        out[int(L)] = row
    return pd.DataFrame(out)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out: dict[int, dict[str, float]] = {}
    for L, d in df.groupby("length"):
        real = d[d.kind == "real"]
        row: dict[str, float] = {}
        for case in ("0", "1", "2", "10%", "20%"):
            r = real[real.case == case]
            row[f"real {case} p1"] = r.identity.quantile(0.01) if len(r) else np.nan
            row[f"real {case} right isotype"] = r.right_isotype.mean() if len(r) else np.nan
            row[f"real {case} wrong isotype"] = r.wrong_isotype.mean() if len(r) else np.nan
        row["real 0 unique subclass"] = real[real.case == "0"].unique_subclass.mean()
        groups = {
            "missing isotype": d[(d.kind == "missing") & (d.case == "isotype")],
            # A missing subclass scores near 1 against its siblings: a wrong
            # subclass but the right isotype, so it is left out of the margin.
            "missing subclass": d[(d.kind == "missing") & (d.case == "subclass")],
            "non_c": d[d.kind == "non_c"],
            "register": d[d.kind == "register"],
        }
        for label, k in groups.items():
            row[f"{label} max"] = k.identity.max()
            row[f"{label} p99"] = k.identity.quantile(0.99)
        wrong = max(row["missing isotype max"], row["non_c max"], row["register max"])
        row["wrong max (isotype, non_c, register)"] = wrong
        row["margin: real 2 p1 - wrong max"] = row["real 2 p1"] - wrong
        row["margin: real 20% p1 - wrong max"] = row["real 20% p1"] - wrong
        out[int(L)] = row
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--species", default="Homo sapiens")
    ap.add_argument("--chain", default="H")
    ap.add_argument("--lengths", type=int, nargs="+", default=[5, 8, 10, 12, 15, 20, 30, 40])
    ap.add_argument("--draws", type=int, default=20, help="substitution draws per allele")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--reads", type=Path, nargs="+", help="OAS paired CSVs: score real reads")
    ap.add_argument("--max-reads", type=int, default=None, help="per file")
    args = ap.parse_args()

    if args.reads:
        reads = run_reads(args.reads, args.chain, args.species, args.lengths, args.max_reads)
        out = args.out or RESULTS / "c_tail_length_reads.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        reads.to_csv(out, index=False)
        with pd.option_context("display.width", 200, "display.max_rows", 100):
            print(summarise_reads(reads).round(3).to_string())
        print(f"\nwrote {out}")
        return

    df = run(args.chain, args.species, args.lengths, args.draws, args.seed)
    args.out = args.out or RESULTS / "c_tail_length.csv"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summarise(df).round(2).to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
