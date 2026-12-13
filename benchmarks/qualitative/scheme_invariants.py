"""Scheme invariants on real sequences from the CDR3-length and truncation tails.

Every scheme labels one IMGT-frame alignment by its own state map and length
rules, so the code most likely to be wrong is the length rules, at the lengths
they rarely see. Agreement with ANARCI is no pass condition there (its choices
at those extremes are partly convention), so this checks properties that hold
whatever another tool does:

- ``order``: the labels strictly ascend in the scheme's order (IMGT's
  33/61/112 insertion codes descend), with no label repeated.
- ``residues``: the numbered residues, gaps dropped, are exactly
  ``sequence[start:end + 1]``.
- ``insertions``: inside a length-ruled range (a CDR, FW1's N terminus, the
  FW3 stretches Martin and Chothia light place), every insertion code sits on
  the range's site. Sites gracer chose where the publication is silent count
  as ``convention``; insertions in framework the scheme leaves to the aligner,
  or in a CDR3 the read does not cover whole, as ``aligner``. Both are
  reported in ``convention_sites.tsv`` (one count per inserted residue), not
  failed.
- ``anchors``: the residue IMGT numbers 23, 41, 104 and 118 sits on the
  scheme's published position for it (Cys, Trp, Cys, Trp/Phe), by sequence
  index, so a mutated anchor residue is still checked.
- ``regions``: each region's residues are those whose base position falls in
  the bounds of the scheme's own CDR definition, as tabulated in
  docs/numbering-schemes.md, and the regions together cover the domain.
- ``span``: every scheme numbers the same residues of a sequence as IMGT
  (AHo may take one more at its 149), or declines the domain.
- ``idempotent``: numbering ``sequence[start:end + 1]`` on its own gives the
  same labelled residues. A failure here may be the aligner reacting to the
  lost flank, not a length rule: triage, not a verdict.

Inputs are OAS human bulk repertoires (heavy ERR220445, kappa ERR3004231,
lambda ERR3004232), stratified by OAS's own annotation, which only selects the
inputs: ``cdr3_short`` / ``cdr3_long`` are the bottom and top 1% by
``cdr3_aa`` length, ``ntrunc`` has an ``fwr1_aa`` of at most 22 residues (or
none: the read starts past it), ``ctrunc`` an ``fwr4_aa`` of 1-8, and ``cdr3_mid`` is a
random control. Needs the production database to hold human IG.

Writes per-check counts to ``results/scheme_invariants/summary.tsv`` and every
violation to ``violations.tsv``.

Usage (from the repo root):
    python benchmarks/qualitative/scheme_invariants.py
    python benchmarks/qualitative/scheme_invariants.py --n 500 --schemes chothia --backends nw
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import DATASETS, ensure_dataset  # noqa: E402

OUT_DIR = Path(__file__).parent / "results" / "scheme_invariants"
SCHEMES = ["imgt", "chothia", "kabat", "martin", "aho"]
BACKENDS = ["hmmer", "nw"]
CHAINS = {"H": "oas_heavy", "K": "oas_kappa", "L": "oas_lambda"}
STRATA = ["cdr3_short", "cdr3_long", "ntrunc", "ctrunc", "cdr3_mid"]

# ── Published expectations, written from the scheme papers, not gracer's tables ──

# IMGT (Lefranc 2003): CDR insertions on either side of each CDR's centre.
# Codes on the C-terminal side run backwards (112B, 112A, 112).
_IMGT_DESCENDING = {33, 61, 112}

# Insertion sites per scheme and chain class ("H" heavy, "L" light).
# published: defined by the scheme's paper. convention: gracer's choice where
# the paper defines none (FW1 overflow, AHo's centres, light CDR2), as stated
# in gracer/numbering/schemes/tables.py; reported but not failed.
# IMGT framework insertions are not in the scheme at all; gracer keeps the
# aligner's placement, so they are reported as convention too.
INSERTION_SITES: dict[tuple[str, str], tuple[set[int], set[int]]] = {
    ("imgt", "H"): ({32, 33, 60, 61, 111, 112}, set()),
    ("imgt", "L"): ({32, 33, 60, 61, 111, 112}, set()),
    # Kabat 1991: H35, H52, H82, H100; L27, L95, L106.
    ("kabat", "H"): ({35, 52, 82, 100}, {6}),
    ("kabat", "L"): ({27, 95, 106}, {52}),
    # Chothia & Lesk 1987 / Al-Lazikani 1997: H31, H52, H82, H100; L30, L95, L106.
    ("chothia", "H"): ({31, 52, 82, 100}, {6}),
    ("chothia", "L"): ({30, 95, 106}, {52, 68}),
    # Abhinandan & Martin 2008: H FW3 insertions on 72 (not 82), H FW1 on 8,
    # light FW3 on 68.
    ("martin", "H"): ({31, 52, 72, 100}, {8}),
    ("martin", "L"): ({30, 68, 95, 106}, {52}),
    # AHo (Honegger & Plückthun 2001) has a position for every length it saw
    # and defines no insertion; gracer's overflow goes on region centres.
    ("aho", "H"): (set(), {8, 36, 63, 85, 123}),
    ("aho", "L"): (set(), {8, 36, 63, 85, 123}),
}

# Length-ruled ranges: (first, last, sites, bounded). An insertion inside one
# must sit on one of its sites. A bounded range (every IMGT CDR, every CDR3)
# keeps the aligner's labels when the read does not cover it whole, so an
# off-site insertion there, or anywhere outside these ranges (framework the
# scheme leaves to the aligner), is counted as ``aligner``, not failed.
_IMGT_R = [(27, 38, {32, 33}, True), (56, 65, {60, 61}, True), (105, 117, {111, 112}, True)]
_CHOTHIA_L = [
    (24, 34, {30}, False),
    (50, 54, {52}, False),
    (55, 88, {68}, False),
    (89, 97, {95}, True),
]
_AHO_R = [
    (1, 10, {8}, False),
    (25, 42, {36}, False),
    (58, 77, {63}, False),
    (78, 93, {85}, False),
    (107, 138, {123}, True),
]
RULED: dict[tuple[str, str], list[tuple[int, int, set[int], bool]]] = {
    ("imgt", "H"): _IMGT_R,
    ("imgt", "L"): _IMGT_R,
    ("kabat", "H"): [
        (1, 9, {6}, False),
        (23, 35, {35}, False),
        (50, 58, {52}, False),
        (93, 102, {100}, True),
    ],
    ("kabat", "L"): [(24, 34, {27}, False), (50, 54, {52}, False), (89, 97, {95}, True)],
    ("chothia", "H"): [
        (1, 9, {6}, False),
        (23, 33, {31}, False),
        (50, 58, {52}, False),
        (93, 102, {100}, True),
    ],
    ("chothia", "L"): _CHOTHIA_L,
    ("martin", "H"): [
        (1, 9, {8}, False),
        (23, 33, {31}, False),
        (50, 57, {52}, False),
        (59, 92, {72}, False),
        (93, 102, {100}, True),
    ],
    ("martin", "L"): _CHOTHIA_L,
    ("aho", "H"): _AHO_R,
    ("aho", "L"): _AHO_R,
}

# Conserved residues: IMGT position → scheme position.
ANCHORS: dict[tuple[str, str], dict[int, int]] = {
    ("imgt", "H"): {23: 23, 41: 41, 104: 104, 118: 118},
    ("imgt", "L"): {23: 23, 41: 41, 104: 104, 118: 118},
    ("kabat", "H"): {23: 22, 41: 36, 104: 92, 118: 103},
    ("kabat", "L"): {23: 23, 41: 35, 104: 88, 118: 98},
    ("chothia", "H"): {23: 22, 41: 36, 104: 92, 118: 103},
    ("chothia", "L"): {23: 23, 41: 35, 104: 88, 118: 98},
    ("martin", "H"): {23: 22, 41: 36, 104: 92, 118: 103},
    ("martin", "L"): {23: 23, 41: 35, 104: 88, 118: 98},
    ("aho", "H"): {23: 23, 41: 43, 104: 106, 118: 139},
    ("aho", "L"): {23: 23, 41: 43, 104: 106, 118: 139},
}

# Default region bounds (inclusive), docs/numbering-schemes.md.
_REGIONS = ["fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4"]
_IMGT_B = [(1, 26), (27, 38), (39, 55), (56, 65), (66, 104), (105, 117), (118, 128)]
REGION_BOUNDS: dict[tuple[str, str], list[tuple[int, int]]] = {
    ("imgt", "H"): _IMGT_B,
    ("imgt", "L"): _IMGT_B,
    ("chothia", "H"): [(1, 25), (26, 32), (33, 51), (52, 56), (57, 95), (96, 101), (102, 113)],
    ("chothia", "L"): [(1, 25), (26, 32), (33, 49), (50, 52), (53, 90), (91, 96), (97, 108)],
    ("kabat", "H"): [(1, 30), (31, 35), (36, 49), (50, 65), (66, 94), (95, 102), (103, 113)],
    ("kabat", "L"): [(1, 23), (24, 34), (35, 49), (50, 56), (57, 88), (89, 97), (98, 107)],
    ("martin", "H"): [(1, 25), (26, 35), (36, 49), (50, 58), (59, 94), (95, 102), (103, 113)],
    ("martin", "L"): [(1, 23), (24, 34), (35, 49), (50, 56), (57, 88), (89, 97), (98, 108)],
    ("aho", "H"): [(1, 25), (26, 42), (43, 57), (58, 77), (78, 106), (107, 138), (139, 149)],
    ("aho", "L"): [(1, 25), (26, 42), (43, 57), (58, 77), (78, 106), (107, 138), (139, 149)],
}


def _cls(chain: str) -> str:
    return "H" if chain == "H" else "L"


def _code_rank(code: str) -> int:
    """A..Z, then AA..ZZ; blank first."""
    code = code.strip()
    if not code:
        return 0
    if len(code) == 1:
        return ord(code) - 64
    return 26 + (ord(code[0]) - 65) * 26 + (ord(code[1]) - 64)


def _order_key(scheme: str, pos: int, code: str) -> tuple[int, int]:
    rank = _code_rank(code)
    if scheme == "imgt" and pos in _IMGT_DESCENDING:
        # 112B < 112A < 112: the more letters, the earlier.
        return pos, -rank if rank else 0
    return pos, rank


def _label(pos: int, code: str) -> str:
    return f"{pos}{code.strip()}"


# ── Inputs ──────────────────────────────────────────────────────────────────


def _read_oas(chain: str) -> pd.DataFrame:
    dataset = CHAINS[chain]
    ensure_dataset(dataset)
    cols = ["sequence_alignment_aa", "cdr3_aa", "fwr1_aa", "fwr4_aa", "locus"]
    df = pd.read_csv(DATASETS[dataset], skiprows=1, usecols=cols)
    df = df[df["locus"] == chain].dropna(subset=["sequence_alignment_aa", "cdr3_aa"])
    seq = df["sequence_alignment_aa"]
    df = df[~seq.str.contains(r"[X*]", regex=True) & seq.str.len().between(70, 160)]
    return df.drop_duplicates("sequence_alignment_aa").reset_index(drop=True)


def _strata(df: pd.DataFrame, n: int, seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    cdr3 = df["cdr3_aa"].str.len()
    lo, hi = cdr3.quantile(0.01), cdr3.quantile(0.99)
    out: dict[str, pd.Series] = {
        "cdr3_short": df.loc[cdr3 <= lo, "sequence_alignment_aa"],
        "cdr3_long": df.loc[cdr3 >= hi, "sequence_alignment_aa"],
        "cdr3_mid": df.loc[cdr3.between(lo + 1, hi - 1), "sequence_alignment_aa"],
    }
    # Full IMGT FWR1 is 25-26 residues and FWR4 10-11; a read short of them
    # by 3 or more was cut (OAS leaves fwr1_aa empty when the read starts past it).
    fwr1 = df["fwr1_aa"].fillna("").str.len()
    fwr4 = df["fwr4_aa"].fillna("").str.len()
    out["ntrunc"] = df.loc[fwr1 <= 22, "sequence_alignment_aa"]
    out["ctrunc"] = df.loc[(fwr4 > 0) & (fwr4 <= 8), "sequence_alignment_aa"]
    picked = {}
    for name, s in out.items():
        s = s.tolist()
        idx = rng.permutation(len(s))[:n]
        picked[name] = [s[i] for i in sorted(idx)]
    return picked


# ── Checks ──────────────────────────────────────────────────────────────────


def _numbered(d) -> list[tuple[int, str, str]]:
    return [(p, c, aa) for (p, c), aa in d.numbering if aa != "-"]


def _check_domain(scheme, chain, seq, d, viol, conv, extra):
    cls = _cls(chain)
    items = [(p, c, aa) for (p, c), aa in d.numbering]
    keys = [_order_key(scheme, p, c) for p, c, _ in items]
    # order
    if any(b <= a for a, b in zip(keys, keys[1:])):
        bad = next(i for i, (a, b) in enumerate(zip(keys, keys[1:])) if b <= a)
        viol("order", f"{_label(*items[bad][:2])} then {_label(*items[bad + 1][:2])}")
    res = [(p, c, aa) for p, c, aa in items if aa != "-"]
    # residues
    got = "".join(aa for *_, aa in res)
    want = seq[d.start : d.end + 1]
    if got != want:
        viol("residues", f"numbered {len(got)} vs span {len(want)}")
    # insertions
    published, convention = INSERTION_SITES[(scheme, cls)]
    have = {p for p, c, _ in res if not c.strip()}
    for p, c, _ in res:
        if not c.strip():
            continue
        ruled = next((r for r in RULED[(scheme, cls)] if r[0] <= p <= r[1]), None)
        if ruled is None:
            kind = "published" if p in published else "aligner"
        elif p in ruled[2]:
            kind = "published" if p in published else "convention"
        elif ruled[3] and not (ruled[0] - 1 in have and ruled[1] + 1 in have):
            kind = "aligner"
        else:
            viol("insertions", _label(p, c))
            continue
        if kind != "published":
            conv(kind, p)
    # regions
    bounds = REGION_BOUNDS[(scheme, cls)]
    expect = {
        r: "".join(aa for p, _, aa in res if lo <= p <= hi) for r, (lo, hi) in zip(_REGIONS, bounds)
    }
    for r in _REGIONS:
        have = getattr(d, f"{r}_aa") or ""
        if have != expect[r]:
            viol("regions", f"{r} {have!r} vs {expect[r]!r}")
            break
    if "".join(expect.values()) != got:
        viol("regions", "regions do not cover the domain")
    extra["index"] = {(p, c.strip()): d.start + i for i, (p, c, _) in enumerate(res)}


def _run(seqs, scheme, backend, ncpu):
    from gracer import number

    return number(seqs, ncpu=ncpu, scheme=scheme, backend=backend, restrict=["H", "K", "L"])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=2000, help="sequences per chain and stratum")
    ap.add_argument("--schemes", nargs="+", default=SCHEMES, choices=SCHEMES)
    ap.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS)
    ap.add_argument("--chains", nargs="+", default=list(CHAINS), choices=list(CHAINS))
    ap.add_argument("--ncpu", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    summary: Counter = Counter()
    conventions: Counter = Counter()
    declined: Counter = Counter()

    for chain in args.chains:
        strata = _strata(_read_oas(chain), args.n, args.seed)
        for stratum in STRATA:
            seqs = strata[stratum]
            for backend in args.backends:
                # IMGT first: the reference span and anchor indices.
                ref_span: dict[int, list[tuple[int, int]]] = {}
                ref_index: dict[tuple[int, int], dict] = {}
                schemes = ["imgt"] + [s for s in args.schemes if s != "imgt"]
                for scheme in schemes:
                    results = _run(seqs, scheme, backend, args.ncpu)
                    tag = (chain, stratum, backend, scheme)
                    spans: dict[int, list[tuple[int, int]]] = {}
                    sub_jobs: list[tuple[int, int, str]] = []
                    for si, (seq, r) in enumerate(zip(seqs, results)):
                        doms = [d for d in r.domains if d.start is not None]
                        spans[si] = [(d.start, d.end) for d in doms]
                        for di, d in enumerate(doms):
                            summary[tag + ("domains",)] += 1
                            extra: dict = {}

                            def viol(check, detail, seq=seq, si=si, di=di):
                                summary[tag + (check,)] += 1
                                rows.append(
                                    dict(zip(("chain", "stratum", "backend", "scheme"), tag))
                                    | {
                                        "check": check,
                                        "seq_index": si,
                                        "domain": di,
                                        "detail": detail,
                                        "sequence": seq,
                                    }
                                )

                            def conv(kind, site):
                                conventions[(scheme, _cls(chain), kind, site)] += 1

                            _check_domain(scheme, chain, seq, d, viol, conv, extra)
                            # anchors, by sequence index against IMGT
                            if scheme == "imgt":
                                ref_index[(si, di)] = extra["index"]
                            elif (si, di) in ref_index:
                                imgt_idx = ref_index[(si, di)]
                                for ip, sp in ANCHORS[(scheme, _cls(chain))].items():
                                    i = imgt_idx.get((ip, ""))
                                    if i is None:
                                        continue
                                    j = extra["index"].get((sp, ""))
                                    if j != i:
                                        viol(
                                            "anchors",
                                            f"IMGT {ip} (index {i}) vs {scheme} {sp} (index {j})",
                                        )
                            sub_jobs.append((si, di, seq[d.start : d.end + 1]))
                    # span vs IMGT
                    if scheme == "imgt":
                        ref_span = spans
                    else:
                        for si, sp in spans.items():
                            ref = ref_span.get(si, [])
                            if len(sp) < len(ref):
                                declined[tag] += len(ref) - len(sp)
                                continue
                            for (a0, a1), (b0, b1) in zip(ref, sp):
                                ok = a0 == b0 and (a1 == b1 or (scheme == "aho" and b1 == a1 + 1))
                                if not ok:
                                    summary[tag + ("span",)] += 1
                                    rows.append(
                                        dict(zip(("chain", "stratum", "backend", "scheme"), tag))
                                        | {
                                            "check": "span",
                                            "seq_index": si,
                                            "domain": 0,
                                            "detail": f"imgt {a0}-{a1} vs {b0}-{b1}",
                                            "sequence": seqs[si],
                                        }
                                    )
                    # idempotence: the domain on its own
                    again = _run([s for *_, s in sub_jobs], scheme, backend, args.ncpu)
                    for (si, di, sub), r2 in zip(sub_jobs, again):
                        d1 = [d for d in results[si].domains if d.start is not None][di]
                        first = [(p, c.strip(), aa) for p, c, aa in _numbered(d1)]
                        d2 = [d for d in r2.domains if d.start is not None]
                        second = [(p, c.strip(), aa) for p, c, aa in _numbered(d2[0])] if d2 else []
                        if first != second:
                            summary[tag + ("idempotent",)] += 1
                            diff = next(
                                (
                                    f"{_label(*a[:2])}{a[2]} vs {_label(*b[:2])}{b[2]}"
                                    for a, b in zip(first, second)
                                    if a != b
                                ),
                                f"{len(first)} vs {len(second)} residues",
                            )
                            rows.append(
                                dict(zip(("chain", "stratum", "backend", "scheme"), tag))
                                | {
                                    "check": "idempotent",
                                    "seq_index": si,
                                    "domain": di,
                                    "detail": diff,
                                    "sequence": seqs[si],
                                }
                            )
                    print(
                        f"{chain} {stratum:10s} {backend:5s} {scheme:7s} n={len(seqs)} domains={summary[tag + ('domains',)]}",
                        flush=True,
                    )

    checks = ["order", "residues", "insertions", "anchors", "regions", "span", "idempotent"]
    table = []
    for key in sorted({k[:4] for k in summary}):
        table.append(
            dict(zip(("chain", "stratum", "backend", "scheme"), key))
            | {"domains": summary[key + ("domains",)], "declined": declined[key]}
            | {c: summary[key + (c,)] for c in checks}
        )
    summ = pd.DataFrame(table)
    summ.to_csv(OUT_DIR / "summary.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(OUT_DIR / "violations.tsv", sep="\t", index=False)
    pd.DataFrame(
        [
            {"scheme": s, "chain": c, "kind": k, "site": site, "residues": n}
            for (s, c, k, site), n in sorted(conventions.items())
        ]
    ).to_csv(OUT_DIR / "convention_sites.tsv", sep="\t", index=False)

    pd.set_option("display.width", 200)
    print(summ.groupby(["scheme", "backend"])[["domains", "declined", *checks]].sum().to_string())
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
