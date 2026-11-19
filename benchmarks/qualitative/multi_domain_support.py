"""Multi-domain construct support across numbering tools (Table 1 row).

Builds synthetic multi-domain constructs from Thera-SAbDab variable domains
and counts how many domains each tool returns, and of which chain class:

  * scfv_hl    VH-(G4S)3-VL       from the first N whole mAbs
  * scfv_lh    VL-(G4S)3-VH       same mAbs, reversed orientation
  * tandem_hl  VH1-VL1-VH2-VL2    bispecifics with all four domains listed
  * tandem_hh  VH1-(G4S)3-VH2     bispecific single-domain (VH-VH') entries

A construct counts as resolved when the tool returns exactly the expected
domains, in order, with the right chain class (heavy vs light; kappa and
lambda both count as light). AntPack is run twice: SingleChainAnnotator, and
PairedChainAnnotator, its dedicated scFv path. ANARCII is run twice too: its
default numbering call, and its scFv mode (``number(seqs, scfv=True)``); so is
immunum: ``Annotator.number``, and from 2.0 ``Annotator.number_domains``.

Run from the repository root in an environment with every tool installed:

    python benchmarks/qualitative/multi_domain_support.py
"""

from __future__ import annotations

import argparse
import re
from functools import partial
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
THERA = REPO_ROOT / "benchmarks" / "data" / "therasabdab.csv"
OUT = Path(__file__).resolve().parent / "results" / "multi_domain_support.csv"

LINKER = "GGGGS" * 3
CHAINS = ["H", "K", "L"]


def _ok(s: object) -> bool:
    return isinstance(s, str) and len(s) > 80 and s.lower() != "na"


def build_constructs(n_mabs: int) -> list[tuple[str, str, str]]:
    """Return (construct_type, therapeutic, sequence) with expected classes."""
    d = pd.read_csv(THERA)
    h, l = "HeavySequence", "LightSequence"
    h2, l2 = "HeavySequence(ifbispec)", "LightSequence(ifbispec)"
    out: list[tuple[str, str, str]] = []

    mabs = d[(d.Format == "Whole mAb") & d[h].map(_ok) & d[l].map(_ok)].head(n_mabs)
    for _, r in mabs.iterrows():
        out.append(("scfv_hl", r.Therapeutic, r[h] + LINKER + r[l]))
        out.append(("scfv_lh", r.Therapeutic, r[l] + LINKER + r[h]))

    four = d[d[h].map(_ok) & d[l].map(_ok) & d[h2].map(_ok) & d[l2].map(_ok)]
    for _, r in four.iterrows():
        out.append(
            ("tandem_hl", r.Therapeutic, r[h] + LINKER + r[l] + "GGGGS" + r[h2] + LINKER + r[l2])
        )

    hh = d[
        d.Format.str.startswith("Bispecific Single Domains", na=False)
        & d[h].map(_ok)
        & d[h2].map(_ok)
    ]
    for _, r in hh.iterrows():
        out.append(("tandem_hh", r.Therapeutic, r[h] + LINKER + r[h2]))
    return out


EXPECTED = {
    "scfv_hl": ["H", "L"],
    "scfv_lh": ["L", "H"],
    "tandem_hl": ["H", "L", "H", "L"],
    "tandem_hh": ["H", "H"],
}


def _cls(chain: str) -> str:
    return "H" if chain == "H" else "L"


# Each runner returns, per sequence, the chain classes of the returned
# domains in sequence order.


def run_gracer(seqs: list[str], backend: str) -> list[list[str]]:
    from gracer import number

    res = number(seqs, backend=backend, ncpu=1)
    return [
        [_cls(dm.chain_type) for dm in sorted(r.domains, key=lambda x: x.start or 0)] for r in res
    ]


def run_anarci(seqs: list[str]) -> list[list[str]]:
    from anarci import anarci

    _, ali, _ = anarci([(str(i), s) for i, s in enumerate(seqs)], scheme="imgt", allow=set(CHAINS))
    return [
        [_cls(dm["chain_type"]) for dm in sorted(a or [], key=lambda x: x["query_start"])]
        for a in ali
    ]


def run_anarcii(seqs: list[str], scfv: bool = False) -> list[list[str]]:
    from anarcii import Anarcii

    res = Anarcii(seq_type="antibody", cpu=True).number(seqs, scfv=scfv)
    # Keys are "Sequence 001" (1-based); scFv mode splits one into
    # "Sequence 001-1", "Sequence 001-2", ... in N-to-C order.
    out: list[list[str]] = [[] for _ in seqs]
    for key, v in res.items():
        match = re.fullmatch(r"Sequence (\d+)(?:-\d+)?", key)
        if match is None:
            raise ValueError(f"unexpected ANARCII result key {key!r}")
        if not v.get("error"):
            out[int(match.group(1)) - 1].append(_cls(v["chain_type"]))
    return out


def run_antpack_single(seqs: list[str]) -> list[list[str]]:
    from antpack import SingleChainAnnotator

    sc = SingleChainAnnotator(CHAINS, scheme="imgt")
    out = []
    for s in seqs:
        _, _, chain, err = sc.analyze_seq(s)
        out.append([_cls(chain)] if not err else [])
    return out


def run_antpack_paired(seqs: list[str]) -> list[list[str]]:
    from antpack import PairedChainAnnotator

    pc = PairedChainAnnotator(scheme="imgt")
    out = []
    for s in seqs:
        found = []
        for numbering, _, chain, err in pc.analyze_seq(s):
            if err or not chain:
                continue
            first = next(i for i, x in enumerate(numbering) if x != "-")
            found.append((first, _cls(chain)))
        out.append([c for _, c in sorted(found)])
    return out


def run_immunum(seqs: list[str]) -> list[list[str]]:
    from importlib.metadata import version

    import immunum

    print(f"immunum {version('immunum')}")
    ann = immunum.Annotator(chains=CHAINS, scheme="imgt")
    out = []
    for s in seqs:
        try:
            r = ann.number(s)
            out.append([_cls(r.chain)] if not r.error else [])
        except ValueError:
            out.append([])
    return out


def run_immunum_domains(seqs: list[str]) -> list[list[str]]:
    """immunum >= 2.0's multi-domain call; no domains on 1.x, which lacks it."""
    import immunum

    ann = immunum.Annotator(chains=CHAINS, scheme="imgt")
    if not hasattr(ann, "number_domains"):
        return [[] for _ in seqs]
    return [[_cls(d.chain) for d in ann.number_domains(s) if not d.error] for s in seqs]


TOOLS = {
    "GRACER-HMMER": lambda s: run_gracer(s, "hmmer"),
    "GRACER-NW": lambda s: run_gracer(s, "nw"),
    "ANARCI": run_anarci,
    "ANARCII": run_anarcii,
    "ANARCII (scFv)": partial(run_anarcii, scfv=True),
    "AntPack (single)": run_antpack_single,
    "AntPack (paired)": run_antpack_paired,
    "immunum": run_immunum,
    "immunum (domains)": run_immunum_domains,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-mabs", type=int, default=50)
    args = ap.parse_args()

    constructs = build_constructs(args.n_mabs)
    seqs = [s for _, _, s in constructs]
    rows = []
    for tool, fn in TOOLS.items():
        for (ctype, name, _), got in zip(constructs, fn(seqs)):
            rows.append(
                {
                    "tool": tool,
                    "construct": ctype,
                    "therapeutic": name,
                    "expected": "".join(EXPECTED[ctype]),
                    "returned": "".join(got),
                    "resolved": got == EXPECTED[ctype],
                }
            )
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    summary = (
        df.groupby(["tool", "construct"], sort=False)["resolved"]
        .agg(lambda x: f"{x.sum()}/{len(x)}")
        .unstack()
    )
    print(summary[list(EXPECTED)].to_string())
    print(f"\nPer-construct rows: {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
