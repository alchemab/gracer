"""Does a sequence still number correctly when its own species is not in the DB?

Leave-one-species-out test of the HMM route. One GENE-DB build carries several
species at increasing evolutionary distance from human (and alpaca for the
camelid data). Each HMM is built from its own species' alignment alone, so
restricting ``species=`` at number time is exactly equivalent to a build that
never contained the excluded species. Every condition therefore runs against
the same build.

For each dataset the reference numbering comes from the source species' own
HMMs (human for OAS/HIV/therapeutics, alpaca for bactrian camel). Each other
condition is compared against it, per sequence:

  * numbered at all (score threshold still passed) and same chain type;
  * per-residue IMGT label agreement, keyed on sequence index (never on
    residue strings), over residues both runs numbered;
  * exact match of the whole domain (same span, same label on every residue);
  * edge-only differences (one run numbers a terminal residue the other
    leaves out) versus relabels (both number a residue, with different
    labels), and which IMGT regions hold the relabels;
  * the bit-score drop.

Each metric is reported for every reference-numbered sequence ("all") and for
those whose reference numbering reaches the end of FWR4 ("complete"), which
drops reads that stop in or just after the J region.

Isolation: ``gracer db build`` writes into the package directory, so the build
goes into a copy of the ``gracer`` package under ``--workdir`` and every
gracer call runs in a subprocess with that copy first on ``PYTHONPATH``. The
production database is never touched.

Usage (from repo root):
    python benchmarks/qualitative/cross_species_numbering.py
    python benchmarks/qualitative/cross_species_numbering.py --n 2000 --skip-build
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

RESULTS_DIR = Path(__file__).parent / "results"
DEFAULT_WORKDIR = RESULTS_DIR / "cross_species"
GENEDB_RELEASE = "2026-09-14"  # production DB's pinned release

# GENE-DB species in the build, ordered roughly by distance from human.
# Macaque, rat and trout IGHV sit outside the IMGT frame in GENE-DB and are
# re-gapped by the build (germline_db/alignments/regap.py); before that they built no
# heavy-chain HMM, and the first run of this script took macaque from OGRDB.
GENEDB_SPECIES: dict[str, list[str]] = {
    "Homo sapiens": ["IGH", "IGK", "IGL"],
    "Gorilla gorilla gorilla": ["IGH", "IGK", "IGL"],
    "Macaca mulatta": ["IGH", "IGK", "IGL"],
    "Lemur catta": ["IGH", "IGK", "IGL"],
    "Oryctolagus cuniculus": ["IGH", "IGK", "IGL"],
    "Canis lupus familiaris": ["IGH", "IGK", "IGL"],
    "Mus musculus": ["IGH", "IGK", "IGL"],
    "Rattus norvegicus": ["IGH", "IGK", "IGL"],
    "Vicugna pacos": ["IGH"],
    "Gallus gallus": ["IGH", "IGL"],
    "Oncorhynchus mykiss": ["IGH"],
}
ALL_SPECIES = list(GENEDB_SPECIES)

# dataset -> (reference species, restrict, test conditions)
_HUMAN_TESTS = [s for s in ALL_SPECIES if s not in ("Homo sapiens", "Vicugna pacos")]
DATASETS: dict[str, tuple[str, list[str], list[str]]] = {
    "oas_heavy": ("Homo sapiens", ["H"], _HUMAN_TESTS),
    "hiv_bulk_heavy": ("Homo sapiens", ["H"], _HUMAN_TESTS),
    "oas_kappa": ("Homo sapiens", ["K", "L"], _HUMAN_TESTS),
    "oas_lambda": ("Homo sapiens", ["K", "L"], _HUMAN_TESTS),
    "therasabdab": ("Homo sapiens", ["H", "K", "L"], _HUMAN_TESTS),
    "oas_camelid_heavy": (
        "Vicugna pacos",
        ["H"],
        [
            "Homo sapiens",
            "Macaca mulatta",
            "Canis lupus familiaris",
            "Mus musculus",
            "Gallus gallus",
        ],
    ),
}
# Two multi-species conditions on top of the single-species ones:
#   all      – every species, reference included (does adding species hurt?)
#   all-but  – every species except the reference (the realistic "my species
#              is missing from a broad DB" case)


def _conditions(ref: str, tests: list[str]) -> dict[str, list[str]]:
    conds = {"ref": [ref], "all": ALL_SPECIES, "all-but": [s for s in ALL_SPECIES if s != ref]}
    conds.update({s: [s] for s in tests})
    return conds


# ── Build ────────────────────────────────────────────────────────────────────


def _env(workdir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(workdir / "pkg")
    return env


def build_isolated(workdir: Path, cfg: dict) -> Path:
    """Build *cfg* into a private copy of the gracer package under *workdir*.

    Returns the copy's database directory. Run gracer against it with
    ``_env(workdir)``; the production database is never touched.
    """
    import yaml

    pkg = workdir / "pkg"
    if pkg.exists():
        shutil.rmtree(pkg)
    shutil.copytree(
        REPO_ROOT / "gracer",
        pkg / "gracer",
        ignore=shutil.ignore_patterns("__pycache__", "database", "*.nbi", "*.nbc"),
    )
    cfg_path = workdir / "build_config.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from gracer.cli.__main__ import main; main()",
            "db",
            "build",
            "--build-config",
            str(cfg_path),
            "--force",
        ],
        check=True,
        cwd=workdir,
        env=_env(workdir),
    )
    return pkg / "gracer" / "build_database" / "database"


def build(workdir: Path) -> None:
    build_isolated(
        workdir,
        {
            "schema_version": 1,
            "filters": {"exclude_pseudogenes": True, "exclude_partial": "5prime"},
            "gene_db": {
                "enabled": True,
                "species": [
                    {"label": s, "loci": loci, "version": GENEDB_RELEASE}
                    for s, loci in GENEDB_SPECIES.items()
                ],
            },
        },
    )


# ── Worker (runs inside the isolated package) ───────────────────────────────


def _labels(dom) -> tuple[int, list[str]]:
    """(start, IMGT label per residue from start on), gaps skipped."""
    out = [f"{pos}{ins.strip()}" for (pos, ins), aa in dom.numbering if aa != "-"]
    return dom.start, out


def worker(
    seq_file: Path, out_file: Path, conds: dict[str, list[str]], restrict: list[str], ncpu: int
) -> None:
    import gracer
    from gracer import number

    assert "pkg" in Path(gracer.__file__).parts, gracer.__file__
    from gracer.paths import HMM_DIR

    seqs = json.loads(seq_file.read_text())
    hmm_names = [
        line.split()[1]
        for line in (HMM_DIR / "germline.hmm").read_text().splitlines()
        if line.startswith("NAME")
    ]
    rows = []
    for cond, species in conds.items():
        keys = {s.replace(" ", "_") for s in species}
        if not any(
            n.rsplit("_", 1)[0] in keys and n.rsplit("_", 1)[1] in restrict for n in hmm_names
        ):
            print(f"    {cond:<26} no HMM for chains {restrict}, skipped", flush=True)
            continue
        res = number(
            seqs, scheme="imgt", species=species, restrict=restrict, ncpu=ncpu, backend="hmmer"
        )
        for i, r in enumerate(res):
            if not r.domains:
                rows.append({"cond": cond, "i": i, "numbered": False})
                continue
            d = r.domains[0]
            start, labels = _labels(d)
            rows.append(
                {
                    "cond": cond,
                    "i": i,
                    "numbered": True,
                    "chain": d.chain_type,
                    "species": d.species,
                    "bitscore": d.bitscore,
                    "start": start,
                    "labels": "|".join(labels),
                    "n_domains": len(r.domains),
                }
            )
        print(
            f"    {cond:<26} numbered {sum(bool(r.domains) for r in res):>6}/{len(seqs)}",
            flush=True,
        )
    pd.DataFrame(rows).to_parquet(out_file)


# ── Compare ──────────────────────────────────────────────────────────────────

_REGIONS = (
    ("fwr1", 1, 26),
    ("cdr1", 27, 38),
    ("fwr2", 39, 55),
    ("cdr2", 56, 65),
    ("fwr3", 66, 104),
    ("cdr3", 105, 117),
    ("fwr4", 118, 128),
)


def _region(label: str) -> str:
    pos = int("".join(c for c in label if c.isdigit()))
    return next(name for name, lo, hi in _REGIONS if lo <= pos <= hi)


def _domain_stats(r_map: dict[int, str], t_map: dict[int, str]) -> tuple[int, int, set[str]]:
    """(edge residues, relabelled residues, regions holding a relabel).

    An edge residue is numbered by one run and not the other (a span
    difference); a relabelled residue is numbered by both with different
    labels, which is the disagreement that matters. Regions are taken from the
    reference label.
    """
    edge = len(r_map.keys() ^ t_map.keys())
    relabel = {k for k in r_map.keys() & t_map.keys() if r_map[k] != t_map[k]}
    return edge, len(relabel), {_region(r_map[k]) for k in relabel}


def _complete(labels: str) -> bool:
    """Reference reaches the end of FWR4 (IMGT 125+), i.e. not a read that
    stops in or just after the J region."""
    return int("".join(c for c in labels.rsplit("|", 1)[-1] if c.isdigit())) >= 125


def _compare(df: pd.DataFrame) -> pd.DataFrame:
    ref_all = df[df.cond == "ref"].set_index("i")
    ref_all = ref_all[ref_all.numbered]
    out = []
    for subset in ("all", "complete"):
        ref = ref_all if subset == "all" else ref_all[ref_all.labels.map(_complete)]
        for cond, sub in df[df.cond != "ref"].groupby("cond", sort=False):
            sub = sub.set_index("i").reindex(ref.index)
            numbered = sub.numbered.fillna(False).astype(bool)
            both, t = ref[numbered], sub[numbered]
            m = len(both)
            n_res = n_relabel = exact = edge_only = any_relabel = 0
            region_hits = dict.fromkeys((name for name, _, _ in _REGIONS), 0)
            for i in both.index:
                r_map = dict(
                    enumerate(both.at[i, "labels"].split("|"), start=int(both.at[i, "start"]))
                )
                t_map = dict(enumerate(t.at[i, "labels"].split("|"), start=int(t.at[i, "start"])))
                edge, relabel, regions = _domain_stats(r_map, t_map)
                n_res += len(r_map)
                n_relabel += relabel
                exact += not edge and not relabel
                edge_only += bool(edge) and not relabel
                any_relabel += bool(relabel)
                for name in regions:
                    region_hits[name] += 1
            pct = (lambda k: 100 * k / m) if m else (lambda k: float("nan"))
            out.append(
                {
                    "subset": subset,
                    "condition": cond,
                    "n_ref": len(ref),
                    "not_numbered_%": 100 * (1 - numbered.mean()),
                    "chain_diff_%": pct((both.chain != t.chain).sum()),
                    "exact_%": pct(exact),
                    "edge_only_%": pct(edge_only),
                    "relabel_%": pct(any_relabel),
                    "relabel_residues_per_1k": 1000 * n_relabel / n_res if n_res else float("nan"),
                    # % of domains with >=1 relabelled residue in each region
                    **{f"relabel_{name}_%": pct(k) for name, k in region_hits.items()},
                    "median_bits_drop": float((both.bitscore - t.bitscore).median()),
                    "top_hit_species": t.species.value_counts().index[0] if m else "",
                }
            )
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=5000, help="sequences per dataset")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--ncpu", type=int, default=os.cpu_count() or 1)
    ap.add_argument(
        "--worker", nargs=4, metavar=("SEQS", "OUT", "CONDS", "RESTRICT"), help=argparse.SUPPRESS
    )
    args = ap.parse_args()

    if args.worker:
        seq_file, out_file, conds, restrict = args.worker
        worker(Path(seq_file), Path(out_file), json.loads(conds), json.loads(restrict), args.ncpu)
        return

    args.workdir.mkdir(parents=True, exist_ok=True)
    if not args.skip_build:
        build(args.workdir)

    from utils import load_sequences

    tables = []
    for ds in args.datasets:
        ref, restrict, tests = DATASETS[ds]
        seqs = list(dict.fromkeys(load_sequences(ds)))[: args.n]
        print(f"\n=== {ds}: {len(seqs):,} unique sequences, reference {ref} ===", flush=True)
        seq_file = args.workdir / f"{ds}.seqs.json"
        out_file = args.workdir / f"{ds}.parquet"
        seq_file.write_text(json.dumps(seqs))
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--ncpu",
                str(args.ncpu),
                "--worker",
                str(seq_file),
                str(out_file),
                json.dumps(_conditions(ref, tests)),
                json.dumps(restrict),
            ],
            check=True,
            env=_env(args.workdir),
        )
        table = _compare(pd.read_parquet(out_file))
        table.insert(0, "dataset", ds)
        cols = [
            "subset",
            "condition",
            "n_ref",
            "not_numbered_%",
            "chain_diff_%",
            "exact_%",
            "edge_only_%",
            "relabel_%",
            "relabel_residues_per_1k",
            "median_bits_drop",
        ]
        print(table[cols].round(2).to_string(index=False), flush=True)
        tables.append(table)

    out = RESULTS_DIR / "cross_species_numbering.tsv"
    pd.concat(tables).to_csv(out, sep="\t", index=False, float_format="%.3f")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
