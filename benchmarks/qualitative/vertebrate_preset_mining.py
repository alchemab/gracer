"""Do IG domains of species outside the ``vertebrate`` preset still number correctly?

The ``vertebrate`` preset carries one or two species per clade (human, mouse,
rabbit, alpaca, chicken, rainbow trout and zebrafish, sharks) so that IG domains
of mixed or unknown origin are found and numbered by homology to the nearest
panel member.
This script tests that on every other IMGT/GENE-DB species.

Two databases are built into ``--workdir`` (``GRACER_DB_DIR``; the production
database is never touched): the ``vertebrate`` preset, and every bare
IMGT/GENE-DB species with buildable IG loci at the same release. From the
second, each non-panel species contributes up to ``--per-chain`` V alleles per
chain (a seeded sample). Each V allele is joined to the species' first J allele
through a few random junction residues, as in a rearranged gene. V residues up
to IMGT 105 and J residues from IMGT 118 are scored against their germline
column; the CDR3 between them is not. With ``--mutation-rate``, that share of
V residues (IMGT 1-105, sparing the conserved Cys23, Trp41 and Cys104) is
replaced by a random other residue, as a stand-in for somatic hypermutation;
results then go to a ``mutation_<rate>`` subdirectory. Each domain is numbered
twice:

- ``preset``: unrestricted, against the ``vertebrate`` preset;
- ``own``: against the all-species database restricted to its own species,
  the control for what the species' own germlines would give;
- ``anarcii`` (with ``--anarcii``): ANARCII's antibody accuracy model on CPU,
  the alignment-free tool whose premise is that alignment fails on species
  missing from its reference. Scored on the same domains by the same rule; a
  residue it leaves unnumbered counts as wrong, like one the HMM leaves out.

Per domain: found (any domain returned), same chain type, exact (every scored
residue numbered at its true position), wrong residues (true
residues missing from the domain or at another position), unnumbered residues
(the missing ones alone), and, for the preset, the panel species whose HMM
scored best. Unnumbered residues are wrong whatever the true gapping, so they
do not depend on the reference columns, which for some species (both
teleosts) come from the database's own re-gapping against a human seed HMM;
the other wrong residues do.

Usage (from the repo root; ``--anarcii`` needs the benchmark environment):
    python benchmarks/qualitative/vertebrate_preset_mining.py
    python benchmarks/qualitative/vertebrate_preset_mining.py --skip-build
    python benchmarks/qualitative/vertebrate_preset_mining.py --skip-build --mutation-rate 0.1
    python benchmarks/qualitative/vertebrate_preset_mining.py --skip-build --anarcii
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKDIR = Path(__file__).parent / "results" / "vertebrate_preset_mining"
GENEDB_RELEASE = "2026-09-14"  # the vertebrate preset's pinned release
IG_LOCI = ("IGH", "IGK", "IGL")
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
# Random residues between the V and J germlines (N/D-derived), per chain.
JUNCTION_LENGTHS = {"H": (4, 10), "K": (0, 2), "L": (0, 2)}
JUNCTION_AA = "GSYDRATVPLNE"
# IMGT positions selection keeps fixed; never mutated.
CONSERVED = {23, 41, 104}


def _panel() -> set[str]:
    from gracer.germline_db.builder.config import _PRESETS

    return {s["label"] for s in _PRESETS["vertebrate"]["gene_db"]["species"]}


# ── Build ────────────────────────────────────────────────────────────────────


def _gracer(db_dir: Path, *args: str) -> None:
    env = {**os.environ, "GRACER_DB_DIR": str(db_dir)}
    cmd = [sys.executable, "-c", "from gracer.cli.__main__ import main; main()", *args]
    subprocess.run(cmd, env=env, check=True, cwd=REPO_ROOT)


def build(workdir: Path) -> None:
    import yaml

    from gracer.germline_db.sources.list_available import _is_buildable, list_genedb_available

    panel = _panel()
    _, entries = list_genedb_available(GENEDB_RELEASE)
    species = []
    for e in entries:
        if "_" in e["label"]:  # strain rows; the bare species row selects every strain
            continue
        loci = [loc for loc in IG_LOCI if _is_buildable(e["counts"].get(loc, {}))]
        if loci:
            species.append({"label": e["label"], "loci": loci})
    print(f"{len(species)} GENE-DB species with IG loci, {len(panel)} in the panel")
    cfg = {
        "schema_version": 1,
        "gene_db": {"enabled": True, "version": GENEDB_RELEASE, "species": species},
    }
    cfg_path = workdir / "all_species.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    _gracer(workdir / "db_vertebrate", "db", "build", "--preset", "vertebrate", "--force")
    _gracer(workdir / "db_all", "db", "build", "--build-config", str(cfg_path), "--force")


# ── Test domains ─────────────────────────────────────────────────────────────


def _scored(gapped: str, keep) -> list[tuple[int | None, str]]:
    """Residues of an IMGT-gapped germline, with their column if ``keep(column)``."""
    return [(i + 1 if keep(i + 1) else None, aa) for i, aa in enumerate(gapped) if aa != "-"]


def _mutate(v_part: list, rate: float, rng: random.Random) -> list:
    """Replace ``rate`` of the scored, non-conserved V residues by another residue."""
    sites = [i for i, (pos, _) in enumerate(v_part) if pos is not None and pos not in CONSERVED]
    out = list(v_part)
    for i in rng.sample(sites, round(rate * len(sites))):
        pos, aa = out[i]
        out[i] = (pos, rng.choice(sorted(STANDARD_AA - {aa})))
    return out


def make_domains(
    workdir: Path, per_chain: int, seed: int, mutation_rate: float = 0.0
) -> list[dict]:
    """Full V + junction residues + full J, the way recombination joins them.

    V residues up to IMGT 105 and J residues from IMGT 118 keep their germline
    column as the true position. The CDR3 between them (the V and J ends plus
    JUNCTION_LENGTHS random residues) is not scored: where its residues land is
    the scheme's CDR3 rule, not something the germline fixes.
    """
    db = json.loads((workdir / "db_all" / "database.json").read_text())
    panel = _panel()
    rng = random.Random(seed)
    junction_rng = random.Random(seed + 1)  # keeps the V sample independent of it
    mutation_rng = random.Random(seed + 2)
    domains = []
    for chain, by_species in sorted(db["V"].items()):
        if chain not in ("H", "K", "L"):
            continue
        for sp, alleles in sorted(by_species.items()):
            j_alleles = db["J"].get(chain, {}).get(sp)
            if sp in panel or not j_alleles:
                continue
            j_name = sorted(j_alleles)[0]
            j_part = _scored(j_alleles[j_name], lambda col: col >= 118)
            names = sorted(alleles)
            for v_name in sorted(rng.sample(names, min(per_chain, len(names)))):
                lo, hi = JUNCTION_LENGTHS[chain]
                k = junction_rng.randint(lo, hi)
                junction = [(None, aa) for aa in junction_rng.choices(JUNCTION_AA, k=k)]
                v_part = _scored(alleles[v_name], lambda col: col <= 105)
                if mutation_rate:
                    v_part = _mutate(v_part, mutation_rate, mutation_rng)
                truth = v_part + junction + j_part
                seq = "".join(aa for _, aa in truth)
                if not set(seq) <= STANDARD_AA:
                    continue
                domains.append(
                    {
                        "species": sp,
                        "chain": chain,
                        "v_allele": v_name,
                        "j_allele": j_name,
                        "sequence": seq,
                        "truth": [pos for pos, _ in truth],
                    }
                )
    return domains


# ── Numbering (run under a given GRACER_DB_DIR) ─────────────────────────────


def _labels(domain) -> dict[int, str]:
    """Sequence index -> IMGT label for every numbered residue."""
    out = {}
    idx = domain.start
    for (pos, ins), aa in domain.numbering:
        if aa == "-":
            continue
        out[idx] = f"{pos}{ins.strip()}"
        idx += 1
    return out


def _anarcii_rows(domains: list[dict], ncpu: int) -> list:
    """Number *domains* with ANARCII, in the same row format as the HMM modes."""
    from anarcii import Anarcii

    model = Anarcii(seq_type="antibody", mode="accuracy", cpu=True, ncpu=ncpu, verbose=False)
    out = model.number([(str(i), d["sequence"]) for i, d in enumerate(domains)])
    rows = []
    for i in range(len(domains)):
        r = out.get(str(i))
        if r is None or r.get("error") or not r.get("numbering"):
            rows.append(None)
            continue
        labels = {}
        idx = r["query_start"]
        for (pos, ins), aa in r["numbering"]:
            if aa == "-":
                continue
            labels[idx] = f"{pos}{ins.strip()}"
            idx += 1
        rows.append({"chain_type": r["chain_type"], "hmm_species": None, "labels": labels})
    return rows


def worker(domains_path: Path, out_path: Path, mode: str, ncpu: int) -> None:
    from gracer import number

    domains = json.loads(domains_path.read_text())
    if mode == "anarcii":
        out_path.write_text(json.dumps(_anarcii_rows(domains, ncpu)))
        return
    if mode == "preset":
        groups = {None: list(range(len(domains)))}
    else:
        groups: dict[str | None, list[int]] = {}
        for i, d in enumerate(domains):
            groups.setdefault(d["species"], []).append(i)
    rows = [None] * len(domains)
    for sp, idx in groups.items():
        kwargs = {} if sp is None else {"species": [sp]}
        results = number(
            [domains[i]["sequence"] for i in idx], ncpu=ncpu, assign_germline=False, **kwargs
        )
        for i, r in zip(idx, results):
            d = r.domains[0] if r.domains else None
            rows[i] = (
                None
                if d is None
                else {"chain_type": d.chain_type, "hmm_species": d.species, "labels": _labels(d)}
            )
    out_path.write_text(json.dumps(rows))


def run_mode(workdir: Path, out_dir: Path, mode: str, ncpu: int) -> list:
    db_dir = workdir / ("db_vertebrate" if mode == "preset" else "db_all")
    out = out_dir / f"numbered_{mode}.json"
    env = {**os.environ, "GRACER_DB_DIR": str(db_dir)}
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        mode,
        "--workdir",
        str(out_dir),
        "--ncpu",
        str(ncpu),
    ]
    subprocess.run(cmd, env=env, check=True, cwd=REPO_ROOT)
    return json.loads(out.read_text())


# ── Scoring ──────────────────────────────────────────────────────────────────


def score(domain: dict, hit: dict | None) -> dict:
    truth = {i: str(pos) for i, pos in enumerate(domain["truth"]) if pos is not None}
    if hit is None:
        return {
            "found": False,
            "same_chain": False,
            "exact": False,
            "wrong": len(truth),
            "unnumbered": len(truth),
            "hmm_species": None,
        }
    labels = {int(k): v for k, v in hit["labels"].items()}
    wrong = sum(labels.get(i) != pos for i, pos in truth.items())
    unnumbered = sum(i not in labels for i in truth)
    chain_ok = hit["chain_type"] == domain["chain"]
    return {
        "found": True,
        "same_chain": chain_ok,
        "exact": wrong == 0,
        "wrong": wrong,
        "unnumbered": unnumbered,
        "hmm_species": hit["hmm_species"],
    }


def _markdown(df: pd.DataFrame) -> str:
    """A pipe table without the optional ``tabulate`` dependency."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--per-chain", type=int, default=30, help="V alleles per species and chain")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument(
        "--skip-build", action="store_true", help="Reuse the databases in --workdir"
    )
    parser.add_argument(
        "--mutation-rate", type=float, default=0.0, help="Share of V residues substituted"
    )
    parser.add_argument(
        "--anarcii", action="store_true", help="Also number every domain with ANARCII"
    )
    parser.add_argument("--worker", choices=["preset", "own", "anarcii"], help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:  # --workdir is the caller's output directory here
        domains_path = args.workdir / "domains.json"
        worker(domains_path, args.workdir / f"numbered_{args.worker}.json", args.worker, args.ncpu)
        return

    out_dir = args.workdir
    if args.mutation_rate:
        out_dir = args.workdir / f"mutation_{args.mutation_rate:g}"
    out_dir.mkdir(parents=True, exist_ok=True)
    domains_path = out_dir / "domains.json"
    if not args.skip_build:
        build(args.workdir)
    domains = make_domains(args.workdir, args.per_chain, args.seed, args.mutation_rate)
    domains_path.write_text(json.dumps(domains))
    print(f"{len(domains)} test domains from {len({d['species'] for d in domains})} species")

    modes = ["preset", "own"] + (["anarcii"] if args.anarcii else [])
    hits = {mode: run_mode(args.workdir, out_dir, mode, args.ncpu) for mode in modes}
    rows = []
    for i, d in enumerate(domains):
        row = {k: d[k] for k in ("species", "chain", "v_allele", "j_allele")}
        row["residues"] = sum(pos is not None for pos in d["truth"])
        for mode, h in hits.items():
            for k, v in score(d, h[i]).items():
                row[f"{mode}_{k}"] = v
        rows.append(row)
    per_domain = pd.DataFrame(rows)
    per_domain.to_csv(out_dir / "per_domain.csv", index=False)

    def summarise(g: pd.DataFrame) -> pd.Series:
        nearest = Counter(g["preset_hmm_species"].dropna()).most_common(1)
        s: dict = {"domains": len(g)}
        for metric, col in (
            ("found", "found"),
            ("exact", "exact"),
            ("wrong residues", "wrong"),
            ("unnumbered residues", "unnumbered"),
        ):
            for mode in modes:
                s[f"{metric}, {mode}"] = int(g[f"{mode}_{col}"].sum())
        s["chain type kept, preset"] = int(g["preset_same_chain"].sum())
        if "anarcii" in modes:
            s["chain type kept, anarcii"] = int(g["anarcii_same_chain"].sum())
        s["nearest panel HMM"] = nearest[0][0] if nearest else None
        return pd.Series(s)

    by_species = per_domain.groupby(["species", "chain"]).apply(summarise).reset_index()
    total = summarise(per_domain)
    by_species.to_csv(out_dir / "summary.csv", index=False)
    names = {"preset": "preset", "own": "own species", "anarcii": "ANARCII"}
    kept = {m: total.get(f"chain type kept, {m}", "—") for m in modes}
    lines = [
        f"{len(per_domain)} domains, {per_domain['species'].nunique()} species outside the panel",
        "",
        "| | " + " | ".join(names[m] for m in modes) + " |",
        "| --- | " + " | ".join("---:" for _ in modes) + " |",
        "| found | " + " | ".join(str(total[f"found, {m}"]) for m in modes) + " |",
        "| exact | " + " | ".join(str(total[f"exact, {m}"]) for m in modes) + " |",
        "| wrong residues | "
        + " | ".join(str(total[f"wrong residues, {m}"]) for m in modes)
        + " |",
        "| unnumbered residues | "
        + " | ".join(str(total[f"unnumbered residues, {m}"]) for m in modes)
        + " |",
        "| chain type kept | " + " | ".join(str(kept[m]) for m in modes) + " |",
        "",
        _markdown(by_species),
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
