"""Species of the V and J call, with no species restriction.

Every other germline benchmark restricts ``species=`` to the reads' own, so a
change to how the V call weighs evidence across species goes unmeasured there.
This one numbers reads of known species against a multi-species database with
no restriction and scores the species the V and J calls name.

Databases (built on first use into ``results/species_call/<db>/``, the
installed database is never touched):

  five        human, mouse, rat, rabbit and rhesus IG from IMGT/GENE-DB
              (``benchmarks/lockfiles/species_call_ig.yml``), the set a public
              numbering server carries.
  vertebrate  the ``vertebrate`` preset: one or two species per clade.
  tcr         human and mouse TRA/TRB/TRG/TRD from IMGT/GENE-DB
              (``benchmarks/lockfiles/species_call_tr.yml``).

Sets:

  genairr_*      GenAIRR-simulated human and mouse IGH/IGK/IGL (truth: the
                 simulated species).
  oas_*          real human heavy, kappa and lambda (OAS).
  greiff_mouse   real mouse heavy (Greiff et al. 2017).
  thera_*        Thera-SAbDab chains by their stated genetics: genetically
                 human and humanised chains should name human (a humanised
                 chain keeps a human framework and J, whatever its CDR donor),
                 murine and chimeric ones mouse. Humanised CDR grafts are the
                 case where V and J evidence can point at different species.
  vhh            PLAbDab-nano camelid VHHs (vertebrate only; truth: alpaca,
                 the panel's only camelid).
  joins<r>_<chain>_<genus>
                 (five and vertebrate) for each species and chain of the
                 database itself: a V allele (sampled with replacement), a
                 few random junction residues and a J allele of the same
                 species, with r% of the V residues substituted as a stand-in
                 for somatic mutation (vertebrate_preset_mining.py's
                 generator); truth: that species. The only reads of rat,
                 rabbit, rhesus, chicken, the fish and the sharks.
  ots_*          OTS paired TCR beta and alpha chains (tcr only): human
                 (Wang et al. 2024) and mouse (Ke et al. 2023, Larrayoz et al.
                 2023), complete pairs in file order.

A call naming k species earns 1/k if one is the truth's. Reported per set for
V and J; GenAIRR sets, which carry their true alleles, also get V and J gene
accuracy (a call naming k genes earns 1/k if one is the true gene). Each run's per-read calls are saved, so ``--compare`` can list the
reads two revisions call differently.

Usage (from repo root):
    python benchmarks/qualitative/species_call_accuracy.py --db five
    python benchmarks/qualitative/species_call_accuracy.py --db vertebrate
    # A/B: run a second checkout's gracer on the same database, then compare
    python benchmarks/qualitative/species_call_accuracy.py --db five \\
        --gracer-src ../gracer-master --label master
    python benchmarks/qualitative/species_call_accuracy.py --db five --compare master current
    # held-out reads: the next 10,000 of each repertoire
    python benchmarks/qualitative/species_call_accuracy.py --db five --offset 5000 --n 10000
    # another backend (the default is gracer's, hmmer)
    python benchmarks/qualitative/species_call_accuracy.py --db five --backend nw --label nw
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from utils import DATA_DIR, DATASETS, ensure_dataset  # noqa: E402
from vertebrate_preset_mining import (  # noqa: E402
    JUNCTION_AA,
    JUNCTION_LENGTHS,
    STANDARD_AA,
    _mutate,
    _scored,
)

RESULTS = HERE / "results" / "species_call"
DATABASES = {
    "five": ["--build-config", str(HERE.parent / "lockfiles" / "species_call_ig.yml")],
    "vertebrate": ["--preset", "vertebrate"],
    "tcr": ["--build-config", str(HERE.parent / "lockfiles" / "species_call_tr.yml")],
}
HUMAN, MOUSE, ALPACA = "Homo sapiens", "Mus musculus", "Vicugna pacos"
GENAIRR = {
    f"genairr_{sp}_{locus}": (DATA_DIR / "genairr" / f"{sp}_{locus}.tsv.gz", truth)
    for sp, truth in (("human", HUMAN), ("mouse", MOUSE))
    for locus in ("igh", "igk", "igl")
}
OAS = {"oas_heavy": HUMAN, "oas_kappa": HUMAN, "oas_lambda": HUMAN}
THERA = {
    "Genetically human": ("thera_human", HUMAN),
    "Humanised": ("thera_humanised", HUMAN),
    "Chimeric": ("thera_chimeric", MOUSE),
    "Murine": ("thera_murine", MOUSE),
}
OTS = {"ots_human": ("ots_paired", HUMAN), "ots_mouse": ("ots_mouse_paired", MOUSE)}
# Substitution rates of the germline joins, and joins per species and chain.
JOIN_RATES = (0.05, 0.15)
JOINS_PER_CHAIN = 100
CAMELIDS = {"Lama glama", "Vicugna pacos", "Camelus dromedarius", "Camelus bactrianus"}


def germline_joins(db_dir: Path, seed: int = 0) -> pd.DataFrame:
    """JOINS_PER_CHAIN mutated V + junction + J joins per species and IG chain
    of the database in ``db_dir``, at each of JOIN_RATES."""
    import random

    germ = json.loads((db_dir / "database.json").read_text())
    rows = []
    for rate in JOIN_RATES:
        rng = random.Random(seed)
        for chain, by_species in sorted(germ["V"].items()):
            if chain not in JUNCTION_LENGTHS:
                continue
            for sp, alleles in sorted(by_species.items()):
                j_alleles = germ["J"].get(chain, {}).get(sp)
                if not j_alleles:
                    continue
                v_names, j_names = sorted(alleles), sorted(j_alleles)
                name = f"joins{round(rate * 100)}_{chain}_{sp.replace(' ', '_')}"
                for _ in range(JOINS_PER_CHAIN):
                    v_part = _scored(alleles[rng.choice(v_names)], lambda col: col <= 105)
                    v_part = _mutate(v_part, rate, rng)
                    j_part = _scored(j_alleles[rng.choice(j_names)], lambda col: col >= 118)
                    lo, hi = JUNCTION_LENGTHS[chain]
                    junction = rng.choices(JUNCTION_AA, k=rng.randint(lo, hi))
                    seq = "".join(aa for _, aa in v_part) + "".join(junction)
                    seq += "".join(aa for _, aa in j_part)
                    if set(seq) <= STANDARD_AA:
                        rows.append({"set": name, "truth": sp, "aa": seq})
    return pd.DataFrame(rows)


def reads(db: str, n: int, offset: int = 0) -> pd.DataFrame:
    """Every set's reads: columns set, truth, aa. ``offset`` skips that many
    rows of each repertoire (GenAIRR, OAS, Greiff), for reads held out from
    the default run; Thera-SAbDab and the VHHs have no more to hold out."""
    skip = range(1, offset + 1)
    frames = []
    if db == "tcr":
        return _tcr_reads(n, offset)
    for name, (path, truth) in GENAIRR.items():
        df = pd.read_csv(
            path, sep="\t", usecols=["sequence_aa", "v_call", "j_call"], skiprows=skip, nrows=n
        )
        frames.append(
            pd.DataFrame(
                {
                    "set": name,
                    "truth": truth,
                    "aa": df.sequence_aa,
                    "true_v": df.v_call.str.split("*").str[0],
                    "true_j": df.j_call.str.split("*").str[0],
                }
            )
        )
    for name, truth in OAS.items():
        if not DATASETS[name].exists():
            ensure_dataset(name)
        df = pd.read_csv(
            DATASETS[name],
            skiprows=[0, *(r + 1 for r in skip)],
            usecols=["sequence_alignment_aa"],
            nrows=n,
        )
        frames.append(pd.DataFrame({"set": name, "truth": truth, "aa": df.iloc[:, 0]}))
    parts = []
    for path in DATASETS["greiff_mouse_heavy"]:
        part = pd.read_csv(path, skiprows=1, usecols=["sequence_alignment_aa"], nrows=offset + n)
        parts.append(part)
        if sum(map(len, parts)) >= offset + n:
            break
    greiff = pd.concat(parts).iloc[offset : offset + n, 0]
    frames.append(pd.DataFrame({"set": "greiff_mouse", "truth": MOUSE, "aa": greiff}))
    thera = pd.read_csv(DATASETS["therasabdab"])
    genetics = "Genetics (Bispecifics delimited with semicolon)"
    for label, (name, truth) in THERA.items():
        rows = thera[thera[genetics] == label]
        for chain in ("HeavySequence", "LightSequence"):
            seqs = rows[chain][rows[chain].str.fullmatch(r"[A-Z]+", na=False)]
            frames.append(pd.DataFrame({"set": name, "truth": truth, "aa": seqs}))
    if db == "vertebrate":
        vhh = pd.read_csv(DATA_DIR / "plabdab_nano_vhh.csv.gz", usecols=["organism", "sequence"])
        vhh = vhh[vhh.organism.isin(CAMELIDS)].head(n)
        frames.append(pd.DataFrame({"set": "vhh", "truth": ALPACA, "aa": vhh.sequence}))
    frames.append(germline_joins(RESULTS / db / "database"))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["aa"])
    return out[out.aa.str.len() > 0].reset_index(drop=True)


def _tcr_reads(n: int, offset: int) -> pd.DataFrame:
    """OTS beta and alpha chains of complete pairs, ``offset`` pairs on, at
    most ``n`` of each per species."""
    cols = ["sequence_alignment_aa_beta", "sequence_alignment_aa_alpha"]
    frames = []
    for name, (dataset, truth) in OTS.items():
        ensure_dataset(dataset)
        pairs = pd.concat(
            [pd.read_csv(p, skiprows=1, usecols=cols) for p in DATASETS[dataset]],
            ignore_index=True,
        ).dropna()
        pairs = pairs.iloc[offset : offset + n]
        for chain in ("beta", "alpha"):
            aa = pairs[f"sequence_alignment_aa_{chain}"]
            frames.append(pd.DataFrame({"set": f"{name}_{chain}", "truth": truth, "aa": aa}))
    out = pd.concat(frames, ignore_index=True)
    return out[out.aa.str.len() > 0].reset_index(drop=True)


def ensure_database(db: str) -> Path:
    db_dir = RESULTS / db / "database"
    if not (db_dir / "database.json").exists():
        env = os.environ | {"GRACER_DB_DIR": str(db_dir)}
        cmd = [sys.executable, "-m", "gracer", "db", "build", *DATABASES[db], "--force"]
        subprocess.run(cmd, env=env, check=True, cwd=REPO_ROOT)
    return db_dir


_WORKER = """
import json, sys
from gracer import number
if __name__ == "__main__":
    seqs, ncpu, backend = json.load(open(sys.argv[1])), int(sys.argv[3]), sys.argv[4]
    out = []
    for r in number(seqs, assign_germline=True, ncpu=ncpu, backend=backend):
        d = r.domains[0] if r.domains else None
        g = lambda k: getattr(d, k, None) if d is not None else None
        out.append({k: g(k) for k in ("v_call", "v_call_species", "j_call", "j_call_species")})
    json.dump(out, open(sys.argv[2], "w"))
"""


def run(
    db: str,
    label: str,
    gracer_src: Path,
    n: int,
    ncpu: int,
    offset: int = 0,
    backend: str = "hmmer",
) -> pd.DataFrame:
    db_dir = ensure_database(db)
    df = reads(db, n, offset)
    work = RESULTS / db / label
    work.mkdir(parents=True, exist_ok=True)
    (work / "seqs.json").write_text(json.dumps(df.aa.tolist()))
    (work / "worker.py").write_text(_WORKER)
    env = os.environ | {"GRACER_DB_DIR": str(db_dir), "PYTHONPATH": str(gracer_src)}
    subprocess.run(
        [sys.executable, str(work / "worker.py"), "seqs.json", "calls.json", str(ncpu), backend],
        env=env,
        check=True,
        cwd=work,
    )
    calls = pd.DataFrame(json.loads((work / "calls.json").read_text()))
    out = pd.concat([df, calls], axis=1)
    out.to_parquet(work / "calls.parquet")
    return out


def credit(truth: str, species: object) -> float:
    """1/k when the call's k distinct species include the truth, else 0."""
    if not isinstance(species, str) or not species:
        return 0.0
    names = set(species.split(","))
    return (truth in names) / len(names)


def gene_credit(truth: object, call: object) -> float:
    """1/k when the call's k distinct genes include the true gene, else 0;
    NaN when the read has no true gene."""
    if not isinstance(truth, str):
        return float("nan")
    if not isinstance(call, str) or not call:
        return 0.0
    genes = {allele.split("*")[0] for allele in call.split(",")}
    return (truth in genes) / len(genes)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(
        v=[credit(t, s) for t, s in zip(df.truth, df.v_call_species)],
        j=[credit(t, s) for t, s in zip(df.truth, df.j_call_species)],
        called=df.v_call.notna(),
    )
    aggs = {"n": ("v", "size"), "v_species": ("v", "mean"), "j_species": ("j", "mean")}
    if "true_v" in df:
        df = df.assign(
            vg=[gene_credit(t, c) for t, c in zip(df.true_v, df.v_call)],
            jg=[gene_credit(t, c) for t, c in zip(df.true_j, df.j_call)],
        )
        aggs |= {"v_gene": ("vg", "mean"), "j_gene": ("jg", "mean")}
    out = df[df.called].groupby("set", sort=False).agg(**aggs)
    pct = [c for c in out.columns if c != "n"]
    out[pct] = out[pct] * 100
    return out.round(2)


def compare(db: str, a: str, b: str) -> None:
    x = pd.read_parquet(RESULTS / db / a / "calls.parquet")
    y = pd.read_parquet(RESULTS / db / b / "calls.parquet")
    both = summary(x).join(summary(y), lsuffix=f"_{a}", rsuffix=f"_{b}")
    print(both.to_string())
    moved = x.v_call_species.fillna("") != y.v_call_species.fillna("")
    print(f"\n{moved.sum()} of {len(x)} reads change V call species ({a} -> {b}):")
    changed = x[moved].assign(**{f"v_{b}": y.v_call[moved], f"species_{b}": y.v_call_species})
    gained = [credit(t, s) for t, s in zip(changed.truth, changed[f"species_{b}"])]
    lost = [credit(t, s) for t, s in zip(changed.truth, changed.v_call_species)]
    changed = changed.assign(
        delta=pd.Series(gained, changed.index) - pd.Series(lost, changed.index)
    )
    print(
        changed.groupby("set")
        .delta.agg(["size", "sum"])
        .rename(columns={"size": "changed", "sum": "net_correct"})
    )
    cols = ["set", "truth", "v_call", "v_call_species", f"v_{b}", f"species_{b}"]
    print(changed[cols].head(60).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--db", choices=list(DATABASES), default="five")
    parser.add_argument("--n", type=int, default=5000, help="reads per set (at most)")
    parser.add_argument(
        "--offset", type=int, default=0, help="skip this many reads per repertoire (held out)"
    )
    parser.add_argument("--ncpu", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--backend", default="hmmer", help="number() backend (hmmer or nw)")
    parser.add_argument("--gracer-src", type=Path, default=REPO_ROOT, help="checkout to run")
    parser.add_argument("--label", default="current", help="name this run's results")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two saved runs")
    args = parser.parse_args()
    if args.compare:
        compare(args.db, *args.compare)
        return
    df = run(
        args.db,
        args.label,
        args.gracer_src.resolve(),
        args.n,
        args.ncpu,
        args.offset,
        args.backend,
    )
    table = summary(df)
    print(table.to_string())
    table.to_csv(RESULTS / args.db / f"summary_{args.label}.csv")


if __name__ == "__main__":
    main()
