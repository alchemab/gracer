"""How sensitive is the I108→I108 junction boost window to the HMM's training set?

``_JUNCTION_II`` (0.92) was chosen inside a usable window of [0.91, 0.94],
swept on two guard sequences against GENE-DB human heavy. Below the window
Viterbi stops at IMGT 108 and drops J (CDR3 truncation); above it the HMM
misanchors the conserved Cys away from IMGT 104. This script asks whether the
window moves when the HMM is trained on a different germline set, and
measures both failure modes on whole datasets rather than two sequences.

HMM variants (heavy unless noted):

  * ``genedb_full``      GENE-DB human, as the build makes it (*01 V × *01 J)
  * ``genedb_v25/50_sN`` the same with a random 25% / 50% of V genes (seeds N)
  * ``genedb_allele``    every V allele × *01 J, a larger and more redundant set
  * ``ogrdb``            OGRDB human (isolated build)
  * ``mouse``            GENE-DB mouse, the largest IG training set we build
  * ``multi``            every heavy HMM in the cross-species build
                         (cross_species_numbering.py), best hit wins
  * ``alpaca``           GENE-DB alpaca, on bactrian camel VHH reads
  * ``genedb_K/L_*``     human kappa / lambda, full and all-allele

The non-multi variants are rebuilt in memory from ``database.json`` exactly as
``gracer db build`` does (checked bit-for-bit against the production HMMs), so
subsets need no extra builds.

Per (variant, dataset, I→I) the script reports, over sequences with one
accepted domain:

  * ``trunc``  : CDR3 truncation (the ``long_cdr3_failure_rate.py`` criterion:
                 Cys at 104, alignment stops before 123, ≥4 residues left over)
  * ``no_c104``: residue at IMGT 104 is not C (misanchoring, plus a small
                 constant floor of genuinely mutated or truncated reads)
  * ``sv_changed``  : raw state vector differs from the same variant at 0.92
  * ``imgt_changed``: final IMGT numbering (after the CDR3-tail extension and
                      the scheme's own CDR insertion placement) differs from
                      0.92 — what a user would actually see change

Usage (from repo root):
    python benchmarks/qualitative/junction_ii_sensitivity.py
    python benchmarks/qualitative/junction_ii_sensitivity.py --n 5000 --variants genedb_full ogrdb

JII_CROSS_SPECIES_DB and JII_OGRDB_DB, if set, point the ``multi`` and ``ogrdb``
variants at prebuilt database directories (any ``GRACER_DB_DIR``) instead of the
isolated package copies.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pyhmmer
from pyhmmer.easel import Alphabet, TextMSA, TextSequence
from pyhmmer.plan7 import Background, Builder, HMMFile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gracer.annotation.germline import j_cdr3_end_motifs  # noqa: E402
from gracer.numbering import hmm as hmm_mod  # noqa: E402
from gracer.numbering.cdr3_tail import extend_cdr3_to_j_motif  # noqa: E402
from gracer.numbering.schemes import number_imgt  # noqa: E402
from gracer.paths import DB_DIR  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
WORKDIR = RESULTS_DIR / "junction_ii"
CROSS_SPECIES_DB = Path(
    os.environ.get(
        "JII_CROSS_SPECIES_DB",
        RESULTS_DIR / "cross_species" / "pkg" / "gracer" / "build_database" / "database",
    )
)

II_GRID: list[float | None] = [
    None,
    0.80,
    0.85,
    0.88,
    0.90,
    0.91,
    0.92,
    0.93,
    0.94,
    0.95,
    0.96,
    0.97,
    0.98,
    0.99,
]
_ORIGINAL_IG_CHAINS = hmm_mod._IG_CHAINS

# Guard sequences from tests/test_long_cdr3_numbering.py.
GUARDS = {
    "cys_misanchor": (
        "VASVKVSCKASGYTFTSYDINWVRQATGQGLEWMGWMNPNSGNTGYAQKFQGRVTMTNMDPVDTATYYC"
        "ARIRDYESSPYYFNVELWYFDYWGQGTLVTVSS"
    ),
    "synthetic_63aa_cdr3": (
        "QVQLVQSGAEVKKPGATVKISCKASGYNFTKYWMHWVQQAPGKGLEWMGYINIGNGGTKFSQKFQGRV"
        "TMTTNTSISTAYMELSSLRSEDTAVYY"
        "CARGHYADSSGWYGHYADSSGWYGHYADSSGWYGHYADSSGWYGHYADSSGWYGHYADSSGWYGMDV"
        "WGQGTTVTVSS"
    ),
}


# ── HMM construction ─────────────────────────────────────────────────────────


def _msa(db: dict, chain: str, species: str, v_keep=None, all_v_alleles=False) -> TextMSA:
    """The build's training alignment (format_alignments): each V (108 IMGT
    columns) concatenated with each J (last 14 residues, right-justified)."""
    jl = 19 if chain in "KLB" else 20
    seqs = []
    for va, vs in db["V"][chain][species].items():
        if not all_v_alleles and va.split("*")[-1] != "01":
            continue
        if v_keep is not None and va.split("*")[0] not in v_keep:
            continue
        v = vs.replace(".", "-")[:108].ljust(108, "-")
        if v[103] != "C" or v[22] != "C":
            continue
        for ja, js in db["J"][chain][species].items():
            if ja.split("*")[-1] != "01":
                continue
            j = js.replace("-", "").replace(".", "")[-14:].rjust(jl, "-")
            seqs.append(TextSequence(name=f"{va}_{ja}", sequence=v + j))
    msa = TextMSA(name=f"{species.replace(' ', '_')}_{chain}".encode(), sequences=seqs)
    msa.reference = "x" * (108 + jl)
    return msa


def _build(msa: TextMSA) -> pyhmmer.plan7.HMM:
    a = Alphabet.amino()
    hmm, _, _ = Builder(a, architecture="hand").build_msa(msa.digitize(a), Background(a))
    hmm.creation_time = None
    hmm.command_line = None
    return hmm


def _load_hmms(db_dir: Path, chains: str) -> list[pyhmmer.plan7.HMM]:
    with HMMFile(db_dir / "hmms" / "germline.hmm") as f:
        return [h for h in f if h.name.rsplit("_", 1)[1] in chains]


def _ogrdb_db() -> Path:
    from cross_species_numbering import build_isolated

    if "JII_OGRDB_DB" in os.environ:
        return Path(os.environ["JII_OGRDB_DB"])
    db = WORKDIR / "ogrdb" / "pkg" / "gracer" / "build_database" / "database"
    if not (db / "hmms" / "germline.hmm").exists():
        db = build_isolated(
            WORKDIR / "ogrdb",
            {
                "schema_version": 1,
                "filters": {"exclude_pseudogenes": True, "exclude_partial": "5prime"},
                "gene_db": {"enabled": False, "species": []},
                "ogrdb": {
                    "enabled": True,
                    "version": "latest",
                    "species": [{"label": "Homo sapiens"}],
                },
            },
        )
    return db


def variants(selected: list[str] | None) -> dict[str, tuple[str, list]]:
    """name -> (dataset group, list of HMMs). Built lazily per name."""
    db = json.loads((DB_DIR / "database.json").read_text())
    hs = "Homo sapiens"
    v_genes = sorted({a.split("*")[0] for a in db["V"]["H"][hs] if a.endswith("*01")})

    def subset(frac: float, seed: int):
        k = max(1, round(frac * len(v_genes)))
        return set(random.Random(seed).sample(v_genes, k))

    spec = {
        "genedb_full": ("heavy", lambda: [_build(_msa(db, "H", hs))]),
        "genedb_allele": ("heavy", lambda: [_build(_msa(db, "H", hs, all_v_alleles=True))]),
        **{
            f"genedb_v{int(f * 100)}_s{s}": (
                "heavy",
                (lambda f=f, s=s: [_build(_msa(db, "H", hs, v_keep=subset(f, s)))]),
            )
            for f in (0.25, 0.5)
            for s in (1, 2, 3)
        },
        "ogrdb": ("heavy", lambda: _load_hmms(_ogrdb_db(), "H")),
        "mouse": ("heavy", lambda: [_build(_msa(db, "H", "Mus musculus"))]),
        "multi": ("heavy", lambda: _load_hmms(CROSS_SPECIES_DB, "H")),
        "alpaca": ("camelid", lambda: [_build(_msa(db, "H", "Vicugna pacos"))]),
        "genedb_K_full": ("kappa", lambda: [_build(_msa(db, "K", hs))]),
        "genedb_K_allele": ("kappa", lambda: [_build(_msa(db, "K", hs, all_v_alleles=True))]),
        "genedb_L_full": ("lambda", lambda: [_build(_msa(db, "L", hs))]),
        "genedb_L_allele": ("lambda", lambda: [_build(_msa(db, "L", hs, all_v_alleles=True))]),
    }
    return {k: v for k, v in spec.items() if not selected or k in selected}


# ── Data ─────────────────────────────────────────────────────────────────────

DATASET_GROUPS = {
    "heavy": [("oas_heavy", "H"), ("hiv_bulk_heavy", "H"), ("paired_heavy", "H")],
    "camelid": [("oas_camelid_heavy", "H")],
    "kappa": [("oas_kappa", "K")],
    "lambda": [("oas_lambda", "L")],
}


@functools.cache
def _load(name: str, n: int) -> list[str]:
    from utils import DATASETS, ensure_dataset, load_sequences

    if name == "paired_heavy":
        ensure_dataset("paired")
        df = pd.read_csv(DATASETS["paired"], skiprows=1, usecols=["sequence_alignment_aa_heavy"])
        seqs = df["sequence_alignment_aa_heavy"].dropna().tolist()
    else:
        seqs = load_sequences(name)
    out = []
    for s in dict.fromkeys(seqs):
        if 80 <= len(s) <= 250 and "X" not in s and "*" not in s:
            out.append(s)
            if len(out) >= n:
                break
    return out


# ── Sweep ────────────────────────────────────────────────────────────────────


def _apply_ii(ii: float | None) -> None:
    hmm_mod._hmm_cache.clear()
    hmm_mod._IG_CHAINS = frozenset() if ii is None else _ORIGINAL_IG_CHAINS
    if ii is not None:
        hmm_mod._JUNCTION_II = ii
        hmm_mod._JUNCTION_IM = 1.0 - ii


def _imgt(sv, seq: str, desc: dict) -> tuple:
    """Final IMGT numbering as the runner produces it on the hmmer path:
    heavy CDR3 tails are re-laid to the J motif, then the IMGT scheme runs."""
    if desc["chain_type"] == "H":
        ext = extend_cdr3_to_j_motif(sv, seq, j_cdr3_end_motifs("H", desc["species"]))
        if ext is not None:
            sv = ext
    numbering, start, _end = number_imgt(sv, seq)
    return (start, tuple((pos, ins) for (pos, ins), aa in numbering if aa != "-"))


def _score(seqs: list[str], chain: str, ncpu: int):
    """Per-sequence (state-vector key, IMGT key, trunc, no_c104), or None if
    not exactly one domain."""
    results = hmm_mod.run_hmmer(
        [(f"s{i}", s) for i, s in enumerate(seqs)],
        ncpu=ncpu,
        score_threshold=80,
        hmmer_species=None,
        restrict=frozenset({chain}),
    )
    out = []
    for seq, (_hits, svs, tops, _top) in zip(seqs, results):
        if len(svs) != 1:
            out.append(None)
            continue
        sv = svs[0]
        pairs = sv.pairs()
        max_match = max((p for (p, k), _ in pairs if k == "m"), default=0)
        c104 = next(
            (seq[i] for (p, k), i in pairs if p == 104 and k == "m" and i is not None), None
        )
        trunc = max_match < 123 and c104 == "C" and len(seq) - int(tops[0]["query_end"]) >= 4
        out.append((tuple(pairs), _imgt(sv, seq, tops[0]), trunc, c104 != "C"))
    return out


def sweep(name: str, group: str, hmms: list, n: int, ncpu: int, tmp: Path) -> list[dict]:
    hmm_dir = tmp / name
    hmm_dir.mkdir(parents=True, exist_ok=True)
    with open(hmm_dir / "germline.hmm", "wb") as fh:
        for h in hmms:
            h.write(fh)
    hmm_mod.HMM_DIR = hmm_dir
    nseq = sum(h.nseq for h in hmms)
    rows = []
    for ds, chain in DATASET_GROUPS[group]:
        seqs = _load(ds, n)
        runs = {}
        for ii in II_GRID:
            _apply_ii(ii)
            runs[ii] = _score(seqs, chain, ncpu)
        ref = runs[0.92]
        for ii, res in runs.items():
            ok = [r for r in res if r is not None]
            m = len(ok)

            def changed(k: int) -> int:
                return sum(
                    1
                    for a, b in zip(res, ref)
                    if (a is None) != (b is None) or (a and b and a[k] != b[k])
                )

            row = {
                "variant": name,
                "dataset": ds,
                "train_seqs": nseq,
                "ii": "baseline" if ii is None else ii,
                "n": len(seqs),
                "one_domain": m,
                "trunc": sum(r[2] for r in ok),
                "no_c104": sum(r[3] for r in ok),
                "sv_changed": changed(0),
                "imgt_changed": changed(1),
            }
            if chain == "H":
                for g, gseq in GUARDS.items():
                    _apply_ii(ii)
                    r = _score([gseq], "H", 1)[0]
                    row[g] = (
                        "none" if r is None else ("trunc" if r[2] else "no_c104" if r[3] else "ok")
                    )
            rows.append(row)
        _print(rows[-len(II_GRID) :])
    return rows


def _print(rows: list[dict]) -> None:
    r0 = rows[0]
    print(f"\n{r0['variant']} on {r0['dataset']} (train seqs {r0['train_seqs']}, n={r0['n']})")
    df = pd.DataFrame(rows)
    keep = ["ii", "one_domain", "trunc", "no_c104", "sv_changed", "imgt_changed"]
    keep += [g for g in GUARDS if g in df]
    print(df[keep].to_string(index=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=20_000, help="sequences per dataset")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--ncpu", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--outfile", type=Path, default=RESULTS_DIR / "junction_ii_sensitivity.tsv")
    args = ap.parse_args()

    WORKDIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(dir=WORKDIR) as tmp:
        for name, (group, make) in variants(args.variants).items():
            rows += sweep(name, group, make(), args.n, args.ncpu, Path(tmp))
            pd.DataFrame(rows).to_csv(args.outfile, sep="\t", index=False)
    print(f"\nWrote {args.outfile}")


if __name__ == "__main__":
    main()
