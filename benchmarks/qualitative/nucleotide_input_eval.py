"""
Nucleotide input on hmmer/nw (``number(nucleotide=True)``): frame choice,
J-tail trim, frameshifts and speed, on OAS/OTS reads that carry IgBLAST's
own translation and junction.

Modes:

``frames``
    Per dataset (held-out human IG, OTS paired TCR, Greiff 2017 mouse heavy):
    whether the best-scoring frame is IgBLAST's (the frame whose translation
    contains IgBLAST's ``sequence_alignment_aa``), the score margin between
    it and the best wrong frame, how many reads each backend numbers and in
    which frame, ``junction_aa`` against the dataset's, and what the J-tail
    trim changes against translating the whole read. Agreement is with
    IgBLAST, not ground truth.
``frameshift``
    Deletes one nucleotide in the codon of IMGT 45 (FR2), 110 (CDR3) or 122
    (FR4) of full-length in-frame 10x heavy chains numbered cleanly, and
    classifies what the deleted read numbers as.
``motif``
    Every V and J germline of the database against the J-tail motif and the
    two shorter ones it replaced: J alleles without a match are not cut (a
    cost in time), V alleles with one can be cut inside the domain.
``speed``
    ``number(nucleotide=True)`` on hmmer and nw against the igblastn backend
    on 20,000 full-length 10x reads, alternating, medians of ``--repeats``.

The database must hold every species and locus a mode reads: human IG and
TR and mouse IGH for ``frames``, human IG for ``frameshift`` and ``speed``.
The paper's ``frames`` and ``frameshift`` results use
``benchmarks/lockfiles/publication.lock.yml``. ``motif`` scans whatever
database is installed, so its counts depend on it: the paper's use
``benchmarks/lockfiles/nucleotide_motif.lock.yml`` (14 species, with human
and mouse TR), and the result records the scanned database's hash and loci.
``speed`` also needs IgBLAST and a database built with it on PATH. Point ``GRACER_DB_DIR`` at a scratch build to
leave the installed one alone. IgBLAST's run time grows with the database,
so time ``speed`` on a human-IG-only build.

Usage (from the repository root):
    python benchmarks/qualitative/nucleotide_input_eval.py frames
    python benchmarks/qualitative/nucleotide_input_eval.py frameshift
    python benchmarks/qualitative/nucleotide_input_eval.py speed
    gracer db build --build-config benchmarks/lockfiles/nucleotide_motif.lock.yml --force  # with GRACER_DB_DIR set
    python benchmarks/qualitative/nucleotide_input_eval.py motif

Each mode prints its tables and writes
benchmarks/qualitative/results/nucleotide_input_<mode>.json.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import DATASETS, ensure_dataset  # noqa: E402

import gracer  # noqa: E402
import gracer.nucleotide as nuc  # noqa: E402
from gracer._parallel import available_cpus  # noqa: E402
from gracer.nucleotide import nt_span, reverse_complement, translate, translate_frames, trim_after_j  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
SUFFIXES = ("_heavy", "_light", "_beta", "_alpha")
# A J motif that never matches: the trim's ablation, every translation whole.
NO_CUT = re.compile("(?!)")

# dataset → (species, reads per file); None reads every row.
FRAME_SETS = {
    "nt_ig_heldout": ("Homo sapiens", 1500),
    "ots_paired": ("Homo sapiens", None),
    "greiff_mouse_heavy": ("Mus musculus", 3000),
}


def load(dataset: str, per_file: int | None) -> pd.DataFrame:
    """read, IgBLAST translation, junction_aa and chain of every record with a
    read and a translation, chains of paired files one after the other."""
    ensure_dataset(dataset)
    paths = DATASETS[dataset]
    frames = []
    for path in [paths] if isinstance(paths, Path) else paths:
        df = pd.read_csv(path, header=1, nrows=per_file, low_memory=False)
        for sfx in [s for s in SUFFIXES if f"sequence{s}" in df] or [""]:
            sub = pd.DataFrame(
                {
                    "read": df[f"sequence{sfx}"],
                    "aa": df[f"sequence_alignment_aa{sfx}"],
                    "junction": df[f"junction_aa{sfx}"],
                    "chain": sfx.strip("_") or "bulk",
                    "file": path.name,
                }
            )
            frames.append(sub.dropna(subset=["read", "aa"]))
    return pd.concat(frames, ignore_index=True)


def igblast_frame(read: str, aa: str) -> int | None:
    """The frame whose translation holds the start of IgBLAST's translation,
    when exactly one does."""
    head = str(aa).replace("-", "")[:15]
    hits = [f for f in range(6) if head in translate(read, f)]
    return hits[0] if len(hits) == 1 else None


def key(res: gracer.SequenceResult) -> tuple | None:
    if not res.domains:
        return None
    return tuple(
        (tuple(d.numbering), d.v_call, d.j_call, d.junction_aa, d.truncation_cterm)
        for d in res.domains
    )


def number_with(motif: re.Pattern[str], reads: list[str], **kw) -> list[gracer.SequenceResult]:
    """``number(nucleotide=True)`` with the J-tail motif swapped, for the
    trim's ablation (frames are chosen in the parent, so the swap holds)."""
    kept = nuc._J_MOTIF
    nuc._J_MOTIF = motif
    try:
        return list(gracer.number(reads, nucleotide=True, **kw))
    finally:
        nuc._J_MOTIF = kept


def frames_mode(args: argparse.Namespace) -> dict:
    from gracer.numbering.profiles import _stack_pssms, best_ungapped_scores, get_filtered_profiles
    from gracer.runner.domains import _DEFAULT_ALLOW

    out = {}
    for dataset, (species, per_file) in FRAME_SETS.items():
        df = load(dataset, per_file)
        reads = df.read.tolist()
        ref = np.array([igblast_frame(r, a) for r, a in zip(reads, df.aa)], dtype=object)
        known = np.array([f is not None for f in ref])
        rf = np.array([f if f is not None else 0 for f in ref])
        stacked = _stack_pssms(get_filtered_profiles([species], _DEFAULT_ALLOW))
        # The chooser's frame score is the whole translation's: a cut is kept
        # only when it scores the same (frame_chooser).
        s = best_ungapped_scores(translate_frames(reads), *stacked, ncpu=args.ncpu).reshape(-1, 6)
        ref_score = s[np.arange(len(s)), rf]
        wrong = s.copy()
        wrong[np.arange(len(s)), rf] = -np.inf
        rec = {
            "species": species,
            "reads": len(reads),
            "by_chain": dict(Counter(df.chain)),
            "igblast_frame_known": int(known.sum()),
            "best_frame_is_igblast": int((s.argmax(1) == rf)[known].sum()),
            "igblast_frame_score_p0_p1_p50": np.percentile(ref_score[known], [0, 1, 50])
            .round(1)
            .tolist(),
            "best_wrong_frame_p50_p99_max": np.percentile(wrong.max(1)[known], [50, 99, 100])
            .round(1)
            .tolist(),
        }
        for backend in ("hmmer", "nw"):
            kw = dict(backend=backend, ncpu=args.ncpu, assign_germline=True, species=[species])
            cut = number_with(nuc._J_MOTIF, reads, **kw)
            whole = number_with(NO_CUT, reads, **kw)
            ann = [bool(r.domains) for r in cut]
            junc = [
                r.domains[0].junction_aa == j
                for r, j in zip(cut, df.junction)
                if r.domains and isinstance(j, str)
            ]
            changed = Counter()
            for a, b in zip(cut, whole):
                if key(a) != key(b):
                    if not (a.domains and b.domains):
                        changed["numbered in one only"] += 1
                    elif a.domains[0].junction_aa != b.domains[0].junction_aa:
                        changed["junction"] += 1
                    elif a.domains[0].truncation_cterm != b.domains[0].truncation_cterm:
                        changed[
                            f"truncation {b.domains[0].truncation_cterm} -> {a.domains[0].truncation_cterm}"
                        ] += 1
                    else:
                        changed["numbering or calls"] += 1
            translations = [r.translation for r in cut if r.domains]
            # The same reads as IgBLAST's own V-J translation, numbered as
            # amino acids: what the nucleotide route is to be compared with.
            aa_route = gracer.number([str(a).replace("-", "") for a in df.aa], **kw)
            junc_aa = [
                r.domains[0].junction_aa == j
                for r, j in zip(aa_route, df.junction)
                if r.domains and isinstance(j, str)
            ]
            rec[backend] = {
                "annotated": sum(ann),
                "numbered_off_igblast_frame": sum(
                    1 for r, f in zip(cut, ref) if r.domains and f is not None and r.frame != f
                ),
                "junction_equal": sum(junc),
                "junction_compared": len(junc),
                "trim_changed_vs_whole": dict(changed),
                "aa_route_junction_equal": sum(junc_aa),
                "aa_route_junction_compared": len(junc_aa),
                "trim_cut_share": round(
                    sum(len(trim_after_j(t)) < len(t) for t in translations)
                    / max(1, len(translations)),
                    4,
                ),
            }
        out[dataset] = rec
        print(f"\n== {dataset} ({species}): {rec['reads']} reads {rec['by_chain']}")
        print(
            f"  best frame = IgBLAST's on {rec['best_frame_is_igblast']}/{rec['igblast_frame_known']}; "
            f"IgBLAST frame score p0/p1/p50 {rec['igblast_frame_score_p0_p1_p50']}, "
            f"best wrong frame p50/p99/max {rec['best_wrong_frame_p50_p99_max']}"
        )
        for backend in ("hmmer", "nw"):
            b = rec[backend]
            print(
                f"  {backend}: annotated {b['annotated']}; off IgBLAST's frame {b['numbered_off_igblast_frame']}; "
                f"junction equal {b['junction_equal']}/{b['junction_compared']} "
                f"(IgBLAST's translation: {b['aa_route_junction_equal']}/{b['aa_route_junction_compared']}); trim cut {b['trim_cut_share']:.1%}, "
                f"changed vs whole {b['trim_changed_vs_whole']}"
            )
    return out


# Earlier J-tail motifs, for the germline scan: the bare W/F-G-x-G, and with
# FWR4's T/S at 122, the first one used.
MOTIFS = {
    "[WF]G.G": re.compile(r"[WF]G.G"),
    "[WF]G.G[TS]": re.compile(r"[WF]G.G[TS]"),
}


def motif_mode(args: argparse.Namespace) -> dict:
    """Every V and J germline of the installed database against each J-tail
    motif: a J without a match is not cut (time only); a V with one can be
    cut inside the domain when the read's own J motif is mutated."""
    import yaml

    from gracer.paths import DB_DIR, GERMLINE_JSON

    db = json.loads(Path(GERMLINE_JSON).read_text())
    motifs = {**MOTIFS, f"{nuc._J_MOTIF.pattern} (used)": nuc._J_MOTIF}
    # The counts depend on which germlines were scanned: record the database.
    info = yaml.safe_load((DB_DIR / "build_info.yml").read_text())
    loci: dict[str, list[str]] = {}
    for row in info.get("contents", []):
        loci.setdefault(row["species"], []).append(row["locus"])
    out: dict = {
        "database": {
            "database_sha256": info.get("database_sha256"),
            "built_at": info.get("built_at"),
            "loci": loci,
        }
    }
    for name, m in motifs.items():
        rec: dict = {}
        for seg in ("J", "V"):
            hits: Counter = Counter()
            totals: Counter = Counter()
            genes: set[str] = set()
            missed: Counter = Counter()
            for chain, by_species in db[seg].items():
                group = "IG" if chain in "HKL" else "TR"
                for species, alleles in by_species.items():
                    for allele, gapped in alleles.items():
                        hit = bool(m.search(gapped.replace("-", "").replace(".", "")))
                        totals[group] += 1
                        hits[group] += hit
                        if hit and seg == "V":
                            genes.add(f"{species} {allele.split('*')[0]}")
                        if not hit and seg == "J":
                            missed[species] += 1
            rec[seg] = {g: [hits[g], totals[g]] for g in sorted(totals)}
            if seg == "V":
                rec["V_genes_matched"] = sorted(genes)
            else:
                rec["J_unmatched_by_species"] = dict(missed.most_common())
        out[name] = rec
        shown = ", ".join(rec["V_genes_matched"][:4])
        print(
            f"  {name:28s} J matched "
            + ", ".join(f"{g} {a}/{b}" for g, (a, b) in rec["J"].items())
            + " | V matched "
            + ", ".join(f"{g} {a}/{b}" for g, (a, b) in rec["V"].items())
            + (f" ({shown}, ...)" if shown else "")
        )
        print(f"  {'':28s} J unmatched by species: {rec['J_unmatched_by_species']}")
    return out


SITES = {"FR2 (IMGT 45)": "45", "CDR3 (IMGT 110)": "110", "FR4 (IMGT 122)": "122"}
# J amino-acid identity under which a call is reported as suspect: no intact
# read of the set falls below it (each site prints how many do).
J_IDENTITY_FLAG = 0.7


def frameshift_mode(args: argparse.Namespace) -> dict:
    df = load("nt_ig_heldout", None)
    df = df[(df.file == "1279053_1_Paired_All.csv.gz") & (df.chain == "heavy")].head(args.n)
    kw = dict(ncpu=args.ncpu, assign_germline=True, species=["Homo sapiens"])
    intact = gracer.number(df.read.tolist(), nucleotide=True, **kw)
    clean = [
        r
        for r in intact
        if len(r.domains) == 1
        and r.domains[0].complete_vdj
        and r.domains[0].junction_aa
        and r.domains[0].productive
        and not r.domains[0].stop_codon
    ]
    out: dict = {"reads": len(df), "clean_in_frame": len(clean)}
    print(
        f"{len(clean)} of {len(df)} heavy-chain reads number cleanly (complete, productive, one domain)"
    )
    for site, pos in SITES.items():
        mutated, base = [], []
        for r in clean:
            d = r.domains[0]
            try:
                i = d.sequence_index(pos)
            except KeyError:
                continue
            if i is None:
                continue
            oriented = reverse_complement(r.sequence) if r.frame >= 3 else r.sequence
            at = nt_span(r.frame, i, i)[0] + 1  # the codon's middle base
            mutated.append(oriented[:at] + oriented[at + 1 :])
            base.append(d)
        res = gracer.number(mutated, nucleotide=True, **kw)
        c = Counter()
        for d0, r in zip(base, res):
            if not r.domains:
                c["unannotated"] += 1
                continue
            d = r.domains[0]
            if d.junction_aa == d0.junction_aa:
                c[
                    "junction intact"
                    + (f", {d.truncation_cterm}" if d.truncation_cterm != "none" else "")
                    + (", stop_codon" if d.stop_codon else "")
                ] += 1
            elif not d.junction_aa:
                c[f"junction lost ({d.truncation_cterm})"] += 1
            elif d.productive and not d.stop_codon:
                # productive misses these; say which other signal catches
                # them (an out-of-frame J matches its germline poorly).
                low_j = (d.j_call_identity or 0) < J_IDENTITY_FLAG
                c[
                    "different junction, productive=T"
                    + (f", {d.truncation_cterm}" if d.truncation_cterm != "none" else "")
                    + (f", J identity < {J_IDENTITY_FLAG}" if low_j else ", J identity ok")
                ] += 1
            else:
                c["different junction, productive=F or stop"] += 1
        j0 = [d.j_call_identity or 0 for d in base]
        out[site] = {
            "reads": len(mutated),
            "intact_j_identity_below_flag": sum(j < J_IDENTITY_FLAG for j in j0),
            **dict(c),
        }
        print(f"\n  {site}: {len(mutated)} reads")
        for k, v in c.most_common():
            print(f"    {v:5d} ({v / len(mutated):5.1%})  {k}")
    return out


def speed_mode(args: argparse.Namespace) -> dict:
    df = load("nt_ig_heldout", None)
    reads = df[df.file == "1279053_1_Paired_All.csv.gz"].read.tolist()[: args.n]
    kw = dict(ncpu=args.ncpu, assign_germline=True, species=["Homo sapiens"])
    arms = {
        "hmmer --nucleotide": lambda: gracer.number(reads, nucleotide=True, backend="hmmer", **kw),
        "nw --nucleotide": lambda: gracer.number(reads, nucleotide=True, backend="nw", **kw),
        "igblastn": lambda: gracer.number(reads, backend="igblastn", **kw),
    }
    for fn in arms.values():  # warm-up: JIT, HMM cache, IgBLAST's database pages
        fn()
    times: dict[str, list[float]] = {k: [] for k in arms}
    for _ in range(args.repeats):
        for name, fn in arms.items():
            t0 = time.perf_counter()
            fn()
            times[name].append(time.perf_counter() - t0)
    out = {"reads": len(reads), "ncpu": args.ncpu}
    print(f"{len(reads)} full-length 10x reads (Jaffe 1279053), ncpu={args.ncpu}")
    for name, ts in times.items():
        m = statistics.median(ts)
        out[name] = {
            "median_s": round(m, 2),
            "reads_per_s": round(len(reads) / m),
            "runs_s": [round(t, 2) for t in ts],
        }
        print(
            f"  {name:20s} median {m:6.2f} s  {len(reads) / m:7.0f} reads/s  runs {out[name]['runs_s']}"
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["frames", "frameshift", "speed", "motif"])
    ap.add_argument("--ncpu", type=int, default=0, help="0 = every core")
    ap.add_argument(
        "--n",
        type=int,
        default=None,
        help="frameshift: heavy chains (2,000); speed: reads (20,000)",
    )
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    args.ncpu = args.ncpu or available_cpus()
    if args.n is None:
        args.n = 2000 if args.mode == "frameshift" else 20000
    modes = {
        "frames": frames_mode,
        "frameshift": frameshift_mode,
        "speed": speed_mode,
        "motif": motif_mode,
    }
    result = modes[args.mode](args)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"nucleotide_input_{args.mode}.json"
    path.write_text(json.dumps({"gracer_version": gracer.__version__, **result}, indent=2) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
