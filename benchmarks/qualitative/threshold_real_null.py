"""Real proteins either side of the hmmer score threshold.

``docs/score_threshold_calibration.md`` checks the defaults against residue-
shuffled sequences. This script checks the ``hmmer`` default (80 bits) against
real proteins instead, numbering everything with no threshold and keeping each
protein's best domain score:

  * negatives: the reviewed human proteome (UniProt), split into IG and TR
    genes, the surrogate light chain (VPREB, IGLL) and everything else.
    UniProt names some IG and TCR entries without an IG*/TR*V gene name
    ("Immunoglobulin gamma-1 heavy chain", GN=TRA), so descriptions count too;
  * positives: human chains from PDB structures of HIV-1 broadly neutralising
    antibodies (RCSB full-text search by antibody name), real and heavily
    mutated, binned by gracer's V identity.

The installed database is used (GRACER_DB_DIR or the package's), so run it
against the database whose threshold is in question; the doc's figures are
for the human IG database (``--preset antibody``). Proteins longer than 2,000
residues are never aligned, at any threshold, and are reported as such.

Downloads are cached in benchmarks/data/threshold_null/; both sources change
between releases, so the UniProt release and the PDB entries used are written
beside them. Per-protein scores go to results/threshold_real_null.tsv.

``--simulated`` adds, for contrast, the GenAIRR light chains of
``germline_call_accuracy.py`` (generate them there first) whose species the
database has. Each read is compared with its true germline residue for
residue (GenAIRR adds substitutions only): its amino-acid mutation and
whether the conserved Cys23 and Trp41 are mutated. Its best score, with no
threshold, says whether 80 would miss it. Per-read rows go to
results/threshold_real_null_genairr.tsv.

Usage (from the repository root):
    python benchmarks/qualitative/threshold_real_null.py [--simulated]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

import gracer

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "threshold_null"
OUT = ROOT / "results" / "threshold_real_null.tsv"
THRESHOLD = 80
BNABS = [
    "VRC01", "VRC03", "VRC07", "VRC-PG04", "VRC-CH31", "VRC13", "VRC34", "NIH45-46", "3BNC117",
    "3BNC60", "12A21", "N6", "1-18", "8ANC195", "8ANC131", "IOMA", "CH103", "CH235", "PGT121",
    "PGT122", "PGT124", "PGT128", "PGT130", "PGT135", "10-1074", "BG18", "PG9", "PG16", "PGT145",
    "PGDM1400", "CAP256", "CH01", "PGT151", "35O22", "10E8", "4E10", "2F5", "DH511", "LN01",
    "b12", "2G12", "VRC-PG05", "N49P7", "VRC26",
]  # fmt: skip
AA = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
MUTATION_BINS = [-0.1, 10, 20, 30, 40, 100]
SIMULATED_BINS = [-0.1, 15, 20, 25, 30, 50]
ANCHORS = (23, 41)  # IMGT; Cys104 is kept by GenAIRR's productive-only filter


def _get(url: str, data: bytes | None = None, tries: int = 5) -> bytes:
    headers = {"Content-Type": "application/json"} if data else {}
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                body: bytes = r.read()
                return body
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
    raise AssertionError("unreachable")


def fetch_bnab_chains() -> pd.DataFrame:
    path = DATA / "pdb_hiv_bnab_entities.json"
    if not path.exists():
        entries: dict[str, str] = {}
        for name in BNABS:
            query = {
                "query": {
                    "type": "group",
                    "logical_operator": "and",
                    "nodes": [
                        {
                            "type": "terminal",
                            "service": "full_text",
                            "parameters": {"value": f'"{name}"'},
                        },
                        {
                            "type": "terminal",
                            "service": "full_text",
                            "parameters": {"value": "HIV"},
                        },
                    ],
                },
                "return_type": "entry",
                "request_options": {"paginate": {"start": 0, "rows": 500}},
            }
            body = _get("https://search.rcsb.org/rcsbsearch/v2/query", json.dumps(query).encode())
            for hit in json.loads(body or b"{}").get("result_set", []):
                entries.setdefault(hit["identifier"], name)
            time.sleep(0.3)
        rows = []
        # One FASTA per entry: the batch endpoints' long chunked responses
        # were cut off in transit.
        for entry, name in sorted(entries.items()):
            for block in _get(f"https://www.rcsb.org/fasta/entry/{entry}").decode().split(">")[1:]:
                head, *seq = block.strip().split("\n")
                parts = head.split("|")
                rows.append(
                    {
                        "entry": entry,
                        "query": name,
                        "description": parts[2] if len(parts) > 2 else "",
                        "organism": parts[3] if len(parts) > 3 else "",
                        "seq": "".join(seq),
                    }
                )
            time.sleep(0.1)
        path.write_text(json.dumps(rows))
    rows = json.loads(path.read_text())
    human = {}
    for x in rows:
        if "homo sapiens" in x["organism"].lower() and AA.match(x["seq"]):
            human.setdefault(x["seq"], x)
    return pd.DataFrame(
        {
            "source": "pdb",
            "id": [f"{x['entry']}:{x['query']}" for x in human.values()],
            "gene": "",
            "description": [x["description"] for x in human.values()],
            "category": "HIV-1 bnAb chain",
            "seq": list(human),
        }
    )


def category(gene: str, description: str) -> str:
    if re.match(r"^(IGLL|VPREB)", gene):
        return "surrogate light chain"
    if (
        # IGHV3-23, IGKC, IGHG1, TRBV20-1, TRAC, GN=TRA; not IGHMBP2, IGLON5
        # or TRADD.
        re.match(r"^(IG[HKL]([VJDC]|[MGAE]\d?$)|TR[ABDG]([VJDC](\d|-|$)|$))", gene)
        or re.search(
            r"[Ii]mmunoglobulin (heavy|kappa|lambda) (variable|constant|joining|diversity)"
            r"|T cell receptor (alpha|beta|gamma|delta) (variable|constant|joining)",
            description,
        )
        or (not gene and re.match(r"^Immunoglobulin .*(heavy|light) chain$", description))
    ):
        return "IG or TR gene"
    return "non-antibody"


def fetch_proteome() -> pd.DataFrame:
    path = DATA / "uniprot_human_reviewed.fasta"
    if not path.exists():
        query = urllib.parse.urlencode(
            {"query": "(organism_id:9606) AND (reviewed:true)", "size": 1}
        )
        with urllib.request.urlopen(
            f"https://rest.uniprot.org/uniprotkb/search?{query}", timeout=60
        ) as r:
            (DATA / "uniprot_release.txt").write_text(
                r.headers.get("X-UniProt-Release", "unknown") + "\n"
            )
        query = urllib.parse.urlencode(
            {
                "query": "(organism_id:9606) AND (reviewed:true)",
                "format": "fasta",
                "compressed": "true",
            }
        )
        import gzip

        # Compressed: the plain stream was cut off in transit.
        path.write_bytes(
            gzip.decompress(_get(f"https://rest.uniprot.org/uniprotkb/stream?{query}"))
        )
    records = path.read_text().split("\n>")
    rows = []
    for record in records:
        head, *seq = record.lstrip(">").split("\n")
        gene_match = re.search(r" GN=(\S+)", head)
        gene = gene_match[1] if gene_match else ""
        description = re.sub(r" OS=.*", "", head.split(" ", 1)[1])
        rows.append(
            {
                "source": "uniprot",
                "id": head.split("|")[1],
                "gene": gene,
                "description": description,
                "category": category(gene, description),
                "seq": "".join(seq).replace("U", "C"),
            }
        )
    return pd.DataFrame(rows)


def simulated_light_chains() -> None:
    sys.path.insert(0, str(ROOT))
    import germline_call_accuracy as accuracy

    from gracer.annotation.germline import _ensure_loaded, all_germlines

    _ensure_loaded()
    have = {sp for chain in all_germlines["V"].values() for sp in chain}
    sets = [
        name
        for name, (_, species, _, _) in accuracy.GENAIRR_SETS.items()
        if name[-3:] in ("igk", "igl")
        and species in have
        and (accuracy.GENAIRR_DIR / f"{name}.tsv.gz").exists()
    ]
    if not sets:
        print(
            "\n--simulated: no GenAIRR light-chain set for this database's species; "
            "generate them with germline_call_accuracy.py"
        )
        return
    reads = accuracy.genairr_reads(all_germlines, sets)
    reads = reads[reads.keep].reset_index(drop=True)
    rows = {}
    for chain in all_germlines["V"].values():
        for species, alleles in chain.items():
            for allele, row in alleles.items():
                rows[(species, allele)] = row
    mutation, anchors = [], []
    for species, v_ref, aa in zip(reads.species, reads.v_ref, reads.aa):
        row = rows[(species, v_ref.split(",")[0])]
        germ = row.replace("-", "")
        n = min(len(aa), len(germ))
        mutation.append(100 * sum(a != b for a, b in zip(aa[:n], germ[:n])) / n)
        hit = 0
        for p in ANCHORS:
            k = p - 1 - row[: p - 1].count("-")
            hit += row[p - 1] != "-" and k < n and aa[k] != germ[k]
        anchors.append(hit)
    reads["aa_mutation"], reads["anchors_mutated"] = mutation, anchors
    reads["bits"] = float("nan")
    for species, group in reads.groupby("species", sort=False):
        res = gracer.number(group.aa.tolist(), ncpu=8, species=[species], score_threshold=0)
        best = [max((d.bitscore for d in r.domains), default=float("nan")) for r in res]
        reads.loc[group.index, "bits"] = best
    reads["missed"] = reads.bits.fillna(0) < THRESHOLD
    reads["band"] = pd.cut(reads.aa_mutation, SIMULATED_BINS)
    reads.drop(columns=["nt", "aa"]).to_csv(
        OUT.with_name("threshold_real_null_genairr.tsv"), sep="\t", index=False
    )

    print(
        f"\n== GenAIRR light chains ({', '.join(sets)}): % with best score below {THRESHOLD}, "
        "by amino-acid mutation from the true germline and anchors (Cys23, Trp41) mutated"
    )
    table = reads.groupby(["set", "band", "anchors_mutated"], observed=True).missed.agg(
        ["size", "mean"]
    )
    table["mean"] = (100 * table["mean"]).round(1)
    print(
        table.rename(columns={"size": "reads", "mean": "missed %"})
        .unstack("anchors_mutated")
        .to_string()
    )
    high = reads[(reads.aa_mutation > 30) & (reads.aa_mutation <= 50)]
    print("\n-- best score of reads at 30-50% amino-acid mutation, missed vs passing")
    print(
        high.groupby(["set", "missed"])
        .bits.describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]]
        .round(1)
        .to_string()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--simulated", action="store_true", help="add the GenAIRR light chains for contrast"
    )
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    table = pd.concat([fetch_bnab_chains(), fetch_proteome()], ignore_index=True)
    results = gracer.number(table.seq.tolist(), ncpu=8, score_threshold=0, assign_germline=True)
    best = []
    for r in results:
        d = max(r.domains, key=lambda d: d.bitscore) if r.domains else None
        best.append(
            (d.bitscore, d.chain_type, d.v_call, d.v_call_identity)
            if d
            else (None, None, None, None)
        )
    table[["bits", "chain", "v_call", "v_identity"]] = pd.DataFrame(best, index=table.index)
    table["aligned"] = table.seq.str.len() <= 2000
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.drop(columns="seq").to_csv(OUT, sep="\t", index=False)

    pd.set_option("display.width", 200)
    release = DATA / "uniprot_release.txt"
    print(f"UniProt release {release.read_text().strip() if release.exists() else 'unknown'}")
    uni = table[table.source == "uniprot"]
    print(
        f"\n== Reviewed human proteome ({len(uni):,} proteins; {(~uni.aligned).sum()} over 2,000 residues, never aligned)"
    )
    summary = uni.groupby("category").agg(
        proteins=("bits", "size"),
        with_a_hit=("bits", lambda s: s.notna().sum()),
        max_bits=("bits", "max"),
        at_or_above_threshold=("bits", lambda s: (s >= THRESHOLD).sum()),
    )
    print(summary.round(1).to_string())
    for cat in ("non-antibody", "surrogate light chain"):
        top = uni[uni.category == cat].nlargest(8, "bits")
        print(f"\n-- best-scoring {cat}:")
        print(top[["id", "gene", "description", "bits", "chain"]].round(1).to_string(index=False))
    tcr = uni[(uni.category == "IG or TR gene") & uni.gene.isin(["TRA", "TRB", "TRG", "TRD"])]
    print(
        "\n-- T-cell receptor chains named TRA/TRB/TRG/TRD (V domains scored against the database):"
    )
    print(tcr[["id", "gene", "description", "bits", "chain"]].round(1).to_string(index=False))

    pdb = table[(table.source == "pdb") & table.chain.notna()].copy()
    pdb["v_mutation"] = 100 * (1 - pdb.v_identity)
    pdb["band"] = pd.cut(pdb.v_mutation, MUTATION_BINS)
    for label, chains in (("light", ["K", "L"]), ("heavy", ["H"])):
        sub = pdb[pdb.chain.isin(chains)]
        print(
            f"\n== HIV-1 bnAb {label} chains (unique human PDB sequences) by V amino-acid mutation"
        )
        print(
            sub.groupby("band", observed=True)
            .bits.agg(["size", "min", "median", lambda s: (s < THRESHOLD).sum()])
            .rename(columns={"size": "chains", "<lambda_0>": f"below {THRESHOLD}"})
            .round(1)
            .to_string()
        )
    low = pdb[pdb.bits < THRESHOLD]
    print(
        f"\n-- PDB chains below {THRESHOLD} bits (non-antibody chains of the complexes included):"
    )
    print(low[["id", "description", "chain", "bits", "v_identity"]].round(3).to_string(index=False))
    if args.simulated:
        simulated_light_chains()


if __name__ == "__main__":
    main()
