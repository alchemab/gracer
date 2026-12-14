"""Hash gracer's output for an output-identity check across two revisions.

For each dataset × backend × scheme × filter, numbers a fixed sample and
hashes its canonical rows: per domain the chain, species, start, end, bit
score and e-value (as ``repr(float)``, never rounded: a ×2 e-value change once
hid behind 6-decimal rounding), numbering, V/J/D/C calls and regions. It also
hashes the ``annotate()`` TSV bytes, the final gate. Run it on both revisions
(each from its own editable install) and diff the two JSON files:

    python benchmarks/performance/tools/output_identity.py --out a.json
    python benchmarks/performance/tools/output_identity.py --out b.json
    diff a.json b.json

Datasets cover heavy, kappa, lambda, VHH and TCR (OTS paired) input.
``--datasets tcr_germline`` adds TCR input built from the database's own
germlines (each V, a short junction, a J of its species and chain), for a
database whose species OTS does not cover. A key that differs names the
slice to investigate.

``--numbering-only`` compares numbering alone, for a change meant to move
germline calls but not numbering (the V call also picks the alleles whose
layout the germline-guided V layout copies): per domain the chain, species,
start, end and numbering, and the CDR definitions' FR1-CDR2, as one short
hash per sequence, so a diff counts the sequences that differ. The
``annotate()`` TSV, which carries the calls, is left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from utils import load_sequences

_DATASETS = ("oas_heavy", "oas_kappa", "oas_lambda", "plabdab_nano_vhh", "ots_paired")
_SCHEMES = ("imgt", "kabat", "aho")
# (label, number() keyword arguments) for the filters each slice runs under.
_FILTERS = (("default", {}), ("human", {"species": ["Homo sapiens"]}))
# CDR definitions read under IMGT: each numbers the domains a second time
# under the definition's native scheme (Kabat on Chothia, North on IMGT).
_DEFINITIONS = ("kabat", "north")


def _tcr_germline(n: int) -> list[str]:
    """Up to *n* TCR sequences built from the installed germlines, in a fixed
    order: V (IMGT 1-108, ungapped), ``ASSL``, then J (ungapped)."""
    import json as _json

    from gracer.paths import GERMLINE_JSON

    db = _json.loads(GERMLINE_JSON.read_text())
    seqs = []
    for chain in "ABGD":
        for species, vs in sorted(db["V"].get(chain, {}).items()):
            js = sorted(db["J"].get(chain, {}).get(species, {}).values())
            for i, (_, v) in enumerate(sorted(vs.items())):
                if js:
                    j = js[i % len(js)][108:].replace("-", "")
                    seqs.append(v[:108].replace("-", "") + "ASSL" + j)
    return seqs[:n]


def _domain_row(d) -> tuple:
    return (
        d.chain_type,
        d.species,
        d.start,
        d.end,
        repr(d.bitscore),
        repr(d.evalue),
        list(d.numbering),
        d.v_call,
        d.j_call,
        d.d_call,
        d.c_call,
        repr(d.v_call_identity),
        repr(d.j_call_identity),
        d.cdr3_aa,
        d.fwr4_aa,
        d.junction_aa,
        d.truncation_nterm,
        d.truncation_cterm,
        repr(d.vhh_score),
    )


def _numbering_row(d) -> tuple:
    return (d.chain_type, d.species, d.start, d.end, list(d.numbering))


def _hash(rows) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(repr(row).encode())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=2000, help="sequences per dataset")
    parser.add_argument("--ncpu", type=int, default=4)
    parser.add_argument("--datasets", nargs="+", default=list(_DATASETS))
    parser.add_argument(
        "--filters",
        nargs="+",
        default=[label for label, _ in _FILTERS],
        choices=[label for label, _ in _FILTERS],
        help="species filters to run (leave out 'human' on a database without it)",
    )
    parser.add_argument(
        "--schemes",
        nargs="+",
        default=list(_SCHEMES),
        choices=["imgt", "chothia", "kabat", "martin", "aho"],
        help="numbering schemes to run (default: imgt kabat aho)",
    )
    parser.add_argument(
        "--numbering-only",
        action="store_true",
        help="hash numbering alone, one short hash per sequence (see the module docstring)",
    )
    args = parser.parse_args()
    row_of = _numbering_row if args.numbering_only else _domain_row

    def digest(rows: list) -> str | list[str]:
        if args.numbering_only:
            return [_hash([row])[:12] for row in rows]
        return _hash(rows)

    import gracer

    print(f"gracer from {gracer.__file__}", flush=True)
    out: dict[str, str | list[str]] = {}
    for dataset in args.datasets:
        seqs = (
            _tcr_germline(args.n) if dataset == "tcr_germline" else load_sequences(dataset, args.n)
        )
        for backend in ("hmmer", "nw"):
            for scheme in args.schemes:
                for label, filt in (f for f in _FILTERS if f[0] in args.filters):
                    kw = dict(scheme=scheme, backend=backend, ncpu=args.ncpu, **filt)
                    results = gracer.number(
                        seqs, assign_germline=True, assign_d_gene=True, assign_c_gene=True, **kw
                    )
                    rows = [
                        (
                            i,
                            None if args.numbering_only else r.top_score,
                            r.unnumbered_domains,
                            [row_of(d) for d in r.domains],
                        )
                        for i, r in enumerate(results)
                    ]
                    key = f"{dataset}/{backend}/{scheme}/{label}"
                    out[f"{key}/number"] = digest(rows)
                    if args.numbering_only:
                        print(key, flush=True)
                        continue
                    with tempfile.TemporaryDirectory() as td:
                        path = Path(td) / "out.tsv"
                        gracer.annotate(
                            seqs, str(path), assign_germline=True, annotate_regions=True, **kw
                        )
                        out[f"{key}/annotate_tsv"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    print(key, flush=True)
            for definition in _DEFINITIONS:
                kw = dict(scheme="imgt", backend=backend, ncpu=args.ncpu, cdr_definition=definition)
                results = gracer.number(seqs, assign_germline=True, **kw)
                rows = [
                    (i, [(row_of(d), d.fwr1_aa, d.cdr1_aa, d.cdr2_aa) for d in r.domains])
                    for i, r in enumerate(results)
                ]
                out[f"{dataset}/{backend}/imgt/cdr_{definition}/number"] = digest(rows)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{len(out)} hashes → {args.out}")


if __name__ == "__main__":
    main()
