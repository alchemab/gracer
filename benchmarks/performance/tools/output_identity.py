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

Datasets cover heavy (oas_heavy), kappa and lambda (paired), VHH
(plabdab_nano_vhh) and TCR input. No TCR repertoire downloads at present, so
``tcr_germline`` is built from the database's own TCR germlines: each V, a
short junction, and each J of the same species and chain. A key that differs
names the slice to investigate.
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

_DATASETS = ("oas_heavy", "paired", "plabdab_nano_vhh", "tcr_germline")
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
    args = parser.parse_args()

    import gracer

    out: dict[str, str] = {}
    for dataset in args.datasets:
        seqs = (
            _tcr_germline(args.n) if dataset == "tcr_germline" else load_sequences(dataset, args.n)
        )
        for backend in ("hmmer", "nw"):
            for scheme in _SCHEMES:
                for label, filt in (f for f in _FILTERS if f[0] in args.filters):
                    kw = dict(scheme=scheme, backend=backend, ncpu=args.ncpu, **filt)
                    results = gracer.number(
                        seqs, assign_germline=True, assign_d_gene=True, assign_c_gene=True, **kw
                    )
                    rows = [
                        (i, r.top_score, r.unnumbered_domains, [_domain_row(d) for d in r.domains])
                        for i, r in enumerate(results)
                    ]
                    key = f"{dataset}/{backend}/{scheme}/{label}"
                    out[f"{key}/number"] = _hash(rows)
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
                    (i, [(_domain_row(d), d.fwr1_aa, d.cdr1_aa, d.cdr2_aa) for d in r.domains])
                    for i, r in enumerate(results)
                ]
                out[f"{dataset}/{backend}/imgt/cdr_{definition}/number"] = _hash(rows)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{len(out)} hashes → {args.out}")


if __name__ == "__main__":
    main()
