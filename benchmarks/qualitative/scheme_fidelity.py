"""Per-scheme fidelity comparison of GRACER vs ANARCI on therapeutic mAbs.

Runs each backend (hmmer, nw) against ANARCI reference dumps for five schemes
across 4 mAbs x 2 chains and reports per-position match counts. Regenerates
the Aho JSON dumps if run with --refresh-references, using the same layout as
the existing chothia/kabat/martin dumps in tests/anarci_output.

Existing dumps in tests/anarci_output/ follow two naming conventions:
  * IMGT (default scheme):     {mab}_{chain}_anarci_output.json
  * Non-IMGT schemes:          {mab}_{chain}_{scheme}_anarci_output.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from gracer import run_gracer


REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = REPO_ROOT / "tests"
ANARCI_DIR = TESTS_DIR / "anarci_output"
SEQ_DIR = TESTS_DIR / "test_sequences"

MABS = ["adalimumab", "evolocumab", "lecanemab", "pembrolizumab"]
CHAINS = ["vh", "vl"]
SCHEMES = ["imgt", "chothia", "kabat", "martin", "aho"]


def parse_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    name, parts = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                out[name] = "".join(parts)
            name, parts = line[1:], []
        else:
            parts.append(line.strip())
    if name is not None:
        out[name] = "".join(parts)
    return out


def anarci_dump_path(mab: str, chain: str, scheme: str) -> Path:
    suffix = "" if scheme == "imgt" else f"_{scheme}"
    return ANARCI_DIR / f"{mab}_{chain}{suffix}_anarci_output.json"


def refresh_anarci_dumps(schemes: Iterable[str]) -> None:
    from anarci import anarci

    for mab in MABS:
        seqs = parse_fasta(SEQ_DIR / f"{mab}.fasta")
        for chain in CHAINS:
            for scheme in schemes:
                path = anarci_dump_path(mab, chain, scheme)
                if path.exists():
                    continue
                result = anarci([(chain, seqs[chain])], scheme=scheme, output=False)
                # ANARCI returns (numbered, alignment_details, hit_tables); dump as-is
                path.write_text(json.dumps(result, indent=4, default=list))
                print(f"wrote {path.relative_to(REPO_ROOT)}")


def load_reference(mab: str, chain: str, scheme: str) -> list[tuple[tuple[int, str], str]]:
    """Return the single-domain numbering from the ANARCI dump."""
    data = json.loads(anarci_dump_path(mab, chain, scheme).read_text())
    domains = data[0][0]
    assert len(domains) == 1, f"{mab} {chain} {scheme}: expected 1 domain, got {len(domains)}"
    return [((pos, ins), aa) for (pos, ins), aa in domains[0][0]]


def count_matches(
    gracer_numbering: list[tuple[tuple[int, str], str]],
    ref_numbering: list[tuple[tuple[int, str], str]],
) -> tuple[int, int, int]:
    """Return (matches, gracer_positions, ref_positions) counting non-gap residues.

    A match = same (pos, ins) key AND same residue. Gap residues ('-') are
    ignored on both sides; this counts the number of residues placed at
    identical positions.
    """
    ref_map = {key: aa for key, aa in ref_numbering if aa != "-"}
    g_map = {key: aa for key, aa in gracer_numbering if aa != "-"}
    matches = sum(1 for key, aa in g_map.items() if ref_map.get(key) == aa)
    return matches, len(g_map), len(ref_map)


def evaluate(backends: Iterable[str]) -> list[dict]:
    rows: list[dict] = []
    for mab in MABS:
        seqs = parse_fasta(SEQ_DIR / f"{mab}.fasta")
        for chain in CHAINS:
            for scheme in SCHEMES:
                ref = load_reference(mab, chain, scheme)
                ref_positions = sum(1 for _, aa in ref if aa != "-")
                for backend in backends:
                    result = run_gracer([seqs[chain]], scheme=scheme, backend=backend)
                    domain = result[0].domains[0]
                    matches, g_positions, _ = count_matches(domain.numbering, ref)
                    exact = (
                        [(tuple(k), v) for k, v in domain.numbering]
                        == [(tuple(k), v) for k, v in ref]
                    )
                    rows.append(
                        {
                            "mab": mab,
                            "chain": chain,
                            "scheme": scheme,
                            "backend": backend,
                            "ref_positions": ref_positions,
                            "gracer_positions": g_positions,
                            "matches": matches,
                            "mismatches": g_positions - matches,
                            "exact_string_match": exact,
                        }
                    )
    return rows


def format_markdown(rows: list[dict]) -> str:
    header = (
        "| mAb | Chain | Scheme | Backend | Ref pos | GRACER pos | Matches | Mismatches | Exact |\n"
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: |\n"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['mab']} | {r['chain'].upper()} | {r['scheme']} | {r['backend']} | "
            f"{r['ref_positions']} | {r['gracer_positions']} | {r['matches']} | "
            f"{r['mismatches']} | {'yes' if r['exact_string_match'] else 'no'} |\n"
        )
    return "".join(lines)


def format_summary(rows: list[dict]) -> str:
    from collections import defaultdict

    agg = defaultdict(lambda: [0, 0, 0])  # (matches, ref_positions, n)
    for r in rows:
        key = (r["scheme"], r["backend"])
        agg[key][0] += r["matches"]
        agg[key][1] += r["ref_positions"]
        agg[key][2] += 1

    out = (
        "| Scheme | Backend | n | Total ref pos | Total matches | Per-position agreement |\n"
        "| --- | --- | ---: | ---: | ---: | ---: |\n"
    )
    for (scheme, backend), (m, r, n) in sorted(agg.items()):
        pct = 100.0 * m / r if r else 0.0
        out += f"| {scheme} | {backend} | {n} | {r} | {m} | {pct:.2f}% |\n"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--refresh-references",
        action="store_true",
        help="Generate missing Aho ANARCI dumps then exit.",
    )
    ap.add_argument("--backends", nargs="+", default=["hmmer", "nw"])
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    args = ap.parse_args()

    if args.refresh_references:
        refresh_anarci_dumps(["aho"])
        return

    rows = evaluate(args.backends)
    md = format_markdown(rows) + "\n" + format_summary(rows)
    print(md)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(rows, indent=2))
    if args.md_out is not None:
        args.md_out.write_text(md)


if __name__ == "__main__":
    main()
