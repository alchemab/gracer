"""Regression tests: airrnarci numbering output matches reference JSON snapshots."""

import json
from pathlib import Path

import pytest
from airrnarci import run_airrnarci

TESTS_DIR = Path(__file__).parent
ANARCI_OUTPUT_DIR = TESTS_DIR / "anarci_output"
SEQUENCES_DIR = TESTS_DIR / "test_sequences"


def _parse_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    name, seq_parts = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                sequences[name] = "".join(seq_parts)
            name, seq_parts = line[1:], []
        else:
            seq_parts.append(line.strip())
    if name is not None:
        sequences[name] = "".join(seq_parts)
    return sequences


def _load_reference_numbering(json_path: Path) -> list[list[tuple[tuple[int, str], str]]]:
    """Return list of domains; each domain is a list of ((pos, ins), aa) tuples."""
    data = json.loads(json_path.read_text())
    domains_raw = data[0][0]  # data[0] = sequence entry, data[0][0] = domain list
    result = []
    for domain in domains_raw:
        numbering_raw, _start, _end = domain[0], domain[1], domain[2]
        numbering = [((pos, ins), aa) for (pos, ins), aa in numbering_raw]
        result.append(numbering)
    return result


@pytest.mark.parametrize("backend", ["hmmer", "profile_nw"])
@pytest.mark.parametrize(
    "mab,chain",
    [
        ("pembrolizumab", "vh"),
        ("pembrolizumab", "vl"),
        ("adalimumab", "vh"),
        ("adalimumab", "vl"),
        ("evolocumab", "vh"),
        ("evolocumab", "vl"),
        ("lecanemab", "vh"),
        ("lecanemab", "vl"),
    ],
)
def test_numbering_matches_reference(mab, chain, backend):
    sequences = _parse_fasta(SEQUENCES_DIR / f"{mab}.fasta")
    seq = sequences[chain]

    results = run_airrnarci([seq], scheme="imgt", backend=backend)
    assert len(results) == 1

    reference_domains = _load_reference_numbering(
        ANARCI_OUTPUT_DIR / f"{mab}_{chain}_anarci_output.json"
    )

    assert len(results[0].domains) == len(reference_domains), (
        f"{mab} {chain} backend={backend}: expected {len(reference_domains)} domain(s), "
        f"got {len(results[0].domains)}"
    )

    for domain_idx, (domain, ref_numbering) in enumerate(
        zip(results[0].domains, reference_domains)
    ):
        assert domain.numbering == ref_numbering, (
            f"{mab} {chain} domain {domain_idx} backend={backend}: numbering mismatch"
        )


@pytest.mark.parametrize("backend", ["hmmer", "profile_nw"])
def test_cdr3_insertions_match_reference(backend):
    """VH with a 31-residue CDR3 (18 insertions at positions 111/112) must number
    identically to the pre-computed ANARCI output for both backends."""
    json_path = ANARCI_OUTPUT_DIR / "alextatug_vh_anarci_output.json"
    reference_domains = _load_reference_numbering(json_path)
    assert len(reference_domains) == 1

    # Sequence reconstructed from the ANARCI JSON (non-gap residues in order).
    data = json.loads(json_path.read_text())
    seq = "".join(aa for (_, _ins), aa in data[0][0][0][0] if aa != "-")

    results = run_airrnarci([seq], scheme="imgt", backend=backend)
    assert len(results) == 1
    domain = results[0].domains[0]

    assert domain.numbering == reference_domains[0], (
        f"backend={backend}: CDR3 insertion numbering mismatch"
    )
