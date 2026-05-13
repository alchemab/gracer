"""Regression tests: chothia/kabat/martin schemes and TCR IMGT numbering vs ANARCI snapshots."""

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
    domains_raw = data[0][0]
    result = []
    for domain in domains_raw:
        numbering_raw, _start, _end = domain[0], domain[1], domain[2]
        numbering = [((pos, ins), aa) for (pos, ins), aa in numbering_raw]
        result.append(numbering)
    return result


@pytest.mark.parametrize("backend", ["hmmer", "profile_nw"])
@pytest.mark.parametrize(
    "mab,chain,scheme",
    [
        ("adalimumab",   "vh", "chothia"),
        ("adalimumab",   "vl", "chothia"),
        ("evolocumab",   "vh", "chothia"),
        ("evolocumab",   "vl", "chothia"),
        ("lecanemab",    "vh", "chothia"),
        ("lecanemab",    "vl", "chothia"),
        ("pembrolizumab","vh", "chothia"),
        ("pembrolizumab","vl", "chothia"),
        ("adalimumab",   "vh", "kabat"),
        ("adalimumab",   "vl", "kabat"),
        ("evolocumab",   "vh", "kabat"),
        ("evolocumab",   "vl", "kabat"),
        ("lecanemab",    "vh", "kabat"),
        ("lecanemab",    "vl", "kabat"),
        ("pembrolizumab","vh", "kabat"),
        ("pembrolizumab","vl", "kabat"),
        ("adalimumab",   "vh", "martin"),
        ("adalimumab",   "vl", "martin"),
        ("evolocumab",   "vh", "martin"),
        ("evolocumab",   "vl", "martin"),
        ("lecanemab",    "vh", "martin"),
        ("lecanemab",    "vl", "martin"),
        ("pembrolizumab","vh", "martin"),
        ("pembrolizumab","vl", "martin"),
    ],
)
def test_numbering_matches_reference_other_schemes(mab, chain, scheme, backend):
    sequences = _parse_fasta(SEQUENCES_DIR / f"{mab}.fasta")
    seq = sequences[chain]

    results = run_airrnarci([seq], scheme=scheme, backend=backend)
    assert len(results) == 1

    reference_domains = _load_reference_numbering(
        ANARCI_OUTPUT_DIR / f"{mab}_{chain}_{scheme}_anarci_output.json"
    )

    assert len(results[0].domains) == len(reference_domains), (
        f"{mab} {chain} {scheme} backend={backend}: expected {len(reference_domains)} domain(s), "
        f"got {len(results[0].domains)}"
    )

    for domain_idx, (domain, ref_numbering) in enumerate(
        zip(results[0].domains, reference_domains)
    ):
        assert domain.numbering == ref_numbering, (
            f"{mab} {chain} {scheme} domain {domain_idx} backend={backend}: numbering mismatch"
        )


@pytest.mark.parametrize(
    "tcr_name,expected_chain_type",
    [
        ("tcr_alpha", "A"),
        ("tcr_beta",  "B"),
    ],
)
def test_tcr_chain_type_and_backend_consistency(tcr_name, expected_chain_type):
    """TCR alpha and beta chains must be classified correctly and produce consistent numbering
    across backends.  We do not compare against ANARCI reference because AirrNARCI builds its
    TCR HMMs from IMGT/GENE-DB (not ANARCI's bundled profiles), so CDR3 gap placement may
    differ legitimately."""
    sequences = _parse_fasta(SEQUENCES_DIR / "tcr_1g4.fasta")
    seq = sequences[tcr_name]

    result_hmm = run_airrnarci([seq], scheme="imgt", backend="hmmer")
    result_nw = run_airrnarci([seq], scheme="imgt", backend="profile_nw")

    for backend, result in [("hmmer", result_hmm), ("profile_nw", result_nw)]:
        assert len(result[0].domains) == 1, (
            f"{tcr_name} backend={backend}: expected 1 domain, got {len(result[0].domains)}"
        )
        domain = result[0].domains[0]
        assert domain.chain_type == expected_chain_type, (
            f"{tcr_name} backend={backend}: expected chain_type={expected_chain_type!r}, "
            f"got {domain.chain_type!r}"
        )

    # Both backends must agree on numbering
    assert result_hmm[0].domains[0].numbering == result_nw[0].domains[0].numbering, (
        f"{tcr_name}: hmmer/profile_nw numbering mismatch"
    )
