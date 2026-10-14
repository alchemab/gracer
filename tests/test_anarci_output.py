"""Regression tests: gracer numbering matches ANARCI reference snapshots.

TCR chains are not compared here — see ``test_other_schemes.py`` for why.
"""

import pytest
from _data import ANARCI_OUTPUT_DIR, corpus_sequence, load_reference_numbering

from gracer import number

_MABS = ["pembrolizumab", "adalimumab", "evolocumab", "lecanemab"]


def _snapshot(mab: str, chain: str, scheme: str):
    # IMGT snapshots predate the per-scheme ones and carry no scheme suffix.
    suffix = "" if scheme == "imgt" else f"_{scheme}"
    return ANARCI_OUTPUT_DIR / f"{mab}_{chain}{suffix}_anarci_output.json"


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
@pytest.mark.parametrize("chain", ["vh", "vl"])
@pytest.mark.parametrize("mab", _MABS)
def test_numbering_matches_reference(mab, chain, scheme, backend):
    results = number([corpus_sequence(mab, chain)], scheme=scheme, backend=backend)
    assert len(results) == 1

    reference_domains = load_reference_numbering(_snapshot(mab, chain, scheme))

    assert len(results[0].domains) == len(reference_domains), (
        f"{mab} {chain} {scheme} backend={backend}: expected "
        f"{len(reference_domains)} domain(s), got {len(results[0].domains)}"
    )
    for domain_idx, (domain, ref_numbering) in enumerate(
        zip(results[0].domains, reference_domains)
    ):
        assert domain.numbering == ref_numbering, (
            f"{mab} {chain} {scheme} domain {domain_idx} backend={backend}: numbering mismatch"
        )


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_cdr3_insertions_match_reference(backend):
    """VH with a 31-residue CDR3 (18 insertions at positions 111/112) must number
    identically to the pre-computed ANARCI output for both backends."""
    reference_domains = load_reference_numbering(
        ANARCI_OUTPUT_DIR / "alextatug_vh_anarci_output.json"
    )
    assert len(reference_domains) == 1

    results = number([corpus_sequence("alextatug", "vh")], scheme="imgt", backend=backend)
    assert len(results) == 1
    assert results[0].domains[0].numbering == reference_domains[0], (
        f"backend={backend}: CDR3 insertion numbering mismatch"
    )
