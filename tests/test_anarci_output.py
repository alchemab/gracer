"""Regression tests: gracer numbering matches ANARCI reference snapshots.

TCR chains are not compared here — see ``test_other_schemes.py`` for why.
"""

import pytest
from _data import corpus_sequence, load_snapshot

from gracer import number

_MABS = ["pembrolizumab", "adalimumab", "evolocumab", "lecanemab"]


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
@pytest.mark.parametrize("chain", ["vh", "vl"])
@pytest.mark.parametrize("mab", _MABS)
def test_numbering_matches_reference(mab, chain, scheme, backend):
    results = number([corpus_sequence(mab, chain)], scheme=scheme, backend=backend)
    assert len(results) == 1

    reference_domains = load_snapshot(f"{mab}_{chain}", scheme)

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
    """Alextatug VH, a 31-residue CDR3 (18 insertions at positions 111/112),
    must number identically to the pre-computed ANARCI output for both
    backends, as one heavy domain. Before the junction tuning (see
    test_long_cdr3_numbering.py) hmmer's alignment stopped at IMGT 108."""
    (reference,) = load_snapshot("alextatug_vh")

    seq = corpus_sequence("alextatug", "vh")
    results = number([seq], scheme="imgt", backend=backend)
    assert len(results) == 1
    (domain,) = results[0].domains
    assert domain.chain_type == "H"
    assert domain.end == len(seq) - 1
    assert domain.numbering == reference, f"backend={backend}: CDR3 insertion numbering mismatch"
