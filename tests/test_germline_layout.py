"""Germline-guided V layout (numbering.germline_layout): unit tests
on hand-built state vectors, and the genes consensus HMMs misnumber."""

import numpy as np
import pytest

from gracer import number
from gracer.annotation.germline import (
    _DomainSpec,
    _encoding,
    _ensure_loaded,
    _germline_np,
    _match_counts,
    v_layout_alleles,
)
from gracer.numbering import StateVector
from gracer.numbering.germline_layout import transfer_layout

_LETTERS = "ADEFGHIKLMNPQRSTVWY"


def _row(gaps: set[int]) -> np.ndarray:
    """A 128-state germline row filled over 1-104 except *gaps*, Cys at 23
    and 104, nothing past 104."""
    row = np.full(128, ord("-"), dtype=np.uint8)
    for col in range(1, 105):
        if col not in gaps:
            row[col - 1] = ord(_LETTERS[col % len(_LETTERS)])
    row[22] = row[103] = ord("C")
    return row


def _v(row: np.ndarray) -> str:
    return bytes(row[:104][row[:104] != ord("-")]).decode()


_TAIL = "ARDY"  # CDR3 residues after the Cys, on 105-108


def _sv(cols: list[int], offset: int = 0, tail: bool = True) -> StateVector:
    """Residues ``offset, offset + 1, ...`` matched to *cols*, then the tail."""
    pairs = [((c, "m"), offset + k) for k, c in enumerate(cols)]
    if tail:
        n = offset + len(cols)
        pairs += [((105 + k, "m"), n + k) for k in range(len(_TAIL))]
    return StateVector.from_pairs(pairs)


# The germline gaps 50; the consensus layout put the deletion on 47 instead.
_GERMLINE = _row({50})
_SEQ = _v(_GERMLINE) + _TAIL
_TRUE = [c for c in range(1, 105) if c != 50]
_CONSENSUS = [c for c in range(1, 105) if c != 47]


def _states(sv: StateVector) -> dict[int, int]:
    """Residue index -> state for residues on 1-104."""
    return {int(i): int(s) for s, i in zip(sv.state, sv.si) if i >= 0 and s <= 104}


def test_transfer_restores_the_germline_gap():
    imgt = _sv(_CONSENSUS)
    out = transfer_layout(imgt, imgt, _SEQ, [_GERMLINE])
    assert out is not None
    assert _states(out) == dict(enumerate(_TRUE))
    assert (50, "d") in [state for state, _ in out.pairs()]
    # The CDR3 tail rides along untouched.
    assert out.pairs()[-len(_TAIL) :] == _sv(_TRUE).pairs()[-len(_TAIL) :]


def test_layout_already_the_germlines_is_a_no_op():
    imgt = _sv(_TRUE)
    assert transfer_layout(imgt, imgt, _SEQ, [_GERMLINE]) is None


def test_tied_alleles_with_other_layouts_are_a_no_op():
    imgt = _sv(_CONSENSUS)
    other = _row({49})
    assert transfer_layout(imgt, imgt, _SEQ, [_GERMLINE, other]) is None


def test_tied_alleles_with_the_same_layout_agree():
    imgt = _sv(_CONSENSUS)
    assert transfer_layout(imgt, imgt, _SEQ, [_GERMLINE, _GERMLINE.copy()]) is not None


@pytest.mark.parametrize("left_out, applies", [(3, True), (6, False)])
def test_numbers_at_most_four_residues_the_aligner_left_out(left_out, applies):
    # The aligner numbered from the residue on column left_out + 1 on, in the
    # germline's own layout; the transfer would add the residues before it.
    imgt = _sv(_TRUE[left_out:], offset=left_out)
    out = transfer_layout(imgt, imgt, _SEQ, [_GERMLINE])
    assert (out is not None) == applies
    if applies:
        assert out is not None and min(_states(out)) == 0


def test_does_not_claim_residues_of_the_domain_before():
    imgt = _sv(_TRUE[3:], offset=3)
    assert transfer_layout(imgt, imgt, _SEQ, [_GERMLINE], first_free=3) is None


def test_needs_the_cys_at_104():
    imgt = _sv(_CONSENSUS[:-1], tail=False)
    assert transfer_layout(imgt, imgt, _SEQ, [_GERMLINE]) is None


def test_a_real_indel_against_the_germline_keeps_the_aligners_layout():
    # One residue deleted from the read at germline column 30: right-anchored
    # on 104, every residue before it falls out of register.
    seq = _SEQ[:28] + _SEQ[29:]
    cols = [c for c in _TRUE if c != 30]
    imgt = _sv(cols)
    assert transfer_layout(imgt, imgt, seq, [_GERMLINE]) is None


# ── Genes consensus HMMs misnumber ──────────────────────────────────────────


def _row_of(chain: str, species: str, allele: str) -> np.ndarray:
    _ensure_loaded()
    v = _germline_np[("V", chain)]
    return v["matrix"][v["names"].index((species, allele))]


def _germline(allele: str) -> tuple[str, str]:
    gapped = bytes(_row_of("A", "Homo sapiens", allele)[:104]).decode()
    return gapped, gapped.replace("-", "")


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("assign_germline", [False, True])
def test_trav12_1_keeps_its_cdr2(backend, assign_germline):
    # IMGT gaps 66 on TRAV12-1 and nearly every other TRAV fills it; the
    # consensus HMM moved CDR2's last residue into FWR3.
    _, seq = _germline("TRAV12-1*01")
    (d,) = number(
        [seq],
        backend=backend,
        species=["Homo sapiens"],
        restrict={"A"},
        assign_germline=assign_germline,
        ncpu=1,
    )[0].domains
    assert d.cdr2_aa == "VYSSGN"
    assert d.fwr3_aa.startswith("EDG")


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("allele", ["TRAV12-1*01", "TRAV36/DV7*01", "TRAV30*01"])
def test_outlier_germline_numbers_in_its_imgt_gapping(backend, allele):
    gapped, seq = _germline(allele)
    (d,) = number([seq], backend=backend, species=["Homo sapiens"], restrict={"A"}, ncpu=1)[
        0
    ].domains
    got = [(pos, aa) for (pos, ins), aa in d.numbering if aa != "-" and pos <= 104 and ins == " "]
    want = [(col, aa) for col, aa in enumerate(gapped, 1) if aa != "-"]
    assert got == want


def _imgt_spec(seq: str, chain: str):
    from gracer.runner.domains import _imgt_state_vector

    (d,) = number([seq], species=["Homo sapiens"], restrict={chain}, ncpu=1)[0].domains
    sv = _imgt_state_vector(d.numbering, d.start, d.end)
    assert sv is not None
    return _DomainSpec(sv, seq, chain, "", "")


def test_alleles_are_returned_only_where_the_layout_may_differ():
    from _data import VH

    _, trav = _germline("TRAV12-1*01")
    # Numbered (with the fix) in its own allele's layout, the TRAV12-1
    # germline is settled in numpy; forcing it hands back its rows.
    specs = [_imgt_spec(VH, "H"), _imgt_spec(trav, "A")]
    assert v_layout_alleles(specs, [False, False], ["Homo sapiens"]) == [None, None]
    forced = v_layout_alleles(specs, [False, True], ["Homo sapiens"])
    assert forced[0] is None
    assert forced[1] is not None
    assert any(np.array_equal(r, _row_of("A", "Homo sapiens", "TRAV12-1*01")) for r in forced[1])


def test_one_hot_match_counts_equal_the_elementwise_ones():
    _ensure_loaded()
    matrix = _germline_np[("V", "H")]["matrix"]
    rng = np.random.default_rng(0)
    query = matrix[rng.choice(len(matrix), 50)].copy()
    query[rng.random(query.shape) < 0.1] = ord("-")
    query[rng.random(query.shape) < 0.1] = ord("W")
    want = ((matrix[None] == query[:, None]) & (matrix[None] != ord("-"))).sum(axis=2)
    assert np.array_equal(_match_counts(query, _encoding(matrix)), want)


def test_heavy_chain_in_its_layout_is_unchanged():
    from _data import VH

    import gracer.runner.domains as domains

    with_step = number([VH], ncpu=1)[0].domains[0].numbering
    original = domains._apply_germline_layouts
    domains._apply_germline_layouts = lambda *a: None
    try:
        without = number([VH], ncpu=1)[0].domains[0].numbering
    finally:
        domains._apply_germline_layouts = original
    assert list(with_step) == list(without)
