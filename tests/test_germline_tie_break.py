"""Alleles tied for a V or J call are told apart by their germline codons:
the call keeps those needing the fewest nucleotide changes to give the
read's residues."""

import numpy as np
import pytest

from gracer import number
from gracer.annotation import germline
from gracer.annotation.germline import (
    _CODON_INDEX,
    _NO_CODON,
    _best_germlines,
    _change_cost_table,
    _codon_states,
    _tie_costs,
)


def _cost(state: int, residue: str) -> int:
    return int(_change_cost_table()[state, ord(residue)])


def test_change_costs():
    gtg, tgg = _CODON_INDEX["GTG"], _CODON_INDEX["TGG"]
    assert (_cost(gtg, "V"), _cost(tgg, "W")) == (0, 0)
    assert (_cost(gtg, "M"), _cost(tgg, "M")) == (1, 2)  # ATG
    assert (_cost(gtg, "R"), _cost(tgg, "R")) == (2, 1)  # CGG, AGG
    assert (_cost(gtg, "L"), _cost(tgg, "L")) == (1, 1)  # CTG / TTG
    # A read residue that is no amino acid says nothing.
    assert _cost(gtg, "X") == _cost(gtg, "-") == 0
    # Without a codon: the fewest changes between any codons of the two.
    assert _cost(_NO_CODON + ord("V"), "M") == 1
    assert _cost(_NO_CODON + ord("W"), "W") == 0
    assert _cost(_NO_CODON + ord("-"), "A") == 3


def test_codon_states_place_the_rows_codons_and_a_j_head():
    # A J row starting at IMGT 116 (column 115) with VVF, and a head GVV at
    # IMGT 115-117 whose G (GGT) comes before the row's first codon.
    nt = "AGGTGTGGTCTTC"  # A | GGT GTG GTC TTC
    row = "-" * 115 + "VVF" + "-" * 10
    called = np.frombuffer(("-" * 114 + "GVVF" + "-" * 10).encode(), dtype=np.uint8)
    states = _codon_states(row, nt, called)
    assert [int(states[c]) for c in (114, 115, 116, 117)] == [
        _CODON_INDEX[c] for c in ("GGT", "GTG", "GTC", "TTC")
    ]
    assert states[0] == _NO_CODON + ord("-")
    # No nucleotide germline: every column keeps its residue.
    assert (_codon_states(row, None, called) == _NO_CODON + called).all()


def _states(*codons: str) -> np.ndarray:
    states = np.full((len(codons), 4), _NO_CODON + ord("-"), dtype=np.int16)
    states[:, 0] = [_CODON_INDEX[c] for c in codons]
    return states


_M = np.frombuffer(b"M---", dtype=np.uint8)[None, :]


def test_costs_narrow_a_tie_and_leave_single_calls_alone():
    states = _states("GTG", "TGG", "GTG")
    score = np.array([[5, 5, 4]])
    names = [("sp", "J2*01"), ("sp", "J1*01"), ("sp", "J3*01")]
    cost = _tie_costs(_M, score, states, names)
    # 1 and 2 changes, less the fewest; the third germline is not tied.
    assert cost.tolist() == [[0, 1, 0]]
    ((hit, _, row),) = _best_germlines(_M, np.zeros((3, 4), np.uint8), names, score, cost=cost)
    assert (hit.call, row) == ("J2*01", 0)
    # A single best germline costs nothing.
    assert not _tie_costs(_M, np.array([[5, 4, 4]]), states, names).any()


def test_costs_compare_alleles_within_a_species_only():
    """Alleles tied across species are left for the J call to order."""
    states = _states("GTG", "TGG", "TGG")
    names = [("human", "J1*01"), ("human", "J1*02"), ("alpaca", "J1*01")]
    score = np.array([[5, 5, 5]])
    cost = _tie_costs(_M, score, states, names)
    assert cost.tolist() == [[0, 1, 0]]
    ((hit, _, _),) = _best_germlines(_M, np.zeros((3, 4), np.uint8), names, score, cost=cost)
    assert hit.tied == [("human", "J1*01"), ("alpaca", "J1*01")]


def test_costs_skip_columns_a_tied_germline_does_not_cover():
    """A read residue opposite one germline's gap may be N or D: it counts
    against no germline, or a long J head would win every tie."""
    states = _states("GTG", "TGG")
    states[1, 1] = _CODON_INDEX["AAA"]  # only the second germline covers column 1
    query = np.frombuffer(b"MK--", dtype=np.uint8)[None, :]
    names = [("sp", "J4*01"), ("sp", "J1*01")]
    assert _tie_costs(query, np.array([[5, 5]]), states, names).tolist() == [[0, 1]]


@pytest.mark.parametrize(
    "residue, alleles",
    [
        ("M", {"IGLJ2*01", "IGLJ2A*01", "IGLJ3*01"}),  # GTG: 1 change, TGG: 2
        ("R", {"IGLJ2A*02", "IGLJ2B*01", "IGLJ3*02"}),  # GTG: 2, TGG: 1
        # 1 change from either: the tie stays.
        ("L", {"IGLJ2*01", "IGLJ2A*01", "IGLJ3*01", "IGLJ2A*02", "IGLJ2B*01", "IGLJ3*02"}),
    ],
)
def test_lambda_j_tie_follows_the_codons(residue, alleles):
    """Human IGLJ2/J3 alleles carry V (GTG) or W (TGG) at IMGT 116; a read
    with neither ties them on identity."""
    germline._ensure_loaded()
    js = germline.all_germlines["J"]["L"]["Homo sapiens"]
    assert alleles <= set(js)
    v = (
        "QSALTQPASVSGSPGQSITISCTGTSSDVGGYNYVSWYQQHPGKAPKLMIYEVSNRPSGVSNRFSGSKSGNTASLTISGLQA"
        "EDEADYYCSSYTSSSTL"
    )
    (res,) = number(
        [v + residue + "VFGGGTKLTVL"],
        ncpu=1,
        species=["Homo sapiens"],
        assign_germline=True,
        top_germlines=2,
    )
    d = res.domains[0]
    assert set(d.j_call.split(",")) == alleles
    # The top list still starts with the call.
    assert d.germlines["j_call_top"][0][1] == d.j_call.split(",")[0]
