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
    _NO_READ_CODON,
    _best_germlines,
    _change_cost_table,
    _codon_placement,
    _codon_states,
    _DomainSpec,
    _junction_columns,
    _read_codon_matrix,
    _tie_costs,
)
from gracer.numbering import StateVector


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


# ── Nucleotide input: the read's own codons ───────────────────────────────────


def test_read_codons_split_a_synonymous_tie():
    """GTG and GTC both give V: on residues the alleles tie, on the read's
    codon only the one it carries costs nothing."""
    states = _states("GTG", "GTC")
    query = np.frombuffer(b"V---", dtype=np.uint8)[None, :]
    names = [("sp", "V1*01"), ("sp", "V1*02")]
    score = np.array([[5, 5]])
    read = np.full((1, 4), _NO_READ_CODON, dtype=np.int16)
    read[0, 0] = _CODON_INDEX["GTC"]
    everywhere = np.ones((2, 4), dtype=bool)
    assert _tie_costs(query, score, states, names).tolist() == [[0, 0]]
    assert _tie_costs(query, score, states, names, read, everywhere).tolist() == [[1, 0]]
    # A column off one tied germline's nt_cols (its junction) keeps the
    # residue cost for every tied germline.
    off = everywhere.copy()
    off[0, 0] = False
    assert _tie_costs(query, score, states, names, read, off).tolist() == [[0, 0]]
    # No codon at the column (an N in it): the residue cost.
    read[0, 0] = _NO_READ_CODON
    assert _tie_costs(query, score, states, names, read, everywhere).tolist() == [[0, 0]]


def test_read_codon_matrix_places_codons_by_state():
    sv = StateVector.from_pairs([((1, "m"), 0), ((2, "m"), 1), ((3, "i"), 2), ((3, "m"), 3)])
    spec = _DomainSpec(sv, "VKLA", "H", "", codons="GTCAAGCTNGCC")
    m = _read_codon_matrix([spec, spec._replace(codons="")])
    assert m is not None
    assert m[0, :3].tolist() == [_CODON_INDEX["GTC"], _CODON_INDEX["AAG"], _CODON_INDEX["GCC"]]
    assert (m[0, 3:] == _NO_READ_CODON).all() and (m[1] == _NO_READ_CODON).all()
    # RNA: U reads as T.
    rna = _read_codon_matrix([spec._replace(codons="GUCAAGCUNGCC")])
    assert rna is not None and (rna[0] == m[0]).all()
    # Protein input carries no codons.
    assert _read_codon_matrix([spec._replace(codons="")]) is None


def _synonymous_v_pair() -> tuple[str, str, str]:
    """Two human IGHV alleles with the same residues but a different codon
    where the tie-break reads the read's codons, and the first's nucleotides."""
    germline._ensure_loaded()
    rows = germline.all_germlines["V"]["H"]["Homo sapiens"]
    nts = germline.all_germlines["V_nt"]["H"]["Homo sapiens"]
    by_row: dict[str, list[str]] = {}
    for allele, row in rows.items():
        by_row.setdefault(row, []).append(allele)
    for row, alleles in by_row.items():
        for a, b in zip(alleles, alleles[1:]):
            pa, pb = _codon_placement(row, nts.get(a)), _codon_placement(row, nts.get(b))
            if pa is None or pb is None:
                continue
            junction = set(_junction_columns("V", "H", row, nts[a]))
            codons_a, codons_b = (
                [p[1][p[2] + 3 * j : p[2] + 3 * j + 3] for j in range(len(p[0]))] for p in (pa, pb)
            )
            if (
                any(x != y and c not in junction for c, x, y in zip(pa[0], codons_a, codons_b))
                and pa[2] == pb[2]
            ):
                return a, b, nts[a][pa[2] :]
    pytest.skip("no synonymous IGHV pair in this database")


def test_nucleotide_read_calls_its_own_allele():
    """An unmutated read of one of two alleles that tie on residues is called
    that allele on nucleotide input; its translation ties them."""
    a, b, v_nt = _synonymous_v_pair()
    j_row = germline.all_germlines["J"]["H"]["Homo sapiens"]["IGHJ4*02"]
    j_nt = germline.all_germlines["J_nt"]["H"]["Homo sapiens"]["IGHJ4*02"]
    placed = _codon_placement(j_row, j_nt)
    assert placed is not None
    j_in_frame = j_nt[placed[2] % 3 :]
    v_in_frame = v_nt[: len(v_nt) // 3 * 3]
    read = v_in_frame + "GATCGGTAC" + j_in_frame[: len(j_in_frame) // 3 * 3]
    (nt_res,) = number(
        [read], nucleotide=True, ncpu=1, species=["Homo sapiens"], assign_germline=True
    )
    (aa_res,) = number([nt_res.translation], ncpu=1, species=["Homo sapiens"], assign_germline=True)
    assert {a, b} <= set(aa_res.domains[0].v_call.split(","))
    assert nt_res.domains[0].v_call == a
