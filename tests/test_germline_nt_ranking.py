"""Nucleotide reads rank V and J alleles on their own codons."""

import numpy as np

from gracer.annotation.germline import (
    _CODON_INDEX,
    _NO_CODON,
    _NO_READ_CODON,
    _READ_CODON_ROW,
    _V_CHANGE_SCORE,
    _V_GAP_SCORE,
    _V_MATCH_SCORE,
    _codon_states,
    _j_call_scores,
    _query_codes,
    _split_placement,
    _v_score_table,
)


def _score(read_codon: str, state: int) -> int:
    return int(_v_score_table()[_READ_CODON_ROW + _CODON_INDEX[read_codon], state])


def test_read_codon_rows():
    gtg = _CODON_INDEX["GTG"]
    assert _score("GTG", gtg) == _V_MATCH_SCORE
    # A synonymous change counts, as a residue comparison would not.
    assert _score("GTC", gtg) == _V_CHANGE_SCORE
    assert _score("ATC", gtg) == 2 * _V_CHANGE_SCORE
    assert _score("GTG", _NO_CODON + ord("-")) == _V_GAP_SCORE
    # The residue rows are unchanged.
    assert int(_v_score_table()[ord("V"), gtg]) == _V_MATCH_SCORE


def test_query_codes_take_the_read_codon_where_there_is_one():
    query = np.frombuffer(b"VK", dtype=np.uint8)[None, :]
    read = np.array([[_CODON_INDEX["GTC"], _NO_READ_CODON]], dtype=np.int16)
    codes = _query_codes(query, read, slice(0, 2))
    assert codes.tolist() == [[_READ_CODON_ROW + _CODON_INDEX["GTC"], ord("K")]]
    assert _query_codes(query, None, slice(0, 2)).tolist() == [[ord("V"), ord("K")]]


def test_a_frameshifted_germline_is_placed_on_both_sides():
    """A one-base deletion inside the gene: its protein follows neither frame
    whole, so each side is placed in its own frame."""
    head, tail = "GAAGTGCAGCTGGTGCAGTCTGGA", "TCTGATACCGCCATGTATTACTGT"  # EVQLVQSG, SDTAMYYC
    nt = head + "G" + tail  # one extra base before the tail: a frameshift
    row = "EVQLVQSG" + "-" * 4 + "SDTAMYYC"
    placed = _split_placement(row, nt)
    assert [placed[c] for c in range(8)] == [head[3 * i : 3 * i + 3] for i in range(8)]
    assert [placed[c] for c in range(12, 20)] == [tail[3 * i : 3 * i + 3] for i in range(8)]
    called = np.frombuffer(row.encode(), dtype=np.uint8)
    states = _codon_states(row, nt, called)
    assert (states[[*range(8), *range(12, 20)]] < _NO_CODON).all()
    # Runs too short to place by chance stay residues.
    assert _split_placement("EVQ" + "-" * 9 + "SDT", nt) == {}


def test_j_call_scores_mask_other_species():
    query = np.full((1, 128), ord("-"), dtype=np.uint8)
    query[0, 117:121] = np.frombuffer(b"WGQG", dtype=np.uint8)
    read = np.full((1, 128), _NO_READ_CODON, dtype=np.int16)
    read[0, 117:121] = [_CODON_INDEX[c] for c in ("TGG", "GGC", "CAG", "GGC")]
    states = np.full((2, 128), _NO_CODON + ord("-"), dtype=np.int16)
    states[:, 117:121] = [_CODON_INDEX[c] for c in ("TGG", "GGC", "CAG", "GGC")]
    states[1, 118] = _CODON_INDEX["GGT"]  # a synonymous change from the read
    scores = _j_call_scores(query, read, states, np.array([True, True]))
    assert scores.tolist() == [[4 * _V_MATCH_SCORE, 3 * _V_MATCH_SCORE + _V_CHANGE_SCORE]]
    masked = _j_call_scores(query, read, states, np.array([True, False]))
    assert masked[0, 1] == -1
