"""Nucleotide reads rank V and J alleles on their own codons."""

import numpy as np

from gracer.annotation.germline import (
    _CODON_INDEX,
    _J_BASE_MATCH,
    _J_BASE_MISMATCH,
    _NO_CODON,
    _NO_READ_CODON,
    _READ_CODON_ROW,
    _V_CHANGE_SCORE,
    _V_GAP_SCORE,
    _V_MATCH_SCORE,
    _V_TAIL,
    _V_TAIL_COLS,
    _codon_states,
    _j_call_scores,
    _query_codes,
    _split_offsets,
    _split_placement,
    _tie_costs,
    _v_score_table,
    _v_tail,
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


def test_j_call_scores_count_bases():
    query = np.full((1, 128), ord("-"), dtype=np.uint8)
    query[0, 117:121] = np.frombuffer(b"WGQG", dtype=np.uint8)
    read = np.full((1, 128), _NO_READ_CODON, dtype=np.int16)
    read[0, 117:121] = [_CODON_INDEX[c] for c in ("TGG", "GGC", "CAG", "GGC")]
    states = np.full((2, 128), _NO_CODON + ord("-"), dtype=np.int16)
    states[:, 117:121] = [_CODON_INDEX[c] for c in ("TGG", "GGC", "CAG", "GGC")]
    states[1, 118] = _CODON_INDEX["GGT"]  # a synonymous change from the read
    scores = _j_call_scores(query, read, states, np.array([True, True]))
    # 12 matching bases; one base off costs a match and a mismatch.
    assert scores.tolist() == [[12 * _J_BASE_MATCH, 11 * _J_BASE_MATCH + _J_BASE_MISMATCH]]
    masked = _j_call_scores(query, read, states, np.array([True, False]))
    assert masked[0, 1] == -1


def test_j_call_scores_keep_a_trimmed_codon_s_surviving_bases():
    """A read whose J is trimmed into IMGT 117 keeps the codon's last base,
    which tells the two alleles apart."""
    query = np.full((1, 128), ord("-"), dtype=np.uint8)
    read = np.full((1, 128), _NO_READ_CODON, dtype=np.int16)
    read[0, 116:118] = [_CODON_INDEX["CCA"], _CODON_INDEX["TTC"]]  # N addition + A, then 118
    states = np.full((2, 128), _NO_CODON + ord("-"), dtype=np.int16)
    states[0, 116:118] = [_CODON_INDEX["GTA"], _CODON_INDEX["TTC"]]
    states[1, 116:118] = [_CODON_INDEX["GTG"], _CODON_INDEX["TTC"]]
    scores = _j_call_scores(query, read, states, np.array([True, True]))
    assert scores[0, 0] > scores[0, 1]


def test_v_tail_takes_the_bases_past_the_row():
    nt = "GAAGTGCAGTGTGCGAGAGACAC"  # E V Q C A R D T, then ...
    row = "-" * 102 + "EVQCAR" + "-" * 20  # last residue at column 107 (IMGT 108)
    col, bases = _v_tail(row, nt)
    assert col == 107
    assert "".join("TCAG"[b] for b in bases if b >= 0) == "GACAC"
    assert (bases[5:] == -1).all()
    # A row that cannot be placed has no tail.
    assert _v_tail("-" * 102 + "WWWWWW" + "-" * 20, nt)[0] == -1


def test_tied_v_alleles_split_on_their_tails():
    """Two V alleles the same through their rows, differing in the second
    base past them: the read's base there keeps one."""
    query = np.frombuffer(b"V---", dtype=np.uint8)[None, :]
    states = np.full((2, 4), _NO_CODON + ord("-"), dtype=np.int16)
    states[:, 0] = _CODON_INDEX["GTG"]
    names = [("sp", "V1*01"), ("sp", "V1*02")]
    score = np.array([[5, 5]])
    first = _V_TAIL_COLS[0]
    read_tails = np.full((1, len(_V_TAIL_COLS), _V_TAIL), -1, dtype=np.int8)
    read_tails[0, 0, :3] = [2, 1, 3]  # ACG
    tail_col = np.array([first, first])
    germ = np.full((2, _V_TAIL), -1, dtype=np.int8)
    germ[0, :3] = [2, 1, 3]  # ACG
    germ[1, :3] = [2, 0, 3]  # ATG
    cost = _tie_costs(query, score, states, names, tails=(read_tails, tail_col, germ))
    # Runs of 3 and 1 bases: the second leaves two more unmatched.
    assert cost.tolist() == [[0, 2]]
    # Past the first difference nothing counts: both stop at once.
    read_tails[0, 0, 0] = 0
    cost = _tie_costs(query, score, states, names, tails=(read_tails, tail_col, germ))
    assert cost.tolist() == [[0, 0]]


def test_a_short_rest_is_placed_where_it_must_sit():
    """Past a codon the row dropped, a rest too short to search for anywhere
    (rat IGHV2-39*01 keeps only YCAT past its extra FR3 S) is placed right
    after the leading run, so the dropped codon is the only one left out."""
    lead = "GAGGTGCAGCTGGTGGAGTCTGGGGGAGGCGCCATGTCG"  # EVQLVESGGGAMS
    row = "EVQLVESGGGAMS" + "YCAT"
    nt = lead + "TCC" + "TACTGTGCCACA"  # the extra S, then YCAT
    offsets = _split_offsets(row, nt)
    assert len(offsets) == len(row)
    assert [offsets[c] for c in range(13, 17)] == [42, 45, 48, 51]
    # Nothing to place right after the run: the rest stays unplaced.
    assert len(_split_offsets(row, lead + "TCC" + "GGGGGGGGGGGG")) == 13
