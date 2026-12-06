"""The V call score (BLOSUM62 over the best stretch of IMGT 1-108), and the J
call's rows."""

import numpy as np
import pytest

from gracer import number
from gracer.annotation import germline
from gracer.annotation.blosum62 import LETTERS, blosum62
from gracer.annotation.germline import _top_germlines, _v_call_scores, _v_score_table


def test_blosum62_is_biopythons():
    from Bio.Align import substitution_matrices

    b62 = substitution_matrices.load("BLOSUM62")
    assert LETTERS == str(b62.alphabet)
    m = blosum62()
    code, table = _v_score_table()
    for i, a in enumerate(LETTERS):
        for j, b in enumerate(LETTERS):
            assert m[i, j] == table[code[ord(a)], code[ord(b)]] == int(b62[a][b])


def test_v_score_table_gap_and_unknown_letters():
    code, table = _v_score_table()
    gap = code[ord("-")]
    assert table[gap, gap] == 0
    assert table[gap, code[ord("A")]] == table[code[ord("A")], gap] == germline._V_GAP_SCORE
    # Anything else counts as X.
    assert code[ord("J")] == code[ord("X")]


def _brute_force(query, matrix):
    """Best-stretch score of every query row against every germline."""
    code, table = _v_score_table()
    q = code[query[:, : germline._V_SCORE_COLS]]
    g = code[matrix[:, : germline._V_SCORE_COLS]]
    s = table[q[:, None, :], g[None, :, :]].astype(np.int32)
    run = np.zeros(s.shape[:2], dtype=np.int32)
    best = run.copy()
    for col in range(s.shape[2]):
        run = np.maximum(run + s[:, :, col], 0)
        best = np.maximum(best, run)
    return best


@pytest.fixture(scope="module")
def human_vh():
    germline._ensure_loaded()
    v = germline._germline_np[("V", "H")]
    rows = germline._species_rows(("V", "H"), ["Homo sapiens"])
    return v["matrix"][rows], [v["names"][i] for i in rows]


def _mutated_queries(matrix, n=300, seed=0):
    """Germline rows with up to 30% of residues substituted, some gapped or
    truncated at either end."""
    rng = np.random.default_rng(seed)
    letters = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", dtype=np.uint8)
    out = matrix[rng.integers(0, len(matrix), n)].copy()
    for row, rate in zip(out, rng.uniform(0, 0.3, n)):
        filled = np.flatnonzero(row != ord("-"))
        hit = filled[rng.random(len(filled)) < rate]
        row[hit] = rng.choice(letters, len(hit))
        row[: rng.integers(0, 20)] = ord("-")
        row[germline._V_SCORE_COLS - rng.integers(0, 10) :] = ord("-")
    return out


def test_pruned_scores_equal_a_full_scan(human_vh):
    matrix, names = human_vh
    query = _mutated_queries(matrix)
    full = _brute_force(query, matrix)
    got = _v_call_scores(query, matrix, names)
    for k in range(len(query)):
        best = full[k].max()
        assert got[k].max() == best
        np.testing.assert_array_equal(
            np.flatnonzero(got[k] == best), np.flatnonzero(full[k] == best)
        )
        # Every germline left unscored could not have won.
        assert (full[k][got[k] < 0] < best).all()


def test_pruned_scores_give_the_full_scans_top_genes(human_vh):
    matrix, names = human_vh
    query = _mutated_queries(matrix, seed=1)
    full = _brute_force(query, matrix)
    got = _v_call_scores(query, matrix, names, n_genes=4)
    assert _top_germlines(got, names, 4) == _top_germlines(full, names, 4)


# IGHV3-23*01, then a CDR3 ending GWYFEH and IGHJ1/J4/J5's shared FWR4: an
# IGHJ1 read (head AEYFQH) whose AE was trimmed and Q mutated to E. Scored
# with its head, IGHJ1 lost IMGT 112-113 to the N residues GW, which count
# for nothing against IGHJ4's shorter head YFDY, and the call was IGHJ4.
_VH_TRIMMED_IGHJ1 = (
    "EVQLLESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
    "DRGYSSGWYFEHWGQGTLVTVSS"
)


def test_a_trimmed_j_head_does_not_count_against_its_gene():
    d = number([_VH_TRIMMED_IGHJ1], ncpu=1, species=["Homo sapiens"], assign_germline=True)
    j_call = d[0].domains[0].j_call
    assert {a.split("*")[0] for a in j_call.split(",")} == {"IGHJ1"}
