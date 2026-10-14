"""encode_positions: the fixed-width ML encoding of numbered position columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _data import VH, VL

import gracer
from gracer import number
from gracer.output.encoding import ALPHABET, GAP, OTHER, UNOBSERVED


def _frame(rows: list[dict[str, str]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"sequence_id": [str(i) for i in range(len(rows))]}
        | {c: [r.get(c, np.nan) for r in rows] for c in columns}
    )


def _decode(codes: np.ndarray) -> list[str]:
    symbols = ALPHABET + "X."
    return ["".join(symbols[c] for c in row) for row in codes]


def test_indices_cover_residue_gap_other_and_unobserved():
    df = _frame(
        [{"2": "Q", "3": "-", "4": "X"}, {}],
        ["1", "2", "3", "4", "5"],
    )
    codes, positions = gracer.encode_positions(df, encoding="index")
    assert positions == ["1", "2", "3", "4", "5"]
    assert codes.dtype == np.uint8
    assert _decode(codes) == [".Q-X.", "....."]
    assert codes[0, 3] == OTHER and codes[1, 0] == UNOBSERVED


def test_one_hot_matches_indices():
    df = _frame([{"1": "A", "2": "-", "3": "X"}], ["1", "2", "3"])
    one_hot, _ = gracer.encode_positions(df)
    assert one_hot.shape == (1, 3, len(ALPHABET)) and one_hot.dtype == bool
    assert one_hot[0, 0, ALPHABET.index("A")] and one_hot[0, 0].sum() == 1
    assert one_hot[0, 1, GAP] and one_hot[0, 1].sum() == 1
    assert not one_hot[0, 2].any()  # non-standard residue: all channels off


def test_blosum62_rows_gap_channel_and_zeros():
    from Bio.Align import substitution_matrices

    blosum = substitution_matrices.load("BLOSUM62")
    df = _frame([{"1": "W", "2": "-", "3": "X"}], ["1", "2", "3", "4"])
    out, _ = gracer.encode_positions(df, encoding="blosum62")
    assert out.shape == (1, 4, len(ALPHABET)) and out.dtype == np.int8
    assert out[0, 0, :GAP].tolist() == [blosum["W"][b] for b in ALPHABET[:GAP]]
    assert out[0, 0, GAP] == 0 and out[0, 0, ALPHABET.index("W")] == 11
    assert out[0, 1].tolist() == [0] * GAP + [1]
    assert not out[0, 2].any() and not out[0, 3].any()  # X, then not reached


def test_missing_column_is_a_gap_only_inside_the_covered_stretch():
    """A test set without a training column (gracer writes none for a
    gap-only position) must encode it as the writer would have printed it."""
    df = _frame(
        [{"1": "A", "112": "W"}, {"112": "W", "113": "Y"}],
        ["1", "112", "113"],
    )
    codes, _ = gracer.encode_positions(
        df, positions=["1", "111", "111A", "112", "113"], encoding="index"
    )
    assert _decode(codes) == ["A--W.", "...WY"]


def test_unlisted_residue_column_warns_and_is_dropped():
    df = _frame([{"1": "A", "111A": "G", "112": "W"}, {"1": "A", "112": "W"}], ["1", "111A", "112"])
    with pytest.warns(UserWarning, match="111A"):
        codes, positions = gracer.encode_positions(df, positions=["1", "112"], encoding="index")
    assert positions == ["1", "112"]
    assert _decode(codes) == ["AW", "AW"]


def test_unlisted_gap_only_column_is_dropped_silently(recwarn):
    df = _frame([{"1": "A", "111A": "-", "112": "W"}], ["1", "111A", "112"])
    gracer.encode_positions(df, positions=["1", "112"])
    assert not recwarn.list


@pytest.mark.parametrize(
    ("df", "positions", "match"),
    [
        (pd.DataFrame({"sequence_id": ["a"]}), None, "no numbered position columns"),
        (_frame([{"1": "A"}], ["1"]), [], "empty"),
        (_frame([{"1": "A"}], ["1"]), ["1", "1"], "duplicates"),
    ],
)
def test_rejects_bad_inputs(df, positions, match):
    with pytest.raises(ValueError, match=match):
        gracer.encode_positions(df, positions=positions)


def test_rejects_unknown_encoding():
    with pytest.raises(ValueError, match="encoding must be one of"):
        gracer.encode_positions(_frame([{"1": "A"}], ["1"]), encoding="one_hot")


def test_encodes_numbered_results_and_round_trips_through_tsv(tmp_path):
    from gracer.output.writers import airr_tsv_output

    results = number([VH, VL, "NOTANANTIBODY"], scheme="imgt")
    df = results.to_pandas()
    one_hot, positions = gracer.encode_positions(df)
    codes, _ = gracer.encode_positions(df, encoding="index")

    assert one_hot.shape == (3, len(positions), len(ALPHABET))
    assert positions == [c for c in df.columns if c[0].isdigit()]
    # Each numbered residue reads back in order, gaps and unreached cells dropped.
    for row, seq in zip(_decode(codes)[:2], [VH, VL]):
        assert row.replace("-", "").strip(".") in seq
    assert (codes[2] == UNOBSERVED).all()  # the unannotated row
    # Every encoding is a lookup on the same codes: the residue channels agree.
    blosum, _ = gracer.encode_positions(df, encoding="blosum62")
    np.testing.assert_array_equal(blosum.any(axis=2), one_hot.any(axis=2))

    tsv = tmp_path / "out.tsv"
    airr_tsv_output(results, str(tsv))
    from_tsv, tsv_positions = gracer.encode_positions(
        pd.read_csv(tsv, sep="\t"), positions=positions, encoding="index"
    )
    assert tsv_positions == positions
    np.testing.assert_array_equal(from_tsv, codes)


def test_separately_numbered_sets_share_an_axis():
    """Encoding VH alone against the joint axis equals its row of the joint
    encoding, although VH's own frame lacks the VL-only columns."""
    joint = number([VH, VL], scheme="imgt").to_pandas()
    joint_codes, positions = gracer.encode_positions(joint, encoding="index")
    alone = number([VH], scheme="imgt").to_pandas()
    assert len([c for c in alone.columns if c[0].isdigit()]) < len(positions)
    alone_codes, _ = gracer.encode_positions(alone, positions=positions, encoding="index")
    np.testing.assert_array_equal(alone_codes[0], joint_codes[0])
