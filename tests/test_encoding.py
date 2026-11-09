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


def test_covered_stretch_does_not_depend_on_the_positions_listed():
    """The stretch was read off the listed positions alone, so a subset that
    left out a row's residues turned its internal gaps into not observed."""
    df = _frame([{"1": "A", "3": "C"}, {"3": "C"}], ["1", "3"])
    subset = ["2", "111A"]
    codes, _ = gracer.encode_positions(df, positions=subset, encoding="index")
    assert _decode(codes) == ["-.", ".."]
    whole, _ = gracer.encode_positions(df, positions=["1", "2", "3"], encoding="index")
    assert _decode(whole)[0][1] == _decode(codes)[0][0]


def test_insertion_on_a_stretch_end_is_not_assumed_reached():
    # IMGT 112A comes before 112: a row starting on 112 may not reach it.
    df = _frame([{"112": "W", "113": "Y"}, {"111": "G", "113": "Y"}], ["111", "112", "113"])
    codes, _ = gracer.encode_positions(df, positions=["112A"], encoding="index")
    assert _decode(codes) == [".", "-"]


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


# --- align_embeddings --------------------------------------------------------


def _index_embedding(sequence: str, offset: int = 0) -> np.ndarray:
    """``(offset + L, 2)`` embedding whose vector for residue ``j`` is
    ``(j, 1)``, so placement is checkable exactly; leading tokens are -1."""
    vectors = np.stack([np.arange(len(sequence)), np.ones(len(sequence))], axis=1)
    return np.concatenate([np.full((offset, 2), -1.0), vectors])


def _assert_placed(df: pd.DataFrame, out: np.ndarray, codes: np.ndarray, positions: list[str]):
    """Every cell with a vector carries its own residue's input index, and
    every other cell is zero."""
    has_vector = (codes != GAP) & (codes != UNOBSERVED)
    assert not out[~has_vector].any()
    for i, (seq, row) in enumerate(zip(df["sequence_aa"], out)):
        for j in np.flatnonzero(has_vector[i]):
            assert row[j, 1] == 1
            assert seq[int(row[j, 0])] == df[positions[j]].iloc[i]


def _numbered_frame(rows: list[dict[str, str]], columns: list[str], spans) -> pd.DataFrame:
    df = _frame(rows, columns)
    df["sequence_aa"] = [s for s, _, _ in spans]
    df["sequence_start"] = [b for _, b, _ in spans]
    df["sequence_end"] = [e for _, _, e in spans]
    return df


# IMGT CDR3 insertion order (111, 111A, 112A, 112) in a domain that starts
# inside its input: residues ACDEF are sequence_aa[2:7].
_CDR3_COLUMNS = ["110", "111", "111A", "112A", "112", "113"]
_CDR3_ROW = {"110": "A", "111": "C", "111A": "D", "112A": "E", "112": "F", "113": "-"}


def test_vectors_follow_insertion_order_and_domain_start():
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    out, codes, positions = gracer.align_embeddings(df, [_index_embedding("GGACDEFGG")])
    assert positions == _CDR3_COLUMNS and out.shape == (1, 6, 2) and out.dtype == np.float32
    assert out[0, :, 0].tolist() == [2, 3, 4, 5, 6, 0]
    assert _decode(codes) == ["ACDEF-"]


def test_a_positions_subset_keeps_each_residue_its_own_vector():
    """Residues are counted over every column of the frame, not over the
    subset, or CDR-H3-only output would take FWR1's vectors."""
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    out, _, positions = gracer.align_embeddings(
        df, [_index_embedding("GGACDEFGG")], positions=["112A", "112"]
    )
    assert positions == ["112A", "112"]
    assert out[0, :, 0].tolist() == [5, 6]


def test_offset_skips_leading_tokens_per_row():
    df = _numbered_frame(
        [_CDR3_ROW, _CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7), ("GGACDEFGG", 3, 7)]
    )
    embs = [_index_embedding("GGACDEFGG", 1), _index_embedding("GGACDEFGG", 4)]
    out, _, _ = gracer.align_embeddings(df, embs, offset=[1, 4])
    assert out[0, :5, 0].tolist() == out[1, :5, 0].tolist() == [2, 3, 4, 5, 6]


def test_non_standard_residue_keeps_its_vector():
    row = _CDR3_ROW | {"111A": "X"}
    df = _numbered_frame([row], _CDR3_COLUMNS, [("GGACXEFGG", 3, 7)])
    out, codes, _ = gracer.align_embeddings(df, [_index_embedding("GGACXEFGG")], dtype="float16")
    assert codes[0, 2] == OTHER and out[0, 2, 0] == 4 and out.dtype == np.float16


def test_missing_listed_column_is_a_zero_gap():
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    out, codes, _ = gracer.align_embeddings(
        df, [_index_embedding("GGACDEFGG")], positions=["111", "111B", "111A", "200"]
    )
    assert _decode(codes) == ["C-D."]
    assert out[0, :, 0].tolist() == [3, 0, 4, 0]


def test_numbered_results_scfv_and_truncated_read():
    linker = "GGGGSGGGGSGGGGS"
    seqs = [VH, VL, VH + linker + VL, VH[18:-6], "NOTANANTIBODY"]
    df = number(seqs, scheme="imgt").to_pandas()
    assert (df["sequence_aa"] == seqs[2]).sum() == 2  # scFv: one row per domain
    shared = {s: _index_embedding(s, 1) for s in seqs}  # the scFv rows share one array
    embs = [shared[s] if a else None for s, a in zip(df["sequence_aa"], df["annotated"])]
    out, codes, positions = gracer.align_embeddings(df, embs, offset=1)
    assert positions == [c for c in df.columns if c[0].isdigit()]
    _assert_placed(df, out, codes, positions)
    assert not out[~df["annotated"].to_numpy(bool)].any()


def test_rejects_columns_out_of_order():
    """A pd.concat of separately numbered frames appends the second frame's
    extra columns at the end; the residues no longer read in order."""
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    shuffled = df[[c for c in df.columns if c != "111A"] + ["111A"]]
    with pytest.raises(ValueError, match=r"column order \(0\)"):
        gracer.align_embeddings(shuffled, [_index_embedding("GGACDEFGG")])


def test_rejects_a_frame_missing_a_residue_column():
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    with pytest.raises(ValueError, match="column order"):
        gracer.align_embeddings(df.drop(columns="111A"), [_index_embedding("GGACDEFGG")])


def test_rejects_an_embedding_too_short_for_its_offset():
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    with pytest.raises(ValueError, match="too few"):
        gracer.align_embeddings(df, [_index_embedding("GGACDEF")], offset=1)


@pytest.mark.parametrize(
    ("embeddings", "kwargs", "match"),
    [
        ([], {}, "1 DataFrame rows"),
        ([None], {}, "every entry of embeddings is None"),
        ([np.zeros((9, 2)), np.zeros((9, 2))], {}, "2 entries"),
        ([np.zeros(9)], {}, r"shape \(9,\)"),
        ([np.zeros((9, 2))], {"offset": [0, 1]}, "one per row"),
        ([np.zeros((9, 2))], {"offset": -1}, "negative"),
    ],
)
def test_rejects_bad_embedding_arguments(embeddings, kwargs, match):
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    with pytest.raises(ValueError, match=match):
        gracer.align_embeddings(df, embeddings, **kwargs)


def test_rejects_igblastn_output_and_frames_without_spans():
    df = _numbered_frame([_CDR3_ROW], _CDR3_COLUMNS, [("GGACDEFGG", 3, 7)])
    emb = [_index_embedding("GGACDEFGG")]
    with pytest.raises(ValueError, match="igblastn"):
        gracer.align_embeddings(df.assign(sequence="ACGT"), emb)
    with pytest.raises(ValueError, match="sequence_start"):
        gracer.align_embeddings(df.drop(columns="sequence_start"), emb)
