"""How the writer prints cells: one rule per column type for the whole run.

Columns carry the type columns.META_SCHEMA gives them, so a value prints the
same whichever rows share its file chunk. The old writer typed each chunk
from its own values, and a chunk whose identities were all 1.0 printed "1".
"""

from __future__ import annotations

import pytest

from gracer.output.columns import Columns, delimited_text, parquet_table

# Neither the network nor the test database (see conftest.build_database).
pytestmark = pytest.mark.offline


def _cols(**meta):
    n = len(next(iter(meta.values())))
    return Columns({k: list(v) for k, v in meta.items()}, [None] * n, [None] * n, [None] * n)


def _cells(cols, names, sep="\t"):
    """Cells of ``names``, written after an ID column as in real output."""
    cols.meta["sequence_id"] = ["x"] * len(cols)
    text = delimited_text(cols, ["sequence_id", *names], [], sep)
    return [line.split(sep)[1:] for line in text.splitlines()]


@pytest.mark.parametrize(
    "name,values,expected",
    [
        # A float column prints floats even when every value is integral.
        ("v_aa_identity", [1.0, 1.0, None], ["1.0", "1.0", ""]),
        ("v_aa_identity", [1.0, 0.95, None], ["1.0", "0.95", ""]),
        ("evalue", [6.72987118013345e-58, 1e30], ["6.72987118013345e-58", "1e+30"]),
        ("sequence_start", [1, None, 17], ["1", "", "17"]),
        ("productive", [True, False, None], ["T", "F", ""]),
        ("top_score", [181.5372, None, 80.0, 99.995], ["181.54", "", "80.00", "100.00"]),
        ("v_call", ["IGHV1-2*02", None], ["IGHV1-2*02", ""]),
    ],
)
def test_cells_follow_the_column_type(name, values, expected):
    assert [row[0] for row in _cells(_cols(**{name: values}), [name])] == expected


def test_a_value_prints_the_same_alone_and_in_company():
    alone = _cells(_cols(v_aa_identity=[1.0]), ["v_aa_identity"])
    mixed = _cells(_cols(v_aa_identity=[1.0, 0.875]), ["v_aa_identity"])
    assert alone[0] == mixed[0] == ["1.0"]


def test_csv_quotes_cells_holding_the_delimiter():
    cols = _cols(sequence_id=["a"], fwr1_fill_ambiguous=["3,5"])
    text = delimited_text(cols, ["sequence_id", "fwr1_fill_ambiguous"], [], ",")
    assert text == 'a,"3,5"\n'


@pytest.mark.parametrize("pos_cols", [[], ["1"]])
def test_a_cell_holding_a_line_break_is_quoted(pos_cols):
    # Python 3.12.0-3.12.2 quoted it only when the line terminator holds it.
    cols = _cols(sequence_id=["a\nb"], v_call=["c\rd"])
    text = delimited_text(cols, ["sequence_id", "v_call"], pos_cols, ",")
    assert text == '"a\nb","c\rd"' + ("," if pos_cols else "") + "\n"


def test_position_cells_dash_gaps_and_blank_the_unobserved():
    # '-' only inside the stretch the alignment covers; outside it (after the
    # last residue, or a row with no numbering at all) the cell is empty.
    from gracer.numbering.compact import _CompactNumbering

    num = _CompactNumbering.from_pairs([((1, " "), "E"), ((2, " "), "-"), ((3, "A"), "Q")])
    cols = Columns(
        {"sequence_id": [0, 1]}, [num.pos.tobytes(), None], [num.ins, None], [num.aa, None]
    )
    text = delimited_text(cols, ["sequence_id"], ["1", "2", "3A", "4"], "\t")
    assert text.splitlines() == ["0\tE\t-\tQ\t", "1\t\t\t\t"]
    table = parquet_table(cols, ["sequence_id"], ["1", "2", "3A", "4"])
    assert table.column("2").to_pylist() == ["-", None]  # a gap, then not observed
    assert table.column("4").to_pylist() == [None, None]


def test_an_insertion_code_inside_the_stretch_is_a_gap():
    from gracer.numbering.compact import _CompactNumbering

    num = _CompactNumbering.from_pairs([((1, " "), "E"), ((2, " "), "V")])
    cols = Columns({"sequence_id": [0]}, [num.pos.tobytes()], [num.ins], [num.aa])
    assert delimited_text(cols, ["sequence_id"], ["1", "1A", "2", "3"], "\t") == "0\tE\t-\tV\t\n"
    assert parquet_table(cols, ["sequence_id"], ["1", "1A", "2", "3"]).column("1A").to_pylist() == [
        "-"
    ]


def test_parquet_keeps_the_schema_types():
    table = parquet_table(
        _cols(v_aa_identity=[1.0, None], sequence_start=[1, None], productive=[True, None]),
        ["v_aa_identity", "sequence_start", "productive"],
        [],
    )
    assert [str(f.type) for f in table.schema] == ["double", "int64", "bool"]


def test_position_columns_do_not_depend_on_the_hash_seed():
    # Two layouts that disagree on the order within 33 tie on rank: 33 and 33D
    # both reach rank 4, 33A and 33C rank 3. The column order used to fall
    # back to set iteration order, which varies with PYTHONHASHSEED.
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "from gracer.output.rows import _final_columns, _record_layout\n"
        "ranks, pos = {}, set()\n"
        "for codes in ('DCBA ', ' ABCD'):\n"
        "    _record_layout([(33, c, True) for c in codes], ranks, pos)\n"
        "print(_final_columns(ranks, pos, set(), False)[0])\n"
    )
    root = Path(__file__).resolve().parent.parent
    outs = set()
    for seed in ("0", "1", "2", "3"):
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=root,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout.strip())
    assert len(outs) == 1, outs
