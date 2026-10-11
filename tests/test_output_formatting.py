"""The annotate() part formatter prints metadata cells without pandas.

``_format_meta_cells`` reproduces what ``DataFrame(rows).convert_dtypes()``
followed by ``_format_frame_cells`` prints, so a pandas-free TSV/CSV writer
stays byte-identical to the frame path. These pin the inference rules that are
easy to get wrong, each against the frame path itself rather than against
hand-written expectations.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from gracer.annotation.output import _format_frame_cells
from gracer.annotation.parallel_writer import _format_meta_cells


def _frame_path(rows, cols):
    meta = pd.DataFrame.from_records(rows, columns=cols).convert_dtypes()
    return _format_frame_cells(meta, cols, frozenset())


def _column(col, values):
    return [{col: v} if v is not _ABSENT else {} for v in values]


_ABSENT = object()

CASES = {
    # A part whose floats are all integral prints them as integers.
    "integral floats": ("v_identity", [1.0, 1.0, None, 1.0]),
    "mixed floats": ("v_identity", [1.0, 0.95, math.nan, 0.875]),
    "float32 values": ("bitscore", [np.float32(126.93907), np.float32(80.5), None]),
    "float32 nan": ("bitscore", [np.float32("nan"), np.float32(12.0)]),
    "ints with missing": ("sequence_start", [1, None, 17, _ABSENT]),
    "ints and integral floats": ("sequence_start", [1, 2.0, None]),
    "ints and fractional floats": ("sequence_start", [1, 2.5]),
    "huge integral float": ("evalue", [1e30, 2.0]),
    "tiny floats": ("evalue", [6.72987118013345e-58, 3.5e-40, math.nan]),
    "all missing": ("d2_call", [None, _ABSENT, None]),
    "all absent": ("d2_call", [_ABSENT, _ABSENT]),
    "T/F bools": ("productive", [True, False, None, _ABSENT]),
    "non-TSV bools": ("truncation_nterm", [True, False, None]),
    "strings": ("v_call", ["IGHV1-2*02", None, "IGHV3-23*01,IGHV3-23*04"]),
    "top_score": ("top_score", [181.5372, None, 80.0, 99.995]),
    "top_score all missing": ("top_score", [None, None]),
    "numpy ints": ("domain_idx", [np.int64(0), np.int32(1), None]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_meta_cells_match_frame_path(name):
    col, values = CASES[name]
    rows = _column(col, values)
    assert _format_meta_cells(rows, [col]) == _frame_path(rows, [col])


def test_several_columns_together():
    rows = [
        {"annotated": True, "v_identity": 1.0, "locus": "IGH", "top_score": 120.0},
        {"annotated": False, "top_score": 12.345},
        {"annotated": True, "v_identity": 0.9, "locus": "IGK", "top_score": None},
    ]
    cols = ["annotated", "v_identity", "locus", "top_score", "d_call"]
    assert _format_meta_cells(rows, cols) == _frame_path(rows, cols)


@pytest.mark.parametrize("values", [
    ["IGHV1", 3],            # str and int: pandas keeps an object column
    [True, 1],               # bool and int
    [[1, 2], None],          # a list
])
def test_unmodelled_mixes_fall_back(values):
    assert _format_meta_cells(_column("v_call", values), ["v_call"]) is None


def test_position_columns_do_not_depend_on_the_hash_seed():
    # Two layouts that disagree on the order within 33 tie on rank: 33 and 33D
    # both reach rank 4, 33A and 33C rank 3. The column order used to fall
    # back to set iteration order, which varies with PYTHONHASHSEED.
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "from gracer.annotation.rows import _final_columns, _record_layout\n"
        "ranks, pos = {}, set()\n"
        "for codes in ('DCBA ', ' ABCD'):\n"
        "    _record_layout([(33, c, True) for c in codes], ranks, pos)\n"
        "print(_final_columns(ranks, pos, set(), False)[0])\n"
    )
    root = Path(__file__).resolve().parent.parent
    outs = set()
    for seed in ("0", "1", "2", "3"):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=root, env={**os.environ, "PYTHONHASHSEED": seed})
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout.strip())
    assert len(outs) == 1, outs
