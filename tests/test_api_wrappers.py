"""Tests for the path-input variant of ``stream_gracer`` and for
``annotate_dataframe``. Covers FASTA / CSV / TSV / Parquet input plus DataFrame
column-preservation and multi-domain row expansion semantics.
"""
from pathlib import Path

import pytest

from gracer import SequenceResult, annotate_dataframe, stream_gracer

VH = "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS"
VL = "EIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK"


class TestStreamGracerFromFile:
    def _write_fasta(self, tmp_path: Path) -> Path:
        p = tmp_path / "in.fasta"
        p.write_text(f">vh\n{VH}\n>vl\n{VL}\n")
        return p

    def test_fasta_path_str(self, tmp_path):
        p = self._write_fasta(tmp_path)
        results = list(stream_gracer(str(p), backend="nw"))
        assert len(results) == 2
        assert all(isinstance(r, SequenceResult) for r in results)

    def test_fasta_path_object(self, tmp_path):
        p = self._write_fasta(tmp_path)
        results = list(stream_gracer(p, backend="nw"))
        assert len(results) == 2

    def test_fasta_gz(self, tmp_path):
        import gzip
        p = tmp_path / "in.fasta.gz"
        with gzip.open(p, "wt") as f:
            f.write(f">vh\n{VH}\n>vl\n{VL}\n")
        results = list(stream_gracer(p, backend="nw"))
        assert len(results) == 2

    def test_csv_path(self, tmp_path):
        import pandas as pd
        p = tmp_path / "in.csv"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_csv(p, index=False)
        results = list(stream_gracer(p, backend="nw"))
        assert len(results) == 2

    def test_tsv_path(self, tmp_path):
        import pandas as pd
        p = tmp_path / "in.tsv"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_csv(p, sep="\t", index=False)
        results = list(stream_gracer(p, backend="nw"))
        assert len(results) == 2

    def test_parquet_path(self, tmp_path):
        import pandas as pd
        p = tmp_path / "in.parquet"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_parquet(p, index=False)
        results = list(stream_gracer(p, backend="nw"))
        assert len(results) == 2

    def test_custom_sequence_column(self, tmp_path):
        import pandas as pd
        p = tmp_path / "in.csv"
        pd.DataFrame({"my_seq": [VH, VL]}).to_csv(p, index=False)
        results = list(stream_gracer(p, backend="nw", sequence_column="my_seq"))
        assert len(results) == 2

    def test_missing_column_raises(self, tmp_path):
        import pandas as pd
        p = tmp_path / "in.csv"
        pd.DataFrame({"wrong_col": [VH]}).to_csv(p, index=False)
        with pytest.raises(ValueError, match="sequence_aa"):
            list(stream_gracer(p, backend="nw"))

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            list(stream_gracer(tmp_path / "nope.fasta", backend="nw"))

    def test_iterable_input_still_works(self):
        results = list(stream_gracer([VH, VL], backend="nw"))
        assert len(results) == 2

    def test_pandas_series_input(self):
        import pandas as pd
        s = pd.Series([VH, VL])
        results = list(stream_gracer(s, backend="nw"))
        assert len(results) == 2


class TestAnnotateDataframe:
    def test_preserves_input_columns(self):
        import pandas as pd
        df = pd.DataFrame({"sequence_aa": [VH, VL], "sample_id": ["s1", "s2"]})
        out = annotate_dataframe(df, backend="nw")
        assert "sample_id" in out.columns
        assert list(out["sample_id"]) == ["s1", "s2"]

    def test_adds_gracer_columns(self):
        import pandas as pd
        df = pd.DataFrame({"sequence_aa": [VH, VL]})
        out = annotate_dataframe(df, backend="nw", assign_germline=True)
        assert "locus" in out.columns
        assert "v_call" in out.columns
        assert out.loc[out.sequence_aa == VH, "locus"].iloc[0] == "IGH"

    def test_regions_flag_adds_region_columns(self):
        import pandas as pd
        df = pd.DataFrame({"sequence_aa": [VH]})
        out = annotate_dataframe(df, backend="nw", annotate_regions=True)
        assert "cdr3_aa" in out.columns
        assert out["cdr3_aa"].iloc[0]  # non-empty

    def test_custom_sequence_column(self):
        import pandas as pd
        df = pd.DataFrame({"my_seq": [VH, VL]})
        out = annotate_dataframe(df, sequence_column="my_seq", backend="nw")
        assert "my_seq" in out.columns
        assert len(out) == 2

    def test_missing_column_raises(self):
        import pandas as pd
        df = pd.DataFrame({"other": [VH]})
        with pytest.raises(ValueError, match="sequence_aa"):
            annotate_dataframe(df, backend="nw")

    def test_row_count_matches_domains(self):
        # nw backend is single-domain — one output row per input row (assuming
        # every sequence gets a hit).
        import pandas as pd
        df = pd.DataFrame({"sequence_aa": [VH, VL]})
        out = annotate_dataframe(df, backend="nw")
        assert len(out) == 2

    def test_input_column_collision_keeps_input_value(self):
        # gracer emits its own ``sequence_aa`` column. When the user's input
        # column has the same name, the input value must win.
        import pandas as pd
        df = pd.DataFrame({"sequence_aa": [VH, VL]})
        out = annotate_dataframe(df, backend="nw")
        # exactly one sequence_aa column, equal to input
        assert list(out.columns).count("sequence_aa") == 1
        assert list(out["sequence_aa"]) == [VH, VL]
