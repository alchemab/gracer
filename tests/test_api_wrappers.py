"""Tests for the path-input variant of ``stream`` and for
``number_dataframe``. Covers FASTA / CSV / TSV / Parquet input plus DataFrame
column-preservation and multi-domain row expansion semantics.
"""

from pathlib import Path

import pytest
from _data import LYSOZYME, VH, VL

from gracer import (
    SequenceResult,
    annotate,
    number,
    number_dataframe,
    stream,
)
from gracer.io import _stream_id_seq_from_file


class TestStreamGracerFromFile:
    def _write_fasta(self, tmp_path: Path) -> Path:
        p = tmp_path / "in.fasta"
        p.write_text(f">vh\n{VH}\n>vl\n{VL}\n")
        return p

    def test_fasta_path_str(self, tmp_path):
        p = self._write_fasta(tmp_path)
        results = list(stream(str(p), backend="nw"))
        assert len(results) == 2
        assert all(isinstance(r, SequenceResult) for r in results)

    def test_fasta_path_object(self, tmp_path):
        p = self._write_fasta(tmp_path)
        results = list(stream(p, backend="nw"))
        assert len(results) == 2

    def test_fasta_gz(self, tmp_path):
        import gzip

        p = tmp_path / "in.fasta.gz"
        with gzip.open(p, "wt") as f:
            f.write(f">vh\n{VH}\n>vl\n{VL}\n")
        results = list(stream(p, backend="nw"))
        assert len(results) == 2

    @pytest.mark.offline
    @pytest.mark.parametrize("name", ["in.fasta", "in.fasta.gz"])
    def test_fasta_byte_order_mark_is_dropped(self, tmp_path, name):
        import gzip

        p = tmp_path / name
        data = f"\ufeff>vh\n{VH}\n>vl\n{VL}\n".encode()
        p.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
        assert [i for i, _ in _stream_id_seq_from_file(p)] == ["vh", "vl"]

    @pytest.mark.offline
    def test_fasta_gz_suffix_in_any_case(self, tmp_path):
        import gzip

        p = tmp_path / "in.fasta.GZ"
        p.write_bytes(gzip.compress(f">vh\n{VH}\n".encode()))
        assert list(_stream_id_seq_from_file(p)) == [("vh", VH)]

    @pytest.mark.offline
    def test_fasta_is_read_as_utf8_whatever_the_locale(self, tmp_path, monkeypatch):
        """A Windows locale codec read a UTF-8 header as mojibake; the partial
        stands in for one on any platform."""
        import builtins
        import functools

        import gracer.io

        monkeypatch.setattr(
            gracer.io, "open", functools.partial(builtins.open, encoding="cp1252"), raising=False
        )
        p = tmp_path / "in.fasta"
        p.write_bytes(f">żółw d\n{VH}\n".encode())
        assert [i for i, _ in _stream_id_seq_from_file(p)] == ["żółw"]

    @pytest.mark.parametrize("suffix", [".fa", ".faa", ".fna"])
    def test_every_fasta_suffix_reads_as_fasta(self, tmp_path, suffix):
        """Suffixes the reader and the pool-size counter treat as FASTA must
        agree; .fna used to be counted as FASTA but parsed as CSV."""
        from gracer.runner.pool import _count_input_sequences

        p = tmp_path / f"in{suffix}"
        p.write_text(f">vh\n{VH}\n>vl\n{VL}\n")
        assert len(list(stream(p, backend="nw"))) == 2
        assert _count_input_sequences(p) == 2

    def test_csv_path(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_csv(p, index=False)
        results = list(stream(p, backend="nw"))
        assert len(results) == 2

    def test_tsv_path(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.tsv"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_csv(p, sep="\t", index=False)
        results = list(stream(p, backend="nw"))
        assert len(results) == 2

    def test_parquet_path(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.parquet"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_parquet(p, index=False)
        results = list(stream(p, backend="nw"))
        assert len(results) == 2

    def test_custom_sequence_column(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"my_seq": [VH, VL]}).to_csv(p, index=False)
        results = list(stream(p, backend="nw", sequence_column="my_seq"))
        assert len(results) == 2

    def test_missing_column_raises(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"wrong_col": [VH]}).to_csv(p, index=False)
        with pytest.raises(ValueError, match="sequence_aa"):
            list(stream(p, backend="nw"))

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            list(stream(tmp_path / "nope.fasta", backend="nw"))

    def test_iterable_input_still_works(self):
        results = list(stream([VH, VL], backend="nw"))
        assert len(results) == 2

    def test_pandas_series_input(self):
        import pandas as pd

        s = pd.Series([VH, VL])
        results = list(stream(s, backend="nw"))
        assert len(results) == 2


class TestAnnotateDataframe:
    def test_preserves_input_columns(self):
        import pandas as pd

        df = pd.DataFrame({"sequence_aa": [VH, VL], "sample_id": ["s1", "s2"]})
        out = number_dataframe(df, backend="nw")
        assert "sample_id" in out.columns
        assert list(out["sample_id"]) == ["s1", "s2"]

    def test_adds_gracer_columns(self):
        import pandas as pd

        df = pd.DataFrame({"sequence_aa": [VH, VL]})
        out = number_dataframe(df, backend="nw", assign_germline=True)
        assert "locus" in out.columns
        assert "v_call" in out.columns
        assert out.loc[out.sequence_aa == VH, "locus"].iloc[0] == "IGH"

    def test_regions_flag_adds_region_columns(self):
        import pandas as pd

        df = pd.DataFrame({"sequence_aa": [VH]})
        out = number_dataframe(df, backend="nw", annotate_regions=True)
        assert "cdr3_aa" in out.columns
        assert out["cdr3_aa"].iloc[0]  # non-empty

    def test_custom_sequence_column(self):
        import pandas as pd

        df = pd.DataFrame({"my_seq": [VH, VL]})
        out = number_dataframe(df, sequence_column="my_seq", backend="nw")
        assert "my_seq" in out.columns
        assert len(out) == 2

    def test_missing_column_raises(self):
        import pandas as pd

        df = pd.DataFrame({"other": [VH]})
        with pytest.raises(ValueError, match="sequence_aa"):
            number_dataframe(df, backend="nw")

    def test_row_count_matches_domains(self):
        # One domain per input sequence here, so one output row per input row.
        import pandas as pd

        df = pd.DataFrame({"sequence_aa": [VH, VL]})
        out = number_dataframe(df, backend="nw")
        assert len(out) == 2

    def test_input_column_collision_keeps_input_value(self):
        # gracer emits its own ``sequence_aa`` column. When the user's input
        # column has the same name, the input value must win.
        import pandas as pd

        df = pd.DataFrame({"sequence_aa": [VH, VL]})
        out = number_dataframe(df, backend="nw")
        # exactly one sequence_aa column, equal to input
        assert list(out.columns).count("sequence_aa") == 1
        assert list(out["sequence_aa"]) == [VH, VL]


def _pandas_reference(path: Path, sep: str) -> list[tuple[str, str]]:
    """The pandas reader gracer used before pyarrow, as the parity oracle."""
    import pandas as pd

    from gracer.io import _cell_text

    header = pd.read_csv(path, sep=sep, nrows=0)
    has_id = "sequence_id" in header.columns
    cols = ["sequence_aa", "sequence_id"] if has_id else ["sequence_aa"]
    out: list[tuple[str, str]] = []
    for chunk in pd.read_csv(
        path, sep=sep, usecols=cols, chunksize=3, dtype=str, keep_default_na=False
    ):
        ids = chunk["sequence_id"].tolist() if has_id else [None] * len(chunk)
        for sid, seq in zip(ids, chunk["sequence_aa"].tolist()):
            out.append((_cell_text(sid) or str(len(out)), _cell_text(seq)))
    return out


_GOOD = "".join(f"s{i},EVQL{i}\n" for i in range(60))
_CSV_CASES = {
    "plain": "sequence_id,sequence_aa\n007,EVQL\nb,QVQL\n",
    "quoted comma": 'sequence_id,sequence_aa\n"a,1",EVQL\n',
    "quoted newline": 'sequence_id,sequence_aa\n"a\n1",EVQL\nb,QVQL\n',
    "BOM": "\ufeffsequence_id,sequence_aa\na,EVQL\n",
    "CRLF": "sequence_id,sequence_aa\r\na,EVQL\r\nb,QVQL\r\n",
    "empty cells and NA": "sequence_id,sequence_aa\n,EVQL\nNA,\nnull,NA\n",
    "spaces": "sequence_id,sequence_aa\n a , EVQL \n",
    "no id column": "sequence_aa,other\nEVQL,1\nQVQL,2\n",
    "duplicate header": "sequence_id,sequence_aa,sequence_aa\na,EVQL,QVQL\n",
    "short row": "sequence_id,sequence_aa,x\na,EVQL\nb,QVQL,1\n",
    "short row without id": "sequence_aa,sequence_id\nEVQL\nQVQL,b\n",
    "short row without sequence": "sequence_id,sequence_aa\na\nb,QVQL\n",
    "long row": "sequence_id,sequence_aa\na,EVQL,extra\nb,QVQL\n",
    "ragged after many rows": "sequence_id,sequence_aa\n" + _GOOD + "bad,EVQL,extra\n" + _GOOD,
}


class TestCsvParity:
    """CSV/TSV are read with pyarrow, falling back to pandas for ragged rows;
    the pairs must match what the pandas reader gave, and stdin TSV must give
    the same pairs as a file."""

    @pytest.mark.parametrize("gz", [False, True])
    @pytest.mark.parametrize("case", list(_CSV_CASES))
    def test_matches_pandas(self, tmp_path, monkeypatch, case, gz):
        import gzip

        import gracer.io as gio

        # Small blocks, so the ragged case fails after several batches.
        monkeypatch.setattr(gio, "_CSV_BLOCK_BYTES", 128)
        text = _CSV_CASES[case]
        p = tmp_path / ("in.csv.gz" if gz else "in.csv")
        data = text.encode("utf-8")
        p.write_bytes(gzip.compress(data) if gz else data)
        plain = tmp_path / "plain.csv"
        plain.write_bytes(data)
        assert list(_stream_id_seq_from_file(p)) == _pandas_reference(plain, ",")

    def test_tsv_matches_pandas(self, tmp_path):
        p = tmp_path / "in.tsv"
        p.write_text("sequence_id\tsequence_aa\n007\tEVQL\n\tQVQL\nc\tEV,QL\n")
        assert list(_stream_id_seq_from_file(p)) == _pandas_reference(p, "\t")

    @pytest.mark.parametrize("case", list(_CSV_CASES) + ["blank lines"])
    def test_stdin_matches_file(self, tmp_path, monkeypatch, case):
        # Stdin TSV has its own reader (the csv module); it must give the
        # pairs file input gives. PR #9 fixed a short row that only it broke.
        import io
        import sys

        import gracer.io as gio
        from gracer.cli.run import _stdin_id_seq_pairs

        monkeypatch.setattr(gio, "_CSV_BLOCK_BYTES", 128)
        text = (
            "sequence_id,sequence_aa\na,EVQL\n\n\nb,QVQL\n"
            if case == "blank lines"
            else _CSV_CASES[case]
        )
        # The CSV cases as TSV: a quoted comma becomes a quoted tab.
        data = text.replace(",", "\t").encode("utf-8")
        p = tmp_path / "in.tsv"
        p.write_bytes(data)
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
        from_stdin = list(_stdin_id_seq_pairs("sequence_aa", "sequence_id"))
        assert from_stdin == list(_stream_id_seq_from_file(p))

    def test_empty_file_names_the_missing_column(self, tmp_path):
        p = tmp_path / "empty.csv"
        p.write_text("")
        with pytest.raises(ValueError, match="sequence_aa"):
            list(_stream_id_seq_from_file(p))

    def test_reading_csv_does_not_import_pandas(self, tmp_path):
        import subprocess
        import sys

        p = tmp_path / "in.csv"
        p.write_text("sequence_id,sequence_aa\na,EVQL\n")
        code = (
            "import sys\n"
            "from gracer.io import _stream_id_seq_from_file\n"
            f"assert list(_stream_id_seq_from_file({str(p)!r})) == [('a', 'EVQL')]\n"
            "print('pandas' in sys.modules)"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "False"


class TestChunkedTabularReads:
    """Verifies that CSV/TSV/Parquet inputs are streamed row-group-by-row-group
    rather than loaded all-at-once."""

    @pytest.mark.parametrize("suffix, sep", [(".csv", ","), (".tsv", "\t")])
    def test_csv_tsv_stream_in_pyarrow_blocks(self, tmp_path, monkeypatch, suffix, sep):
        import pandas as pd
        import pyarrow.csv as pacsv

        import gracer.io as gio

        p = tmp_path / f"big{suffix}"
        pd.DataFrame({"sequence_aa": ["ACDEF"] * 2_000}).to_csv(p, sep=sep, index=False)
        batches: list[int] = []
        real_open_csv = pacsv.open_csv

        def spy(*args, **kwargs):
            reader = real_open_csv(*args, **kwargs)
            real_next = reader.read_next_batch

            class Counting:
                def read_next_batch(self):
                    batch = real_next()
                    batches.append(batch.num_rows)
                    return batch

            return Counting()

        monkeypatch.setattr(pacsv, "open_csv", spy)
        monkeypatch.setattr(gio, "_CSV_BLOCK_BYTES", 1_024)
        out = list(_stream_id_seq_from_file(p, id_column=None))
        assert len(out) == 2_000
        assert len(batches) > 1 and sum(batches) == 2_000

    def test_parquet_uses_pyarrow_iter_batches(self, tmp_path, monkeypatch):
        import pandas as pd
        import pyarrow.parquet as pq

        p = tmp_path / "big.parquet"
        pd.DataFrame({"sequence_aa": ["ACDEF"] * 25, "other": range(25)}).to_parquet(p, index=False)

        real_iter_batches = pq.ParquetFile.iter_batches
        seen: list[dict] = []

        def spy(self, *args, **kwargs):
            seen.append(kwargs.copy())
            return real_iter_batches(self, *args, **kwargs)

        monkeypatch.setattr(pq.ParquetFile, "iter_batches", spy)
        out = list(_stream_id_seq_from_file(p, id_column=None, chunk_size=8))
        assert len(out) == 25
        assert seen and seen[0].get("batch_size") == 8
        assert seen[0].get("columns") == ["sequence_aa"]

    def test_missing_column_error_before_body_read(self, tmp_path, monkeypatch):
        import pandas as pd
        import pyarrow.csv as pacsv

        p = tmp_path / "bad.csv"
        pd.DataFrame({"other": ["ACDEF"] * 25}).to_csv(p, index=False)

        body_reads: list[object] = []
        monkeypatch.setattr(pacsv, "open_csv", lambda *a, **k: body_reads.append(a))
        monkeypatch.setattr(pd, "read_csv", lambda *a, **k: body_reads.append(a))
        with pytest.raises(ValueError, match="sequence_aa"):
            list(_stream_id_seq_from_file(p, id_column=None))
        assert not body_reads, "the body read started before column validation failed"

    def test_row_count_across_many_chunks(self, tmp_path):
        # 3× the read chunk to exercise multi-chunk stitching.
        import pandas as pd

        n = 3_005
        p = tmp_path / "big.csv"
        pd.DataFrame({"sequence_aa": ["ACDEF"] * n}).to_csv(p, index=False)
        assert sum(1 for _ in _stream_id_seq_from_file(p, id_column=None, chunk_size=1_000)) == n


class TestMissingSequences:
    """A missing sequence cell (empty in CSV/TSV, null in Parquet, None or NaN
    in memory) is an unannotated row, not a crash; every input keeps its row.
    pandas read empty TSV cells as NaN floats, which crashed the
    pre-classifier with "'float' object has no attribute 'upper'"."""

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    @pytest.mark.parametrize("suffix", [".tsv", ".csv", ".parquet"])
    def test_file_with_missing_cells(self, tmp_path, suffix, backend):
        import pandas as pd

        p = tmp_path / f"in{suffix}"
        df = pd.DataFrame(
            {"sequence_id": ["a", "b", None, "007"], "sequence_aa": [VH, None, VL, ""]}
        )
        if suffix == ".parquet":
            df.to_parquet(p)
        else:
            df.to_csv(p, index=False, sep="\t" if suffix == ".tsv" else ",")
        results = list(stream(p, backend=backend, ncpu=1))
        # A missing ID falls back to the row index; "007" stays text.
        assert [r.sequence_id for r in results] == ["a", "b", "2", "007"]
        assert [r.sequence for r in results] == [VH, "", VL, ""]
        assert [bool(r.domains) for r in results] == [True, False, True, False]

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_in_memory_missing_values(self, backend):
        import pandas as pd

        results = number(
            pd.Series([VH, float("nan"), None, pd.NA], dtype=object), backend=backend, ncpu=1
        )
        assert [r.sequence for r in results] == [VH, "", "", ""]
        assert [bool(r.domains) for r in results] == [True, False, False, False]

    def test_annotate_writes_an_unannotated_row(self, tmp_path):
        import pandas as pd

        src = tmp_path / "in.tsv"
        pd.DataFrame({"sequence_id": ["a", "b"], "sequence_aa": [VH, None]}).to_csv(
            src, index=False, sep="\t"
        )
        out = tmp_path / "out.tsv"
        annotate(str(src), str(out), ncpu=1, backend="nw")
        rows = pd.read_csv(out, sep="\t", dtype=str, keep_default_na=False)
        assert rows.sequence_id.tolist() == ["a", "b"]
        assert rows.annotated.tolist() == ["T", "F"]
        assert rows.sequence_aa.tolist() == [VH, ""]


class TestUnalignableSequences:
    """A sequence with a character outside the amino-acid alphabet is left
    unannotated instead of aborting the run (pyhmmer refused to digitize it,
    and nw crashed on non-ASCII or aligned the character as X)."""

    BAD = {
        "digit": VH[:30] + "1" + VH[30:],
        "blank": "   ",
        "space": VH[:50] + " " + VH[50:],
        "nonascii": VH[:40] + "\u00e9" + VH[40:],
        # An aligner reads a gap as a residue: it took IMGT 28-29 and shifted
        # CDR1 two positions right, with end counting the gaps.
        "gap": VH[:26] + "--" + VH[26:],
        "dot": VH[:60] + "." + VH[60:],
    }

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_left_unannotated_and_the_rest_numbered(self, backend):
        pairs = [("good", VH), *self.BAD.items(), ("light", VL)]
        results = number(pairs, backend=backend, ncpu=1)
        assert [r.sequence_id for r in results] == [i for i, _ in pairs]
        assert [r.sequence for r in results] == [s for _, s in pairs]
        assert [bool(r.domains) for r in results] == [True] + [False] * len(self.BAD) + [True]

    def test_warns_naming_the_first_bad_sequence(self):
        from gracer import GracerWarning

        with pytest.warns(GracerWarning, match="not an amino-acid code") as caught:
            number([("good", VH), ("digit", self.BAD["digit"])], backend="nw", ncpu=1)
        messages = [str(w.message) for w in caught if "amino-acid code" in str(w.message)]
        assert len(messages) == 1 and "'digit' contains '1'" in messages[0]
        assert "alignment gaps" not in messages[0]

    @pytest.mark.parametrize("key", ["gap", "dot"])
    def test_gapped_input_is_told_to_remove_the_gaps(self, key):
        """Gapped input is usually a whole MSA, so the one notice says the fix."""
        from gracer import GracerWarning

        with pytest.warns(GracerWarning, match="Remove alignment gaps before numbering"):
            number([(key, self.BAD[key])], backend="nw", ncpu=1)

    def test_stream_warns_once_per_call(self):
        """stream() checks batch by batch; once it has warned it stops looking."""
        from gracer import GracerWarning, stream

        pairs = [("digit", self.BAD["digit"]), ("blank", self.BAD["blank"])]
        with pytest.warns(GracerWarning) as caught:
            list(stream(pairs, backend="nw", ncpu=1, batch_size=1))
        assert sum("amino-acid code" in str(w.message) for w in caught) == 1

    def test_alphabet(self):
        from gracer.numbering import is_alignable, unalignable_chars

        assert is_alignable("EVQLvesgg*XBZJOU")
        assert is_alignable("")
        assert unalignable_chars("EV1Q L\u00e9") == "1 \u00e9"
        assert unalignable_chars("EV-Q.L_~") == "-._~"


class TestNucleotideInput:
    """A, C, G and T are amino-acid codes, so a nucleotide read passes the
    alphabet check and came out unannotated with no notice."""

    # Human IGHV3-23 leader-less V region, nucleotides.
    NT = (
        "GAGGTGCAGCTGGTGGAGTCTGGGGGAGGCTTGGTACAGCCTGGGGGGTCCCTGAGACTCTCCTGTGCAGCC"
        "TCTGGATTCACCTTTAGCAGCTATGCCATGAGCTGGGTCCGCCAGGCTCCAGGGAAGGGGCTGGAGTGGGTC"
        "TCAGCTATTAGTGGTAGTGGTGGTAGCACATACTACGCAGACTCCGTGAAGGGCCGGTTCACCATCTCCAGA"
    )

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_warns_naming_the_read(self, backend):
        from gracer import GracerWarning

        with pytest.warns(GracerWarning, match="looks like nucleotides") as caught:
            results = number([("good", VH), ("read", self.NT)], backend=backend, ncpu=1)
        messages = [str(w.message) for w in caught if "nucleotides" in str(w.message)]
        assert len(messages) == 1 and "'read'" in messages[0] and "igblastn" in messages[0]
        assert [bool(r.domains) for r in results] == [True, False]

    def test_lowercase_and_n_count(self):
        from gracer import GracerWarning

        read = self.NT[:100].lower() + "N" * 5
        with pytest.warns(GracerWarning, match="looks like nucleotides"):
            number([read], backend="nw", ncpu=1)

    def test_stream_warns_once_per_call(self):
        from gracer import GracerWarning, stream

        with pytest.warns(GracerWarning) as caught:
            list(stream([self.NT, self.NT[::-1]], backend="nw", ncpu=1, batch_size=1))
        assert sum("nucleotides" in str(w.message) for w in caught) == 1

    def test_proteins_are_not_flagged(self):
        """No protein in the test corpus trips it, nor a long (G4S) linker."""
        from _data import SEQUENCES_DIR, parse_fasta

        from gracer.runner.notices import _maybe_notify_nucleotide

        proteins = [s for f in SEQUENCES_DIR.glob("*.fasta") for _, s in parse_fasta(f)]
        proteins += [VH, VL, LYSOZYME, "GGGGS" * 20]
        assert proteins
        assert not _maybe_notify_nucleotide(map(str, range(len(proteins))), proteins)

    def test_short_reads_are_not_flagged(self):
        from gracer.runner.notices import _maybe_notify_nucleotide

        assert not _maybe_notify_nucleotide(["short"], [self.NT[:59]])


class TestStreamSequenceIds:
    """stream() labels each result with its input ID, in order, across all
    input shapes."""

    def test_iterable_of_str_uses_index_ids(self):
        results = list(stream([VH, VL], backend="nw"))
        assert [r.sequence_id for r in results] == ["0", "1"]
        assert all(isinstance(r, SequenceResult) for r in results)

    def test_iterable_of_pairs_passes_ids_through(self):
        results = list(stream([("h1", VH), ("l1", VL)], backend="nw"))
        assert [r.sequence_id for r in results] == ["h1", "l1"]

    def test_two_item_lists_are_pairs(self):
        """``df[["id", "seq"]].values.tolist()`` gives lists, not tuples."""
        results = list(stream([["h1", VH], ["l1", VL]], backend="nw"))
        assert [r.sequence_id for r in results] == ["h1", "l1"]
        assert all(r.domains for r in results)

    def test_mapping_reads_id_to_sequence(self):
        """Iterating a dict gives its keys, which were numbered as sequences."""
        results = list(stream({"h1": VH, "l1": VL}, backend="nw"))
        assert [r.sequence_id for r in results] == ["h1", "l1"]
        assert [r.sequence for r in results] == [VH, VL]
        assert all(r.domains for r in results)

    def test_number_accepts_a_mapping(self):
        results = number({"h1": VH, "l1": VL}, backend="nw", ncpu=1)
        assert [r.sequence_id for r in results] == ["h1", "l1"]
        assert all(r.domains for r in results)

    def test_missing_pair_id_falls_back_to_the_index(self):
        results = list(stream([("h1", VH), (None, VL)], backend="nw"))
        assert [r.sequence_id for r in results] == ["h1", "1"]

    def test_single_sequence_string_names_the_mistake(self):
        with pytest.raises(FileNotFoundError, match="looks like a single sequence"):
            list(stream(VH, backend="nw"))

    def test_fasta_path_uses_description_token(self, tmp_path):
        p = tmp_path / "in.fasta"
        p.write_text(f">heavy_chain some description\n{VH}\n>light_chain\n{VL}\n")
        results = list(stream(p, backend="nw"))
        assert [r.sequence_id for r in results] == ["heavy_chain", "light_chain"]

    def test_csv_path_uses_sequence_id_column_when_present(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"sequence_id": ["s_H", "s_L"], "sequence_aa": [VH, VL]}).to_csv(
            p, index=False
        )
        results = list(stream(p, backend="nw"))
        assert [r.sequence_id for r in results] == ["s_H", "s_L"]

    def test_csv_path_falls_back_to_row_index(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_csv(p, index=False)
        results = list(stream(p, backend="nw"))
        assert [r.sequence_id for r in results] == ["0", "1"]

    def test_parquet_path_uses_sequence_id_column_when_present(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.parquet"
        pd.DataFrame({"sequence_id": ["p_H", "p_L"], "sequence_aa": [VH, VL]}).to_parquet(
            p, index=False
        )
        results = list(stream(p, backend="nw"))
        assert [r.sequence_id for r in results] == ["p_H", "p_L"]

    @pytest.mark.offline
    @pytest.mark.parametrize("fmt", ["csv", "tsv", "parquet", "ragged csv"])
    def test_id_column_may_be_the_sequence_column(self, tmp_path, fmt):
        """Selecting the sequence column twice gave pyarrow a duplicate field,
        which its CSV reader then refused to pick from. The ragged file goes
        through the pandas fallback."""
        import pandas as pd

        df = pd.DataFrame({"sequence_id": ["a", "b"], "sequence_aa": [VH, VL]})
        p = tmp_path / f"in.{fmt.split()[-1]}"
        if fmt == "parquet":
            df.to_parquet(p, index=False)
        elif fmt == "ragged csv":
            p.write_text(f"sequence_id,sequence_aa,x\na,{VH},1\nb,{VL}\n")
        else:
            df.to_csv(p, sep="\t" if fmt == "tsv" else ",", index=False)
        pairs = list(_stream_id_seq_from_file(p, id_column="sequence_aa"))
        assert pairs == [(VH, VH), (VL, VL)]

    def test_order_preserved(self):
        seqs = [(f"s{i}", VH if i % 2 == 0 else VL) for i in range(6)]
        results = list(stream(seqs, backend="nw"))
        assert [r.sequence_id for r in results] == [i for i, _ in seqs]

    def test_duplicates_in_a_batch_keep_their_own_ids(self):
        results = list(stream([("a", VH), ("b", VH)], backend="nw"))
        assert [r.sequence_id for r in results] == ["a", "b"]
        assert results[0] is not results[1]


class TestAnnotate:
    """One-liner file-in-file-out API. Verifies format inference, ID
    round-tripping, and streaming (no full materialisation)."""

    def _fasta(self, tmp_path):
        p = tmp_path / "in.fasta"
        p.write_text(f">vh\n{VH}\n>vl\n{VL}\n")
        return p

    def test_tsv_output(self, tmp_path):
        outp = tmp_path / "out.tsv"
        annotate(self._fasta(tmp_path), str(outp), backend="nw")
        assert outp.exists()
        header = outp.read_text().splitlines()[0].split("\t")
        assert "sequence_id" in header
        assert "sequence_aa" in header

    def test_csv_output(self, tmp_path):
        outp = tmp_path / "out.csv"
        annotate(self._fasta(tmp_path), str(outp), backend="nw")
        assert outp.exists()
        header = outp.read_text().splitlines()[0].split(",")
        assert "sequence_id" in header

    def test_parquet_output(self, tmp_path):
        import pandas as pd

        outp = tmp_path / "out.parquet"
        annotate(self._fasta(tmp_path), str(outp), backend="nw")
        assert outp.exists()
        df = pd.read_parquet(outp)
        assert set(df["sequence_id"]) == {"vh", "vl"}

    def test_csv_input_uses_sequence_id_column(self, tmp_path):
        import pandas as pd

        inp = tmp_path / "in.csv"
        pd.DataFrame({"sequence_id": ["alpha", "beta"], "sequence_aa": [VH, VL]}).to_csv(
            inp, index=False
        )
        outp = tmp_path / "out.tsv"
        annotate(str(inp), str(outp), backend="nw")
        rows = [ln.split("\t") for ln in outp.read_text().splitlines()]
        id_idx = rows[0].index("sequence_id")
        assert {row[id_idx] for row in rows[1:]} == {"alpha", "beta"}

    def test_regions_flag_adds_columns(self, tmp_path):
        outp = tmp_path / "out.tsv"
        annotate(self._fasta(tmp_path), str(outp), backend="nw", annotate_regions=True)
        header = outp.read_text().splitlines()[0].split("\t")
        assert "cdr3_aa" in header

    @pytest.mark.parametrize("suffix", [".tsv", ".csv.gz", ".parquet"])
    def test_path_outfile(self, tmp_path, suffix):
        import pandas as pd

        outp = tmp_path / f"out{suffix}"
        annotate(self._fasta(tmp_path), outp, backend="nw")
        df = (
            pd.read_parquet(outp)
            if suffix == ".parquet"
            else pd.read_csv(outp, sep="\t" if suffix == ".tsv" else ",")
        )
        assert df["sequence_id"].tolist() == ["vh", "vl"]

    @pytest.mark.parametrize("fmt", ["tsv", "csv", "parquet"])
    def test_writers_take_a_path(self, tmp_path, fmt):
        from gracer.output import writers

        outp = tmp_path / f"out.{fmt}"
        getattr(writers, f"airr_{fmt}_output")(number([VH], backend="nw", ncpu=1), outp)
        assert outp.stat().st_size > 0

    def test_mapping_input(self, tmp_path):
        outp = tmp_path / "out.tsv"
        annotate({"h1": VH, "l1": VL}, outp, backend="nw")
        rows = [ln.split("\t") for ln in outp.read_text().splitlines()]
        assert [row[rows[0].index("sequence_id")] for row in rows[1:]] == ["h1", "l1"]

    def test_iterable_input(self, tmp_path):
        outp = tmp_path / "out.tsv"
        annotate([VH, VL], str(outp), backend="nw")
        assert outp.exists()
        rows = outp.read_text().splitlines()
        assert len(rows) == 3  # header + 2 rows

    @pytest.mark.offline
    def test_missing_input_path_fails_before_loading(self, tmp_path, monkeypatch):
        """The path used to be checked only when the first batch was read,
        after the germline data and profiles had loaded, so a missing
        database or a load error hid the real mistake."""

        def prepared(*args, **kwargs):
            raise AssertionError("prepared before checking the input")

        monkeypatch.setattr("gracer.runner.core._prepare_run", prepared)
        outp = tmp_path / "out.tsv"
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            annotate(tmp_path / "nope.fasta", str(outp), backend="nw")
        assert not outp.exists()

    @pytest.mark.offline
    def test_species_is_resolved_after_the_other_checks(self, tmp_path, monkeypatch):
        """Resolving species reads the germline database. It came first, so
        with no database a missing file or a scheme typo was reported as the
        database's absence, and with one the data loaded before either."""
        from gracer.exceptions import SchemeError

        monkeypatch.setattr("gracer.runner.domains.available_species", lambda: [])
        human = {"species": ["Homo sapiens"]}
        missing = tmp_path / "nope.fasta"
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            number(missing, **human)
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            stream(missing, **human)
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            annotate(missing, str(tmp_path / "out.tsv"), **human)
        with pytest.raises(SchemeError, match="Unrecognised scheme"):
            number([VH], scheme="nope", **human)


class TestRunGracerFromFile:
    """Path input for number + ID propagation into GracerResults.to_pandas()."""

    def test_list_input_uses_index_ids(self):
        # Stringified, as stream(), annotate() and the tabular fallback give them.
        results = number([VH, VL], backend="nw")
        assert len(results) == 2
        assert [r.sequence_id for r in results] == ["0", "1"]
        assert list(results.to_pandas()["sequence_id"]) == ["0", "1"]

    def test_pairs_input_passes_ids_through(self):
        results = number([("h1", VH), ("l1", VL)], backend="nw")
        assert [r.sequence_id for r in results] == ["h1", "l1"]
        assert [r.sequence for r in results] == [VH, VL]

    def test_fasta_path_carries_descriptions_into_to_pandas(self, tmp_path):
        p = tmp_path / "in.fasta"
        p.write_text(f">alpha\n{VH}\n>beta\n{VL}\n")
        results = number(p, backend="nw")
        assert len(results) == 2
        assert list(results.to_pandas()["sequence_id"]) == ["alpha", "beta"]

    def test_csv_path_carries_sequence_id_column(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"sequence_id": ["s_H", "s_L"], "sequence_aa": [VH, VL]}).to_csv(
            p, index=False
        )
        results = number(p, backend="nw")
        assert list(results.to_pandas()["sequence_id"]) == ["s_H", "s_L"]

    def test_csv_without_sequence_id_uses_row_index(self, tmp_path):
        import pandas as pd

        p = tmp_path / "in.csv"
        pd.DataFrame({"sequence_aa": [VH, VL]}).to_csv(p, index=False)
        results = number(p, backend="nw")
        # ids fall back to stringified row index
        assert list(results.to_pandas()["sequence_id"]) == ["0", "1"]

    def test_explicit_seq_ids_override_stored(self, tmp_path):
        p = tmp_path / "in.fasta"
        p.write_text(f">alpha\n{VH}\n>beta\n{VL}\n")
        results = number(p, backend="nw")
        df = results.to_pandas(seq_ids=["overridden_1", "overridden_2"])
        assert list(df["sequence_id"]) == ["overridden_1", "overridden_2"]

    def test_global_dedup_still_applied(self, tmp_path):
        # Same sequence twice with different IDs: dedup on seq, results in
        # 2 output rows (order-preserved), each with the correct id.
        p = tmp_path / "in.fasta"
        p.write_text(f">first\n{VH}\n>second\n{VH}\n")
        results = number(p, backend="nw")
        assert len(results) == 2
        ids = list(results.to_pandas()["sequence_id"])
        assert ids == ["first", "second"]
        # Aligned once, but each occurrence is its own result carrying its own ID.
        assert [r.sequence_id for r in results] == ["first", "second"]
        assert results[0] is not results[1]


SCFV = VH + "GGGGSGGGGSGGGGS" + VL


def _reference_annotate(seqs, outfile, fmt, annotate_regions=False, **kw):
    """Write AIRR output through the SequenceResult writer — the path
    ``annotate`` used before rows moved into the pool workers, and the one
    igblast still takes."""
    from gracer.output.writers import (
        airr_csv_output,
        airr_parquet_output,
        airr_tsv_output,
    )

    writer = {"tsv": airr_tsv_output, "csv": airr_csv_output, "parquet": airr_parquet_output}[fmt]
    writer(stream(seqs, **kw), str(outfile), annotate_regions=annotate_regions)


def _same_output(a: Path, b: Path, fmt: str) -> bool:
    if fmt == "parquet":
        import pyarrow.parquet as pq

        ta, tb = pq.read_table(a), pq.read_table(b)
        return bool(ta.equals(tb) and ta.schema.equals(tb.schema, check_metadata=True))
    return a.read_bytes() == b.read_bytes()


class TestAnnotateRowBatchWriter:
    """``annotate`` builds AIRR rows inside the pool workers; output must stay
    byte-identical to the SequenceResult writer it replaced."""

    CASES = {
        "single": [VH],
        "mixed": [VH, VL, LYSOZYME],
        "duplicates": [VH, VH, VL, VH, LYSOZYME, VL],
        "multi_domain": [SCFV, VH],
        "none_annotated": [LYSOZYME],
        "empty": [],
    }

    @pytest.mark.parametrize("case", sorted(CASES))
    @pytest.mark.parametrize(
        "fmt,suffix", [("tsv", ".tsv"), ("csv", ".csv"), ("parquet", ".parquet")]
    )
    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_matches_sequence_result_writer(self, tmp_path, case, fmt, suffix, backend):
        seqs = self.CASES[case]
        a, b = tmp_path / f"new{suffix}", tmp_path / f"ref{suffix}"
        annotate(seqs, str(a), ncpu=1, backend=backend)
        _reference_annotate(seqs, b, fmt, ncpu=1, backend=backend)
        assert _same_output(a, b, fmt)

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_matches_with_regions(self, tmp_path, backend):
        seqs = self.CASES["mixed"]
        a, b = tmp_path / "new.tsv", tmp_path / "ref.tsv"
        annotate(seqs, str(a), ncpu=1, backend=backend, annotate_regions=True)
        _reference_annotate(seqs, b, "tsv", annotate_regions=True, ncpu=1, backend=backend)
        assert a.read_bytes() == b.read_bytes()

    def test_matches_across_batch_boundary(self, tmp_path):
        # Layout/column bookkeeping is merged per batch; a layout first seen in
        # batch 2 must still reach the writer.
        seqs = ([VH] * 3 + [VL] * 3) * 4
        a, b = tmp_path / "new.tsv", tmp_path / "ref.tsv"
        annotate(seqs, str(a), ncpu=1, backend="nw", batch_size=5)
        _reference_annotate(seqs, b, "tsv", ncpu=1, backend="nw", batch_size=5)
        assert a.read_bytes() == b.read_bytes()

    def test_repeated_calls_in_one_process_agree(self, tmp_path):
        # Regression: the worker-side layout cache is keyed per annotate() call.
        # A process-wide cache made the second call withhold layouts its writer
        # had never seen, silently dropping position columns.
        seqs = [VH, VL, LYSOZYME]
        ref = tmp_path / "ref.tsv"
        _reference_annotate(seqs, ref, "tsv", ncpu=1, backend="nw")
        for i in range(3):
            out = tmp_path / f"call{i}.tsv"
            annotate(seqs, str(out), ncpu=1, backend="nw")
            assert out.read_bytes() == ref.read_bytes(), f"call {i} diverged"

    @pytest.mark.parametrize("suffix", [".tsv", ".tsv.gz"])
    def test_pooled_formatting_matches_serial(self, tmp_path, suffix):
        # 3,000 inputs at ncpu=2 spawn an hmmer pool (one worker per 1,250;
        # nw would need 5,000) and spill more than one part, so the parts are
        # formatted in a fresh pool and come back compressed (gzip members for
        # .gz, zlib otherwise). The text must not change.
        import gzip

        from gracer.output import parallel_writer

        calls: list[int] = []
        real = parallel_writer._windowed_imap

        def spy(pool, fn, jobs):
            calls.append(len(jobs))
            return real(pool, fn, jobs)

        seqs = [VH, VL, LYSOZYME] * 1000
        pooled, serial = tmp_path / f"pooled{suffix}", tmp_path / "serial.tsv"
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(parallel_writer, "_windowed_imap", spy)
            annotate(seqs, str(pooled), ncpu=2, backend="hmmer")
        annotate(seqs, str(serial), ncpu=1, backend="hmmer")
        assert calls and calls[0] > 1, "the pooled formatting path did not run"
        text = gzip.open(pooled, "rb").read() if suffix.endswith(".gz") else pooled.read_bytes()
        assert text == serial.read_bytes()

    def test_gzip_output_matches(self, tmp_path):
        import gzip

        seqs = self.CASES["mixed"]
        a, b = tmp_path / "new.tsv.gz", tmp_path / "ref.tsv.gz"
        annotate(seqs, str(a), ncpu=1, backend="nw")
        _reference_annotate(seqs, b, "tsv", ncpu=1, backend="nw")
        assert gzip.open(a, "rb").read() == gzip.open(b, "rb").read()

    def test_stdout_output(self, tmp_path, capsys):
        annotate([VH], "-", ncpu=1, backend="nw")
        out = capsys.readouterr().out
        assert out.startswith("sequence_id\tsequence_aa\tannotated")
        assert len(out.splitlines()) == 2

    def test_ids_preserved_from_fasta(self, tmp_path):
        p = tmp_path / "in.fasta"
        p.write_text(f">alpha\n{VH}\n>beta\n{VL}\n")
        out = tmp_path / "out.tsv"
        annotate(str(p), str(out), ncpu=1, backend="nw")
        rows = out.read_text().splitlines()
        assert [r.split("\t")[0] for r in rows[1:]] == ["alpha", "beta"]


@pytest.mark.offline
@pytest.mark.parametrize("chunk_size", [0, -1])
@pytest.mark.parametrize(
    "writer,suffix",
    [("airr_tsv_output", ".tsv"), ("airr_csv_output", ".csv"), ("airr_parquet_output", ".parquet")],
)
def test_writer_rejects_non_positive_chunk_size(tmp_path, writer, suffix, chunk_size):
    # The spiller cuts rows into chunks of chunk_size: at 0 it never advanced
    # (a CPU spin) and at -1 it wrote empty part files until the disk filled.
    from gracer.output import writers

    out = tmp_path / f"out{suffix}"
    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        getattr(writers, writer)([], out, chunk_size=chunk_size)
    assert not out.exists()


class TestIntegerColumnsStayIntegers:
    """Integer meta fields used to render as ``1.0`` and land in Parquet as
    double, because a chunk containing one unannotated row made pandas widen
    the whole column to float64. The writers ask for nullable dtypes now, so
    the missing value is pd.NA in an Int64 column instead.
    """

    SEQS = [VH, VL, LYSOZYME]  # lysozyme yields no domain → missing ints
    INT_FIELDS = ("domain_idx", "sequence_start", "sequence_end")

    def _rows(self, path: Path):
        lines = path.read_text().splitlines()
        header = lines[0].split("\t")
        return header, [dict(zip(header, ln.split("\t"))) for ln in lines[1:]]

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_tsv_has_no_trailing_dot_zero(self, tmp_path, backend):
        out = tmp_path / "out.tsv"
        annotate(self.SEQS, str(out), ncpu=1, backend=backend)
        _, rows = self._rows(out)
        annotated = [r for r in rows if r["annotated"] == "T"]
        assert annotated, "expected at least one annotated row"
        for row in annotated:
            for field in self.INT_FIELDS:
                assert not row[field].endswith(".0"), f"{field}={row[field]!r}"
                assert row[field].isdigit()

    def test_missing_values_are_still_blank(self, tmp_path):
        out = tmp_path / "out.tsv"
        annotate(self.SEQS, str(out), ncpu=1, backend="nw")
        _, rows = self._rows(out)
        unannotated = [r for r in rows if r["annotated"] == "F"]
        assert unannotated, "expected an unannotated row"
        for row in unannotated:
            for field in self.INT_FIELDS:
                assert row[field] == ""

    def test_parquet_integer_columns_are_integral(self, tmp_path):
        import pyarrow.parquet as pq

        out = tmp_path / "out.parquet"
        annotate(self.SEQS, str(out), ncpu=1, backend="nw")
        schema = pq.read_table(out).schema
        for field in self.INT_FIELDS:
            if field in schema.names:
                assert "int" in str(schema.field(field).type), (
                    f"{field} is {schema.field(field).type}, expected an integer type"
                )

    def test_to_pandas_uses_nullable_integers(self):
        df = number(self.SEQS, ncpu=1, backend="nw").to_pandas()
        for field in self.INT_FIELDS:
            if field in df.columns:
                assert str(df[field].dtype) == "Int64", f"{field}: {df[field].dtype}"

    def test_floats_are_untouched(self, tmp_path):
        out = tmp_path / "out.tsv"
        annotate(self.SEQS, str(out), ncpu=1, backend="nw", assign_germline=True)
        _, rows = self._rows(out)
        scored = [r for r in rows if r["annotated"] == "T" and r.get("v_aa_identity")]
        assert scored, "expected a germline-assigned row"
        assert any("." in r["v_aa_identity"] for r in scored)


class TestAirrNamesMatchTheirMeaning:
    """AIRR's v_identity is a nucleotide-alignment identity and its
    v_germline_start/end are coordinates in the germline reference. The
    HMM/NW backends compute neither, so they write amino-acid identities as
    v_aa_identity and V/J extents in the chosen numbering scheme as
    v_numbering_start/end, and leave the AIRR names to igblast.
    """

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_aa_backends_use_extension_names(self, backend):
        df = number([VH], ncpu=1, backend=backend, assign_germline=True).to_pandas()
        for col in (
            "v_aa_identity",
            "j_aa_identity",
            "v_numbering_start",
            "v_numbering_end",
            "j_numbering_start",
            "j_numbering_end",
        ):
            assert col in df.columns, col
        for col in (
            "v_identity",
            "j_identity",
            "v_germline_start",
            "v_germline_end",
            "j_germline_start",
            "j_germline_end",
        ):
            assert col not in df.columns, col

    @pytest.mark.parametrize(
        "scheme, v_end_max, j_start_min", [("imgt", 104, 118), ("kabat", 94, 103)]
    )
    def test_numbering_extents_follow_the_scheme(self, scheme, v_end_max, j_start_min):
        dom = number([VH], scheme=scheme, ncpu=1, backend="hmmer")[0].domains[0]
        assert dom.v_numbering_start is not None and dom.v_numbering_end is not None
        assert dom.v_numbering_end <= v_end_max
        assert dom.j_numbering_start is not None and dom.j_numbering_start >= j_start_min
        assert dom.v_germline_start is None and dom.j_germline_end is None

    def test_igblastn_keeps_the_airr_names(self):
        from test_igblast import _minimal_airr_row

        from gracer.annotation.igblast import _airr_row_to_domain
        from gracer.output.rows import _domain_meta_row

        seq = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQ"
        dom = _airr_row_to_domain(_minimal_airr_row())
        assert dom is not None
        res = SequenceResult(sequence=seq, domains=[dom], top_score=0.0, hit_table=[])
        row = _domain_meta_row(res, "q", dom, 0, None, annotate_regions=False)
        assert row["v_identity"] == pytest.approx(0.985)
        assert row["j_identity"] == pytest.approx(1.0)
        assert row["v_aa_identity"] is None and row["j_aa_identity"] is None
        assert (row["v_germline_start"], row["v_germline_end"]) == (1, 296)
        assert row["v_numbering_start"] is None


class TestParquetPartsWithDisagreeingTypes:
    """Parts are formatted separately, and each used to be typed from its own
    values (issue 07): a rare string column all-missing in a part came out
    ``int64`` and failed to unify, and a part whose float values were all
    integral came out ``int64``. Columns now have one type for the run
    (columns.META_SCHEMA); these keep two-row parts, each pairing LYSOZYME
    with an annotated row, as the guard."""

    RARE = "IGHD3-10*01"
    SEQS = [LYSOZYME, VL, LYSOZYME, VH, LYSOZYME, VL]

    @pytest.fixture
    def two_row_parts(self, monkeypatch):
        from gracer.output import parallel_writer

        monkeypatch.setattr(parallel_writer, "_SUB_CHUNKS_PER_CHUNK", 25_000)

    @pytest.fixture
    def rare_d2_call(self, monkeypatch):
        # The test DB makes no D-D calls on these sequences; give VH one so
        # d2_call is populated in exactly one part.
        from gracer.output import columns

        original = columns._domain_meta_row

        def patched(result, *args, **kwargs):
            row = original(result, *args, **kwargs)
            if result.sequence == VH:
                row["d2_call"] = self.RARE
            return row

        monkeypatch.setattr(columns, "_domain_meta_row", patched)

    def _expected_d2(self):
        return [self.RARE if s == VH else None for s in self.SEQS]

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_rare_string_column(self, tmp_path, two_row_parts, rare_d2_call, backend):
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = tmp_path / "out.parquet"
        annotate(self.SEQS, str(out), ncpu=1, backend=backend, assign_germline=True)
        table = pq.read_table(out)
        d2_type = table.schema.field("d2_call").type
        assert pa.types.is_string(d2_type) or pa.types.is_large_string(d2_type)
        assert table.column("d2_call").to_pylist() == self._expected_d2()

    def test_rare_string_column_sequence_result_writer(self, tmp_path, rare_d2_call):
        import pyarrow.parquet as pq

        from gracer.output.writers import airr_parquet_output

        out = tmp_path / "out.parquet"
        airr_parquet_output(
            stream(self.SEQS, ncpu=1, backend="nw", assign_germline=True),
            str(out),
            chunk_size=2,
        )
        assert pq.read_table(out).column("d2_call").to_pylist() == self._expected_d2()

    def test_integral_floats_in_one_part(self, tmp_path, two_row_parts):
        # VL's J identity is exactly 1.0 against the test DB, VH's is not.
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = tmp_path / "out.parquet"
        annotate(self.SEQS, str(out), ncpu=1, backend="nw", assign_germline=True)
        table = pq.read_table(out)
        assert pa.types.is_floating(table.schema.field("j_aa_identity").type)
        assert 1.0 in table.column("j_aa_identity").to_pylist()

    def test_column_populated_nowhere_stays_absent(self, tmp_path, two_row_parts):
        import pyarrow.parquet as pq

        out = tmp_path / "out.parquet"
        annotate(self.SEQS, str(out), ncpu=1, backend="nw", assign_germline=True)
        assert "d2_call" not in pq.read_table(out).schema.names

    def test_matches_sequence_result_writer(self, tmp_path, two_row_parts, rare_d2_call):
        from gracer.output.writers import airr_parquet_output

        a, b = tmp_path / "new.parquet", tmp_path / "ref.parquet"
        annotate(self.SEQS, str(a), ncpu=1, backend="nw", assign_germline=True)
        airr_parquet_output(
            stream(self.SEQS, ncpu=1, backend="nw", assign_germline=True),
            str(b),
            chunk_size=2,
        )
        assert _same_output(a, b, "parquet")


# ── Germline call accessors live on the domain ────────────────────────────────

_GENE_CALL_ATTRS = (
    "v_call",
    "v_call_identity",
    "v_call_species",
    "j_call",
    "j_call_identity",
    "j_call_species",
    "d_call",
    "d_call_identity",
    "d_call_species",
    "d2_call",
    "d2_call_identity",
    "d2_call_species",
    "c_call",
    "c_call_identity",
    "c_call_species",
    "v_aa_mismatch",
    "j_aa_mismatch",
    "d_aa_mismatch",
    "d2_aa_mismatch",
    "c_aa_mismatch",
    "d_frame",
    "d2_frame",
)

_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSK"
    "NTLYLQMNSLRAEDTAVYYCAKDLGWSDYWGQGTLVTVSS"
)
_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTIS"
    "SLQPEDFATYYCQQSYSTPPTFGQGTKVEIK"
)


class TestGermlineCallAccessors:
    """Germline assignment is per-domain data, so the accessors belong on
    DomainResult. docs/python-api.md documents them there; they used to exist
    only on SequenceResult, which made the documented multi-domain idiom
    (`for d in result.domains: d.v_call`) raise AttributeError.
    """

    def test_all_accessors_exist_on_domain_result(self):
        from gracer.models import DomainResult

        missing = [a for a in _GENE_CALL_ATTRS if not hasattr(DomainResult, a)]
        assert not missing, f"missing from DomainResult: {missing}"

    def test_sequence_result_exposes_every_domain_attribute(self):
        """SequenceResult's forwarding list is hand-written, so it can drift:
        it once lacked stop_codon. germlines and top_score are per-domain
        data SequenceResult deliberately does not forward (it has its own
        top_score)."""
        from gracer.models import DomainResult, SequenceResult

        public = {a for a in dir(DomainResult) if not a.startswith("_")}
        public |= {f for f in DomainResult.__dataclass_fields__ if not f.startswith("_")}
        missing = sorted(
            a for a in public - {"germlines", "top_score"} if not hasattr(SequenceResult, a)
        )
        assert not missing, f"missing from SequenceResult: {missing}"

    def test_sequence_result_delegates_to_first_domain(self):
        res = number([_VH], scheme="imgt", ncpu=1, backend="hmmer", assign_germline=True)[0]
        assert res.domains
        for attr in _GENE_CALL_ATTRS:
            assert getattr(res, attr) == getattr(res.domains[0], attr), attr

    def test_multi_domain_calls_are_reachable_per_domain(self):
        """On an scFv the second domain's calls must be reachable as properties,
        not only through the raw germlines dict."""
        scfv = _VH + "GGGGSGGGGSGGGGS" + _VL
        res = number([scfv], scheme="imgt", ncpu=1, backend="hmmer", assign_germline=True)[0]
        assert len(res.domains) == 2, "expected a two-domain scFv hit"
        heavy, light = res.domains
        assert heavy.chain_type == "H" and light.chain_type == "K"
        assert heavy.v_call and light.v_call
        assert heavy.v_call != light.v_call
        # SequenceResult still reports only the first domain, and says so.
        with pytest.warns(UserWarning, match="multiple domains"):
            assert res.v_call == heavy.v_call
        # And the property agrees with the underlying dict.
        assert light.v_call == light.germlines["v_gene"].call


class TestInputEdgeCases:
    @pytest.mark.parametrize(
        "bad",
        [[b"QVQLVQSG"], [("a", VH, "x")], [("a", VH), VH], [VH, ("a", VH)], [VH, 5]],
    )
    def test_malformed_in_memory_input_raises(self, bad):
        with pytest.raises(TypeError):
            number(bad, ncpu=1)

    def test_missing_sequences_stay_unannotated_rows(self):
        results = number([VH, None, float("nan")], ncpu=1)
        assert [bool(r.domains) for r in results] == [True, False, False]

    def test_sized_inputs_are_counted_for_pool_sizing(self):
        import numpy as np
        import pandas as pd

        from gracer.runner.pool import _count_input_sequences

        assert _count_input_sequences(pd.Series([VH, VL, VH])) == 3
        assert _count_input_sequences(np.array([VH, VL])) == 2
        assert _count_input_sequences(s for s in [VH]) is None

    def test_annotate_rejects_an_unknown_output_suffix(self, tmp_path):
        with pytest.raises(ValueError, match="Cannot infer the output format"):
            annotate([VH], str(tmp_path / "out.xlsx"), ncpu=1)

    def test_numbering_leaves_the_root_logger_alone(self):
        """Module-level logging.info() used to install a stderr handler on the
        root logger, which made a later logging.basicConfig() a no-op."""
        import subprocess
        import sys

        code = (
            "import logging, gracer\n"
            "if __name__ == '__main__':\n"
            f"    gracer.number([{VH!r}], ncpu=1)\n"
            "    print(logging.getLogger().handlers)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout
        assert out.strip() == "[]"

    def test_number_dataframe_on_no_rows_returns_the_input(self):
        import pandas as pd

        df = pd.DataFrame({"sequence_aa": [VH, VL], "tag": ["a", "b"]}).iloc[0:0]
        out = number_dataframe(df, ncpu=1)
        assert out.empty and list(out.columns) == ["sequence_aa", "tag"]

    def test_number_dataframe_on_no_rows_still_validates(self):
        import pandas as pd

        with pytest.raises(Exception, match="kabatt"):
            number_dataframe(pd.DataFrame({"sequence_aa": []}), scheme="kabatt", ncpu=1)

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_gzipped_parquet_output_is_refused(self, tmp_path, backend):
        """hmmer/nw used to write plain Parquet under the .gz name."""
        out = tmp_path / "out.parquet.gz"
        with pytest.raises(ValueError, match="do not add a '.gz' suffix"):
            annotate([VH], str(out), ncpu=1, backend=backend)
        assert not out.exists()

    def test_gzipped_parquet_input_is_refused(self, tmp_path):
        p = tmp_path / "in.parquet.gz"
        p.write_bytes(b"\x1f\x8b")
        with pytest.raises(ValueError, match="gzipped Parquet"):
            list(_stream_id_seq_from_file(p))

    def test_lowercase_input_is_read_as_uppercase(self):
        upper, lower = number([VH, VH.lower().replace("w", "x", 1)], ncpu=1)
        assert lower.sequence == VH.replace("W", "X", 1)
        assert lower.contains_x is True
        assert lower.domains[0].cdr3_aa == upper.domains[0].cdr3_aa

    def test_lowercase_duplicates_share_one_alignment(self):
        a, b = number([VH, VH.lower()], ncpu=1)
        # Aligned once: the repeat gets its own domain objects (so its
        # germline calls can change independently) over the same numbering.
        assert a.domains[0].numbering is b.domains[0].numbering

    def test_stream_rejects_a_bad_scheme_at_the_call(self):
        with pytest.raises(Exception, match="kabatt"):
            stream([VH], scheme="kabatt")

    def test_stream_rejects_a_missing_file_at_the_call(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            stream(str(tmp_path / "missing.fasta"))


@pytest.mark.parametrize("entry", ["number", "stream"])
def test_duplicate_inputs_do_not_share_mutable_domains(entry):
    """Duplicates are aligned once; changing one result's germline calls must
    not change another occurrence's."""
    import gracer

    results = list(getattr(gracer, entry)([VH, VH], ncpu=1, assign_germline=True))
    first, second = results[0].domains[0], results[1].domains[0]
    assert first is not second
    first.germlines["v_gene"] = None
    assert second.germlines["v_gene"] is not None
    assert list(first.numbering) == list(second.numbering)
