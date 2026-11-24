"""annotate()'s provenance record: the sidecar beside every file output and
the copy in a Parquet output's metadata."""

import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _data import VH, VL

from gracer import annotate
from gracer._version import gracer_version
from gracer.paths import DB_DIR
from gracer.runner import provenance, tables


def _fasta(tmp_path: Path) -> Path:
    p = tmp_path / "in.fasta"
    p.write_text(f">vh\n{VH}\n>vl\n{VL}\n")
    return p


def _installed_lockfile() -> dict:
    return yaml.safe_load((DB_DIR / "gracer-build.lock.yml").read_text())


def test_sidecar_records_the_run_and_the_database(tmp_path):
    out = tmp_path / "out.tsv"
    annotate(_fasta(tmp_path), out, backend="nw", ncpu=1, assign_germline=True, scheme="kabat")
    record = yaml.safe_load(provenance.sidecar_path(out).read_text())
    run = record.pop("run")
    assert run["gracer_version"] == gracer_version()
    assert run["input"] == str(tmp_path / "in.fasta")
    assert (run["backend"], run["scheme"], run["assign_germline"]) == ("nw", "kabat", True)
    assert "ncpu" not in run and "batch_size" not in run
    # Below run:, the installed lockfile verbatim (hashes included).
    assert record == _installed_lockfile()
    # The output itself is untouched: a plain TSV.
    assert pd.read_csv(out, sep="\t")["sequence_id"].tolist() == [0, 1]


def test_iterable_input_is_named_as_such(tmp_path):
    out = tmp_path / "out.csv"
    annotate([VH], out, backend="nw", ncpu=1)
    assert yaml.safe_load(provenance.sidecar_path(out).read_text())["run"]["input"] == "<iterable>"


def test_parquet_carries_the_record_and_reads_unchanged(tmp_path):
    import pyarrow.parquet as pq

    out = tmp_path / "out.parquet"
    annotate(_fasta(tmp_path), out, backend="nw", ncpu=1)
    embedded = pq.read_metadata(out).metadata[provenance.PARQUET_KEY.encode()].decode()
    assert embedded == provenance.sidecar_path(out).read_text()
    df = pd.read_parquet(out)
    assert df["sequence_id"].tolist() == [0, 1]


def test_sidecar_is_a_build_config(tmp_path):
    """The build ignores run: and reads the rest as the lockfile it is."""
    from gracer.germline_db.builder.config import _load_config

    out = tmp_path / "out.tsv"
    annotate(_fasta(tmp_path), out, backend="nw", ncpu=1)
    cfg = _load_config(provenance.sidecar_path(out))
    assert "run" not in cfg
    assert cfg["build_info"] == _installed_lockfile()["build_info"]


def test_stdout_gets_no_sidecar(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    annotate([VH], "-", backend="nw", ncpu=1)
    assert capsys.readouterr().out.startswith("sequence_id")
    assert not list(tmp_path.glob("*.gracer.yml"))


def test_failed_run_leaves_no_stale_sidecar(tmp_path, monkeypatch):
    out = tmp_path / "out.tsv"
    stale = provenance.sidecar_path(out)
    stale.write_text("run: {}\n")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tables, "write_row_batches", fail)
    with pytest.raises(OSError, match="disk full"):
        annotate([VH], out, backend="nw", ncpu=1)
    assert not stale.exists()


def test_igblast_version_is_read_from_the_tool(monkeypatch):
    from gracer import _ncbi

    monkeypatch.setattr(_ncbi, "find_tool", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        _ncbi,
        "run",
        lambda cmd: subprocess.CompletedProcess(
            cmd, 0, "igblastn: 1.22.0\n Package: igblast 1.22.0, build Oct 11 2023\n", ""
        ),
    )
    assert provenance._igblast_version("igblastn") == "1.22.0"
    monkeypatch.setattr(_ncbi, "find_tool", lambda name: None)
    assert provenance._igblast_version("igblastn") is None


def test_nucleotide_runs_record_it_and_the_column_read(tmp_path):
    """Whether reads were translated changes every row, so the record says
    so, with the column actually read (None meant 'the default')."""
    from test_nucleotide import READ

    table = tmp_path / "in.tsv"
    pd.DataFrame({"sequence": [READ]}).to_csv(table, sep="\t", index=False)
    out = tmp_path / "out.tsv"
    annotate(table, out, ncpu=1, nucleotide=True)
    run = yaml.safe_load(provenance.sidecar_path(out).read_text())["run"]
    assert (run["nucleotide"], run["sequence_column"]) == (True, "sequence")
    annotate(_fasta(tmp_path), out, ncpu=1)
    run = yaml.safe_load(provenance.sidecar_path(out).read_text())["run"]
    assert (run["nucleotide"], run["sequence_column"]) == (False, "sequence_aa")
