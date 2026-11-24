"""``annotate(airr_strict=True)`` / ``--airr-strict``: every column the AIRR
Rearrangement schema requires, so the file passes the AIRR validator."""

import csv

import pytest
from _data import VL
from typer.testing import CliRunner

from gracer import annotate
from gracer.output.rows import AIRR_REQUIRED

# Human lysozyme C (UniProt P61626): no domain, so an annotated=F row.
LYSOZYME = "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV"


def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_required_columns_written(tmp_path):
    """Strict: every required column, junction_aa filled from the regions it
    implies; the nucleotide ones empty on amino-acid input. Default: they go
    when empty, as before."""
    strict, plain = tmp_path / "strict.tsv", tmp_path / "plain.tsv"
    annotate([VL, LYSOZYME], strict, ncpu=1, airr_strict=True)
    annotate([VL, LYSOZYME], plain, ncpu=1)
    rows = _rows(strict)
    assert set(AIRR_REQUIRED) <= set(rows[0])
    assert rows[0]["junction_aa"].startswith("C") and rows[0]["cdr3_aa"]
    for column in ("sequence", "sequence_alignment", "v_cigar", "junction", "v_call"):
        assert {r[column] for r in rows} == {""}
    assert not {"sequence_alignment", "v_call", "junction_aa"} & set(_rows(plain)[0])


def test_airr_validator_accepts_it(tmp_path):
    airr = pytest.importorskip("airr")
    from airr.schema import RearrangementSchema

    assert set(AIRR_REQUIRED) == set(RearrangementSchema.required)
    out = tmp_path / "out.tsv"
    annotate([VL, LYSOZYME], out, ncpu=1, airr_strict=True, assign_germline=True)
    assert airr.validate_rearrangement(str(out))


def test_cli_flag(tmp_path):
    from gracer.cli import app

    fasta = tmp_path / "in.fasta"
    fasta.write_text(f">vl\n{VL}\n")
    out = tmp_path / "out.tsv"
    result = CliRunner().invoke(app, ["annotate", str(fasta), "-o", str(out), "--airr-strict"])
    assert result.exit_code == 0, result.output
    assert set(AIRR_REQUIRED) <= set(_rows(out)[0])
    assert "airr_strict: true" in (tmp_path / "out.tsv.gracer.yml").read_text()
