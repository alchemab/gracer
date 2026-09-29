import csv
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

_parquet_available = pytest.mark.skipif(
    not any(
        __import__("importlib").util.find_spec(m) is not None
        for m in ("pyarrow", "fastparquet")
    ),
    reason="no parquet engine (pyarrow or fastparquet) installed",
)

from gracer.cli import app

runner = CliRunner()

TESTS_DIR = Path(__file__).parent


def _parse_fasta(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    name, seq_parts = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                entries.append((name, "".join(seq_parts)))
            name, seq_parts = line[1:], []
        else:
            seq_parts.append(line.strip())
    if name is not None:
        entries.append((name, "".join(seq_parts)))
    return entries


_all_entries: list[tuple[str, str]] = []
for _fasta in sorted((TESTS_DIR / "test_sequences").glob("*.fasta")):
    for _header, _seq in _parse_fasta(_fasta):
        _all_entries.append((f"{_fasta.stem}_{_header.split()[0]}", _seq))

NAMES = [name for name, _ in _all_entries]
SEQUENCES = [seq for _, seq in _all_entries]


@pytest.fixture()
def fasta_file(tmp_path):
    p = tmp_path / "input.fasta"
    lines = []
    for name, seq in zip(NAMES, SEQUENCES):
        lines.append(f">{name}")
        lines.append(seq)
    p.write_text("\n".join(lines) + "\n")
    return p


@pytest.fixture()
def tsv_file(tmp_path):
    p = tmp_path / "input.tsv"
    with p.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["sequence_id", "sequence_aa"], delimiter="\t"
        )
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence_aa": seq})
    return p


@pytest.fixture()
def csv_file(tmp_path):
    p = tmp_path / "input.csv"
    with p.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sequence_id", "sequence_aa"])
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence_aa": seq})
    return p


@pytest.fixture()
def tsv_gz_file(tmp_path):
    import gzip
    p = tmp_path / "input.tsv.gz"
    with gzip.open(p, "wt", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["sequence_id", "sequence_aa"], delimiter="\t"
        )
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence_aa": seq})
    return p


@pytest.fixture()
def parquet_file(tmp_path):
    pytest.importorskip("pyarrow", reason="pyarrow required for parquet tests")
    p = tmp_path / "input.parquet"
    df = pd.DataFrame({"sequence_id": NAMES, "sequence_aa": SEQUENCES})
    df.to_parquet(p, index=False)
    return p


def _run_cli(
    input_path: Path, tmp_path: Path, extra_args: list[str] | None = None
) -> Path:
    outfile = tmp_path / "out.tsv"
    args = ["annotate", str(input_path), "--outfile", str(outfile)] + (extra_args or [])
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return outfile


def _row_count(tsv_path: Path) -> int:
    with tsv_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        return sum(1 for _ in reader)


def test_cli_fasta_input(fasta_file, tmp_path):
    outfile = _run_cli(fasta_file, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


def test_cli_fasta_preserves_sequence_ids(fasta_file, tmp_path):
    outfile = _run_cli(fasta_file, tmp_path)
    with outfile.open(newline="") as fh:
        got_ids = [r["sequence_id"] for r in csv.DictReader(fh, delimiter="\t")]
    assert got_ids == NAMES


def test_cli_tsv_input(tsv_file, tmp_path):
    outfile = _run_cli(tsv_file, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


def test_cli_csv_input(csv_file, tmp_path):
    outfile = _run_cli(csv_file, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


def test_cli_tsv_gz_input(tsv_gz_file, tmp_path):
    outfile = _run_cli(tsv_gz_file, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


@_parquet_available
def test_cli_parquet_input(parquet_file, tmp_path):
    outfile = _run_cli(parquet_file, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


def test_cli_tsv_missing_sequence_column(tmp_path):
    bad_tsv = tmp_path / "bad.tsv"
    bad_tsv.write_text("sequence_id\tother_col\nseq1\tAAA\n")
    result = runner.invoke(app, ["annotate", str(bad_tsv), "--outfile", str(tmp_path / "out.tsv")])
    assert result.exit_code != 0


@_parquet_available
def test_cli_parquet_missing_sequence_column(tmp_path):
    bad_parquet = tmp_path / "bad.parquet"
    pd.DataFrame({"sequence_id": ["s1"], "other_col": ["AAA"]}).to_parquet(bad_parquet)
    result = runner.invoke(
        app, ["annotate", str(bad_parquet), "--outfile", str(tmp_path / "out.tsv")]
    )
    assert result.exit_code != 0


def test_cli_tsv_sequence_aa_column(tmp_path):
    p = tmp_path / "input_aa.tsv"
    with p.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sequence_id", "sequence_aa"], delimiter="\t")
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence_aa": seq})
    outfile = _run_cli(p, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


def test_cli_csv_sequence_aa_column(tmp_path):
    p = tmp_path / "input_aa.csv"
    with p.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sequence_id", "sequence_aa"])
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence_aa": seq})
    outfile = _run_cli(p, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


@_parquet_available
def test_cli_parquet_sequence_aa_column(tmp_path):
    p = tmp_path / "input_aa.parquet"
    pd.DataFrame({"sequence_id": NAMES, "sequence_aa": SEQUENCES}).to_parquet(p, index=False)
    outfile = _run_cli(p, tmp_path)
    assert outfile.exists()
    assert _row_count(outfile) == len(SEQUENCES)


@_parquet_available
def test_cli_parquet_output(fasta_file, tmp_path):
    outfile = tmp_path / "out.parquet"
    # -a assigns V/J germlines so v_call is populated; without it the empty
    # v_call column is dropped by the writer.
    result = runner.invoke(app, ["annotate", str(fasta_file), "-a", "--outfile", str(outfile)])
    assert result.exit_code == 0, result.output
    assert outfile.exists()
    df = pd.read_parquet(outfile)
    assert len(df) == len(SEQUENCES)
    assert "sequence_id" in df.columns
    assert "sequence_aa" in df.columns
    assert "v_call" in df.columns
    # At least one numbered-position column should appear.
    assert any(c[0].isdigit() for c in df.columns)


def test_cli_sequence_column_rejected(tmp_path):
    """Files with only a 'sequence' column (not 'sequence_aa') must be rejected."""
    p = tmp_path / "sequence_only.tsv"
    with p.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sequence_id", "sequence"], delimiter="\t")
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence": seq})
    result = runner.invoke(app, ["annotate", str(p), "--outfile", str(tmp_path / "out.tsv")])
    assert result.exit_code != 0


def test_cli_restrict_rejects_legacy_shortcut(fasta_file, tmp_path):
    """Legacy --restrict-locus shortcuts (ig, tr, heavy, light, H, K, L, …) are no longer accepted."""
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv"), "--restrict-locus", "heavy"],
    )
    assert result.exit_code != 0


def test_cli_restrict_flag_renamed(fasta_file, tmp_path):
    """The old --restrict flag was renamed to --restrict-locus; the old name must be rejected."""
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv"), "--restrict", "IGH"],
    )
    assert result.exit_code != 0


def test_cli_tcr_restrict_with_non_imgt_scheme_errors(fasta_file, tmp_path):
    """Explicit TCR restrict combined with a non-IMGT/AHo scheme must error."""
    result = runner.invoke(
        app,
        [
            "annotate",
            str(fasta_file),
            "--outfile",
            str(tmp_path / "out.tsv"),
            "--restrict-locus",
            "TRA",
            "--scheme",
            "chothia",
        ],
    )
    assert result.exit_code != 0


@pytest.mark.parametrize("scheme", ["aho", "chothia", "kabat", "martin"])
def test_cli_vnar_species_with_non_imgt_scheme_errors(fasta_file, tmp_path, monkeypatch, scheme):
    """--restrict-species naming a shark (VNAR) species must be rejected up
    front for every scheme but IMGT, before any numbering runs."""
    import gracer.runner

    monkeypatch.setattr(
        gracer.runner, "available_species", lambda: ["Ginglymostoma cirratum"],
    )

    def _must_not_run(*args, **kwargs):
        raise AssertionError("annotate() ran; the VNAR check should have stopped it")

    monkeypatch.setattr(gracer.runner, "annotate", _must_not_run)
    result = runner.invoke(
        app,
        [
            "annotate",
            str(fasta_file),
            "--outfile",
            str(tmp_path / "out.tsv"),
            "--restrict-species",
            "Ginglymostoma cirratum",
            "--scheme",
            scheme,
        ],
    )
    assert result.exit_code == 1
    message = " ".join(result.output.split())  # Rich wraps long lines
    assert f"can only be numbered with IMGT, not {scheme!r}" in message


def test_cli_strict_airr_flag_removed(fasta_file, tmp_path):
    """The --strict-airr flag was removed and should no longer be accepted."""
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv"), "--strict-airr"],
    )
    assert result.exit_code != 0


class TestCLIIsALayerOverTheAPI:
    """The CLI must delegate to ``gracer.annotate`` rather than rebuild the
    pipeline. It used to wire ``stream_with_ids`` to the writers itself, which
    let the two drift: identical output, but the CLI ran the pre-parallel
    writer and was ~2x slower on large inputs with nothing to catch it.
    """

    @pytest.mark.parametrize("suffix", [".tsv", ".csv"])
    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_cli_output_matches_annotate(self, fasta_file, tmp_path, suffix, backend):
        from gracer import annotate

        cli_out = tmp_path / f"cli{suffix}"
        api_out = tmp_path / f"api{suffix}"
        result = runner.invoke(
            app,
            ["annotate", str(fasta_file), "--outfile", str(cli_out),
             "--backend", backend, "--ncpu", "1", "--regions"],
        )
        assert result.exit_code == 0, result.output
        annotate(str(fasta_file), str(api_out), backend=backend, ncpu=1,
                 annotate_regions=True)
        assert cli_out.read_bytes() == api_out.read_bytes()

    def test_cli_does_not_rebuild_the_pipeline(self):
        """Guard the delegation itself: the CLI module should not reach for the
        writers or the result stream directly."""
        import inspect

        from gracer.cli import run as cli_run

        src = inspect.getsource(cli_run)
        for symbol in ("airr_tsv_output", "airr_csv_output", "airr_parquet_output"):
            assert symbol not in src, f"CLI references {symbol}; it should call annotate()"
        assert "stream_with_ids(" not in src


class TestAnnotateProgressCallback:
    def test_progress_reports_input_sequence_count(self, fasta_file, tmp_path):
        from gracer import annotate

        seen: list[int] = []
        annotate(str(fasta_file), str(tmp_path / "out.tsv"), ncpu=1, backend="nw",
                 batch_size=2, progress=seen.append)
        n_input = len(_parse_fasta(fasta_file))
        assert sum(seen) == n_input
        assert len(seen) > 1, "batch_size=2 should produce several ticks"

    def test_progress_is_optional(self, fasta_file, tmp_path):
        from gracer import annotate

        out = tmp_path / "out.tsv"
        annotate(str(fasta_file), str(out), ncpu=1, backend="nw")
        assert out.exists()


def test_library_does_not_import_the_cli():
    """The CLI is a layer over the API, so nothing under gracer/ outside
    gracer/cli/ may import from it. The database build pipeline used to live in
    gracer/cli/build.py while gracer/__init__.py re-exported it as public API,
    which inverted the dependency.
    """
    import re
    from pathlib import Path

    import gracer

    root = Path(gracer.__file__).parent
    pattern = re.compile(r"^\s*from\s+(gracer\.cli|\.cli|\.\.cli)\b|^\s*import\s+gracer\.cli\b", re.M)
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if "cli/" not in str(path.relative_to(root)).replace("\\", "/")
        and pattern.search(path.read_text())
    ]
    assert not offenders, f"library modules importing the CLI: {offenders}"


def test_build_pipeline_is_free_of_cli_dependencies():
    """The build pipeline reports progress through an injected callback so it
    carries no typer/Rich dependency of its own."""
    from pathlib import Path

    from gracer.build_database import pipeline

    src = Path(pipeline.__file__).read_text()
    assert "import typer" not in src
    assert "rich.console" not in src
    assert "_console." not in src


def test_build_database_reporter_receives_steps(monkeypatch):
    """build_database threads its reporter down to the step messages."""
    from gracer.build_database import pipeline

    seen: list[str] = []

    with pipeline._reporting(seen.append):
        pipeline._report("[bold cyan]\\[1/5][/bold cyan] Something")
    assert seen == ["[bold cyan]\\[1/5][/bold cyan] Something"]

    # Restored afterwards: a library default that discards.
    pipeline._report("dropped")
    assert len(seen) == 1
