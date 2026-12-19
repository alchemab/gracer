import csv
import os
import re
import tomllib
from pathlib import Path

import pandas as pd
import pytest
from _data import CORPUS, parse_fasta
from typer.testing import CliRunner

import gracer
from gracer.cli import app

runner = CliRunner()

# The lysozyme header has spaces; its first word names it.
_all_entries = [(f"{stem}_{header.split()[0]}", seq) for stem, header, seq in CORPUS]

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
        writer = csv.DictWriter(fh, fieldnames=["sequence_id", "sequence_aa"], delimiter="\t")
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
        writer = csv.DictWriter(fh, fieldnames=["sequence_id", "sequence_aa"], delimiter="\t")
        writer.writeheader()
        for name, seq in zip(NAMES, SEQUENCES):
            writer.writerow({"sequence_id": name, "sequence_aa": seq})
    return p


@pytest.fixture()
def parquet_file(tmp_path):
    p = tmp_path / "input.parquet"
    df = pd.DataFrame({"sequence_id": NAMES, "sequence_aa": SEQUENCES})
    df.to_parquet(p, index=False)
    return p


def _run_cli(input_path: Path, tmp_path: Path, extra_args: list[str] | None = None) -> Path:
    outfile = tmp_path / "out.tsv"
    args = ["annotate", str(input_path), "--outfile", str(outfile)] + (extra_args or [])
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return outfile


def _message(result) -> str:
    """CLI output with Rich's box drawing and line wrapping flattened away."""
    return " ".join(result.output.replace("│", " ").split())


def _row_count(tsv_path: Path) -> int:
    with tsv_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        return sum(1 for _ in reader)


@pytest.mark.parametrize(
    "input_fixture", ["fasta_file", "tsv_file", "csv_file", "tsv_gz_file", "parquet_file"]
)
def test_cli_input_formats(request, tmp_path, input_fixture):
    """One row per input, IDs are record positions (a tabular input's
    sequence_id column is not read)."""
    outfile = _run_cli(request.getfixturevalue(input_fixture), tmp_path)
    with outfile.open(newline="") as fh:
        got_ids = [r["sequence_id"] for r in csv.DictReader(fh, delimiter="\t")]
    assert got_ids == [str(i) for i in range(len(SEQUENCES))]


@pytest.mark.parametrize(
    "name, columns",
    [
        ("bad.tsv", ["sequence_id", "other_col"]),
        ("bad.parquet", ["sequence_id", "other_col"]),
        # A 'sequence' column is not read as 'sequence_aa'.
        ("sequence_only.tsv", ["sequence_id", "sequence"]),
    ],
)
def test_cli_missing_sequence_column(tmp_path, name, columns):
    bad = tmp_path / name
    frame = pd.DataFrame({columns[0]: ["s1"], columns[1]: [SEQUENCES[0]]})
    if name.endswith(".parquet"):
        frame.to_parquet(bad)
    else:
        frame.to_csv(bad, sep="\t", index=False)
    result = runner.invoke(app, ["annotate", str(bad), "--outfile", str(tmp_path / "out.tsv")])
    assert result.exit_code == 1
    assert "must have a 'sequence_aa' column" in _message(result)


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


def test_cli_restrict_rejects_legacy_shortcut(fasta_file, tmp_path):
    """Legacy --restrict-locus shortcuts (ig, tr, heavy, light, H, K, L, …) are no longer accepted."""
    result = runner.invoke(
        app,
        [
            "annotate",
            str(fasta_file),
            "--outfile",
            str(tmp_path / "out.tsv"),
            "--restrict-locus",
            "heavy",
        ],
    )
    assert result.exit_code == 2
    assert "'heavy' is not one of" in _message(result)


def test_cli_restrict_flag_renamed(fasta_file, tmp_path):
    """The old --restrict flag was renamed to --restrict-locus; the old name must be rejected."""
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv"), "--restrict", "IGH"],
    )
    assert result.exit_code == 2
    # click 8.5 words it "No such option '--restrict'."; earlier releases
    # "No such option: --restrict (Possible options: ...)".
    assert re.search(r"No such option:? '?--restrict'?[ .]", _message(result))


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
    assert result.exit_code == 1
    assert "TCR chains can only be numbered with IMGT or AHo schemes, not 'chothia'" in _message(
        result
    )


@pytest.mark.parametrize("scheme", ["aho", "chothia", "kabat", "martin"])
def test_cli_vnar_species_with_non_imgt_scheme_errors(fasta_file, tmp_path, monkeypatch, scheme):
    """--restrict-species naming a shark (VNAR) species must be rejected up
    front for every scheme but IMGT, before any numbering runs."""
    import gracer.runner.domains
    import gracer.runner.tables

    monkeypatch.setattr(
        gracer.runner.domains,
        "available_species",
        lambda: ["Ginglymostoma cirratum"],
    )

    def _must_not_run(*args, **kwargs):
        raise AssertionError("annotate() ran; the VNAR check should have stopped it")

    monkeypatch.setattr(gracer.runner.tables, "annotate", _must_not_run)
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
    assert f"IMGT positions and IMGT CDRs, not {scheme!r}" in message


class _Reached(Exception):
    """Raised by a stubbed annotate(): the CLI's up-front checks passed."""


def _stub_annotate(monkeypatch, species=("Ginglymostoma cirratum",)):
    import gracer.runner.domains
    import gracer.runner.tables

    monkeypatch.setattr(gracer.runner.domains, "available_species", lambda: list(species))

    def _reached(*args, **kwargs):
        raise _Reached

    monkeypatch.setattr(gracer.runner.tables, "annotate", _reached)


def test_cli_vnar_species_with_non_imgt_cdr_definition_errors(fasta_file, tmp_path, monkeypatch):
    """Phase 2 skips VNAR under a non-IMGT CDR definition too, so the CLI
    rejects it up front instead of numbering nothing."""
    _stub_annotate(monkeypatch)
    result = runner.invoke(
        app,
        [
            "annotate",
            str(fasta_file),
            "--outfile",
            str(tmp_path / "out.tsv"),
            "--restrict-species",
            "Ginglymostoma cirratum",
            "--cdr-definition",
            "kabat",
        ],
    )
    assert result.exit_code == 1
    message = " ".join(result.output.split())
    assert "not '--cdr-definition kabat'" in message


@pytest.mark.parametrize(
    "extra",
    [
        ["--restrict-species", "Ginglymostoma cirratum"],
        ["--restrict-locus", "TRB"],
    ],
)
def test_cli_igblast_ignores_scheme_in_the_up_front_checks(
    fasta_file, tmp_path, monkeypatch, extra
):
    """IgBLAST ignores --scheme, so a non-IMGT scheme must not reject a VNAR
    species or a TCR locus before an igblast run."""
    _stub_annotate(monkeypatch)
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv")]
        + ["--backend", "igblastn", "--scheme", "kabat", *extra],
    )
    assert isinstance(result.exception, _Reached), result.output


@pytest.mark.parametrize("backend", ["igblastp", "igblastn", "hmmer"])
def test_cli_warns_that_igblast_calls_no_c_genes(fasta_file, tmp_path, monkeypatch, backend):
    """--assign-c-gene asks for c_call, which the igblast backends never fill;
    the run goes on, saying so, as for the other hmmer/nw-only options."""
    _stub_annotate(monkeypatch)
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv")]
        + ["--backend", backend, "--assign-c-gene"],
    )
    assert isinstance(result.exception, _Reached), result.output
    warned = "--assign-c-gene is ignored" in _message(result)
    assert warned is (backend != "hmmer")


def test_cli_strict_airr_flag_removed(fasta_file, tmp_path):
    """The --strict-airr flag was removed and should no longer be accepted."""
    result = runner.invoke(
        app,
        ["annotate", str(fasta_file), "--outfile", str(tmp_path / "out.tsv"), "--strict-airr"],
    )
    assert result.exit_code == 2
    assert re.search(r"No such option:? '?--strict-airr\b", _message(result))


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
            [
                "annotate",
                str(fasta_file),
                "--outfile",
                str(cli_out),
                "--backend",
                backend,
                "--ncpu",
                "1",
                "--regions",
            ],
        )
        assert result.exit_code == 0, result.output
        annotate(str(fasta_file), str(api_out), backend=backend, ncpu=1, annotate_regions=True)
        assert cli_out.read_bytes() == api_out.read_bytes()

    def test_cli_does_not_rebuild_the_pipeline(self):
        """Guard the delegation itself: the CLI module should not reach for the
        writers or the result stream directly."""
        import inspect

        from gracer.cli import run as cli_run

        src = inspect.getsource(cli_run)
        for symbol in ("airr_tsv_output", "airr_csv_output", "airr_parquet_output"):
            assert symbol not in src, f"CLI references {symbol}; it should call annotate()"
        assert "stream(" not in src


class TestAnnotateProgressCallback:
    def test_progress_reports_input_sequence_count(self, fasta_file, tmp_path):
        from gracer import annotate

        seen: list[int] = []
        annotate(
            str(fasta_file),
            str(tmp_path / "out.tsv"),
            ncpu=1,
            backend="nw",
            batch_size=2,
            progress=seen.append,
        )
        n_input = len(parse_fasta(fasta_file))
        assert sum(seen) == n_input
        assert len(seen) > 1, "batch_size=2 should produce several ticks"


def test_library_does_not_import_the_cli():
    """The CLI is a layer over the API, so nothing under gracer/ outside
    gracer/cli/ may import from it. The database build pipeline used to live in
    gracer/cli/build.py while gracer/__init__.py re-exported it as public API,
    which inverted the dependency.
    """

    import gracer

    root = Path(gracer.__file__).parent
    pattern = re.compile(
        r"^\s*from\s+(gracer\.cli|\.cli|\.\.cli)\b|^\s*import\s+gracer\.cli\b", re.M
    )
    # __main__.py is `python -m gracer`, the command line's own entry point.
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if "cli/" not in str(path.relative_to(root)).replace("\\", "/")
        and path.relative_to(root) != Path("__main__.py")
        and pattern.search(path.read_text())
    ]
    assert not offenders, f"library modules importing the CLI: {offenders}"


def test_build_pipeline_is_free_of_cli_dependencies():
    """The build pipeline reports progress through an injected callback so it
    carries no typer/Rich dependency of its own."""

    from gracer.germline_db.builder import _common, config, lockfile, pipeline, steps

    for module in (_common, config, lockfile, pipeline, steps):
        src = Path(module.__file__).read_text()
        assert "import typer" not in src, module.__name__
        assert "rich.console" not in src, module.__name__
        assert "_console." not in src, module.__name__


# ── `gracer file.fasta` points at `gracer annotate` ───────────────────────────


class TestBareInputIsRejected:
    """`gracer <file>` is not a shortcut; the error names the explicit command."""

    def test_bare_file_suggests_annotate(self):
        # Wide terminal: rich wraps the command inside its error box.
        result = runner.invoke(app, ["seqs.fasta", "-o", "out.tsv"], env={"COLUMNS": "200"})
        assert result.exit_code == 2
        assert "gracer annotate seqs.fasta -o out.tsv" in result.output

    def test_command_typo_keeps_typer_suggestion(self):
        result = runner.invoke(app, ["anotate", "x.fa"])
        assert result.exit_code == 2
        assert "'annotate'" in result.output
        assert "gracer annotate anotate" not in result.output

    def test_main_runs_explicit_annotate(self, fasta_file, tmp_path, monkeypatch):
        from gracer.cli.__main__ import main

        out = tmp_path / "out.tsv"
        monkeypatch.setattr(
            "sys.argv",
            ["gracer", "annotate", str(fasta_file), "--outfile", str(out), "--ncpu", "1"],
        )
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
        assert _row_count(out) == len(SEQUENCES)


# ── Reading from stdin ────────────────────────────────────────────────────────


class TestStdinInput:
    def _run(self, tmp_path, stdin: str | bytes, *args: str):
        out = tmp_path / "out.tsv"
        result = runner.invoke(
            app, ["annotate", *args, "--outfile", str(out), "--ncpu", "1"], input=stdin
        )
        return result, out

    def _ids(self, out: Path) -> list[str]:
        with out.open(newline="") as fh:
            return [r["sequence_id"] for r in csv.DictReader(fh, delimiter="\t")]

    @pytest.mark.parametrize("args", [["-"], []], ids=["dash", "implicit"])
    def test_fasta(self, tmp_path, args):
        stdin = "".join(f">{n}\n{s}\n" for n, s in zip(NAMES, SEQUENCES))
        result, out = self._run(tmp_path, stdin, *args)
        assert result.exit_code == 0, result.output
        assert self._ids(out) == [str(i) for i in range(len(SEQUENCES))]

    @pytest.mark.parametrize("with_ids", [True, False], ids=["id_column", "no_id_column"])
    def test_tsv_ids_are_row_positions(self, tmp_path, with_ids):
        """A sequence_id column, when present, is not read."""
        if with_ids:
            stdin = "sequence_id\tsequence_aa\n" + "".join(
                f"{n}\t{s}\n" for n, s in zip(NAMES, SEQUENCES)
            )
        else:
            stdin = "sequence_aa\n" + "".join(f"{s}\n" for s in SEQUENCES)
        result, out = self._run(tmp_path, stdin, "-")
        assert result.exit_code == 0, result.output
        assert self._ids(out) == [str(i) for i in range(len(SEQUENCES))]

    def test_tsv_short_rows_are_padded(self, tmp_path):
        """A short row raised IndexError; file input pads it with empty
        cells, so a missing sequence is an unannotated row."""
        vh, vl = SEQUENCES[0], SEQUENCES[1]
        stdin = f"sequence_id\tsequence_aa\na\t{vh}\nb\n\t{vl}\n"
        result, out = self._run(tmp_path, stdin, "-")
        assert result.exit_code == 0, result.output
        with out.open(newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        assert list(dict.fromkeys(r["sequence_id"] for r in rows)) == ["0", "1", "2"]
        b = [(r["sequence_aa"], r["annotated"]) for r in rows if r["sequence_id"] == "1"]
        assert b == [("", "F")]

    @pytest.mark.parametrize("fmt", ["fasta", "tsv"])
    def test_stdin_byte_order_mark_is_dropped(self, tmp_path, fmt):
        """A BOM made FASTA look like TSV, and hid a leading sequence_aa
        column; either way the input was refused."""
        if fmt == "fasta":
            text = "".join(f">{n}\n{s}\n" for n, s in zip(NAMES, SEQUENCES))
        else:
            text = "sequence_aa\tsequence_id\n" + "".join(
                f"{s}\t{n}\n" for n, s in zip(NAMES, SEQUENCES)
            )
        result, out = self._run(tmp_path, b"\xef\xbb\xbf" + text.encode(), "-")
        assert result.exit_code == 0, result.output
        assert self._ids(out) == [str(i) for i in range(len(SEQUENCES))]

    def test_stdin_is_read_as_utf8(self, tmp_path):
        """Piped input is UTF-8 whatever the locale, like file input: cp1252
        has no byte 0x81, the second byte of "ā"."""
        out = tmp_path / "out.tsv"
        result = CliRunner(charset="cp1252").invoke(
            app,
            ["annotate", "-", "--outfile", str(out), "--ncpu", "1"],
            input=f">ā\n{SEQUENCES[0]}\n".encode(),
        )
        assert result.exit_code == 0, result.output
        with out.open(newline="", encoding="utf-8") as fh:
            ids = [r["sequence_id"] for r in csv.DictReader(fh, delimiter="\t")]
        assert ids == ["0"]

    def test_empty_stdin_errors(self, tmp_path):
        result, _ = self._run(tmp_path, "\n\n", "-")
        assert result.exit_code == 1
        assert "stdin is empty" in _message(result)

    def test_tsv_without_sequence_column_errors(self, tmp_path):
        result, _ = self._run(tmp_path, "sequence_id\tseq\nx\tAAA\n", "-")
        assert result.exit_code == 1
        assert "must have a 'sequence_aa' column" in _message(result)


# ── Paths ─────────────────────────────────────────────────────────────────────


class TestAnnotatePaths:
    def test_default_outfile_sits_beside_the_input(self, fasta_file):
        result = runner.invoke(app, ["annotate", str(fasta_file), "--ncpu", "1"])
        assert result.exit_code == 0, result.output
        assert _row_count(fasta_file.with_name("input_gracer_output.tsv")) == len(SEQUENCES)

    def test_default_outfile_drops_the_gz_suffix(self, tsv_gz_file):
        result = runner.invoke(app, ["annotate", str(tsv_gz_file), "--ncpu", "1"])
        assert result.exit_code == 0, result.output
        assert tsv_gz_file.with_name("input_gracer_output.tsv").is_file()

    def test_default_outfile_for_stdin_is_in_the_working_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ["annotate", "-", "--ncpu", "1"], input=f">a\n{SEQUENCES[0]}\n")
        assert result.exit_code == 0, result.output
        assert (tmp_path / "gracer_output.tsv").is_file()

    def test_missing_input_file_errors(self, tmp_path):
        result = runner.invoke(app, ["annotate", str(tmp_path / "nope.fasta")])
        assert result.exit_code == 1
        assert "Input file not found" in _message(result)

    def test_missing_output_directory_errors(self, fasta_file, tmp_path):
        out = tmp_path / "no_such_dir" / "out.tsv"
        result = runner.invoke(app, ["annotate", str(fasta_file), "--outfile", str(out)])
        assert result.exit_code == 1
        assert "Output directory does not exist" in _message(result)

    def test_unknown_species_errors(self, fasta_file, tmp_path):
        result = runner.invoke(
            app,
            [
                "annotate",
                str(fasta_file),
                "--outfile",
                str(tmp_path / "out.tsv"),
                "--restrict-species",
                "Felis catus",
            ],
        )
        assert result.exit_code == 1
        assert "Unknown species 'Felis catus'" in _message(result)

    @pytest.mark.parametrize("name", ["out.xlsx", "out.txt", "out"])
    def test_output_with_an_unknown_suffix_errors(self, fasta_file, tmp_path, name):
        out = tmp_path / name
        result = runner.invoke(app, ["annotate", str(fasta_file), "-o", str(out), "--ncpu", "1"])
        assert result.exit_code == 1
        assert "Cannot infer the output format" in _message(result)
        assert not out.exists()

    @pytest.mark.parametrize("alias", ["same", "symlink", "hardlink", "case"])
    def test_output_that_is_the_input_errors(self, tmp_path, alias):
        tsv = tmp_path / "in.tsv"
        tsv.write_text(f"sequence_id\tsequence_aa\na\t{SEQUENCES[0]}\n")
        before = tsv.read_bytes()
        out = tsv
        if alias == "symlink":
            out = tmp_path / "link.tsv"
            out.symlink_to(tsv)
        elif alias == "hardlink":
            out = tmp_path / "link.tsv"
            os.link(tsv, out)
        elif alias == "case":
            out = tmp_path / "IN.TSV"
            if not out.exists():
                pytest.skip("case-sensitive filesystem: IN.TSV is another file")
        result = runner.invoke(app, ["annotate", str(tsv), "-o", str(out), "--ncpu", "1"])
        assert result.exit_code == 1
        assert "is the input file" in _message(result)
        assert tsv.read_bytes() == before

    def test_input_with_an_unknown_suffix_errors(self, tmp_path):
        txt = tmp_path / "in.txt"
        txt.write_text(f">a\n{SEQUENCES[0]}\n")
        result = runner.invoke(app, ["annotate", str(txt), "-o", str(tmp_path / "o.tsv")])
        assert result.exit_code == 1
        assert "Cannot infer the format of input" in _message(result)

    @pytest.mark.parametrize("suffix", [".tsv", ".csv.gz", ".parquet"])
    def test_empty_input_writes_the_header(self, tmp_path, suffix):
        empty = tmp_path / "empty.fasta"
        empty.write_text("")
        out = tmp_path / f"out{suffix}"
        result = runner.invoke(app, ["annotate", str(empty), "-o", str(out), "--ncpu", "1"])
        assert result.exit_code == 0, result.output
        if suffix == ".parquet":
            frame = pd.read_parquet(out)
        else:
            frame = pd.read_csv(out, sep="\t" if suffix == ".tsv" else ",")
        assert list(frame.columns) == ["sequence_id", "sequence_aa", "annotated"]
        assert frame.empty

    def test_restrict_species_is_repeatable_and_case_insensitive(self, fasta_file, tmp_path):
        out = _run_cli(
            fasta_file,
            tmp_path,
            ["--restrict-species", "homo sapiens", "--restrict-species", "Homo_sapiens"],
        )
        assert _row_count(out) >= len(SEQUENCES)

    def test_gracer_warnings_print_as_gracer_lines(self, tmp_path):
        fasta = tmp_path / "bad.fasta"
        fasta.write_text(f">good\n{SEQUENCES[0]}\n>bad\nEVQL1VES\n")
        result = runner.invoke(app, ["annotate", str(fasta), "-o", "-", "--ncpu", "1"])
        assert result.exit_code == 0, result.output
        assert "gracer: sequence 1 contains '1'" in result.output
        assert "GracerWarning" not in result.output


@pytest.mark.offline
class TestErrorReporting:
    """Bad input, options or a missing database print one line; anything
    else is a bug and keeps its traceback."""

    @staticmethod
    def _annotate_raising(monkeypatch, fasta_file, exc):
        def broken(*args, **kwargs):
            raise exc

        monkeypatch.setattr("gracer.runner.tables.annotate", broken)
        return runner.invoke(app, ["annotate", str(fasta_file), "-o", "-"])

    def test_user_error_is_one_line(self, monkeypatch, fasta_file):
        result = self._annotate_raising(monkeypatch, fasta_file, ValueError("bad input"))
        assert result.exit_code == 1
        assert "Error: bad input" in _message(result)
        assert isinstance(result.exception, SystemExit)

    def test_internal_error_keeps_its_traceback(self, monkeypatch, fasta_file):
        result = self._annotate_raising(monkeypatch, fasta_file, KeyError("x"))
        assert result.exit_code == 1
        assert isinstance(result.exception, KeyError)

    def test_undecodable_stdin_is_one_line(self):
        result = runner.invoke(app, ["annotate", "-", "-o", "-"], input=b">\xff\nEVQL\n")
        assert result.exit_code == 1
        assert "Error: Cannot read input from stdin" in _message(result)
        assert isinstance(result.exception, SystemExit)

    @pytest.mark.parametrize("segment", ["[run1]", "[/foo]"])
    def test_paths_are_printed_literally(self, tmp_path, segment):
        """Rich read a bracketed path segment as markup: '[run1]' vanished
        from the message and '[/foo]' raised MarkupError."""
        missing = str(tmp_path / segment / "x.fa")
        result = runner.invoke(app, ["annotate", missing])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert segment in _message(result)

    @staticmethod
    def _annotate_reading(monkeypatch, args, input=None):
        """Run the CLI with annotate stubbed to read its whole input, as the
        real one does before it needs the database."""
        from gracer.io import _iter_id_seq_pairs

        def reading(labelled_input, *args, **kwargs):
            list(_iter_id_seq_pairs(labelled_input, "sequence_aa"))

        monkeypatch.setattr("gracer.runner.tables.annotate", reading)
        return runner.invoke(app, ["annotate", *args, "-o", "-"], input=input)

    # For the TSV, the header peek is what meets the corrupt bytes.
    @pytest.mark.parametrize("name", ["in.fasta.gz", "in.tsv.gz"])
    def test_corrupt_gzip_input_is_one_line(self, monkeypatch, tmp_path, name):
        """A corrupt deflate stream raises zlib.error, which is not an
        OSError, unlike a bad gzip header or a truncated file."""
        import gzip

        if name.endswith(".fasta.gz"):
            text = "".join(f">s{i}\nEVQLVESGGGLVQPGGSLRLSCAAS{i}\n" for i in range(2000))
        else:
            text = "sequence_aa\n" + "".join(f"EVQLVESGGGLVQ{i}\n" for i in range(2000))
        data = bytearray(gzip.compress(text.encode()))
        for i in range(20, 60):
            data[i] ^= 0xFF
        path = tmp_path / name
        path.write_bytes(bytes(data))
        result = self._annotate_reading(monkeypatch, [str(path)])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert f"Cannot read input {str(path)!r}" in _message(result)

    @pytest.mark.parametrize(
        "tsv",
        [
            "sequence_id\tsequence_aa\nx\t" + "E" * 200_000 + "\n",
            "E" * 200_000 + "\tsequence_aa\n",
        ],
        ids=["row", "header"],
    )
    def test_malformed_stdin_tsv_is_one_line(self, monkeypatch, tsv):
        """A cell over the csv module's field size limit raises csv.Error,
        whether in the header stdin is sniffed by or in a later row."""
        result = self._annotate_reading(monkeypatch, ["-"], input=tsv)
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Cannot read input from stdin" in _message(result)

    @pytest.mark.parametrize(
        "tsv",
        [
            "sequence_id\tsequence_aa\na\tEVQL\n \nb\tQVQL\n",
            "sequence_id\tsequence_aa\na\tEVQL\n \t \nb\tQVQL\n",
            "sequence_aa\nEVQL\n  \nQVQL\n",
            "sequence_id\tsequence_aa\na\nb\tQVQL\n",
            "\nsequence_id\tsequence_aa\na\tEVQL\n",
        ],
        ids=["blank_line", "blank_cells", "one_column_blank", "short_row", "leading_blank"],
    )
    def test_stdin_tsv_reads_as_the_file_does(self, monkeypatch, tmp_path, tsv):
        """A whitespace-only line in a multi-column TSV was an extra record on
        stdin only, and a leading blank line was read from stdin but rejected
        from a file."""
        from gracer.io import _iter_id_seq_pairs

        seen: list[list[str]] = []

        def reading(labelled_input, *args, **kwargs):
            seen.append([s for _, s in _iter_id_seq_pairs(labelled_input, "sequence_aa")])

        monkeypatch.setattr("gracer.runner.tables.annotate", reading)
        path = tmp_path / "in.tsv"
        path.write_text(tsv)
        from_file = runner.invoke(app, ["annotate", str(path), "-o", "-"])
        from_stdin = runner.invoke(app, ["annotate", "-", "-o", "-"], input=tsv)
        assert from_file.exit_code == from_stdin.exit_code == 0, (
            from_file.output + from_stdin.output
        )
        assert len(seen) == 2 and seen[0] == seen[1]


# ── validate / db info / db export-lock ───────────────────────────────────────


class TestValidateCommand:
    """`gracer validate` is the install self-check the README points users to."""

    def test_passes_on_the_test_database(self):
        from gracer.paths import DB_DIR

        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 0, result.output
        assert "VALIDATION PASSED" in _message(result)
        assert str(DB_DIR) in result.output.replace("\n", "")

    def test_reports_a_wrong_call(self, monkeypatch):
        from gracer.cli import validate as validate_mod

        expected = list(validate_mod._VALIDATE_EXPECTED)
        sid, locus, _v = expected[0]
        expected[0] = (sid, locus, "IGHV9-99")
        monkeypatch.setattr(validate_mod, "_VALIDATE_EXPECTED", expected)
        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 1
        message = _message(result)
        assert "VALIDATION FAILED" in message
        assert "IGHV9-99" in message

    def test_reports_an_expected_list_out_of_step_with_the_fasta(self, monkeypatch):
        from gracer.cli import validate as validate_mod

        extra = ("missing_seq", "IGH", "IGHV1")
        monkeypatch.setattr(
            validate_mod, "_VALIDATE_EXPECTED", [*validate_mod._VALIDATE_EXPECTED, extra]
        )
        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 1
        assert "expected 11" in _message(result)

    def test_db_list_species_lists_every_source(self, monkeypatch):
        from gracer.germline_db.sources import list_available

        monkeypatch.setattr(list_available, "list_ogrdb_available", lambda: [])
        monkeypatch.setattr(list_available, "list_genedb_available", lambda *_a: ("2026-09-14", []))
        monkeypatch.setattr(list_available, "list_vquest_available", lambda *_a: ("202631-1", []))
        result = runner.invoke(app, ["db", "list-species"])
        assert result.exit_code == 0, result.output
        message = _message(result)
        assert "OGRDB" in message and "2026-09-14" in message and "202631-1" in message

    @pytest.mark.offline
    def test_db_list_species_fails_when_no_source_answers(self, monkeypatch):
        """Offline, it printed three warnings and exited 0, as if it had
        listed everything."""
        import requests

        from gracer.germline_db.sources import list_available

        def offline(*_a):
            raise requests.ConnectionError("offline")

        for lister in ("list_ogrdb_available", "list_genedb_available", "list_vquest_available"):
            monkeypatch.setattr(list_available, lister, offline)
        result = runner.invoke(app, ["db", "list-species"])
        assert result.exit_code == 1
        assert "none of OGRDB, IMGT/GENE-DB or V-QUEST could be listed" in _message(result)

    @pytest.mark.offline
    def test_db_list_species_lists_what_answered(self, monkeypatch):
        import requests

        from gracer.germline_db.sources import list_available

        def offline(*_a):
            raise requests.ConnectionError("offline")

        monkeypatch.setattr(list_available, "list_ogrdb_available", offline)
        monkeypatch.setattr(list_available, "list_genedb_available", lambda *_a: ("2026-09-14", []))
        monkeypatch.setattr(list_available, "list_vquest_available", lambda *_a: ("202631-1", []))
        result = runner.invoke(app, ["db", "list-species"])
        assert result.exit_code == 0, result.output
        message = _message(result)
        assert "Could not reach OGRDB" in message
        assert "2026-09-14" in message and "202631-1" in message


class TestDbCommands:
    def test_info_reports_the_installed_build(self):
        import yaml

        from gracer.paths import DB_DIR

        info = yaml.safe_load((DB_DIR / "build_info.yml").read_text())
        result = runner.invoke(app, ["db", "info"])
        assert result.exit_code == 0, result.output
        message = _message(result)
        assert info["hmm_sha256"] in result.output.replace("\n", "")
        assert "gene_db" in message and "Homo sapiens" in message
        pinned = yaml.safe_load((Path(__file__).parent / "test_build_config.yml").read_text())
        assert pinned["gene_db"]["version"] in message
        assert info["database_sha256"] in result.output.replace("\n", "")
        assert "exclude_partial" in message and "5prime" in message
        # Finding the database took a python -c one-liner.
        assert str(DB_DIR) in result.output.replace("\n", "")

    def test_export_lock_writes_a_reusable_lockfile(self, tmp_path):
        import yaml

        from gracer.germline_db.builder.config import _validate_build_config

        dest = tmp_path / "lock.yml"
        result = runner.invoke(app, ["db", "export-lock", str(dest)])
        assert result.exit_code == 0, result.output
        cfg = yaml.safe_load(dest.read_text())
        _validate_build_config(cfg)
        pinned = yaml.safe_load((Path(__file__).parent / "test_build_config.yml").read_text())
        assert [(s["label"], s["version"]) for s in cfg["gene_db"]["species"]] == [
            (s["label"], pinned["gene_db"]["version"]) for s in pinned["gene_db"]["species"]
        ]
        assert cfg["build_info"]["hmm_sha256"]

    @pytest.mark.parametrize("command", ["export-lock", "init-config"])
    def test_writing_into_a_missing_directory_is_an_error_line(self, tmp_path, command):
        """Both were an OSError traceback."""
        result = runner.invoke(app, ["db", command, str(tmp_path / "missing" / "out.yml")])
        assert result.exit_code == 1
        assert "could not write" in _message(result)
        assert result.exception is None or isinstance(result.exception, SystemExit)


def test_negative_ncpu_is_rejected(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(">a\nEVQL\n")
    result = CliRunner().invoke(app, ["annotate", str(fasta), "--ncpu", "-2"])
    assert result.exit_code == 2


class TestDatabaseVersionNotice:
    """A database survives a gracer upgrade; a new major version says so and
    gives the rebuild that keeps the same germline releases."""

    @pytest.fixture
    def notices(self):
        import gracer.runner.notices as notices

        notices._db_version_message.cache_clear()
        yield notices
        notices._db_version_message.cache_clear()

    @staticmethod
    def _db(tmp_path, built_with):
        (tmp_path / "build_info.yml").write_text(f"gracer_version: {built_with}\n")
        return tmp_path

    @pytest.mark.parametrize("built_with", ["1.0.0", "1.4.2"])
    def test_same_major_is_quiet(self, notices, tmp_path, monkeypatch, recwarn, built_with):
        monkeypatch.setattr("importlib.metadata.version", lambda _name: "1.9.0")
        notices._maybe_warn_db_version(self._db(tmp_path, built_with))
        assert not recwarn

    def test_other_major_names_the_rebuild(self, notices, tmp_path, monkeypatch):
        from gracer import GracerWarning

        monkeypatch.setattr("importlib.metadata.version", lambda _name: "2.0.0")
        db = self._db(tmp_path, "1.3.0")
        with pytest.warns(GracerWarning, match="built by gracer 1.3.0") as caught:
            notices._maybe_warn_db_version(db)
        # --allow-mismatch: a new gracer is not expected to reproduce the old
        # hashes, so without it the advised command fails.
        assert f"--build-config {db / 'gracer-build.lock.yml'} --force --allow-mismatch" in str(
            caught[0].message
        )

    def test_no_database_is_quiet(self, notices, tmp_path, recwarn):
        notices._maybe_warn_db_version(tmp_path / "missing")
        assert not recwarn

    @pytest.mark.offline
    def test_no_package_metadata_is_quiet(self, notices, tmp_path, monkeypatch, recwarn):
        """A source tree run without an install has no version to compare,
        and the notice used to raise PackageNotFoundError on every run."""
        from importlib.metadata import PackageNotFoundError

        def no_metadata(name):
            raise PackageNotFoundError(name)

        monkeypatch.setattr("importlib.metadata.version", no_metadata)
        notices._maybe_warn_db_version(self._db(tmp_path, "1.0.0"))
        assert not recwarn


class TestMissingDatabaseMessage:
    def test_names_every_preset(self):
        from gracer.germline_db.builder.config import (
            PRESET_SUMMARIES,
            VALID_PRESETS,
            missing_database_message,
        )

        assert tuple(PRESET_SUMMARIES) == VALID_PRESETS
        message = missing_database_message(Path("/nowhere"))
        for preset in VALID_PRESETS:
            assert f"--preset {preset} " in message
        assert "--build-config" in message and "GRACER_DB_DIR" in message

    def test_validate_without_a_database_is_a_message_not_a_traceback(self, tmp_path, monkeypatch):
        import gracer.paths

        monkeypatch.setattr(gracer.paths, "DB_DIR", tmp_path)
        monkeypatch.setattr(gracer.paths, "HMM_DIR", tmp_path / "hmms")
        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "--preset vertebrate" in _message(result)

    @pytest.mark.offline
    def test_species_filter_without_a_database_is_a_message(self, tmp_path, monkeypatch):
        monkeypatch.setattr("gracer.runner.domains.available_species", lambda: [])
        fasta = tmp_path / "in.fasta"
        fasta.write_text(f">vh\n{SEQUENCES[0]}\n")
        result = runner.invoke(
            app,
            [
                "annotate",
                str(fasta),
                "--outfile",
                str(tmp_path / "out.tsv"),
                "--restrict-species",
                "Homo sapiens",
            ],
        )
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "--preset antibody" in _message(result)

    def test_validate_without_human_ig_says_why(self, monkeypatch):
        from gracer.annotation import germline

        monkeypatch.setattr(germline, "all_germlines", {"V": {"A": {"Homo sapiens": {}}}})
        monkeypatch.setattr(germline, "_ensure_loaded", lambda: None)
        result = runner.invoke(app, ["validate"])
        assert result.exit_code == 1
        assert "no human IGH, IGK, IGL germlines" in _message(result)
        # db build --preset antibody refused while another database was
        # installed; db add keeps it and builds one when there is none.
        assert "gracer db add --preset antibody" in _message(result)


def test_cli_enums_match_the_api():
    """The CLI declares its choices statically, for typer and mypy; each must
    stay the set the API accepts (Preset has its own check in test_build)."""
    from gracer.cli.renumber import NumberingBackend
    from gracer.cli.run import Backend, CdrDefinition, Locus, Scheme
    from gracer.loci import ALL_LOCI
    from gracer.numbering.schemes import SCHEMES
    from gracer.output.regions import CDR_DEFINITIONS
    from gracer.runner.core import valid_backends

    assert {s.value for s in Scheme} == set(SCHEMES)
    assert {d.value for d in CdrDefinition} == set(CDR_DEFINITIONS)
    assert {b.value for b in Backend} == valid_backends
    assert {loc.value for loc in Locus} == set(ALL_LOCI)
    assert {b.value for b in NumberingBackend} == valid_backends - {"igblastp", "igblastn"}


def test_version_without_installed_metadata():
    """A source tree run without installing it (PYTHONPATH=.) has no
    distribution: --version crashed, and a build did once it had run. A fresh
    interpreter, so the metadata is hidden before gracer imports it."""
    import subprocess
    import sys

    code = (
        "import importlib.metadata as m\n"
        "real = m.version\n"
        "def hidden(name):\n"
        "    if name == 'gracer':\n"
        "        raise m.PackageNotFoundError(name)\n"
        "    return real(name)\n"
        "m.version = hidden\n"
        "from gracer.cli import app\n"
        "app(['--version'])\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == tomllib.loads(pyproject)["project"]["version"]


def test_build_lines_print_brackets_in_paths_as_written(capsys):
    """Build lines were read whole as markup: a "[run1]" segment of a path
    vanished and a "[/x]" one raised MarkupError."""
    from gracer.cli.db import _report

    _report(
        "[bold cyan]\\[1d/5][/bold cyan] [yellow]Warning:[/yellow] /data/[run1]/x.fa, /a/[/x]/b.fa"
    )
    out = capsys.readouterr().out
    assert "[1d/5] Warning: /data/[run1]/x.fa, /a/[/x]/b.fa" in out


@pytest.mark.parametrize("latest", [False, True])
def test_list_species_lists_the_releases_a_build_uses(monkeypatch, latest):
    """It listed the newest releases while a build used the pinned ones."""
    from gracer.germline_db.builder.config import _PINNED_GENEDB_VERSION, _PINNED_VQUEST_VERSION
    from gracer.germline_db.sources import list_available

    seen = {}

    def fake(genedb_date=None, vquest_version=None, query=None):
        seen.update(genedb=genedb_date, vquest=vquest_version)
        return True

    monkeypatch.setattr(list_available, "print_available_species", fake)
    result = runner.invoke(app, ["db", "list-species", *(["--latest"] if latest else [])])
    assert result.exit_code == 0, result.output
    expected = (None, None) if latest else (_PINNED_GENEDB_VERSION, _PINNED_VQUEST_VERSION)
    assert (seen["genedb"], seen["vquest"]) == expected


def test_python_dash_m_gracer_runs_the_cli():
    """It failed: the package had no __main__.py."""
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-m", "gracer", "--version"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == gracer.__version__
