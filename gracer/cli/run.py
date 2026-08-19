import sys
from enum import Enum
from pathlib import Path
from typing import Annotated, Iterator

import typer

from gracer.cli.common import _err, app
from gracer.models import SequenceResult


class Scheme(str, Enum):
    imgt = "imgt"
    chothia = "chothia"
    kabat = "kabat"
    martin = "martin"
    aho = "aho"


class Backend(str, Enum):
    nw = "nw"
    hmmer = "hmmer"
    igblastp = "igblastp"
    igblastn = "igblastn"


class Locus(str, Enum):
    IGH = "IGH"
    IGK = "IGK"
    IGL = "IGL"
    TRA = "TRA"
    TRB = "TRB"
    TRG = "TRG"
    TRD = "TRD"


def _progress_wrap(
    labelled_results: Iterator[tuple[str, SequenceResult]],
    description: str = "Annotating",
) -> Iterator[tuple[str, SequenceResult]]:
    """Yield ``(id, result)`` pairs while updating an indeterminate Rich
    progress display on stderr. Ticks in fixed-size chunks so overhead is
    negligible."""
    from rich.progress import (Progress, SpinnerColumn, TextColumn,
                               TimeElapsedColumn)

    _TICK_EVERY = 500

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TextColumn("[bold]{task.completed:,}[/bold] sequences"),
        TimeElapsedColumn(),
        console=_err,
        transient=False,
    ) as progress:
        task_id = progress.add_task(description, total=None)
        pending = 0
        for pair in labelled_results:
            yield pair
            pending += 1
            if pending >= _TICK_EVERY:
                progress.update(task_id, advance=pending)
                pending = 0
        if pending:
            progress.update(task_id, advance=pending)


def _stdin_id_seq_pairs(
    sequence_column: str,
    id_column: str,
) -> list[tuple[str, str]]:
    """Materialise ``(id, seq)`` pairs from stdin, auto-detecting FASTA vs
    AIRR TSV by peeking at the first non-blank line."""
    from io import StringIO

    data = sys.stdin.read()
    first = next((line for line in data.splitlines() if line.strip()), "")

    if not first:
        _err.print(
            "[bold red]Error:[/bold red] stdin is empty. "
            "Pipe FASTA or AIRR TSV data, pass a file path, or see `gracer annotate --help`."
        )
        raise typer.Exit(1)

    if first.startswith(">"):
        from Bio import SeqIO

        records = list(SeqIO.parse(StringIO(data), "fasta"))
        return [(r.id, str(r.seq)) for r in records]

    import pandas as pd

    df = pd.read_csv(StringIO(data), delimiter="\t")
    if sequence_column not in df.columns:
        _err.print(
            f"[bold red]Error:[/bold red] Input from stdin must have a '{sequence_column}' column "
            "(FASTA must start with '>', otherwise stdin is parsed as AIRR TSV)."
        )
        raise typer.Exit(1)

    seqs = df[sequence_column].tolist()
    if id_column in df.columns:
        ids = df[id_column].tolist()
        return [(str(i) if i is not None else str(idx), s) for idx, (i, s) in enumerate(zip(ids, seqs))]
    return [(str(i), s) for i, s in enumerate(seqs)]


@app.command(
    "annotate",
    context_settings={"help_option_names": ["-h", "--help"]},
)
def annotate(
    input_file: Annotated[
        str | None,
        typer.Argument(
            help="Input file: FASTA (.fa/.fasta/.faa[.gz]), AIRR TSV (.tsv[.gz]), CSV (.csv[.gz]), or Parquet (.parquet). Omit or pass '-' to read FASTA or AIRR TSV from stdin (auto-detected)."
        ),
    ] = None,
    # ── Input / Output ──────────────────────────────────────────────
    sequence_column: Annotated[
        str,
        typer.Option(
            "--sequence-column",
            "-c",
            help="Column name containing amino acid sequences",
            rich_help_panel="Input / Output",
        ),
    ] = "sequence_aa",
    outfile: Annotated[
        str | None,
        typer.Option(
            "--outfile",
            "-o",
            help="Output file: AIRR TSV (.tsv[.gz]), AIRR CSV (.csv[.gz]), or Parquet (.parquet). Format is inferred from the extension. Pass '-' to write TSV to stdout. Default: '<input_stem>_gracer_output.tsv' next to the input file, or 'gracer_output.tsv' when reading from stdin.",
            rich_help_panel="Input / Output",
        ),
    ] = None,
    # ── Numbering ───────────────────────────────────────────────────
    scheme: Annotated[
        Scheme,
        typer.Option(
            "--scheme",
            "-s",
            help="Numbering scheme (TCR chains support only imgt and aho; VNAR supports only imgt).",
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = Scheme.imgt,
    restrict: Annotated[
        list[Locus] | None,
        typer.Option(
            "--restrict-locus",
            help="Restrict to AIRR locus (repeatable).",
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = None,
    restrict_species: Annotated[
        str | None,
        typer.Option(
            "--restrict-species",
            help="Restrict HMM profiles and germline assignment to specific species (e.g. 'Homo sapiens')",
            rich_help_panel="Numbering",
        ),
    ] = None,
    backend: Annotated[
        Backend,
        typer.Option(
            "--backend",
            help=(
                "Alignment backend: 'hmmer' (pyhmmer, multi-domain; default), "
                "'nw' (profile Needleman-Wunsch, single domain per sequence), "
                "'igblastp' (NCBI IgBLAST, AA input), or "
                "'igblastn' (NCBI IgBLAST, NT input). The igblast backends bypass --scheme."
            ),
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = Backend.hmmer,
    score_threshold: Annotated[
        float | None,
        typer.Option(
            "--score-threshold",
            "-t",
            help="Minimum domain score. HMMER bit-scores and NW log2-odds are on different scales; default is 80 for --backend hmmer, 98 for --backend nw (equivalent stringency on typical human IG). Ignored by igblast backends.",
            rich_help_panel="Numbering",
        ),
    ] = None,
    annotate_regions: Annotated[
        bool,
        typer.Option(
            "--regions",
            "-r",
            help="Add fwr1/cdr1/fwr2/cdr2/fwr3/cdr3/fwr4 columns to output",
            rich_help_panel="Numbering",
        ),
    ] = False,
    # ── Germline assignment ─────────────────────────────────────────
    assign_germline: Annotated[
        bool,
        typer.Option(
            "--assign-germline",
            "-a",
            help="Assign the closest V/J germline genes (implied by --assign-d-gene / --assign-c-gene)",
            rich_help_panel="Germline assignment",
        ),
    ] = False,
    assign_d_gene: Annotated[
        bool,
        typer.Option(
            "--assign-d-gene",
            "-d",
            help="Assign D and D2 genes (heavy/TRB/TRD only; implies --assign-germline)",
            rich_help_panel="Germline assignment",
        ),
    ] = False,
    assign_c_gene: Annotated[
        bool,
        typer.Option(
            "--assign-c-gene",
            help="Assign C gene (implies --assign-germline)",
            rich_help_panel="Germline assignment",
        ),
    ] = False,
    # ── Execution ───────────────────────────────────────────────────
    ncpu: Annotated[
        int,
        typer.Option(
            "--ncpu",
            "-p",
            help="Number of parallel workers (0 = all CPU cores)",
            rich_help_panel="Execution",
        ),
    ] = 0,
) -> None:
    """Number sequences and write AIRR-formatted output.

    Accepts FASTA, AIRR TSV/CSV, or Parquet input (also from stdin); writes
    TSV/CSV/Parquet based on the --outfile extension. Assign V/J/D/C germlines
    and per-region FWR/CDR columns with the flags below.
    """

    if input_file is None:
        if sys.stdin.isatty():
            _err.print(
                "[bold red]Error:[/bold red] No input file provided and stdin is a TTY. "
                "Pass a file path, '-' for stdin, or see `gracer annotate --help`."
            )
            raise typer.Exit(1)
        input_file = "-"

    if input_file != "-" and not Path(input_file).is_file():
        _err.print(f"[bold red]Error:[/bold red] Input file not found: {input_file!r}")
        raise typer.Exit(1)

    if outfile is None:
        if input_file == "-":
            outfile = "gracer_output.tsv"
        else:
            _in_path = Path(input_file)
            if _in_path.suffix.lower() == ".gz":
                _in_path = _in_path.with_suffix("")
            outfile = str(_in_path.with_name(f"{_in_path.stem}_gracer_output.tsv"))

    from gracer.annotation.germline import _ensure_loaded as _load_germlines
    from gracer.runner import (airr_csv_output, airr_parquet_output,
                                  airr_tsv_output, all_species,
                                  stream_with_ids)

    _load_germlines()

    scheme_value = scheme.value

    _out_suffix = Path(outfile).suffix.lower()
    _out_base_suffix = (
        Path(Path(outfile).stem).suffix.lower() if _out_suffix == ".gz" else _out_suffix
    )
    if _out_base_suffix == ".parquet":
        output_format = "parquet"
    elif _out_base_suffix == ".csv":
        output_format = "csv"
    else:
        output_format = "tsv"

    if outfile != "-":
        out_dir = Path(outfile).parent
        if str(out_dir) != "." and not out_dir.exists():
            _err.print("[bold red]Error:[/bold red] Output directory does not exist.")
            raise typer.Exit(1)

    _LOCUS_TO_CHAIN = {
        "IGH": "H",
        "IGK": "K",
        "IGL": "L",
        "TRA": "A",
        "TRB": "B",
        "TRG": "G",
        "TRD": "D",
    }
    resolved_restrict: set[str]
    if restrict:
        resolved_restrict = {_LOCUS_TO_CHAIN[locus.value] for locus in restrict}
        if scheme_value not in ("imgt", "aho") and resolved_restrict - {"H", "K", "L"}:
            _err.print(
                f"[bold red]Error:[/bold red] TCR chains can only be numbered with IMGT or AHo schemes, "
                f"not {scheme_value!r}."
            )
            raise typer.Exit(1)
    elif scheme_value in ("imgt", "aho"):
        resolved_restrict = {"H", "K", "L", "A", "B", "G", "D"}
    else:
        # Non-IMGT/AHo scheme definitions cover IG only, not TCRs — default to IG.
        resolved_restrict = {"H", "K", "L"}

    effective_ncpu = ncpu if ncpu > 0 else None  # None → stream_with_ids uses os.cpu_count()

    species = None
    if restrict_species:
        species_lookup = {s.lower(): s for s in all_species}
        match = species_lookup.get(restrict_species.lower())
        if match is None:
            _err.print(f"[bold red]Error:[/bold red] Unknown species '{restrict_species}'.")
            raise typer.Exit(1)
        # Shark VNAR has a deleted CDR2 and non-canonical framework, so
        # Chothia/Kabat/Martin positions are undefined for it. Catch the
        # mismatch here rather than crashing deep inside the numbering pass.
        from gracer.runner import _VNAR_SPECIES_LABELS
        if match in _VNAR_SPECIES_LABELS and scheme_value not in ("imgt", "aho"):
            _err.print(
                f"[bold red]Error:[/bold red] Shark VNAR species {match!r} can only be "
                f"numbered with IMGT or AHo, not {scheme_value!r}. VNAR has a deleted "
                "CDR2 and non-canonical framework, so Chothia/Kabat/Martin positions "
                "are undefined."
            )
            raise typer.Exit(1)
        species = [match]

    igblast_mode = backend in (Backend.igblastp, Backend.igblastn)
    runner_backend = backend.value

    if igblast_mode and scheme_value != "imgt":
        _err.print(
            "[yellow]Warning:[/yellow] --scheme is ignored when --backend is 'igblastp' or 'igblastn' "
            "(IgBLAST does not produce per-residue numbering)."
        )

    # -d / -c imply --assign-germline; the underlying assignment step is a
    # prerequisite for D- and C-gene calls, so requiring the flag explicitly
    # was pure friction.
    if (assign_d_gene or assign_c_gene) and not assign_germline:
        assign_germline = True

    # Stdin is materialised (auto-detect needs to peek at bytes); file paths
    # flow through stream_with_ids untouched so tabular chunks stream.
    if input_file == "-":
        try:
            labelled_input: "str | list[tuple[str, str]]" = _stdin_id_seq_pairs(
                sequence_column, id_column="sequence_id",
            )
        except typer.Exit:
            raise
        except Exception as e:
            _err.print(f"[bold red]Error reading input:[/bold red] {e}")
            raise typer.Exit(1)
    else:
        labelled_input = input_file

    try:
        _writer = {
            "parquet": airr_parquet_output,
            "csv": airr_csv_output,
            "tsv": airr_tsv_output,
        }[output_format]
        _stream = stream_with_ids(
            labelled_input,
            scheme=scheme_value,
            restrict=resolved_restrict,
            ncpu=effective_ncpu,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            species=species,
            score_threshold=score_threshold,
            backend=runner_backend,
            sequence_column=sequence_column,
        )
        if sys.stderr.isatty():
            _stream = _progress_wrap(_stream)
        _writer(
            _stream,
            outfile,
            annotate_regions=annotate_regions or igblast_mode,
        )

    except Exception as e:
        _err.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)

    if outfile != "-":
        _err.print(f"[bold green]Wrote[/bold green] {outfile}")
