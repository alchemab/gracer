import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from gracer.cli.common import _USER_ERRORS, _die, _err, app


class Scheme(str, Enum):
    imgt = "imgt"
    chothia = "chothia"
    chothia_legacy = "chothia_legacy"
    kabat = "kabat"
    martin = "martin"
    aho = "aho"


class CdrDefinition(str, Enum):
    imgt = "imgt"
    kabat = "kabat"
    chothia = "chothia"
    chothia_legacy = "chothia_legacy"
    abm = "abm"
    contact = "contact"
    north = "north"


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


# The --scheme and --restrict-locus options, as annotate and renumber share them.
SchemeOption = Annotated[
    Scheme,
    typer.Option(
        "--scheme",
        "-s",
        help="Numbering scheme (TCR chains support only imgt and aho; VNAR supports only imgt).",
        rich_help_panel="Numbering",
        case_sensitive=False,
    ),
]
LocusOption = Annotated[
    list[Locus] | None,
    typer.Option(
        "--restrict-locus",
        help="Restrict to AIRR locus (repeatable).",
        rich_help_panel="Numbering",
        case_sensitive=False,
    ),
]


@contextmanager
def _progress_reporter(
    enabled: bool,
    description: str = "Annotating",
) -> Iterator["Callable[[int], None] | None"]:
    """Yield a callback that advances an indeterminate Rich progress display on
    stderr, or ``None`` when ``enabled`` is False.

    ``tables.annotate`` calls the callback with the number of input sequences
    finished since the last call, so the CLI gets its display without
    reimplementing the pipeline.
    """
    if not enabled:
        yield None
        return

    from rich.progress import Progress, SpinnerColumn, TaskID, TextColumn, TimeElapsedColumn

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TextColumn("[bold]{task.completed:,}[/bold] sequences"),
        TimeElapsedColumn(),
        console=_err,
        transient=False,
    )
    task_id: TaskID | None = None

    def tick(n: int) -> None:
        # Started on the first tick, so an option the API rejects before
        # reading any input prints its error without a progress line above it.
        nonlocal task_id
        if task_id is None:
            progress.start()
            task_id = progress.add_task(description, total=None)
        progress.update(task_id, advance=n)

    try:
        yield tick
    finally:
        progress.stop()


def _stdin_sequences(sequence_column: str) -> "Iterator[str]":
    """Stream the sequence of every record on stdin, auto-detecting FASTA vs
    AIRR TSV from the first non-blank line.

    Only that line is read before returning, so an empty stream or a TSV
    without the sequence column still fails before numbering starts. The rest
    is consumed lazily, so a piped input of any length is never held in memory.
    """
    import io
    import itertools

    # Piped stdin is decoded with the locale codec, but file input and all
    # output are UTF-8: read stdin the same way, dropping a BOM as the file
    # readers do. Nothing has been read yet, so the codec can still change.
    stdin = sys.stdin
    if isinstance(stdin, io.TextIOWrapper):
        stdin.reconfigure(encoding="utf-8-sig")
    lines = iter(stdin)
    first = next((line for line in lines if line.strip()), "")

    if not first:
        _die(
            "stdin is empty. "
            "Pipe FASTA or AIRR TSV data, pass a file path, or see `gracer annotate --help`."
        )

    if first.startswith(">"):
        from gracer.io import parse_fasta

        def _fasta() -> "Iterator[str]":
            for _title, seq in parse_fasta(itertools.chain([first], lines)):
                yield seq

        return _fasta()

    import csv

    def _unreadable(e: csv.Error) -> ValueError:
        # Such as a cell over the csv module's size limit: bad input, so a
        # ValueError, as file input raises for its parse errors.
        return ValueError(f"Cannot read input from stdin: {e}")

    try:
        header = next(csv.reader([first], delimiter="\t"))
    except csv.Error as e:
        raise _unreadable(e) from e
    if sequence_column not in header:
        _die(
            f"Input from stdin must have a '{sequence_column}' column "
            "(FASTA must start with '>', otherwise stdin is parsed as AIRR TSV)."
        )
    seq_at = header.index(sequence_column)

    def _tsv() -> "Iterator[str]":
        # A short row is padded with empty cells, as file input pads it: a
        # missing sequence is an unannotated row.
        width = len(header)
        # A whitespace-only line is a blank line to pandas when the table has
        # several columns, but a (blank) record in a one-column one.
        rows = (
            r + [""] * (width - len(r))
            for r in csv.reader(lines, delimiter="\t")
            if r and (width == 1 or len(r) > 1 or r[0].strip())
        )
        try:
            for row in rows:
                yield row[seq_at]
        except csv.Error as e:
            raise _unreadable(e) from e

    return _tsv()


def _resolve_species(
    restrict_species: list[str] | None, scheme: str, cdr_definition: str | None = None
) -> list[str] | None:
    """``--restrict-species`` as the database spells it (matched as the API
    matches ``species``), checked against ``scheme`` and ``cdr_definition``."""
    if not restrict_species:
        return None
    from gracer.exceptions import GracerError
    from gracer.runner.domains import _canonical_species, scheme_supports_species

    try:
        species = _canonical_species(restrict_species)
    except (ValueError, GracerError) as e:
        _die(str(e))
    for match in species or []:
        # Catch an unsupported scheme/species pair here rather than crashing
        # deep inside the numbering pass.
        if not scheme_supports_species(scheme, match, cdr_definition):
            used = scheme if scheme != "imgt" else f"--cdr-definition {cdr_definition}"
            _die(
                f"Shark VNAR species {match!r} can only be numbered with IMGT "
                f"positions and IMGT CDRs, not {used!r}. VNAR has a deleted CDR2 "
                "and non-canonical framework, so Chothia/Kabat/Martin/AHo "
                "positions and CDRs are undefined."
            )
    return species


@app.command("annotate")
def annotate(
    input_file: Annotated[
        str | None,
        typer.Argument(
            help="Input file: FASTA (.fa/.fasta/.faa/.fna[.gz]), TSV (.tsv[.gz]), CSV (.csv[.gz]), or Parquet (.parquet). Omit or pass '-' to read FASTA or AIRR TSV from stdin (auto-detected)."
        ),
    ] = None,
    # ── Input / Output ──────────────────────────────────────────────
    sequence_column: Annotated[
        str | None,
        typer.Option(
            "--sequence-column",
            "-c",
            help=(
                "Column name containing the sequences. Default: 'sequence_aa', or "
                "'sequence' for nucleotide input (--nucleotide or --backend igblastn)"
            ),
            rich_help_panel="Input / Output",
        ),
    ] = None,
    nucleotide: Annotated[
        bool,
        typer.Option(
            "--nucleotide",
            "-n",
            help=(
                "Input is nucleotide sequences: hmmer/nw translate each read and number its "
                "best-scoring frame, writing the read to 'sequence'. Implied by "
                "--backend igblastn; not with igblastp"
            ),
            rich_help_panel="Input / Output",
        ),
    ] = False,
    outfile: Annotated[
        str | None,
        typer.Option(
            "--outfile",
            "-o",
            help="Output file: AIRR TSV (.tsv[.gz]), AIRR CSV (.csv[.gz]), or Parquet (.parquet). Format is inferred from the extension. Pass '-' to write TSV to stdout. Default: '<input_stem>_gracer_output.tsv' next to the input file, or 'gracer_output.tsv' when reading from stdin.",
            rich_help_panel="Input / Output",
        ),
    ] = None,
    airr_strict: Annotated[
        bool,
        typer.Option(
            "--airr-strict",
            help=(
                "Write every column the AIRR Rearrangement schema requires, empty where "
                "gracer has no value (the nucleotide alignments and CIGARs on amino-acid "
                "input), so the file passes AIRR validation. Implies --regions."
            ),
            rich_help_panel="Input / Output",
        ),
    ] = False,
    # ── Numbering ───────────────────────────────────────────────────
    scheme: SchemeOption = Scheme.imgt,
    restrict: LocusOption = None,
    restrict_species: Annotated[
        list[str] | None,
        typer.Option(
            "--restrict-species",
            help=(
                "Restrict HMM profiles and germline assignment to a species, e.g. "
                "'Homo sapiens' (repeatable)"
            ),
            rich_help_panel="Numbering",
        ),
    ] = None,
    backend: Annotated[
        Backend,
        typer.Option(
            "--backend",
            help=(
                "Alignment backend: 'hmmer' (pyhmmer, multi-domain; default), "
                "'nw' (profile Needleman-Wunsch, multi-domain, faster), "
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
            help="Minimum domain score. HMMER bit-scores and NW log2-odds are on different scales; default is 80 for --backend hmmer; for --backend nw it scales with the query's length (98 for a V domain), matching hmmer's stringency. Ignored by igblast backends.",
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
    cdr_definition: Annotated[
        CdrDefinition | None,
        typer.Option(
            "--cdr-definition",
            help=(
                "CDR/FWR boundaries to use regardless of --scheme, e.g. Kabat CDRs on IMGT "
                "numbering (default: the scheme's own). Antibody chains only, apart from imgt. "
                "Implies --regions."
            ),
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = None,
    # ── Germline assignment ─────────────────────────────────────────
    assign_germline: Annotated[
        bool,
        typer.Option(
            "--assign-germline",
            "-a",
            help=(
                "Assign the closest V/J germline genes (implied by --assign-d-gene / "
                "--assign-c-gene / --fill-fwr1 / --mutations / --top-germlines)"
            ),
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
    fill_fwr1: Annotated[
        bool,
        typer.Option(
            "--fill-fwr1",
            help=(
                "For domains starting inside FWR1, report the missing residues from the V germline "
                "call as fwr1_fill_aa (implies --assign-germline; not with igblast backends)"
            ),
            rich_help_panel="Germline assignment",
        ),
    ] = False,
    mutations: Annotated[
        bool,
        typer.Option(
            "--mutations",
            help=(
                "List where each domain differs from its V and J germline calls as "
                "v_mutations_aa / j_mutations_aa, e.g. S35T,G58D, labelled in --scheme "
                "(implies --assign-germline; not with igblast backends)"
            ),
            rich_help_panel="Germline assignment",
        ),
    ] = False,
    top_germlines: Annotated[
        int,
        typer.Option(
            "--top-germlines",
            min=0,
            help=(
                "List each domain's N best V genes and N best J genes, each named by its best "
                "allele, with species and identities, as v_call_top / v_call_top_species / "
                "v_call_top_identities and the j_call_top equivalents "
                "(implies --assign-germline; not with igblast backends)"
            ),
            rich_help_panel="Germline assignment",
        ),
    ] = 0,
    # ── Execution ───────────────────────────────────────────────────
    ncpu: Annotated[
        int,
        typer.Option(
            "--ncpu",
            "-p",
            min=0,
            help="Number of parallel workers (0 = all CPU cores)",
            rich_help_panel="Execution",
        ),
    ] = 0,
) -> None:
    """Number and annotate sequences; write AIRR output.

    Accepts FASTA, AIRR TSV/CSV, or Parquet input (also from stdin); writes
    TSV/CSV/Parquet based on the --outfile extension. Assign V/J/D/C germlines
    and per-region FWR/CDR columns with the flags below.
    """

    if input_file is None:
        if sys.stdin.isatty():
            _die(
                "No input file provided and stdin is a TTY. "
                "Pass a file path, '-' for stdin, or see `gracer annotate --help`."
            )
        input_file = "-"

    if input_file != "-" and not Path(input_file).is_file():
        _die(f"Input file not found: {input_file!r}")

    if outfile is None:
        if input_file == "-":
            outfile = "gracer_output.tsv"
        else:
            _in_path = Path(input_file)
            if _in_path.suffix.lower() == ".gz":
                _in_path = _in_path.with_suffix("")
            outfile = str(_in_path.with_name(f"{_in_path.stem}_gracer_output.tsv"))

    from gracer.runner.core import _sequence_column
    from gracer.runner.provenance import sidecar_path
    from gracer.runner.tables import annotate as _annotate

    scheme_value = scheme.value

    igblast_mode = backend in (Backend.igblastp, Backend.igblastn)
    # IgBLAST ignores --scheme and --cdr-definition, so they can't rule out a
    # species there. The API checks --restrict-locus, and skips it for igblast.
    check_scheme = "imgt" if igblast_mode else scheme_value
    check_cdr = None if igblast_mode or cdr_definition is None else cdr_definition.value
    effective_ncpu = ncpu if ncpu > 0 else None  # None → every available CPU
    species = _resolve_species(restrict_species, check_scheme, check_cdr)
    runner_backend = backend.value

    if igblast_mode:
        ignored = [
            (
                "--scheme",
                scheme_value != "imgt",
                " (IgBLAST does not produce per-residue numbering)",
            ),
            (
                "--cdr-definition",
                cdr_definition is not None,
                " (IgBLAST reports its own IMGT regions)",
            ),
            ("--assign-c-gene", assign_c_gene, " (the IgBLAST backends call no C genes)"),
            ("--fill-fwr1", fill_fwr1, ""),
            ("--mutations", mutations, ""),
            ("--top-germlines", top_germlines, ""),
        ]
        for flag, given, why in ignored:
            if given:
                _err.print(
                    f"[yellow]Warning:[/yellow] {flag} is ignored when --backend is 'igblastp' "
                    f"or 'igblastn'{why}."
                )

    # Stdin streams as a lazy iterator of sequences after a one-line peek for
    # format detection; file paths flow through annotate() untouched.
    if input_file == "-":
        try:
            source: str | Iterator[str] = _stdin_sequences(
                _sequence_column(sequence_column, runner_backend, nucleotide)
            )
        except _USER_ERRORS as e:
            _die(f"Cannot read input from stdin: {e}")
    else:
        source = input_file

    try:
        with _progress_reporter(enabled=sys.stderr.isatty()) as tick:
            _annotate(
                source,
                outfile,
                scheme=scheme_value,
                restrict=[locus.value for locus in restrict] if restrict else None,
                ncpu=effective_ncpu,
                assign_germline=assign_germline,
                assign_d_gene=assign_d_gene,
                assign_c_gene=assign_c_gene,
                fill_fwr1=fill_fwr1,
                cdr_definition=cdr_definition.value if cdr_definition else None,
                mutations=mutations,
                top_germlines=top_germlines,
                species=species,
                score_threshold=score_threshold,
                backend=runner_backend,
                sequence_column=sequence_column,
                nucleotide=nucleotide,
                airr_strict=airr_strict,
                # A CDR definition implies regions in the API itself.
                annotate_regions=annotate_regions or igblast_mode,
                progress=tick,
            )

    except _USER_ERRORS as e:
        _die(str(e))

    if outfile != "-":
        _err.print(
            f"[bold green]Wrote[/bold green] {escape(outfile)} "
            f"(run record: {escape(str(sidecar_path(outfile)))})"
        )
