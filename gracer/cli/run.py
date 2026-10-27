import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from gracer.cli.common import _die, _err, app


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

    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TextColumn("[bold]{task.completed:,}[/bold] sequences"),
        TimeElapsedColumn(),
        console=_err,
        transient=False,
    ) as progress:
        task_id = progress.add_task(description, total=None)
        yield lambda n: progress.update(task_id, advance=n)


def _stdin_id_seq_pairs(
    sequence_column: str,
    id_column: str,
) -> "Iterator[tuple[str, str]]":
    """Stream ``(id, seq)`` pairs from stdin, auto-detecting FASTA vs AIRR TSV
    from the first non-blank line.

    Only that line is read before returning, so an empty stream or a TSV
    without the sequence column still fails before numbering starts. The rest
    is consumed lazily, so a piped input of any length is never held in memory.
    """
    import itertools

    lines = iter(sys.stdin)
    first = next((line for line in lines if line.strip()), "")

    if not first:
        _die(
            "stdin is empty. "
            "Pipe FASTA or AIRR TSV data, pass a file path, or see `gracer annotate --help`."
        )

    if first.startswith(">"):
        from Bio.SeqIO.FastaIO import SimpleFastaParser

        def _fasta() -> "Iterator[tuple[str, str]]":
            for title, seq in SimpleFastaParser(itertools.chain([first], lines)):
                yield (title.split(None, 1)[0] if title.strip() else ""), seq

        return _fasta()

    import csv

    header = next(csv.reader([first], delimiter="\t"))
    if sequence_column not in header:
        _die(
            f"Input from stdin must have a '{sequence_column}' column "
            "(FASTA must start with '>', otherwise stdin is parsed as AIRR TSV)."
        )
    seq_at = header.index(sequence_column)
    id_at = header.index(id_column) if id_column in header else None

    def _tsv() -> "Iterator[tuple[str, str]]":
        rows = (r for r in csv.reader(lines, delimiter="\t") if r)
        for idx, row in enumerate(rows):
            ident = row[id_at] if id_at is not None and row[id_at] else str(idx)
            yield ident, row[seq_at]

    return _tsv()


def _resolve_restrict(restrict: "list[Locus] | None", scheme: str) -> set[str] | None:
    """The chain types of ``--restrict-locus``, or None when unset (the API
    then narrows to IG under schemes whose positions cover IG only)."""
    if not restrict:
        return None
    from gracer.loci import IG_CHAINS, LOCUS_TO_CHAIN

    chains = {LOCUS_TO_CHAIN[locus.value] for locus in restrict}
    if scheme not in ("imgt", "aho") and chains - IG_CHAINS:
        _die(f"TCR chains can only be numbered with IMGT or AHo schemes, not {scheme!r}.")
    return chains


def _resolve_species(restrict_species: list[str] | None, scheme: str) -> list[str] | None:
    """``--restrict-species`` as the database spells it (matched as the API
    matches ``species``), checked against ``scheme``."""
    if not restrict_species:
        return None
    from gracer.runner.domains import _canonical_species, scheme_supports_species

    try:
        species = _canonical_species(restrict_species)
    except ValueError as e:
        _die(str(e))
    for match in species or []:
        # Catch an unsupported scheme/species pair here rather than crashing
        # deep inside the numbering pass.
        if not scheme_supports_species(scheme, match):
            _die(
                f"Shark VNAR species {match!r} can only be "
                f"numbered with IMGT, not {scheme!r}. VNAR has a deleted "
                "CDR2 and non-canonical framework, so Chothia/Kabat/Martin/AHo "
                "positions are undefined."
            )
    return species


@app.command(
    "annotate",
    context_settings={"help_option_names": ["-h", "--help"]},
)
def annotate(
    input_file: Annotated[
        str | None,
        typer.Argument(
            help="Input file: FASTA (.fa/.fasta/.faa/.fna[.gz]), TSV (.tsv[.gz]), CSV (.csv[.gz]), or Parquet (.parquet). Omit or pass '-' to read FASTA or AIRR TSV from stdin (auto-detected)."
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
            help="Assign the closest V/J germline genes (implied by --assign-d-gene / --assign-c-gene / --fill-fwr1)",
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
    top_v_alleles: Annotated[
        int,
        typer.Option(
            "--top-v-alleles",
            min=0,
            help=(
                "List each domain's N best V alleles with their species and identities, as "
                "v_call_top / v_call_top_species / v_call_top_identities "
                "(implies --assign-germline; not with igblast backends)"
            ),
            rich_help_panel="Germline assignment",
        ),
    ] = 0,
    top_j_alleles: Annotated[
        int,
        typer.Option(
            "--top-j-alleles",
            min=0,
            help=(
                "List each domain's N best J alleles, from every allowed species, as "
                "j_call_top / j_call_top_species / j_call_top_identities "
                "(implies --assign-germline; not with igblast backends)"
            ),
            rich_help_panel="Germline assignment",
        ),
    ] = 0,
    top_v_genes: Annotated[
        int,
        typer.Option(
            "--top-v-genes",
            min=0,
            help=(
                "List each domain's N best V genes, each at its best allele's identity, as "
                "v_gene_top / v_gene_top_species / v_gene_top_identities "
                "(implies --assign-germline; not with igblast backends)"
            ),
            rich_help_panel="Germline assignment",
        ),
    ] = 0,
    top_j_genes: Annotated[
        int,
        typer.Option(
            "--top-j-genes",
            min=0,
            help=(
                "List each domain's N best J genes, from every allowed species, as "
                "j_gene_top / j_gene_top_species / j_gene_top_identities "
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
    """Number sequences and write AIRR-formatted output.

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

    from gracer.runner.tables import annotate as _annotate

    scheme_value = scheme.value

    if outfile != "-":
        out_dir = Path(outfile).parent
        if str(out_dir) != "." and not out_dir.exists():
            _die("Output directory does not exist.")

    resolved_restrict = _resolve_restrict(restrict, scheme_value)
    effective_ncpu = ncpu if ncpu > 0 else None  # None → annotate() uses os.cpu_count()
    species = _resolve_species(restrict_species, scheme_value)

    igblast_mode = backend in (Backend.igblastp, Backend.igblastn)
    runner_backend = backend.value

    if igblast_mode and scheme_value != "imgt":
        _err.print(
            "[yellow]Warning:[/yellow] --scheme is ignored when --backend is 'igblastp' or 'igblastn' "
            "(IgBLAST does not produce per-residue numbering)."
        )
    if igblast_mode and cdr_definition is not None:
        _err.print(
            "[yellow]Warning:[/yellow] --cdr-definition is ignored when --backend is 'igblastp' or "
            "'igblastn' (IgBLAST reports its own IMGT regions)."
        )
    if igblast_mode and fill_fwr1:
        _err.print(
            "[yellow]Warning:[/yellow] --fill-fwr1 is ignored when --backend is 'igblastp' or 'igblastn'."
        )
    if igblast_mode and mutations:
        _err.print(
            "[yellow]Warning:[/yellow] --mutations is ignored when --backend is 'igblastp' or 'igblastn'."
        )
    if igblast_mode and (top_v_alleles or top_j_alleles or top_v_genes or top_j_genes):
        _err.print(
            "[yellow]Warning:[/yellow] --top-v-alleles / --top-j-alleles / --top-v-genes / "
            "--top-j-genes are ignored when --backend is 'igblastp' or 'igblastn'."
        )

    # Stdin streams as a lazy (id, seq) iterator after a one-line peek for
    # format detection; file paths flow through annotate() untouched.
    if input_file == "-":
        try:
            labelled_input: str | Iterator[tuple[str, str]] = _stdin_id_seq_pairs(
                sequence_column,
                id_column="sequence_id",
            )
        except typer.Exit:
            raise
        except Exception as e:
            _err.print(f"[bold red]Error reading input:[/bold red] {e}")
            raise typer.Exit(1)
    else:
        labelled_input = input_file

    try:
        with _progress_reporter(enabled=sys.stderr.isatty()) as tick:
            _annotate(
                labelled_input,
                outfile,
                scheme=scheme_value,
                restrict=resolved_restrict,
                ncpu=effective_ncpu,
                assign_germline=assign_germline,
                assign_d_gene=assign_d_gene,
                assign_c_gene=assign_c_gene,
                fill_fwr1=fill_fwr1,
                cdr_definition=cdr_definition.value if cdr_definition else None,
                mutations=mutations,
                top_v_alleles=top_v_alleles,
                top_j_alleles=top_j_alleles,
                top_v_genes=top_v_genes,
                top_j_genes=top_j_genes,
                species=species,
                score_threshold=score_threshold,
                backend=runner_backend,
                sequence_column=sequence_column,
                annotate_regions=annotate_regions or igblast_mode or cdr_definition is not None,
                progress=tick,
            )

    except Exception as e:
        _die(str(e))

    if outfile != "-":
        _err.print(f"[bold green]Wrote[/bold green] {outfile}")
