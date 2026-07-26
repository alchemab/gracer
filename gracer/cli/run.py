import sys
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Annotated, Iterator

import typer
import yaml

from gracer.cli.build import VALID_PRESETS, _build_database, save_build_config
from gracer.exceptions import DatabaseError
from gracer.models import SequenceResult
from gracer.cli.common import (_console, _DB_DIR, _err, _FASTA_SUFFIXES,
                                _gracer_DIR, app)


def _progress_wrap(
    results: Iterator[SequenceResult], description: str = "Annotating"
) -> Iterator[SequenceResult]:
    """Yield results while updating an indeterminate Rich progress display on
    stderr. Ticks in fixed-size chunks so overhead is negligible."""
    from rich.progress import (Progress, SpinnerColumn, TextColumn,
                               TimeElapsedColumn)

    _TICK_EVERY = 500

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TextColumn("[bold]{task.completed:,}[/bold] sequences"),
        TimeElapsedColumn(),
        console=_err,
        transient=True,
    ) as progress:
        task_id = progress.add_task(description, total=None)
        pending = 0
        for r in results:
            yield r
            pending += 1
            if pending >= _TICK_EVERY:
                progress.update(task_id, advance=pending)
                pending = 0
        if pending:
            progress.update(task_id, advance=pending)


def _read_input_file(
    filepath: str, sequence_column: str = "sequence_aa"
) -> tuple[list[str] | None, list[str]]:
    """Read sequences from a FASTA, AIRR TSV, CSV, or Parquet file, or stdin ('-').

    Returns ``(sequence_ids, sequences)``. ``sequence_ids`` is a list of
    per-sequence IDs (first whitespace-separated token of the FASTA description)
    for FASTA inputs, and ``None`` for tabular inputs (which currently fall back
    to row indices downstream).
    """
    from gracer.runner import read_fasta

    if filepath == "-":
        from Bio import SeqIO

        records = list(SeqIO.parse(sys.stdin, "fasta"))  # type: ignore[no-untyped-call]
        ids = [r.id for r in records]
        return ids, [str(r.seq) for r in records]

    path = Path(filepath)
    stem = path.stem
    suffix = path.suffix.lower()

    is_gz = suffix == ".gz"
    base_suffix = Path(stem).suffix.lower() if is_gz else suffix

    if base_suffix in _FASTA_SUFFIXES:
        ids: list[str] = []
        seqs: list[str] = []
        for desc, seq in read_fasta(filepath):
            ids.append(desc.split()[0] if desc else "")
            seqs.append(seq)
        return ids, seqs

    import pandas as pd

    if suffix == ".parquet":
        df = pd.read_parquet(filepath)
        if sequence_column not in df.columns:
            _err.print(
                f"[bold red]Error:[/bold red] Input Parquet must have a '{sequence_column}' column."
            )
            raise typer.Exit(1)
        return None, list(df[sequence_column].tolist())

    delimiter = "\t" if base_suffix == ".tsv" else ","
    df = pd.read_csv(filepath, delimiter=delimiter)
    if sequence_column not in df.columns:
        _err.print(
            f"[bold red]Error:[/bold red] Input TSV/CSV must have a '{sequence_column}' column."
        )
        raise typer.Exit(1)
    return None, list(df[sequence_column].tolist())


_EXAMPLE_FASTA = _gracer_DIR / "example_data" / "OAS_Jaffe2022_subset.fasta"

# Per-sequence expected values: (sequence_id, expected_locus, expected_v_gene_prefix)
# v_gene_prefix matches the first two dash-separated components of the v_call
# (e.g. "IGHV1-2" matches "IGHV1-2*06"). This level is stable across allele updates.
_VALIDATE_EXPECTED: list[tuple[str, str, str]] = [
    ("Jaffe2022_1_VH", "IGH", "IGHV1-2"),
    ("Jaffe2022_1_VL", "IGL", "IGLV3-25"),
    ("Jaffe2022_2_VH", "IGH", "IGHV3-74"),
    ("Jaffe2022_2_VL", "IGK", "IGKV2-28"),
    ("Jaffe2022_3_VH", "IGH", "IGHV3-23"),
    ("Jaffe2022_3_VL", "IGL", "IGLV2-23"),
    ("Jaffe2022_4_VH", "IGH", "IGHV3-33"),
    ("Jaffe2022_4_VL", "IGL", "IGLV2-23"),
    ("Jaffe2022_5_VH", "IGH", "IGHV1-2"),
    ("Jaffe2022_5_VL", "IGL", "IGLV1-51"),
]


def _run_validate() -> None:
    """Run bundled example data through the pipeline and check expected output."""
    from Bio import SeqIO

    from gracer.runner import run_gracer

    _console.print("Running validation on bundled OAS Jaffe 2022 example sequences...")

    seqs: list[str] = []
    seq_ids: list[str] = []
    for rec in SeqIO.parse(str(_EXAMPLE_FASTA), "fasta"):
        seq_ids.append(rec.id)
        seqs.append(str(rec.seq))

    results = run_gracer(seqs, scheme="imgt", assign_germline=True)

    failures: list[str] = []
    for (expected_id, expected_locus, expected_v_prefix), result, sid in zip(
        _VALIDATE_EXPECTED, results, seq_ids
    ):
        if sid != expected_id:
            failures.append(f"ID mismatch: got {sid!r}, expected {expected_id!r}")
            continue

        if not result.domains:
            failures.append(f"{sid}: no domains annotated")
            continue

        dom = result.domains[0]
        from gracer.annotation.output import _CHAIN_TYPE_TO_LOCUS
        locus = _CHAIN_TYPE_TO_LOCUS.get(dom.chain_type, dom.chain_type)
        if locus != expected_locus:
            failures.append(f"{sid}: locus {locus!r} != expected {expected_locus!r}")

        v_hit = dom.germlines.get("v_gene")
        if v_hit is None:
            failures.append(f"{sid}: no v_call assigned")
        else:
            v_call = v_hit.call
            v_gene = v_call.split("*")[0]
            if v_gene != expected_v_prefix:
                failures.append(
                    f"{sid}: v_call {v_call!r} does not match expected prefix {expected_v_prefix!r}"
                )

    if failures:
        _err.print("[bold red]VALIDATION FAILED[/bold red]")
        for msg in failures:
            _err.print(f"  [red]✗[/red] {msg}")
        raise typer.Exit(1)
    else:
        _console.print(
            f"[bold green]VALIDATION PASSED[/bold green] — "
            f"all {len(_VALIDATE_EXPECTED)} sequences annotated with expected locus and V gene"
        )


@app.command(
    context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True
)
def main(
    ctx: typer.Context,
    input_file: Annotated[
        str | None,
        typer.Argument(
            help="Input file: FASTA (.fa/.fasta/.faa[.gz]), AIRR TSV (.tsv[.gz]), CSV (.csv[.gz]), or Parquet (.parquet)"
        ),
    ] = None,
    # ── Input / Output ──────────────────────────────────────────────
    sequence_column: Annotated[
        str,
        typer.Option(
            "--sequence-column",
            "-c",
            help="Column name containing amino acid sequences in TSV/CSV/Parquet input",
            rich_help_panel="Input / Output",
        ),
    ] = "sequence_aa",
    outfile: Annotated[
        str,
        typer.Option(
            "--outfile",
            "-o",
            help="Output file path. Format is inferred from the extension: '.parquet' → Parquet, '.gz' suffix → gzip-compressed TSV, everything else → AIRR TSV.",
            rich_help_panel="Input / Output",
        ),
    ] = "gracer_output.tsv",
    # ── Numbering ───────────────────────────────────────────────────
    scheme: Annotated[
        str,
        typer.Option(
            "--scheme",
            "-s",
            help="Numbering scheme: imgt, chothia, kabat, martin, aho (case-insensitive; TCR chains support only imgt and aho)",
            rich_help_panel="Numbering",
        ),
    ] = "imgt",
    restrict: Annotated[
        list[str] | None,
        typer.Option(
            "--restrict",
            "-r",
            help="Restrict to AIRR locus names: IGH, IGK, IGL, TRA, TRB, TRG, TRD",
            rich_help_panel="Numbering",
        ),
    ] = None,
    restrict_species: Annotated[
        str | None,
        typer.Option(
            "--restrict-species",
            help="Restrict HMM profiles and germline assignment to this species (case-insensitive, e.g. 'Homo sapiens')",
            rich_help_panel="Numbering",
        ),
    ] = None,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help=(
                "Alignment backend: 'nw' (profile Needleman-Wunsch, single domain per sequence), "
                "'hmmer' (multi-domain), 'igblastp' (NCBI IgBLAST, AA input), or "
                "'igblastn' (NCBI IgBLAST, NT input). The igblast backends bypass --scheme "
            ),
            rich_help_panel="Numbering",
        ),
    ] = "nw",
    bit_score_threshold: Annotated[
        int,
        typer.Option(
            "--bit-score-threshold",
            "-t",
            help="HMMER bit score threshold",
            rich_help_panel="Numbering",
        ),
    ] = 80,
    annotate_regions: Annotated[
        bool,
        typer.Option(
            "--annotate-regions",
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
    # ── Database build ──────────────────────────────────────────────
    build: Annotated[
        bool,
        typer.Option(
            "--build",
            "-b",
            help="Download germlines and build HMM database",
            rich_help_panel="Database build",
        ),
    ] = False,
    build_config: Annotated[
        str,
        typer.Option(
            "--build-config",
            metavar="PATH",
            help="Path to build_config.yml to use when building the database",
            rich_help_panel="Database build",
        ),
    ] = "",
    preset: Annotated[
        list[str] | None,
        typer.Option(
            "--preset",
            help=(
                "Build preset (repeatable): 'antibody' (OGRDB human+mouse IG), "
                "'tcr' (GENE-DB human+mouse TCR), 'vhh' (GENE-DB alpaca IGH), "
                "'vnar' (V-QUEST Chondrichthyes IGH; experimental — shark VNAR "
                "hits can only be numbered with --scheme imgt). "
                "Mutually exclusive with --build-config."
            ),
            rich_help_panel="Database build",
        ),
    ] = None,
    custom_fasta: Annotated[
        list[str] | None,
        typer.Option(
            "--custom-fasta",
            metavar="PATH",
            help=(
                "Path to a custom IMGT-formatted FASTA to include in the build "
                "(repeatable). Sequence type (nt/aa) is auto-detected. Appends to "
                "any custom_fasta entries in --build-config; when used alone, "
                "builds a custom-only database with no remote downloads."
            ),
            rich_help_panel="Database build",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Force rebuild even if database already exists",
            rich_help_panel="Database build",
        ),
    ] = False,
    save_config: Annotated[
        bool,
        typer.Option(
            "--save-build-config",
            help="Save the resolved build config (lockfile) to ./gracer-build.lock.yml and exit",
            rich_help_panel="Database build",
        ),
    ] = False,
    build_info: Annotated[
        bool,
        typer.Option(
            "--build-info",
            help="Print build metadata (timestamp, version, SHA-256 hash) for the current database and exit",
            rich_help_panel="Database build",
        ),
    ] = False,
    list_species: Annotated[
        bool,
        typer.Option(
            "--list-species",
            help="List species and loci available from OGRDB and IMGT/GENE-DB, then exit. Useful when writing a custom build_config.yml.",
            rich_help_panel="Database build",
        ),
    ] = False,
    # ── Meta ────────────────────────────────────────────────────────
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            help="Print version and exit",
            is_eager=True,
            rich_help_panel="Meta",
        ),
    ] = False,
    validate: Annotated[
        bool,
        typer.Option(
            "--validate",
            help="Run bundled example sequences and verify expected output (checks installation)",
            rich_help_panel="Meta",
        ),
    ] = False,
) -> None:
    """AIRR-compliant numbering of antibody, TCR, VHH, and VNAR sequences."""

    if version:
        _console.print(_pkg_version("gracer"))
        raise typer.Exit(0)

    if validate:
        _run_validate()
        raise typer.Exit(0)

    if save_config:
        try:
            out = save_build_config()
        except DatabaseError as exc:
            _err.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1)
        _console.print(f"Build config saved to [bold]{out}[/bold]")
        raise typer.Exit(0)

    if build_info:
        info_path = _DB_DIR / "build_info.yml"
        if not info_path.exists():
            _err.print(
                "[bold red]Error:[/bold red] No database found. Run with --build first."
            )
            raise typer.Exit(1)
        info = yaml.safe_load(info_path.read_text())
        _console.print(f"built_at:          {info.get('built_at', 'unknown')}")
        _console.print(f"gracer_version: {info.get('gracer_version', 'unknown')}")
        _console.print(f"hmm_sha256:        {info.get('hmm_sha256', 'unknown')}")
        raise typer.Exit(0)

    if list_species:
        from gracer.build_database.list_available import print_available_species
        print_available_species()
        raise typer.Exit(0)

    if preset and not build:
        _err.print(
            "[bold red]Error:[/bold red] --preset requires --build."
        )
        raise typer.Exit(1)

    if custom_fasta and not build:
        _err.print(
            "[bold red]Error:[/bold red] --custom-fasta requires --build."
        )
        raise typer.Exit(1)

    if build:
        try:
            _build_database(
                force=force,
                build_config=build_config,
                presets=preset,
                cli_custom_fasta=custom_fasta,
            )
        except DatabaseError as exc:
            _err.print(f"[bold red]Error:[/bold red] {exc}")
            raise typer.Exit(1)
        return

    if input_file is None:
        if sys.stdin.isatty():
            _console.print(ctx.get_help())
            raise typer.Exit(0)
        input_file = "-"

    if input_file != "-" and not Path(input_file).is_file():
        _err.print(f"[bold red]Error:[/bold red] Input file not found: {input_file!r}")
        raise typer.Exit(1)

    try:
        from gracer.annotation.germline import \
            _ensure_loaded as _load_germlines
        from gracer.runner import (airr_parquet_output, airr_tsv_output,
                                      all_species, stream_gracer, valid_schemes)

        _load_germlines()
    except ImportError as e:
        _err.print(f"[bold red]Fatal Error:[/bold red] {e}")
        raise typer.Exit(1)

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        _err.print(
            f"[bold red]Error:[/bold red] Unknown scheme '{scheme}'. Choose from: {', '.join(sorted(valid_schemes))}"
        )
        raise typer.Exit(1)

    output_format = "parquet" if Path(outfile).suffix.lower() == ".parquet" else "tsv"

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
    if restrict:
        restrict_set: set[str] = set()
        for r in restrict:
            upper = r.upper()
            if upper not in _LOCUS_TO_CHAIN:
                _err.print(
                    f"[bold red]Error:[/bold red] Unknown --restrict value {r!r}. "
                    f"Choose from: {', '.join(sorted(_LOCUS_TO_CHAIN))}."
                )
                raise typer.Exit(1)
            restrict_set.add(_LOCUS_TO_CHAIN[upper])
        if scheme not in ("imgt", "aho") and restrict_set - {"H", "K", "L"}:
            _err.print(
                f"[bold red]Error:[/bold red] TCR chains can only be numbered with IMGT or AHo schemes, "
                f"not {scheme!r}."
            )
            raise typer.Exit(1)
        restrict = restrict_set
    elif scheme in ("imgt", "aho"):
        restrict = {"H", "K", "L", "A", "B", "G", "D"}
    else:
        # Non-IMGT/AHo schemes cannot number TCRs (ANARCI limitation) — default to IG only.
        restrict = {"H", "K", "L"}

    effective_ncpu = ncpu if ncpu > 0 else None  # None → run_anarci uses os.cpu_count()

    species = None
    if restrict_species:
        species_lookup = {s.lower(): s for s in all_species}
        match = species_lookup.get(restrict_species.lower())
        if match is None:
            _err.print(f"[bold red]Error:[/bold red] Unknown species '{restrict_species}'.")
            raise typer.Exit(1)
        species = [match]

    _VALID_BACKENDS = ("nw", "hmmer", "igblastp", "igblastn")
    backend = backend.lower()
    if backend not in _VALID_BACKENDS:
        _err.print(
            f"[bold red]Error:[/bold red] Unknown --backend {backend!r}. "
            f"Choose from: {', '.join(_VALID_BACKENDS)}."
        )
        raise typer.Exit(1)
    igblastp = backend == "igblastp"
    igblastn = backend == "igblastn"
    igblast_mode = igblastp or igblastn
    # stream_gracer still validates its own backend against {"nw","hmmer"};
    # the igblast branch inside the runner short-circuits before that check,
    # but pass "nw" defensively so a future change there can't trip us up.
    runner_backend = "nw" if igblast_mode else backend

    try:
        sequence_ids, sequences = _read_input_file(
            input_file, sequence_column=sequence_column
        )
    except typer.Exit:
        raise
    except Exception as e:
        _err.print(f"[bold red]Error reading input:[/bold red] {e}")
        raise typer.Exit(1)

    if igblast_mode and scheme != "imgt":
        _err.print(
            "[yellow]Warning:[/yellow] --scheme is ignored when --backend is 'igblastp' or 'igblastn' "
            "(IgBLAST does not produce per-residue numbering)."
        )

    # -d / -c imply --assign-germline; the underlying assignment step is a
    # prerequisite for D- and C-gene calls, so requiring the flag explicitly
    # was pure friction.
    if (assign_d_gene or assign_c_gene) and not assign_germline:
        assign_germline = True

    try:
        _writer = airr_parquet_output if output_format == "parquet" else airr_tsv_output
        _stream = stream_gracer(
            sequences,
            scheme=scheme,
            restrict=restrict,
            ncpu=effective_ncpu,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            species=species,
            bit_score_threshold=bit_score_threshold,
            backend=runner_backend,
            igblastp=igblastp,
            igblastn=igblastn,
        )
        if sys.stderr.isatty():
            _stream = _progress_wrap(_stream)
        _writer(
            _stream,
            outfile,
            sequence_ids=sequence_ids,
            annotate_regions=annotate_regions or igblast_mode,
        )

    except Exception as e:
        _err.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)
