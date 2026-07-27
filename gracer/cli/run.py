import sys
from pathlib import Path
from typing import Annotated, Iterator

import typer

from gracer.cli.common import (_console, _err, _FASTA_SUFFIXES, _gracer_DIR,
                                app)
from gracer.models import SequenceResult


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

    Stdin is auto-detected: a stream whose first non-blank line starts with ``>``
    is parsed as FASTA, otherwise as TSV (requires a header row with the
    ``sequence_column``).

    Returns ``(sequence_ids, sequences)``. ``sequence_ids`` is a list of
    per-sequence IDs (first whitespace-separated token of the FASTA description)
    for FASTA inputs, and ``None`` for tabular inputs (which currently fall back
    to row indices downstream).
    """
    from gracer.runner import read_fasta

    if filepath == "-":
        from io import StringIO

        data = sys.stdin.read()
        first = next((line for line in data.splitlines() if line.strip()), "")
        if first.startswith(">"):
            from Bio import SeqIO

            records = list(SeqIO.parse(StringIO(data), "fasta"))  # type: ignore[no-untyped-call]
            ids = [r.id for r in records]
            return ids, [str(r.seq) for r in records]

        import pandas as pd

        df = pd.read_csv(StringIO(data), delimiter="\t")
        if sequence_column not in df.columns:
            _err.print(
                f"[bold red]Error:[/bold red] Input from stdin must have a '{sequence_column}' column "
                "(FASTA must start with '>', otherwise stdin is parsed as AIRR TSV)."
            )
            raise typer.Exit(1)
        return None, list(df[sequence_column].tolist())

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


@app.command(
    "validate",
    context_settings={"help_option_names": ["-h", "--help"]},
)
def validate() -> None:
    """Run bundled example sequences and verify expected output.

    Useful for checking that the install and the built database work end-to-end.
    """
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
        str,
        typer.Option(
            "--outfile",
            "-o",
            help="Output file: AIRR TSV (.tsv[.gz]), AIRR CSV (.csv[.gz]), or Parquet (.parquet). Format is inferred from the extension.",
            rich_help_panel="Input / Output",
        ),
    ] = "gracer_output.tsv",
    # ── Numbering ───────────────────────────────────────────────────
    scheme: Annotated[
        str,
        typer.Option(
            "--scheme",
            "-s",
            help="Numbering scheme: imgt, chothia, kabat, martin, aho (TCR chains support only imgt and aho; VNAR supports only imgt)",
            rich_help_panel="Numbering",
        ),
    ] = "imgt",
    restrict: Annotated[
        list[str] | None,
        typer.Option(
            "--restrict-locus",
            help="Restrict to AIRR locus names: IGH, IGK, IGL, TRA, TRB, TRG, TRD",
            rich_help_panel="Numbering",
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
    """AIRR-schema numbering, germline assignment, and region extraction for antibody (IG), TCR, VHH, and VNAR sequences."""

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

    try:
        from gracer.annotation.germline import \
            _ensure_loaded as _load_germlines
        from gracer.runner import (airr_csv_output, airr_parquet_output,
                                      airr_tsv_output, all_species,
                                      stream_gracer, valid_schemes)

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
    if restrict:
        restrict_set: set[str] = set()
        for r in restrict:
            upper = r.upper()
            if upper not in _LOCUS_TO_CHAIN:
                _err.print(
                    f"[bold red]Error:[/bold red] Unknown --restrict-locus value {r!r}. "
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
        _writer = {
            "parquet": airr_parquet_output,
            "csv": airr_csv_output,
            "tsv": airr_tsv_output,
        }[output_format]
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
