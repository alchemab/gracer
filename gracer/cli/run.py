import sys
from importlib.metadata import version as _pkg_version
from pathlib import Path
from textwrap import wrap
from typing import Annotated

import typer
import yaml

from gracer.cli.build import _build_database, save_build_config
from gracer.cli.common import (_console, _DB_DIR, _err, _FASTA_SUFFIXES,
                                _gracer_DIR, app)


def _read_input_file(filepath: str, sequence_column: str = "sequence_aa") -> list[str]:
    """Read sequences from a FASTA, AIRR TSV, CSV, or Parquet file, or stdin ('-')."""
    from gracer.runner import read_fasta

    if filepath == "-":
        from Bio import SeqIO

        return [str(r.seq) for r in SeqIO.parse(sys.stdin, "fasta")]  # type: ignore[no-untyped-call]

    path = Path(filepath)
    stem = path.stem
    suffix = path.suffix.lower()

    is_gz = suffix == ".gz"
    base_suffix = Path(stem).suffix.lower() if is_gz else suffix

    if base_suffix in _FASTA_SUFFIXES or (is_gz and base_suffix in _FASTA_SUFFIXES):
        return [seq for _, seq in read_fasta(filepath)]

    import pandas as pd

    if suffix == ".parquet":
        df = pd.read_parquet(filepath)
        if sequence_column not in df.columns:
            _err.print(
                f"[bold red]Error:[/bold red] Input Parquet must have a '{sequence_column}' column."
            )
            raise typer.Exit(1)
        return list(df[sequence_column].tolist())

    delimiter = "\t" if base_suffix == ".tsv" else ","
    df = pd.read_csv(filepath, delimiter=delimiter)
    if sequence_column not in df.columns:
        _err.print(
            f"[bold red]Error:[/bold red] Input TSV/CSV must have a '{sequence_column}' column."
        )
        raise typer.Exit(1)
    return list(df[sequence_column].tolist())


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
            help="Input file: FASTA (.fa/.fasta/.faa[.gz]), AIRR TSV (.tsv), CSV (.csv[.gz]), or Parquet (.parquet)"
        ),
    ] = None,
    sequence_column: Annotated[
        str,
        typer.Option(
            "--sequence-column",
            "-c",
            help="Column name containing amino acid sequences in TSV/CSV/Parquet input (default: sequence_aa)",
        ),
    ] = "sequence_aa",
    version: Annotated[
        bool,
        typer.Option("--version", "-v", help="Print version and exit", is_eager=True),
    ] = False,
    validate: Annotated[
        bool,
        typer.Option(
            "--validate",
            help="Run bundled example sequences and verify expected output (checks installation)",
        ),
    ] = False,
    build: Annotated[
        bool,
        typer.Option(
            "--build",
            "-b",
            help="Download germlines and build HMM database",
        ),
    ] = False,
    build_config: Annotated[
        str,
        typer.Option(
            "--build-config",
            metavar="PATH",
            help="Path to build_config.yml to use when building the database",
        ),
    ] = "",
    force: Annotated[
        bool,
        typer.Option(
            "--force", "-f", help="Force rebuild even if database already exists"
        ),
    ] = False,
    save_config: Annotated[
        bool,
        typer.Option(
            "--save-build-config",
            help="Save the resolved build config (lockfile) to ./gracer-build.lock.yml and exit",
        ),
    ] = False,
    database_info: Annotated[
        bool,
        typer.Option(
            "--database-info",
            help="Print build metadata (timestamp, version, SHA-256 hash) for the current database and exit",
        ),
    ] = False,
    outfile: Annotated[
        str,
        typer.Option(
            "--outfile",
            "-o",
            help="Output AIRR TSV file path (default: anarci_output.tsv)",
        ),
    ] = "gracer_output.tsv",
    scheme: Annotated[
        str,
        typer.Option(
            "--scheme",
            "-s",
            help="Numbering scheme: imgt, chothia, kabat, martin, aho, wolfguy",
        ),
    ] = "imgt",
    restrict: Annotated[
        list[str] | None,
        typer.Option(
            "--restrict",
            "-r",
            help="Restrict to chain types. Accepts AIRR locus names (IGH, IGK, IGL, TRA, TRB, TRG, TRD) "
            "or legacy shortcuts: ig, tr, heavy, light, H, K, L, A, B, G, D",
        ),
    ] = None,
    hitfile: Annotated[
        str | None,
        typer.Option("--outfile-hits", "-ht", help="Output file for domain hit tables"),
    ] = None,
    ncpu: Annotated[
        int,
        typer.Option(
            "--ncpu", "-p", help="Number of parallel workers (default: all CPU cores)"
        ),
    ] = 0,
    assign_germline: Annotated[
        bool,
        typer.Option(
            "--assign-germline", "-a", help="Assign the closest V/J germline genes"
        ),
    ] = False,
    assign_d_gene: Annotated[
        bool,
        typer.Option(
            "--assign-d-gene", "-d", help="Assign D gene (heavy/TRB/TRD only; requires --assign-germline)"
        ),
    ] = False,
    assign_c_gene: Annotated[
        bool,
        typer.Option(
            "--assign-c-gene", "-c", help="Assign C gene (requires --assign-germline)"
        ),
    ] = False,
    use_species: Annotated[
        str | None,
        typer.Option(
            "--use-species", help="Restrict germline assignment to this species"
        ),
    ] = None,
    bit_score_threshold: Annotated[
        int,
        typer.Option(
            "--bit-score-threshold", "-t", help="HMMER bit score threshold (default 80)"
        ),
    ] = 80,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Alignment backend: 'hmmer' (default, accurate) or 'profile_nw' (~3x faster, single domain per sequence)",
        ),
    ] = "hmmer",
    annotate_regions: Annotated[
        bool,
        typer.Option(
            "--annotate-regions",
            "-R",
            help="Add fwr1/cdr1/fwr2/cdr2/fwr3/cdr3/fwr4 columns to output",
        ),
    ] = False,
    igblastp: Annotated[
        bool,
        typer.Option(
            "--igblastp",
            help="Use igblastp (AA input) instead of HMM pipeline for annotation and germline assignment",
        ),
    ] = False,
    igblastn: Annotated[
        bool,
        typer.Option(
            "--igblastn",
            help="Use igblastn (NT input) instead of HMM pipeline for annotation and germline assignment",
        ),
    ] = False,
    strict_airr: Annotated[
        bool,
        typer.Option(
            "--strict-airr",
            help="Suppress GRACER-specific extension columns; emit only AIRR-standard fields (plus numbered positions)",
        ),
    ] = False,
) -> None:
    """AIRR compliant antibody and TCR sequence numbering."""

    if version:
        _console.print(_pkg_version("gracer"))
        raise typer.Exit(0)

    if validate:
        _run_validate()
        raise typer.Exit(0)

    if save_config:
        out = save_build_config()
        _console.print(f"Build config saved to [bold]{out}[/bold]")
        raise typer.Exit(0)

    if database_info:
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

    if build:
        _build_database(
            force=force,
            build_config=build_config,
        )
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
        from gracer.runner import (airr_tsv_output, all_species,
                                      stream_gracer, valid_schemes)

        _load_germlines()
    except ImportError as e:
        _err.print(f"[bold red]Fatal Error:[/bold red] {e}")
        raise typer.Exit(1)

    if scheme not in valid_schemes:
        _err.print(
            f"[bold red]Error:[/bold red] Unknown scheme '{scheme}'. Choose from: {', '.join(sorted(valid_schemes))}"
        )
        raise typer.Exit(1)

    if outfile != "-":
        out_dir = Path(outfile).parent
        if str(out_dir) != "." and not out_dir.exists():
            _err.print("[bold red]Error:[/bold red] Output directory does not exist.")
            raise typer.Exit(1)

    hit_path = None
    if hitfile:
        p = Path(hitfile)
        if p.parent != Path(".") and not p.parent.exists():
            _err.print(
                "[bold red]Error:[/bold red] Hit output file directory does not exist."
            )
            raise typer.Exit(1)
        hit_path = hitfile

    # Accept both AIRR locus names and legacy single-letter / group shortcuts
    _locus_to_chain = {
        "IGH": "H",
        "IGK": "K",
        "IGL": "L",
        "TRA": "A",
        "TRB": "B",
        "TRG": "G",
        "TRD": "D",
    }
    _group_to_chains = {
        "ig": ["H", "K", "L"],
        "tr": ["A", "B", "G", "D"],
        "heavy": ["H"],
        "light": ["K", "L"],
    }
    if restrict:
        restrict_set: set[str] = set()
        for r in restrict:
            upper = r.upper()
            if upper in _locus_to_chain:
                restrict_set.add(_locus_to_chain[upper])
            else:
                restrict_set.update(_group_to_chains.get(r.lower(), [r.upper()]))
        restrict = restrict_set
    else:
        restrict = {"H", "K", "L", "A", "B", "G", "D"}

    effective_ncpu = ncpu if ncpu > 0 else None  # None → run_anarci uses os.cpu_count()

    if scheme not in ("imgt", "aho") and restrict - {"H", "K", "L"}:
        _err.print(
            f"[yellow]Warning:[/yellow] Non-IG chains cannot be numbered with {scheme}. Ignoring."
        )
        restrict -= {"A", "B", "G", "D"}

    species = None
    if use_species:
        if use_species not in all_species:
            _err.print(f"[bold red]Error:[/bold red] Unknown species '{use_species}'.")
            raise typer.Exit(1)
        species = [use_species]

    try:
        sequences = _read_input_file(input_file, sequence_column=sequence_column)
    except typer.Exit:
        raise
    except Exception as e:
        _err.print(f"[bold red]Error reading input:[/bold red] {e}")
        raise typer.Exit(1)

    if igblastp or igblastn:
        if igblastp and igblastn:
            _err.print("[bold red]Error:[/bold red] --igblastp and --igblastn are mutually exclusive.")
            raise typer.Exit(1)
        if backend != "hmmer":
            _err.print("[yellow]Warning:[/yellow] --backend is ignored when --igblastp/--igblastn is set.")
        if scheme != "imgt":
            _err.print("[yellow]Warning:[/yellow] --scheme is ignored when --igblastp/--igblastn is set.")

    try:
        results = airr_tsv_output(
            stream_gracer(
                sequences,
                scheme=scheme,
                restrict=restrict,
                ncpu=effective_ncpu,
                assign_germline=assign_germline,
                assign_d_gene=assign_d_gene,
                assign_c_gene=assign_c_gene,
                species=species,
                bit_score_threshold=bit_score_threshold,
                backend=backend,
                igblastp=igblastp,
                igblastn=igblastn,
            ),
            outfile,
            annotate_regions=annotate_regions or igblastp or igblastn,
            strict_airr=strict_airr,
        )

        if hit_path:
            _hit_fields = [
                "id",
                "description",
                "evalue",
                "bitscore",
                "bias",
                "query_start",
                "query_end",
            ]
            with open(hit_path, "w") as f:
                print("# Hit file for gracer", file=f)
                for i, result in enumerate(results):
                    print("NAME    ", i, file=f)
                    print(
                        "SEQUENCE "
                        + "\n".join(
                            "\nSEQUENCE ".join(wrap(block, width=71))
                            for block in result.sequence.splitlines()
                        ),
                        file=f,
                    )
                    if result.hit_table:
                        pad = max(
                            max(
                                len(str(entry[k]))
                                for entry in result.hit_table
                                for k in _hit_fields
                            ),
                            max(len(k) for k in _hit_fields),
                        )
                        print(" ".join(k.rjust(pad) for k in _hit_fields), file=f)
                        for entry in result.hit_table:
                            print(
                                " ".join(str(entry[k]).rjust(pad) for k in _hit_fields),
                                file=f,
                            )
                    print("//", file=f)

    except Exception as e:
        _err.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)
