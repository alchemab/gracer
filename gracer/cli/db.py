from pathlib import Path
from typing import Annotated

import typer
import yaml

from gracer.cli.build import _build_database
from gracer.cli.build import save_build_config as _save_build_config
from gracer.cli.common import _console, _DB_DIR, _err
from gracer.exceptions import DatabaseError

db_app = typer.Typer(
    name="db",
    help="Manage the germline HMM database.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)


@db_app.command("build")
def build(
    build_config: Annotated[
        str,
        typer.Option(
            "--build-config",
            metavar="PATH",
            help="Path to build_config.yml to use when building the database",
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
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help="Force rebuild even if database already exists",
        ),
    ] = False,
) -> None:
    """Download germlines and build the HMM database.

    Also builds IgBLAST BLAST databases alongside the HMM database when
    ``makeblastdb`` is found in PATH.
    """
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


@db_app.command("info")
def info() -> None:
    """Print build metadata (timestamp, version, SHA-256 hash) for the current database."""
    info_path = _DB_DIR / "build_info.yml"
    if not info_path.exists():
        _err.print(
            "[bold red]Error:[/bold red] No database found. Run `gracer db build` first."
        )
        raise typer.Exit(1)
    metadata = yaml.safe_load(info_path.read_text())
    _console.print(f"built_at:          {metadata.get('built_at', 'unknown')}")
    _console.print(f"gracer_version: {metadata.get('gracer_version', 'unknown')}")
    _console.print(f"hmm_sha256:        {metadata.get('hmm_sha256', 'unknown')}")


@db_app.command("save-config")
def save_config(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="Destination lockfile path (default: ./gracer-build.lock.yml)",
        ),
    ] = None,
) -> None:
    """Save the resolved build config (lockfile) for reproducible rebuilds."""
    try:
        out = _save_build_config(dest=path)
    except DatabaseError as exc:
        _err.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)
    _console.print(f"Build config saved to [bold]{out}[/bold]")


@db_app.command("list-species")
def list_species() -> None:
    """List species and loci available from OGRDB and IMGT/GENE-DB.

    Useful when writing a custom build_config.yml.
    """
    from gracer.build_database.list_available import print_available_species

    print_available_species()
