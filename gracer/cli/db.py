from pathlib import Path
from typing import Annotated

import typer

from gracer.cli.build import (
    build_database as _build_database_api,
    get_database_info as _get_database_info,
    save_build_config as _save_build_config,
)
from gracer.cli.common import _console, _err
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
        _build_database_api(
            preset=preset,
            build_config=build_config or None,
            custom_fasta=custom_fasta,
            force=force,
        )
    except DatabaseError as exc:
        _err.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)


@db_app.command("info")
def info() -> None:
    """Print build metadata (timestamp, version, SHA-256 hash, source species) for the current database."""
    try:
        metadata = _get_database_info()
    except DatabaseError as exc:
        _err.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)
    _console.print(f"built_at:          {metadata.get('built_at', 'unknown')}")
    _console.print(f"gracer_version: {metadata.get('gracer_version', 'unknown')}")
    _console.print(f"hmm_sha256:        {metadata.get('hmm_sha256', 'unknown')}")

    sources = metadata.get("sources") or {}
    if sources:
        _console.print("sources:")
        for src, entries in sources.items():
            _console.print(f"  {src}:")
            for entry in entries:
                _console.print(f"    - {_format_source_entry(src, entry)}")


def _format_source_entry(source: str, entry: object) -> str:
    """One-line summary of a species / custom-fasta entry from the lockfile."""
    if source == "custom_fasta":
        if isinstance(entry, dict):
            return str(entry.get("path", entry))
        return str(entry)
    if not isinstance(entry, dict):
        return str(entry)
    label = entry.get("label", "?")
    qualifiers: list[str] = []
    strains = entry.get("strains")
    if strains:
        qualifiers.append(", ".join(strains))
    loci = entry.get("loci")
    if loci:
        qualifiers.append(", ".join(loci))
    version = entry.get("version")
    if version:
        qualifiers.append(str(version))
    return f"{label} ({'; '.join(qualifiers)})" if qualifiers else str(label)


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
