from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

# The build pipeline is imported inside the commands that use it: it pulls in
# requests and yaml (~90 ms), which every `gracer annotate` run paid for at
# CLI start-up without ever building anything.
from gracer.cli.common import _console, _die
from gracer.exceptions import DatabaseError


class Preset(str, Enum):
    """Build presets offered by ``--preset``.

    Declared statically (rather than built from ``VALID_PRESETS`` via the
    functional ``Enum()`` API) so mypy can see the members and typer can
    render the choices. ``test_preset_enum_matches_registry`` asserts this
    stays in sync with ``_PRESETS`` in ``gracer/build_database/pipeline.py``.
    """

    antibody = "antibody"
    tcr = "tcr"
    vhh = "vhh"
    vnar = "vnar"

db_app = typer.Typer(
    name="db",
    help="Manage the germline HMM database.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)


@db_app.command("build")
def build(
    build_config: Annotated[str, typer.Option(
        "--build-config",
        metavar="PATH",
        help="Path to build_config.yml to use when building the database",
    )] = "",
    preset: Annotated[list[Preset] | None, typer.Option(
        "--preset",
        help=(
            "Build preset (repeatable): 'antibody' (GENE-DB human+mouse IG), "
            "'tcr' (GENE-DB human+mouse TCR), 'vhh' (GENE-DB alpaca IGH), "
            "'vnar' (V-QUEST Chondrichthyes IGH; experimental — shark VNAR "
            "hits can only be numbered with --scheme imgt). "
            "Mutually exclusive with --build-config."
        ),
        case_sensitive=False,
    )] = None,
    custom_fasta: Annotated[list[str] | None, typer.Option(
        "--custom-fasta",
        metavar="PATH",
        help=(
            "Path to a custom IMGT-formatted FASTA to include in the build "
            "(repeatable). Sequence type (nt/aa) is auto-detected. Appends to "
            "any custom_fasta entries in --build-config; when used alone, "
            "builds a custom-only database with no remote downloads."
        ),
    )] = None,
    force: Annotated[bool, typer.Option(
        "--force", "-f",
        help="Force rebuild even if database already exists",
    )] = False,
    latest: Annotated[bool, typer.Option(
        "--latest",
        help=(
            "With --preset, fetch the newest upstream germline release instead "
            "of the versions the presets pin. Presets are pinned so that the "
            "same gracer version always builds the same database."
        ),
    )] = False,
) -> None:
    """Download germlines and build the HMM database.

    Also builds IgBLAST BLAST databases alongside the HMM database when
    ``makeblastdb`` is found in PATH.
    """
    try:
        from gracer.build_database.pipeline import build_database as _build_database_api

        _build_database_api(
            reporter=_console.print,
            preset=[p.value for p in preset] if preset else None,
            build_config=build_config or None,
            custom_fasta=custom_fasta,
            force=force,
            latest=latest,
        )
    except DatabaseError as exc:
        _die(str(exc))


@db_app.command("info")
def info() -> None:
    """Print build metadata (timestamp, version, SHA-256 hash, source species) for the current database."""
    from rich.table import Table

    try:
        from gracer.build_database.pipeline import get_database_info as _get_database_info

        metadata = _get_database_info()
    except DatabaseError as exc:
        _die(str(exc))

    meta_table = Table(show_header=False, box=None, pad_edge=False)
    meta_table.add_column(style="bold")
    meta_table.add_column(overflow="fold")
    meta_table.add_row("built_at", str(metadata.get("built_at", "unknown")))
    meta_table.add_row("gracer_version", str(metadata.get("gracer_version", "unknown")))
    meta_table.add_row("hmm_sha256", str(metadata.get("hmm_sha256", "unknown")))
    _console.print(meta_table)

    sources = metadata.get("sources") or {}
    if sources:
        sources_table = Table(title="sources", title_style="bold", title_justify="left")
        sources_table.add_column("source", style="cyan", no_wrap=True)
        sources_table.add_column("entry", overflow="fold")
        for src, entries in sources.items():
            for entry in entries:
                sources_table.add_row(src, _format_source_entry(src, entry))
        _console.print(sources_table)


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
    path: Annotated[Path | None, typer.Argument(
        help="Destination lockfile path (default: ./gracer-build.lock.yml)",
    )] = None,
) -> None:
    """Save the resolved build config (lockfile) for reproducible rebuilds."""
    try:
        from gracer.build_database.pipeline import save_build_config as _save_build_config

        out = _save_build_config(dest=path)
    except DatabaseError as exc:
        _die(str(exc))
    _console.print(f"Build config saved to [bold]{out}[/bold]")


@db_app.command("list-species")
def list_species() -> None:
    """List species and loci available from OGRDB, IMGT/GENE-DB and IMGT/V-QUEST.

    Useful when writing a custom build_config.yml.
    """
    from gracer.build_database.list_available import print_available_species

    print_available_species()
