from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

# The build pipeline is imported inside the commands that use it: it pulls in
# yaml and the build steps, which every `gracer annotate` run paid for at CLI
# start-up without ever building anything. pyhmmer and requests are imported
# only by the steps that build or download.
from gracer.cli.common import _console, _die
from gracer.exceptions import DatabaseError


class Preset(str, Enum):
    """Build presets offered by ``--preset``.

    Declared statically (rather than built from ``VALID_PRESETS`` via the
    functional ``Enum()`` API) so mypy can see the members and typer can
    render the choices. ``test_preset_enum_matches_registry`` asserts this
    stays in sync with ``_PRESETS`` in ``gracer/germline_db/builder/config.py``.
    """

    antibody = "antibody"
    tcr = "tcr"
    vhh = "vhh"
    vnar = "vnar"
    vertebrate = "vertebrate"


db_app = typer.Typer(
    name="db",
    help="Manage the germline HMM database.",
    no_args_is_help=True,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _report(message: str) -> None:
    """Build progress, unwrapped: the lines carry URLs and paths, which a
    hard wrap at the terminal width (80 columns when piped) breaks mid-word."""
    _console.print(message, soft_wrap=True)


@db_app.command("build")
def build(
    build_config: Annotated[
        str,
        typer.Option(
            "--build-config",
            metavar="PATH",
            help=(
                "Build config or exported lockfile to build from (see `gracer db "
                "init-config` for an annotated template). Relative custom_fasta "
                "paths in it resolve against its directory."
            ),
        ),
    ] = "",
    preset: Annotated[
        list[Preset] | None,
        typer.Option(
            "--preset",
            help=(
                "Build preset (repeatable): 'antibody' (GENE-DB human IG), "
                "'tcr' (GENE-DB human+mouse TCR), 'vhh' (GENE-DB alpaca IGH), "
                "'vnar' (V-QUEST Chondrichthyes IGH; experimental — shark VNAR "
                "hits can only be numbered with --scheme imgt), 'vertebrate' "
                "(one IG panel per clade: human, mouse, rabbit, alpaca, chicken, "
                "trout, shark; for mining mixed-origin data). "
                "Mutually exclusive with --build-config."
            ),
            case_sensitive=False,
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
    latest: Annotated[
        bool,
        typer.Option(
            "--latest",
            help=(
                "With --preset, fetch the newest upstream germline release instead "
                "of the versions the presets pin. Presets are pinned so that the "
                "same gracer version always builds the same database."
            ),
        ),
    ] = False,
    allow_mismatch: Annotated[
        bool,
        typer.Option(
            "--allow-mismatch",
            help=(
                "Install the build even if it does not reproduce the hashes in the "
                "--build-config lockfile. Without it, a mismatch fails and leaves "
                "the installed database unchanged."
            ),
        ),
    ] = False,
) -> None:
    """Download germlines and build the HMM database.

    Name what to build with --preset, --build-config, or --custom-fasta alone.
    Also builds IgBLAST BLAST databases alongside the HMM database when
    ``makeblastdb`` is found in PATH.
    """
    try:
        from gracer.germline_db.builder.pipeline import build_database as _build_database_api

        _build_database_api(
            reporter=_report,
            preset=[p.value for p in preset] if preset else None,
            build_config=build_config or None,
            custom_fasta=custom_fasta,
            force=force,
            latest=latest,
            allow_mismatch=allow_mismatch,
        )
    except DatabaseError as exc:
        _die(str(exc))


@db_app.command("info")
def info() -> None:
    """Print build metadata (timestamp, version, SHA-256 hashes, filters, source species) for the current database."""
    from rich.table import Table

    try:
        from gracer.germline_db.builder.pipeline import describe_source_entry, previous_lockfiles
        from gracer.germline_db.builder.pipeline import get_database_info as _get_database_info

        metadata = _get_database_info()
    except DatabaseError as exc:
        _die(str(exc))

    # Plain lines rather than a table: a table wraps the 64-character hashes at
    # 80 columns, and a hash is only useful if it can be copied whole.
    rows = {
        "built_at": metadata.get("built_at", "unknown"),
        "gracer_version": metadata.get("gracer_version", "unknown"),
        "hmm_sha256": metadata.get("hmm_sha256", "unknown"),
        "database_sha256": metadata.get("database_sha256", "not recorded"),
        **(metadata.get("filters") or {}),
    }
    width = max(map(len, rows)) + 2
    for key, value in rows.items():
        _console.print(f"[bold]{key:<{width}}[/bold]{value}", soft_wrap=True)

    sources = metadata.get("sources") or {}
    if sources:
        sources_table = Table(title="sources", title_style="bold", title_justify="left")
        sources_table.add_column("source", style="cyan", no_wrap=True)
        sources_table.add_column("entry", overflow="fold")
        for src, entries in sources.items():
            for entry in entries:
                sources_table.add_row(src, describe_source_entry(src, entry))
        _console.print(sources_table)

    history = previous_lockfiles()
    if history:
        noun = "lockfile" if len(history) == 1 else "lockfiles"
        _console.print(
            f"[bold]History:[/bold] {len(history)} previous {noun} in {history[0].parent}",
            soft_wrap=True,
        )


@db_app.command("export-lock")
def export_lock(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="Destination lockfile path (default: ./gracer-build.lock.yml)",
        ),
    ] = None,
) -> None:
    """Export the installed database's lockfile, to rebuild it with --build-config."""
    try:
        from gracer.germline_db.builder.lockfile import export_lockfile as _export_lockfile

        out = _export_lockfile(dest=path)
    except DatabaseError as exc:
        _die(str(exc))
    _console.print(f"Lockfile written to [bold]{escape(str(out))}[/bold]", soft_wrap=True)


@db_app.command("init-config")
def init_config(
    path: Annotated[
        Path | None,
        typer.Argument(
            help="Destination path (default: ./build_config.yml)",
        ),
    ] = None,
) -> None:
    """Write an annotated build config template to edit and pass to --build-config."""
    try:
        from gracer.germline_db.builder.pipeline import init_build_config as _init_build_config

        out = _init_build_config(dest=path)
    except DatabaseError as exc:
        _die(str(exc))
    _console.print(
        f"Build config written to [bold]{escape(str(out))}[/bold]. Edit it, then run "
        f"`gracer db build --build-config {escape(str(out))}`.",
        soft_wrap=True,
    )


@db_app.command("list-species")
def list_species() -> None:
    """List species and loci available from OGRDB, IMGT/GENE-DB and IMGT/V-QUEST.

    Useful when writing a custom build_config.yml. Exits non-zero only when
    no source could be listed.
    """
    from gracer.germline_db.sources.list_available import print_available_species

    if not print_available_species():
        _die(
            "none of OGRDB, IMGT/GENE-DB or V-QUEST could be listed; check your "
            "network connection and try again."
        )
