import re
import shlex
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


class Source(str, Enum):
    """The remote germline sources, for ``--source``."""

    gene_db = "gene_db"
    ogrdb = "ogrdb"
    v_quest = "v_quest"


db_app = typer.Typer(
    name="db",
    help="Manage the germline HMM database.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


# The styles the build's progress lines use. Anything else in brackets is
# data (a path, a label) and is printed as written.
_OWN_MARKUP = re.compile(r"\[/?(?:bold cyan|bold green|bold red|bold|dim|yellow|green|red|cyan)\]")


def _report(message: str) -> None:
    """Build progress, unwrapped: the lines carry URLs and paths, which a
    hard wrap at the terminal width (80 columns when piped) breaks mid-word.

    Only gracer's own style tags are read as markup: a path printed in a line
    was markup too, so "data/[run1]/x.fa" lost its "[run1]" and a "[/x]"
    segment raised MarkupError."""
    parts, end = [], 0
    for tag in _OWN_MARKUP.finditer(message):
        parts += [escape(message[end : tag.start()]), tag.group()]
        end = tag.end()
    _console.print("".join([*parts, escape(message[end:])]), soft_wrap=True)


_BuildConfigOpt = Annotated[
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
]
_PresetOpt = Annotated[
    list[Preset] | None,
    typer.Option(
        "--preset",
        help=(
            "Build preset (repeatable): 'antibody' (GENE-DB human IG), "
            "'tcr' (GENE-DB human+mouse TCR), 'vhh' (GENE-DB alpaca IGH), "
            "'vnar' (V-QUEST Chondrichthyes IGH; experimental — shark VNAR "
            "hits can only be numbered with --scheme imgt), 'vertebrate' "
            "(one IG panel per clade: human, mouse, rabbit, alpaca, chicken, "
            "trout, zebrafish, shark; for mining mixed-origin data)."
        ),
        case_sensitive=False,
    ),
]
_SpeciesOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--species",
        metavar="LABEL",
        help=(
            "A species to build from whichever source has it (repeatable), e.g. "
            "'Rattus norvegicus'. Each locus comes from the first of GENE-DB, "
            "OGRDB and V-QUEST with both V and J genes for it. `gracer db "
            "list-species` lists the labels."
        ),
    ),
]
_LociOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--loci",
        metavar="LOCI",
        help=(
            "Loci for every --species (repeatable or comma-separated), e.g. "
            "IGH,IGK,IGL. Default: every locus the sources have for the species."
        ),
    ),
]
_SourceOpt = Annotated[
    Source | None,
    typer.Option(
        "--source",
        help=(
            "Source to try first for every --species, e.g. ogrdb; loci it lacks "
            "still come from the others."
        ),
        case_sensitive=False,
    ),
]
_CustomFastaOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--custom-fasta",
        metavar="PATH",
        help=(
            "Path to a custom IMGT-formatted FASTA to include in the build "
            "(repeatable). Sequence type (nt/aa) is auto-detected. When used "
            "alone, builds a custom-only database with no remote downloads."
        ),
    ),
]
_LatestOpt = Annotated[
    bool,
    typer.Option(
        "--latest",
        help=(
            "Fetch the newest upstream germline release for every entry that "
            "names no version, instead of the releases this gracer version pins "
            "(so that it always builds the same database)."
        ),
    ),
]
_AllowMismatchOpt = Annotated[
    bool,
    typer.Option(
        "--allow-mismatch",
        help=(
            "Install the build even if it does not reproduce the hashes a lockfile "
            "records, for the database or a custom FASTA. Without it, a mismatch "
            "fails and leaves the installed database unchanged."
        ),
    ),
]


def _species_requests(
    species: list[str] | None, loci: list[str] | None, source: Source | None
) -> list[dict[str, object]] | None:
    """--species, with --loci and --source applied to each, as requests for
    the Python API."""
    if not species:
        if loci or source:
            _die("--loci and --source apply to --species; name a species with --species.")
        return None
    loci_list = [l.strip().upper() for item in loci or [] for l in item.split(",") if l.strip()]
    return [
        {
            "label": label,
            **({"loci": loci_list} if loci_list else {}),
            **({"source": source.value} if source else {}),
        }
        for label in species
    ]


@db_app.command("build")
def build(
    build_config: _BuildConfigOpt = "",
    preset: _PresetOpt = None,
    species: _SpeciesOpt = None,
    loci: _LociOpt = None,
    source: _SourceOpt = None,
    custom_fasta: _CustomFastaOpt = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help=(
                "Replace the installed database, even with an identical build. Not "
                "needed to rerun the presets or lockfile it was built from, which does "
                "nothing."
            ),
        ),
    ] = False,
    latest: _LatestOpt = False,
    allow_mismatch: _AllowMismatchOpt = False,
) -> None:
    """Download germlines and build the HMM database.

    Name what to build with any mix of --preset, --species, --build-config and
    --custom-fasta; they combine into one database. Also builds IgBLAST BLAST
    databases alongside the HMM database when ``makeblastdb`` is found in PATH.
    """
    requests = _species_requests(species, loci, source)
    try:
        from gracer.germline_db.builder.pipeline import build_database as _build_database_api

        _build_database_api(
            reporter=_report,
            preset=[p.value for p in preset] if preset else None,
            species=requests,
            build_config=build_config or None,
            custom_fasta=custom_fasta,
            force=force,
            latest=latest,
            allow_mismatch=allow_mismatch,
        )
    except DatabaseError as exc:
        _die(str(exc))


@db_app.command("add")
def add(
    species: _SpeciesOpt = None,
    loci: _LociOpt = None,
    source: _SourceOpt = None,
    preset: _PresetOpt = None,
    build_config: _BuildConfigOpt = "",
    custom_fasta: _CustomFastaOpt = None,
    latest: _LatestOpt = False,
    allow_mismatch: _AllowMismatchOpt = False,
) -> None:
    """Add germlines to the installed database.

    Rebuilds it from its own lockfile plus what you name, so it keeps
    everything it held. A species it already holds is resolved afresh. With no
    database installed, builds one.
    """
    requests = _species_requests(species, loci, source)
    try:
        from gracer.germline_db.builder.pipeline import build_database as _build_database_api

        _build_database_api(
            reporter=_report,
            preset=[p.value for p in preset] if preset else None,
            species=requests,
            build_config=build_config or None,
            custom_fasta=custom_fasta,
            latest=latest,
            allow_mismatch=allow_mismatch,
            add=True,
        )
    except DatabaseError as exc:
        _die(str(exc))


@db_app.command("info")
def info() -> None:
    """Print the database path, build metadata (timestamp, version, SHA-256 hashes, filters, source species) and contents (species, locus, source, allele counts) for the current database."""
    from rich.table import Table

    try:
        from gracer.germline_db.builder.pipeline import describe_source_entry, previous_lockfiles
        from gracer.germline_db.builder.pipeline import get_database_info as _get_database_info

        metadata = _get_database_info()
    except DatabaseError as exc:
        _die(str(exc))

    from gracer.paths import DB_DIR

    # Plain lines rather than a table: a table wraps the 64-character hashes at
    # 80 columns, and a hash is only useful if it can be copied whole.
    rows = {
        "path": str(DB_DIR),
        "built_at": metadata.get("built_at", "unknown"),
        "gracer_version": metadata.get("gracer_version", "unknown"),
        "hmm_sha256": metadata.get("hmm_sha256", "unknown"),
        "database_sha256": metadata.get("database_sha256", "not recorded"),
        **(metadata.get("filters") or {}),
    }
    igblast = metadata.get("igblast") or {}
    built = [
        f"{kind} (--backend {backend})"
        for kind, backend in (("protein", "igblastp"), ("nucleotide", "igblastn"))
        if igblast.get(kind)
    ]
    rows["igblast"] = ", ".join(built) or "none (built when makeblastdb is on PATH)"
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

    contents = metadata.get("contents") or []
    if contents:
        contents_table = Table(title="contents", title_style="bold", title_justify="left")
        for column in ("species", "locus", "source"):
            contents_table.add_column(column, no_wrap=column != "source")
        for column in ("V", "J", "D"):
            contents_table.add_column(column, justify="right")
        for row in contents:
            contents_table.add_row(
                *(str(row.get(k, "")) for k in ("species", "locus", "source", "V", "J", "D"))
            )
        _console.print(contents_table)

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
        f"`gracer db build --build-config {escape(shlex.quote(str(out)))}`.",
        soft_wrap=True,
    )


@db_app.command("list-species")
def list_species(
    query: Annotated[
        str | None,
        typer.Argument(
            help=(
                "Show only labels containing this text, case ignored (e.g. rattus, "
                "macaca); also skips fetching the other species' OGRDB sets."
            ),
        ),
    ] = None,
    latest: Annotated[
        bool,
        typer.Option(
            "--latest",
            help=(
                "List the newest GENE-DB and V-QUEST releases, as `db build --latest` "
                "uses, instead of the ones this gracer version pins."
            ),
        ),
    ] = False,
) -> None:
    """List species and loci available from OGRDB, IMGT/GENE-DB and IMGT/V-QUEST.

    Lists the GENE-DB and V-QUEST releases a build uses: the pinned ones, or
    the newest with --latest. Useful when writing a custom build_config.yml.
    Exits non-zero only when no source could be listed.
    """
    from gracer.germline_db.builder.config import (
        _PINNED_GENEDB_VERSION,
        _PINNED_VQUEST_VERSION,
    )
    from gracer.germline_db.sources.list_available import print_available_species

    # The newest releases were listed while a build used the pinned ones, so a
    # species listed could be one the build then did not find, or the reverse.
    pinned = not latest
    if not print_available_species(
        genedb_date=_PINNED_GENEDB_VERSION if pinned else None,
        vquest_version=_PINNED_VQUEST_VERSION if pinned else None,
        query=query,
    ):
        _die(
            "none of OGRDB, IMGT/GENE-DB or V-QUEST could be listed; check your "
            "network connection and try again."
        )
