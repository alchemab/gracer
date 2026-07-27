from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(
    name="gracer",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

_console = Console()
_err = Console(stderr=True)

_gracer_DIR = Path(__file__).parent.parent
_PIPELINE_DIR = _gracer_DIR / "build_database"
_DB_DIR = _gracer_DIR / "build_database" / "database"

_FASTA_SUFFIXES = {".fa", ".fasta", ".faa"}


def _version_callback(value: bool) -> None:
    if value:
        _console.print(_pkg_version("gracer"))
        raise typer.Exit(0)


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            help="Print version and exit",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """AIRR-schema numbering, germline assignment, and region extraction for antibody (IG), TCR, VHH, and VNAR sequences."""
    return
