from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(
    name="gracer",
    add_completion=False,
    rich_markup_mode="rich",
)

_console = Console()
_err = Console(stderr=True)

_gracer_DIR = Path(__file__).parent.parent
_PIPELINE_DIR = _gracer_DIR / "build_database"
_DB_DIR = _gracer_DIR / "build_database" / "database"

_FASTA_SUFFIXES = {".fa", ".fasta", ".faa"}
