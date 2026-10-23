from importlib.metadata import version as _pkg_version
from typing import Annotated, Any, NoReturn

import typer
from rich.console import Console
from typer.core import TyperGroup


class _OrderedGroup(TyperGroup):
    """TyperGroup that lists commands in a fixed order rather than insertion order.

    Typer inserts ``@command`` handlers before ``add_typer`` sub-groups, which
    would push ``db`` to the end of ``gracer --help``. Overriding
    ``list_commands`` lets us surface annotate → renumber → db → validate regardless of
    registration order.
    """

    _COMMAND_ORDER = ("annotate", "renumber", "db", "validate")

    # ctx is unused. Typed Any rather than typer.Context because the supertype
    # declares the (vendored) click Context, of which typer.Context is a
    # subclass — annotating it would narrow the parameter and break LSP. The
    # vendored class lives at the private typer._click.core, whose path is not
    # stable across the typer>=0.20.1 range this package supports.
    def list_commands(self, ctx: Any) -> list[str]:
        known = set(self.commands)
        ordered = [c for c in self._COMMAND_ORDER if c in known]
        return ordered + [c for c in self.commands if c not in self._COMMAND_ORDER]


app = typer.Typer(
    name="gracer",
    add_completion=True,
    rich_markup_mode="rich",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
    cls=_OrderedGroup,
)

_console = Console()
_err = Console(stderr=True)


def _die(message: str) -> NoReturn:
    """Print ``Error: <message>`` to stderr and exit with status 1."""
    # soft_wrap: the terminal wraps, so a path or command copies whole and a
    # multi-line message keeps its own layout.
    _err.print(f"[bold red]Error:[/bold red] {message}", soft_wrap=True)
    raise typer.Exit(1)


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
