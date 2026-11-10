import shlex
import warnings
from difflib import get_close_matches
from importlib.metadata import version as _pkg_version
from typing import Annotated, Any, NoReturn, TextIO

import typer
from rich.console import Console
from rich.markup import escape
from typer.core import TyperGroup

from gracer.exceptions import GracerError, GracerWarning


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

    # ``gracer <file>`` used to be a shortcut for ``gracer annotate <file>``.
    # It was removed because it confused users; this points them at the
    # explicit form. A near-miss of a command name (``anotate``) is left to
    # typer's own "Did you mean 'annotate'?" suggestion.
    def resolve_command(self, ctx: Any, args: list[str]) -> Any:
        if args and args[0] not in self.commands:
            if not get_close_matches(args[0], list(self.commands)):
                ctx.fail(
                    f"No such command {args[0]!r}. To number sequences, run:\n"
                    f"  gracer annotate {shlex.join(args)}"
                )
        return super().resolve_command(ctx, args)


app = typer.Typer(
    name="gracer",
    add_completion=True,
    rich_markup_mode="rich",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
    cls=_OrderedGroup,
    # A traceback's locals would print whole sequence batches; set rather
    # than left to the default of whichever typer is installed.
    pretty_exceptions_show_locals=False,
)

_console = Console()
_err = Console(stderr=True)

# What the API raises for bad input or options, or a missing database,
# reported as one line. ValueError covers pyarrow's and pandas' parse errors
# and undecodable text; EOFError is a truncated gzip (the readers turn a
# corrupt one's zlib.error, and csv.Error, into a ValueError or GracerError
# naming the input). Anything else is a bug and keeps its traceback.
_USER_ERRORS = (GracerError, ValueError, OSError, EOFError)


def _die(message: str) -> NoReturn:
    """Print ``Error: <message>`` to stderr and exit with status 1."""
    # soft_wrap: the terminal wraps, so a path or command copies whole and a
    # multi-line message keeps its own layout.
    # Escaped: paths and exception text are not markup ("data/[run1]/x.fa"
    # lost its "[run1]", and a "[/foo]" segment raised MarkupError).
    _err.print(f"[bold red]Error:[/bold red] {escape(message)}", soft_wrap=True)
    raise typer.Exit(1)


def _show_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    """Print a GracerWarning as a ``gracer: <message>`` line, without the
    source location Python's default adds; other warnings as Python would."""
    if issubclass(category, GracerWarning):
        _err.print(f"gracer: {message}", soft_wrap=True, markup=False, highlight=False)
        return
    _python_showwarning(message, category, filename, lineno, file, line)


_python_showwarning = warnings.showwarning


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
            "-V",
            help="Print version and exit",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """AIRR-schema numbering, germline assignment, and region extraction for antibody (IG), TCR, VHH, and VNAR sequences."""
    warnings.showwarning = _show_warning
