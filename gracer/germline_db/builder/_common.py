"""Progress reporting, failure and file hashing shared by the build steps."""

import hashlib
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, NoReturn

from gracer.exceptions import DatabaseError, GracerWarning

# Progress reporting. The pipeline runs long enough that silence is unhelpful,
# but a library must not decide where its output goes, so steps are announced
# through an injected callback. pipeline._build_database sets it for the duration of a
# build; the default discards. Messages carry Rich console markup because the
# CLI is the only caller that renders them — anything else can ignore or strip
# it. Errors do not go here: they raise DatabaseError (see _fail).
_Reporter = Callable[[str], None]


def _no_report(_message: str) -> None:
    pass


_reporter: _Reporter = _no_report


def _report(message: str) -> None:
    """Hand *message* to the reporter of the build in progress, if any. A
    function rather than the reporter itself, so the build steps can import
    it from here and still see the reporter _reporting installs."""
    _reporter(message)


# Messages _report_once has given in the build in progress.
_reported: set[str] = set()


def _report_once(message: str) -> None:
    """:func:`_report`, once per build: resolving species and fetching both
    resolve a source's release, and it need only be named once."""
    if message not in _reported:
        _reported.add(message)
        _report(message)


@contextmanager
def _reporting(reporter: "_Reporter | None") -> Iterator[None]:
    global _reporter
    previous = _reporter
    _reporter = reporter or _no_report
    _reported.clear()
    try:
        yield
    finally:
        _reporter = previous


def _warn(msg: str) -> None:
    """A build warning, as a GracerWarning: progress goes to the reporter,
    which build_database() callers do not see by default, but a degraded or
    unverified build must reach them, and be filterable like any warning."""
    warnings.warn(msg, GracerWarning, stacklevel=2)


def _fail(msg: str) -> NoReturn:
    """Raise DatabaseError with a plain-text message.

    Error rendering (Rich formatting, exit code) belongs to the CLI wrapper;
    library callers get an exception they can catch and handle. The `Error:`
    prefix is added by the CLI, so keep messages here without it.
    """
    raise DatabaseError(msg)


def _examples(items: list[str], limit: int = 5) -> str:
    """The first *limit* of *items*, comma-separated, saying how many more."""
    more = f" (and {len(items) - limit} more)" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more


def _hash_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
