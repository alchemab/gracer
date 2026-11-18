"""
Session-scoped fixture that builds a fresh germline database from
``tests/test_build_config.yml`` into a temporary directory before each test
session and removes it afterward.

The directory is handed to gracer through ``GRACER_DB_DIR``, which
``gracer.paths`` reads once at import, so it is set here before anything
imports gracer. Spawned pool workers and CLI subprocesses inherit it through
the environment. The user's own database is never touched: a killed run leaves
at most a stray temporary directory, and a ``gracer`` invoked from another
shell during the run still sees the user's build.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_TEST_DB_ROOT = Path(tempfile.mkdtemp(prefix="gracer_test_db_"))
# Also on a run whose session fixture never starts (--collect-only, -k with no match).
atexit.register(shutil.rmtree, _TEST_DB_ROOT, ignore_errors=True)
os.environ["GRACER_DB_DIR"] = str(_TEST_DB_ROOT / "database")
# No download cache: tests stub the fetchers, and a cached real download would
# answer in their place (and the user's own cache is never touched).
os.environ["GRACER_CACHE_DIR"] = ""
# Typer forces a coloured terminal when GITHUB_ACTIONS is set, and the ANSI
# codes split the CLI messages the tests look for. Read when typer is imported.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"

import pytest  # noqa: E402
import requests  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from gracer.cli import app  # noqa: E402
from gracer.paths import DB_DIR as _DB_DIR  # noqa: E402

_TEST_CONFIG = Path(__file__).parent / "test_build_config.yml"


def _upstream_unreachable(exc: BaseException | None) -> bool:
    """True if *exc* (or what it was raised from) is an upstream outage.

    A fetch raises the requests error itself; a build wraps it in
    DatabaseError("Could not reach …"), which the CLI tests then see in the
    output their exit-code assertion prints.
    """
    while exc is not None:
        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            return True
        if "Could not reach" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Skip a ``network`` test whose upstream source is down or timing out.

    OGRDB and IMGT have outages that have nothing to do with gracer; only a
    failure to connect is skipped, so a changed upstream API still fails.
    """
    try:
        return (yield)
    except Exception as exc:
        if item.get_closest_marker("network") and _upstream_unreachable(exc):
            pytest.skip(f"upstream unreachable: {exc.__class__.__name__}: {exc}"[:300])
        raise


@pytest.fixture(autouse=True)
def _offline_means_offline(request, monkeypatch):
    """Fail an ``offline`` test that makes a real HTTP request, naming it.

    The marker only skipped the database build, so a test that reached the
    network unstubbed (an error path that downloads) still passed online and
    failed under ``pytest -m offline`` without one.
    """
    if not request.node.get_closest_marker("offline"):
        return
    import requests.adapters

    def refuse(_adapter, req, *_args, **_kwargs):
        raise AssertionError(f"an offline test made a network request: {req.url}")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", refuse)


def _snapshot_db(dest: Path) -> None:
    """Copy the current on-disk database directory tree to *dest*."""
    if _DB_DIR.exists():
        shutil.copytree(_DB_DIR, dest, dirs_exist_ok=True)


def _restore_db(src: Path) -> None:
    """Replace _DB_DIR contents with the snapshot at *src* and invalidate caches."""
    if _DB_DIR.exists():
        shutil.rmtree(_DB_DIR)
    shutil.copytree(src, _DB_DIR)

    # What the process read from the prior files (HMMs, profiles, germlines,
    # notices) must go, so the next call re-reads the restored ones.
    from gracer.germline_db.builder.pipeline import _forget_loaded_database

    _forget_loaded_database()


@pytest.fixture(scope="session", autouse=True)
def build_database(request):
    """Build the test database into its own directory; delete it on teardown.

    Skipped when every selected test is marked ``offline``, so ``pytest -m
    offline`` runs with no network and no database.
    """
    if all(item.get_closest_marker("offline") for item in request.session.items):
        try:
            yield
        finally:
            shutil.rmtree(_TEST_DB_ROOT, ignore_errors=True)
        return

    # Something imported gracer.paths before this module set the variable
    # (a plugin, or an import above the os.environ line): the build would
    # overwrite the user's database.
    if _DB_DIR != _TEST_DB_ROOT / "database":
        pytest.exit(
            f"gracer.paths resolved DB_DIR to {_DB_DIR} before tests/conftest.py "
            "could point it at a temporary directory; refusing to build over it.",
            returncode=1,
        )

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["db", "build", "--build-config", str(_TEST_CONFIG), "--force"],
    )
    if result.exit_code != 0:
        shutil.rmtree(_TEST_DB_ROOT, ignore_errors=True)
        # CliRunner keeps an exception the CLI did not handle (anything but
        # a DatabaseError) in result.exception, not in its output, so the
        # message used to show nothing of what failed.
        detail = result.output
        if result.exception is not None and not isinstance(result.exception, SystemExit):
            import traceback

            detail += "".join(traceback.format_exception(result.exception))
        pytest.exit(f"Failed to build germline database for tests:\n{detail}", returncode=1)

    try:
        yield
    finally:
        shutil.rmtree(_TEST_DB_ROOT, ignore_errors=True)


@pytest.fixture
def preserve_test_database(tmp_path):
    """Snapshot the test database before the test and restore it afterward.

    Use for tests that invoke ``db build`` and replace the on-disk database with
    different content (e.g. different species/loci) — without this, subsequent
    tests see the post-build state and fail because HMMs they expect are missing.
    """
    snapshot = tmp_path / "_db_snapshot"
    _snapshot_db(snapshot)
    try:
        yield
    finally:
        _restore_db(snapshot)
