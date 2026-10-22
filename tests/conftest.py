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
# Typer forces a coloured terminal when GITHUB_ACTIONS is set, and the ANSI
# codes split the CLI messages the tests look for. Read when typer is imported.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"

import pytest  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from gracer.cli import app  # noqa: E402
from gracer.paths import DB_DIR as _DB_DIR  # noqa: E402

_TEST_CONFIG = Path(__file__).parent / "test_build_config.yml"


def _snapshot_db(dest: Path) -> None:
    """Copy the current on-disk database directory tree to *dest*."""
    if _DB_DIR.exists():
        shutil.copytree(_DB_DIR, dest, dirs_exist_ok=True)


def _restore_db(src: Path) -> None:
    """Replace _DB_DIR contents with the snapshot at *src* and invalidate caches."""
    if _DB_DIR.exists():
        shutil.rmtree(_DB_DIR)
    shutil.copytree(src, _DB_DIR)

    # In-memory HMM/profile caches hold objects parsed from the prior HMM file;
    # they must be cleared so the next call re-reads the restored file.
    from gracer.numbering import hmm as _hmm_mod
    from gracer.numbering import profiles as _profiles_mod

    _hmm_mod._hmm_cache.clear()
    _hmm_mod.get_hmm_length.cache_clear()
    _profiles_mod._profile_cache.clear()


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
        pytest.exit(
            f"Failed to build germline database for tests:\n{result.output}",
            returncode=1,
        )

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
