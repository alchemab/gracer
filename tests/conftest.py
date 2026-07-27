"""
Session-scoped fixture that builds a fresh germline database from
``tests/test_build_config.yml`` before each test session and removes it
afterward.  If a database already exists (e.g. a user's production build)
it is saved to a temporary directory and restored on teardown so nothing
is lost.
"""

import shutil
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gracer.cli import _gracer_DIR, app

_DB_DIR = _gracer_DIR / "build_database" / "database"
_DATABASE_JSON = _DB_DIR / "database.json"
_HMMS_DIR = _DB_DIR / "hmms"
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
    from gracer.numbering import profile_nw as _pnw_mod
    _hmm_mod._hmm_cache.clear()
    _pnw_mod._profile_cache.clear()


@pytest.fixture(scope="session", autouse=True)
def build_database():
    """Always build a fresh test database; restore any pre-existing one on teardown."""
    db_present = _DATABASE_JSON.exists() and (_HMMS_DIR / "germline.hmm").exists()

    cache_dir: Path | None = None
    if db_present:
        cache_dir = Path(tempfile.mkdtemp(prefix="gracer_db_cache_"))
        shutil.copy(_DATABASE_JSON, cache_dir / "database.json")
        shutil.copytree(_HMMS_DIR, cache_dir / "hmms")

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["db", "build", "--build-config", str(_TEST_CONFIG), "--force"],
    )
    if result.exit_code != 0:
        pytest.exit(
            f"Failed to build germline database for tests:\n{result.output}",
            returncode=1,
        )

    try:
        yield
    finally:
        if _DATABASE_JSON.exists():
            _DATABASE_JSON.unlink()
        if _HMMS_DIR.exists():
            shutil.rmtree(_HMMS_DIR)

        if cache_dir is not None:
            shutil.copy(cache_dir / "database.json", _DATABASE_JSON)
            shutil.copytree(cache_dir / "hmms", _HMMS_DIR)
            shutil.rmtree(cache_dir)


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
