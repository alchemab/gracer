"""
Session-scoped fixture that builds a fresh germline database from
``tests/test_build_config.yml`` before each test session and removes it
afterward.  If a database already exists (e.g. a user's production build)
the whole database directory — germline data, HMMs, build metadata and any
IgBLAST databases — is saved to a temporary directory and restored on
teardown, so a test session leaves the user's build exactly as it found it.
"""

import shutil
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gracer.cli import app
from gracer.paths import DB_DIR as _DB_DIR
from gracer.paths import GERMLINE_JSON as _DATABASE_JSON
from gracer.paths import HMM_DIR as _HMMS_DIR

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
def build_database():
    """Always build a fresh test database; restore any pre-existing one on teardown."""
    db_present = _DATABASE_JSON.exists() and (_HMMS_DIR / "germline.hmm").exists()

    # Snapshot the whole directory, not just database.json + hmms/. The build also
    # writes build_info.yml, gracer-build.lock.yml and
    # the igblast*/ BLAST databases; restoring only the germline data leaves the
    # *test* build's metadata describing the user's germlines, so `gracer db info`
    # and any exported lock file then report a build that is not on disk.
    cache_root: Path | None = None
    if db_present:
        cache_root = Path(tempfile.mkdtemp(prefix="gracer_db_cache_"))
        _snapshot_db(cache_root / "db")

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
        if cache_root is not None:
            _restore_db(cache_root / "db")
            shutil.rmtree(cache_root)
        elif _DB_DIR.exists():
            # Nothing to put back: the whole directory is build output (gitignored),
            # so leaving the test build behind would masquerade as a real database.
            shutil.rmtree(_DB_DIR)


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
