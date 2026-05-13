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

from airrnarci.cli import _airrnarci_DIR, app

_DB_DIR = _airrnarci_DIR / "build_database" / "database"
_DATABASE_JSON = _DB_DIR / "database.json"
_HMMS_DIR = _DB_DIR / "hmms"
_TEST_CONFIG = Path(__file__).parent / "test_build_config.yml"


@pytest.fixture(scope="session", autouse=True)
def build_database():
    """Always build a fresh test database; restore any pre-existing one on teardown."""
    db_present = _DATABASE_JSON.exists() and (_HMMS_DIR / "germline.hmm").exists()

    cache_dir: Path | None = None
    if db_present:
        cache_dir = Path(tempfile.mkdtemp(prefix="airrnarci_db_cache_"))
        shutil.copy(_DATABASE_JSON, cache_dir / "database.json")
        shutil.copytree(_HMMS_DIR, cache_dir / "hmms")

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["--build", "--build-config", str(_TEST_CONFIG), "--force"],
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
