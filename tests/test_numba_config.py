"""A .numba_config.yaml in the working directory stops gracer before numba
reads it: its cache_dir would point numba's pickle-loaded kernel cache at a
directory of the planter's choosing (gracer.numbering._numba)."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.offline

# Imports the nw kernels the way every path does (profiles.py, the workers),
# then reports whether numba got loaded.
_PROBE = """
import sys
from gracer.exceptions import GracerError
try:
    import gracer.numbering.profile_nw
except GracerError as e:
    print("refused:", e)
print("numba loaded:", "numba" in sys.modules)
"""


def _probe(cwd) -> str:
    done = subprocess.run(
        [sys.executable, "-c", _PROBE], cwd=cwd, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_planted_numba_config_is_refused(tmp_path):
    (tmp_path / ".numba_config.yaml").write_text("cache_dir: ./.c\n")
    out = _probe(tmp_path)
    assert "refused:" in out and ".numba_config.yaml" in out
    assert "numba loaded: False" in out


def test_without_the_file_numba_loads(tmp_path):
    out = _probe(tmp_path)
    assert "refused" not in out
    assert "numba loaded: True" in out


def test_a_run_is_refused_before_any_input_is_read(tmp_path, monkeypatch):
    # The default backend imports numba only partway through a large run, so
    # the run's own setup refuses the file up front.
    from gracer.exceptions import GracerError
    from gracer.runner import core

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".numba_config.yaml").write_text("cache_dir: ./.c\n")
    with pytest.raises(GracerError, match=".numba_config.yaml"):
        core.number(["EVQLVESGGGLVQPGGSLRLSCAASGFTFS"])
