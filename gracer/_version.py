"""gracer's version, for lockfiles, messages and ``--version``.

Leaf module: imports nothing from gracer.
"""

from __future__ import annotations

import functools
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


@functools.cache
def gracer_version() -> str:
    """The installed distribution's version; in a source tree run without
    installing it (``PYTHONPATH=.``), the version pyproject.toml beside the
    package gives, else ``"unknown"``. A missing distribution used to crash
    ``gracer --version``, and a build only once it had run to the end."""
    try:
        return version("gracer")
    except PackageNotFoundError:
        pass
    try:
        text = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return "unknown"
    found = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return found.group(1) if found else "unknown"
