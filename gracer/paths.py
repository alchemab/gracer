"""Filesystem locations inside the installed package.

Leaf module: imports nothing from gracer. These used to live in
``gracer.cli.common``, which meant the build pipeline had to import from the
CLI to find its own data directory.
"""
from __future__ import annotations

from pathlib import Path

#: Root of the installed ``gracer`` package.
GRACER_DIR = Path(__file__).parent

#: The build_database package directory (pipeline sources and default config).
PIPELINE_DIR = GRACER_DIR / "build_database"

#: Where ``gracer db build`` writes the built database.
DB_DIR = PIPELINE_DIR / "database"
