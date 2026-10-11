"""Filesystem locations inside the installed package.

Leaf module: imports nothing from gracer. These used to live in
``gracer.cli.common``, which meant the build pipeline had to import from the
CLI to find its own data directory.
"""
from __future__ import annotations

import os
from pathlib import Path

#: Root of the installed ``gracer`` package.
GRACER_DIR = Path(__file__).parent

#: The build_database package directory (pipeline sources and default config).
PIPELINE_DIR = GRACER_DIR / "build_database"

#: Where ``gracer db build`` writes the built database. ``GRACER_DB_DIR``
#: moves it out of the package, where a reinstall or upgrade deletes it and a
#: read-only site-packages cannot hold it. Read once at import, so spawned pool
#: workers see the same directory as the parent through the inherited env.
DB_DIR = (
    Path(os.environ["GRACER_DB_DIR"]).expanduser()
    if os.environ.get("GRACER_DB_DIR")
    else PIPELINE_DIR / "database"
)

#: The pressed germline HMMs the ``hmmer`` and ``nw`` backends load.
HMM_DIR = DB_DIR / "hmms"

#: Germline sequences (IMGT-gapped V/J, raw D/C) used for germline assignment.
GERMLINE_JSON = DB_DIR / "database.json"

#: BLAST databases for the ``igblastp`` and ``igblastn`` backends.
IGBLAST_DB_DIR = DB_DIR / "igblast"
IGBLAST_NT_DB_DIR = DB_DIR / "igblast_nt"
