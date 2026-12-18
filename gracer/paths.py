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

#: The germline_db package directory (pipeline sources and default config).
PIPELINE_DIR = GRACER_DIR / "germline_db"

#: Where ``gracer db build`` writes the built database. Inside the package it
#: survives upgrades (installers remove only the files a package installed) but
#: is per environment; ``GRACER_DB_DIR`` moves it out, for a read-only install
#: or a database shared between environments. Read once at import; pool
#: workers are started with it set to this value (runner.pool), so they use the
#: parent's database even if the variable changed after import.
DB_DIR = (
    # Absolute, so a later os.chdir does not move the database.
    Path(os.environ["GRACER_DB_DIR"]).expanduser().absolute()
    if os.environ.get("GRACER_DB_DIR")
    else PIPELINE_DIR / "database"
)

#: The pressed germline HMMs the ``hmmer`` and ``nw`` backends load.
HMM_DIR = DB_DIR / "hmms"

#: Germline sequences (IMGT-gapped V/J, raw D/C) used for germline assignment.
GERMLINE_JSON = DB_DIR / "database.json"

#: Present only while a build swaps a new database into place (or after one
#: died doing so): the pieces may then come from two builds, so numbering
#: refuses to read them. It lists the entries the swap adds, so the next
#: install can put the previous database back before installing its own.
#: See ``germline_db.builder.pipeline._install``.
INSTALL_MARKER = DB_DIR / ".install-incomplete"

#: Lockfiles of the databases a build replaced, one per replaced build, so
#: overwriting a database never loses the record needed to rebuild it.
LOCKFILE_HISTORY_DIR = DB_DIR / "history"

#: BLAST databases for the ``igblastp`` and ``igblastn`` backends.
IGBLAST_DB_DIR = DB_DIR / "igblast"
IGBLAST_NT_DB_DIR = DB_DIR / "igblast_nt"
#: igblastn's V region annotation (-custom_internal_data) in an igblast_nt
#: directory, from GRACER's IMGT gapping; absent from older builds.
IGBLAST_NT_INTERNAL_DATA = "internal_data.ndm.imgt"
