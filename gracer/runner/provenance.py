"""The provenance record :func:`~gracer.runner.tables.annotate` writes beside
its output, as ``<outfile>.gracer.yml``, and into a Parquet output's metadata.

It holds the run's settings under ``run:`` and, below them, the installed
database's lockfile verbatim, so a result names the gracer version, options
and database that produced it, and ``gracer db build --build-config
<sidecar>`` rebuilds that database (the build ignores ``run:``). Settings that
cannot change the output (``ncpu``, ``batch_size``) are left out.
"""

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from .._version import gracer_version
from ..exceptions import DatabaseError
from . import notices

if TYPE_CHECKING:
    from .core import _Call

SIDECAR_SUFFIX = ".gracer.yml"
#: The key of the record in a Parquet output's key-value metadata.
PARQUET_KEY = "gracer"


def sidecar_path(outfile: str | os.PathLike[str]) -> Path:
    """Where :func:`~gracer.runner.tables.annotate` writes *outfile*'s record."""
    return Path(os.fspath(outfile) + SIDECAR_SUFFIX)


def _igblast_version(tool: str) -> str | None:
    """The version *tool* reports (``igblastn: 1.22.0``), or None."""
    from .. import _ncbi

    path = _ncbi.find_tool(tool)
    if path is None:
        return None
    out = _ncbi.run([path, "-version"]).stdout
    match = re.search(r"(\d+\.\d+\.\d+)", out)
    return match.group(1) if match else None


def run_record(
    call: "_Call",
    input: object,
    options: dict[str, Any],
    sequence_column: str,
) -> dict[str, Any]:
    """The ``run:`` section: gracer version, input and the resolved options."""
    igblast = call.backend.startswith("igblast")
    run: dict[str, Any] = {
        "gracer_version": gracer_version(),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input": os.fspath(input) if isinstance(input, (str, os.PathLike)) else "<iterable>",
        "sequence_column": sequence_column,
        "backend": call.backend,
    }
    if igblast:
        run["igblast_version"] = _igblast_version(call.backend)
    else:
        run["scheme"] = call.scheme
        run["cdr_definition"] = call.cdr_definition
        run["score_threshold"] = call.score_threshold
        # Reads translated in their best frame (gracer.nucleotide).
        run["nucleotide"] = call.nucleotide
    run["species"] = call.species
    run["restrict"] = sorted(call.restrict) if call.restrict else None
    run.update(options)
    return run


def render(run: dict[str, Any], out_dir: Path) -> str:
    """The record as YAML: ``run:`` first, then the installed lockfile with
    custom FASTA paths made relative to *out_dir*, where the sidecar goes.

    A database whose lockfile cannot be read (none installed, or a build
    mid-install) still gets the ``run:`` section, with a warning."""
    from ..germline_db.builder.lockfile import _LockFileDumper, installed_lockfile

    try:
        lockfile = installed_lockfile(out_dir)
    except DatabaseError as exc:
        notices._warn(f"the provenance record has no database lockfile: {exc}")
        lockfile = {}
    return str(
        yaml.dump(
            {"run": run, **lockfile},
            Dumper=_LockFileDumper,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True,
        )
    )
