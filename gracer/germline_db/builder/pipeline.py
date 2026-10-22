"""The `gracer db build` pipeline: resolve the config, fetch and build, check
the result against a supplied lockfile, then install it. Also the read side of
an installed database (`db info`) and the config template.

The steps live beside it: config.py (presets, validation), steps.py
(planning, fetching, HMM building) and lockfile.py.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

import yaml

from gracer.exceptions import DatabaseError
from gracer.germline_db.builder._common import _fail, _report, _Reporter, _reporting
from gracer.germline_db.builder.config import _resolve_config
from gracer.germline_db.builder.lockfile import (
    _LOCKFILE_NAME,
    _check_reproduces,
    _hash_build,
    _write_lockfile,
)
from gracer.germline_db.builder.steps import _build_hmms, _fetch_sources, _plan_sources
from gracer.paths import DB_DIR as _DB_DIR
from gracer.paths import HMM_DIR as _HMM_DIR
from gracer.paths import IGBLAST_DB_DIR as _IGBLAST_DB_DIR
from gracer.paths import IGBLAST_NT_DB_DIR as _IGBLAST_NT_DB_DIR
from gracer.paths import PIPELINE_DIR as _PIPELINE_DIR


def _build_database(
    force: bool = False,
    build_config: str = "",
    presets: list[str] | None = None,
    cli_custom_fasta: list[str] | None = None,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
    allow_mismatch: bool = False,
) -> None:
    """Resolve the config, fetch every source and build the database, check
    it against the lockfile supplied (if any), then install it and write the
    lockfile describing it."""
    with _reporting(reporter):
        if _HMM_DIR.exists() and not force:
            _fail(
                f"HMM database already exists at {_HMM_DIR}. Rebuild with --force "
                "(CLI) or force=True (Python)."
            )
        if presets and build_config:
            _fail("preset and build_config are mutually exclusive.")
        if latest and not presets:
            _fail(
                "latest only applies to --preset builds. A build config or lockfile "
                "carries its own germline versions; edit them there instead."
            )

        cfg, base_dir = _resolve_config(build_config, presets, bool(cli_custom_fasta), latest)
        plan = _plan_sources(cfg, base_dir, cli_custom_fasta or [])
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            fetched = _fetch_sources(plan, tmpdir)
            _build_hmms(tmpdir, plan)
            build_info = _hash_build(tmpdir)
            # Before _install, so a lockfile that does not reproduce leaves the
            # live database untouched instead of replacing it.
            _check_reproduces(cfg, build_info, allow_mismatch)
            _write_lockfile(tmpdir, plan, fetched, build_info)
            _install(tmpdir)
        _build_igblast_dbs()
        _report("[bold green]gracer database built successfully.[/bold green]")


def _install(tmpdir: Path) -> None:
    """Move the built database and its metadata from *tmpdir* into the live
    database directory, all or nothing.

    Staged, then swapped by rename. Copying straight over the live database
    would leave it unusable-but-plausible if the copy died partway, and the
    pieces only make sense together: new HMMs with the previous database.json
    are as broken as no HMMs, and `db info` and `export-lock` read
    build_info.yml and the lockfile, so new germlines under the previous
    metadata report a build that is not on disk. The slow copies happen off to
    the side; the live database is only touched by the same-filesystem renames
    in the swap block, and a failure there is rolled back.
    """
    # (name in the live directory, where the build left it)
    entries = [
        ("hmms", tmpdir / "hmms"),
        ("database.json", tmpdir / "alignments" / "database.json"),
        ("build_info.yml", tmpdir / "build_info.yml"),
        (_LOCKFILE_NAME, tmpdir / _LOCKFILE_NAME),
    ]
    _DB_DIR.mkdir(parents=True, exist_ok=True)

    def incoming(name: str) -> Path:
        return _DB_DIR / f".{name}.incoming"

    def backup(name: str) -> Path:
        return _DB_DIR / f".{name}.backup"

    def remove(path: Path) -> None:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    # Clear leftovers from an earlier interrupted install. A backup with no
    # live entry beside it means a rollback failed partway: the backups are
    # then the previous database, so all of them go back into place (a live
    # entry beside one is from the failed build). Otherwise they are stale.
    orphaned = any(backup(n).exists() and not (_DB_DIR / n).exists() for n, _ in entries)
    for name, _ in entries:
        remove(incoming(name))
        if orphaned and backup(name).exists():
            remove(_DB_DIR / name)
            os.replace(backup(name), _DB_DIR / name)
        else:
            remove(backup(name))

    # Track what has moved so a partial swap can be unwound in reverse.
    backed_up: list[str] = []
    placed: list[str] = []
    try:
        for name, source in entries:
            if source.is_dir():
                shutil.copytree(source, incoming(name))
            else:
                shutil.copy(source, incoming(name))
        for name, _ in entries:
            live = _DB_DIR / name
            if live.exists():
                os.replace(live, backup(name))
                backed_up.append(name)
            os.replace(incoming(name), live)
            placed.append(name)
    except BaseException:
        for name in reversed(placed):
            os.replace(_DB_DIR / name, incoming(name))
        for name in reversed(backed_up):
            os.replace(backup(name), _DB_DIR / name)
        raise
    else:
        # Only once the swap has succeeded: if the rollback above fails
        # partway, the backups are the previous database and must survive.
        for name, _ in entries:
            remove(backup(name))
    finally:
        for name, _ in entries:
            remove(incoming(name))


def _build_igblast_dbs() -> None:
    """Step 5 (optional): IgBLAST BLAST databases from the installed
    database.json. A failure here only warns: the HMM database is complete.

    The previous build's BLAST databases are removed first, so a skipped or
    failed build leaves none rather than ones made from different germlines,
    which the igblast backends would otherwise use without complaint."""
    for stale in (_IGBLAST_DB_DIR, _IGBLAST_NT_DB_DIR):
        shutil.rmtree(stale, ignore_errors=True)
    if not shutil.which("makeblastdb"):
        _report(
            "[yellow]makeblastdb not found — skipping IgBLAST database build.[/yellow] "
            "The igblastp/igblastn backends need NCBI BLAST+ on PATH and a rebuild."
        )
        return
    _report("[bold cyan]\\[5/5][/bold cyan] Building IgBLAST databases...")
    try:
        from gracer.germline_db.builder.igblast import build, build_nt

        build()
        build_nt()
    except Exception as exc:
        # A gene type can fail after others were copied in, and a database
        # missing its J genes still runs (V-only, with no J calls).
        for partial in (_IGBLAST_DB_DIR, _IGBLAST_NT_DB_DIR):
            shutil.rmtree(partial, ignore_errors=True)
        _report(f"[yellow]Warning:[/yellow] IgBLAST database build failed: {exc}")


def build_database(
    preset: "str | list[str] | None" = None,
    build_config: "str | Path | None" = None,
    custom_fasta: "str | Path | Sequence[str | Path] | None" = None,
    force: bool = False,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Build the HMM germline database from Python.

    Programmatic equivalent of ``gracer db build``. Takes a preset, a
    build_config.yml or a previously-exported ``gracer-build.lock.yml``, and/or
    custom FASTA files; at least one is required. To export the lockfile of the
    resulting database (or any already-built one), call :func:`export_lockfile`.

    Parameters
    ----------
    preset:
        Named preset(s): ``"antibody"``, ``"tcr"``, ``"vhh"``, ``"vnar"``,
        ``"vertebrate"``, or a
        list combining several. Mutually exclusive with ``build_config``.
    build_config:
        Path to a build_config.yml or gracer-build.lock.yml (same file format).
        Relative ``custom_fasta`` paths in it resolve against its directory.
        Mutually exclusive with ``preset``.
    custom_fasta:
        One or more IMGT-formatted FASTA paths to include in the build. When
        passed alone (no ``preset`` / ``build_config``), the build is
        custom-only with no remote downloads.
    force:
        Rebuild even if a database already exists.
    latest:
        Resolve preset germlines against the newest upstream release instead of
        the versions the presets pin. ``preset`` only — a build config or lockfile
        carries its own versions.
    allow_mismatch:
        Install the build even when it does not reproduce the hashes recorded in
        the supplied lockfile. Without it, such a build fails and the installed
        database is left unchanged.
    reporter:
        Called with a progress message as each build step starts. Messages
        carry Rich console markup, which the CLI renders and other callers can
        ignore. Failures raise :class:`DatabaseError` rather than going here.

    Returns
    -------
    dict with ``database_dir``, ``built_at``, ``gracer_version``,
    ``hmm_sha256`` and ``database_sha256``.

    Raises
    ------
    DatabaseError
        On any build failure — nothing to build, invalid config, unreachable
        source, missing or changed custom FASTA, existing database without
        ``force=True``, or a lockfile this build does not reproduce (unless
        ``allow_mismatch=True``).
    """
    if isinstance(preset, str):
        presets: list[str] | None = [preset]
    elif preset is None:
        presets = None
    else:
        presets = list(preset)

    if custom_fasta is None:
        custom_paths: list[str] = []
    elif isinstance(custom_fasta, (str, Path)):
        custom_paths = [str(custom_fasta)]
    else:
        custom_paths = [str(p) for p in custom_fasta]

    _build_database(
        force=force,
        build_config=str(build_config) if build_config else "",
        presets=presets,
        cli_custom_fasta=custom_paths,
        reporter=reporter,
        latest=latest,
        allow_mismatch=allow_mismatch,
    )

    info = yaml.safe_load((_DB_DIR / "build_info.yml").read_text())
    return {
        "database_dir": _DB_DIR,
        **{
            key: info.get(key)
            for key in ("built_at", "gracer_version", "hmm_sha256", "database_sha256")
        },
    }


def init_build_config(dest: str | Path | None = None) -> Path:
    """Write the annotated build config template to *dest* (default:
    ./build_config.yml), to edit and pass to ``build_database(build_config=...)``.
    Refuses to overwrite an existing file."""
    out = Path(dest) if dest else Path("build_config.yml")
    if out.exists():
        _fail(f"{out} already exists; remove it or choose another path.")
    shutil.copyfile(_PIPELINE_DIR / "build_config_template.yml", out)
    return out


def get_database_info() -> dict[str, Any]:
    """Return build metadata for the installed germline HMM database.

    Programmatic equivalent of ``gracer db info``. The returned dict contains
    ``built_at``, ``gracer_version``, ``hmm_sha256`` and ``database_sha256``
    (absent for databases built before it was recorded). When the lockfile is
    present, ``filters`` holds the sequence filters the build applied and
    ``sources`` maps each contributing source (``ogrdb``, ``gene_db``,
    ``v_quest``, ``custom_fasta``) to the species entries (or file entries for
    ``custom_fasta``) that fed the build.

    Raises
    ------
    DatabaseError
        When no database has been built (``build_info.yml`` is missing).
    """
    info_path = _DB_DIR / "build_info.yml"
    if not info_path.exists():
        raise DatabaseError(
            f"No database found at {_DB_DIR}. Run `gracer db build` (or "
            "`gracer.build_database(...)`) first."
        )
    info: dict[str, Any] = yaml.safe_load(info_path.read_text()) or {}

    lock_file = _DB_DIR / _LOCKFILE_NAME
    if lock_file.exists():
        cfg = yaml.safe_load(lock_file.read_text()) or {}
        if cfg.get("filters"):
            info["filters"] = cfg["filters"]
        sources: dict[str, Any] = {}
        for src in ("ogrdb", "gene_db", "v_quest"):
            src_cfg = cfg.get(src) or {}
            if src_cfg.get("enabled") and src_cfg.get("species"):
                sources[src] = src_cfg["species"]
        custom = cfg.get("custom_fasta") or []
        if custom:
            sources["custom_fasta"] = custom
        if sources:
            info["sources"] = sources
    return info
