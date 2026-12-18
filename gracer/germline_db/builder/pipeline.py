"""The `gracer db build` pipeline: resolve the config, fetch and build, check
the result against a supplied lockfile, then install it. Also the read side of
an installed database (`db info`) and the config template.

The steps live beside it: config.py (presets, validation), steps.py
(planning, fetching, HMM building) and lockfile.py.
"""

import errno
import fcntl
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import yaml

from gracer import _ncbi
from gracer.exceptions import DatabaseError
from gracer.germline_db import require_database, shared_directory_warning
from gracer.germline_db.builder._common import (
    _fail,
    _hash_file,
    _report,
    _Reporter,
    _reporting,
    _warn,
)
from gracer.germline_db.builder.config import (
    SOURCE_TITLES,
    _canonical,
    _partial_mode,
    _read_installed,
    _resolve_config,
    _validate_build_config,
)
from gracer.germline_db.builder.expand import expand_species
from gracer.germline_db.builder.lockfile import (
    _HASHED_FILES,
    _LOCKFILE_NAME,
    _check_reproduces,
    _hash_build,
    _write_lockfile,
)
from gracer.germline_db.builder.steps import _build_hmms, _fetch_sources, _plan_sources, _summarise
from gracer.paths import DB_DIR as _DB_DIR
from gracer.paths import HMM_DIR as _HMM_DIR
from gracer.paths import IGBLAST_DB_DIR as _IGBLAST_DB_DIR
from gracer.paths import IGBLAST_NT_DB_DIR as _IGBLAST_NT_DB_DIR
from gracer.paths import INSTALL_MARKER as _INSTALL_MARKER
from gracer.paths import LOCKFILE_HISTORY_DIR as _HISTORY_DIR
from gracer.paths import PIPELINE_DIR as _PIPELINE_DIR

# Held for the length of a build, so two builds into one directory cannot
# delete each other's staged files (see _exclusive_build).
_BUILD_LOCK = ".build.lock"

# The form of build_info.built_at once ":" is replaced: the only stamp a
# history file name takes, since the replaced lockfile is anyone's who can
# write the database directory, and its built_at could hold "/" or "..".
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z")

# The entries an install swaps into the database directory, in swap order:
# live name → where the build staged it, under its temporary directory.
_INSTALLED = {
    "hmms": "hmms",
    "database.json": "alignments/database.json",
    "build_info.yml": "build_info.yml",
    _LOCKFILE_NAME: _LOCKFILE_NAME,
    # Nucleotide V/D/J germlines for other tools (alignments.nt_germlines);
    # absent when no source gave nucleotides (an amino-acid custom FASTA).
    "germlines": "germlines",
    # Optional: absent when makeblastdb is not on PATH or the BLAST build
    # failed, and then the previous build's are removed, not kept.
    _IGBLAST_DB_DIR.name: "igblast",
    _IGBLAST_NT_DB_DIR.name: "igblast_nt",
}

# Modules that cache what they read from the database, each with a
# _forget_database() (see _forget_loaded_database).
_DATABASE_CACHES = (
    "gracer.annotation.germline",
    "gracer.numbering.hmm",
    "gracer.numbering.profiles",
    "gracer.runner.notices",
)


def _build_database(
    force: bool = False,
    build_config: str = "",
    presets: list[str] | None = None,
    cli_custom_fasta: list[str] | None = None,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
    allow_mismatch: bool = False,
    species: list[str | dict[str, Any]] | None = None,
    add: bool = False,
) -> None:
    """Resolve the config, fetch every source and build the database, check
    it against the lockfile supplied (if any), then install it and write the
    lockfile describing it. With *add*, the request is layered over the
    installed database's lockfile, so the new database holds both."""
    with _reporting(reporter):
        resolved = None
        if not add:
            # A replacing build's request does not depend on what is installed,
            # so it is resolved first, and a rerun of the installed request
            # returns here: without the lock, which concurrent reruns in a job
            # array would fight over, or write access it does not need.
            resolved = _resolve_config(
                build_config, presets, bool(cli_custom_fasta), latest, species=species
            )
            if not force and _rerun_of_installed(resolved[0], cli_custom_fasta):
                return
        with _exclusive_build():
            # Before the guard: an install killed mid-swap can leave no live
            # hmms, and the guard would then miss the database recovery puts
            # back. Under the lock, since another build's swap carries the
            # same marker as a dead one.
            try:
                if _recover_interrupted_install():
                    _report("Put back the database an interrupted install had replaced.")
            except OSError as exc:
                _fail(
                    f"could not put back the database an interrupted install left in "
                    f"{_DB_DIR}: {exc}."
                )
            installed = _installed_contents() if _HMM_DIR.exists() else None
            installed_lock = _installed_lockfile() if installed is not None else None
            if add and installed is not None and installed_lock is None:
                _fail(
                    f"the database at {_DB_DIR} has no readable lockfile, so there is "
                    "nothing to add to; rebuild it with everything it should hold "
                    "(gracer db build ... --force)."
                )

            cfg, base_dir = resolved or _resolve_config(
                build_config,
                presets,
                bool(cli_custom_fasta),
                latest,
                species=species,
                base=installed_lock,
            )
            repair = False
            if installed is not None and not force and not add:
                if _matches_installed(cfg, installed_lock, cli_custom_fasta):
                    if _installed_intact(installed_lock):
                        _report_rerun()
                        return
                    # The request is the installed one, so rebuilding it is
                    # what the user asked for; no --force needed.
                    _warn(
                        f"the database at {_DB_DIR} was built from this request, but "
                        "its files do not match its lockfile's hashes (damaged or "
                        "edited), so it is being rebuilt."
                    )
                    repair = True
            if installed is not None and not force and not add and not repair:
                holding = f", holding {installed}" if installed else ""
                _fail(
                    f"a germline database is already installed at {_DB_DIR}{holding}.\n"
                    "A build replaces it rather than adding to it. To add to it, run "
                    "`gracer db add` with the same options (add=True in Python). To replace "
                    "it, name everything the new database should hold (e.g. --preset "
                    "antibody --preset tcr) and rebuild with --force (force=True)."
                )

            try:
                expand_species(cfg, latest)
                plan = _plan_sources(cfg, base_dir, cli_custom_fasta or [], allow_mismatch)
                with _disk_full_is_an_error(), tempfile.TemporaryDirectory() as tmp:
                    tmpdir = Path(tmp)
                    fetched = _fetch_sources(plan, tmpdir)
                    _build_hmms(tmpdir, plan)
                    contents = _summarise(tmpdir, fetched)
                    build_info = _hash_build(tmpdir)
                    # Before _install, so a lockfile that does not reproduce leaves the
                    # live database untouched instead of replacing it.
                    _check_reproduces(cfg, build_info, allow_mismatch, plan)
                    # Without --force only: forcing reinstalls, which is how a
                    # database gets the IgBLAST files makeblastdb now on PATH adds.
                    if (
                        installed is not None
                        and not force
                        and not repair
                        and _same_hashes(build_info, installed_lock)
                    ):
                        _report(
                            "[bold green]Already installed:[/bold green] the database at "
                            f"{_DB_DIR} is this build (its hashes match); left it as it was."
                        )
                        return
                    if installed:
                        verb = "Adding to" if add else "Replacing"
                        _report(f"{verb} the installed database, which holds {installed}.")
                    _write_lockfile(tmpdir, plan, fetched, build_info, contents)
                    _build_igblast_dbs(tmpdir)
                    try:
                        # Recovery ran above, so the live lockfile is the database's
                        # this build replaces, and history keeps it.
                        replaced_lockfile = _read_installed_lockfile()
                        _install(tmpdir)
                    except OSError as exc:
                        _install_failed(exc, build_info)
                    _keep_replaced_lockfile(replaced_lockfile, build_info)
                    _forget_loaded_database()
            finally:
                _clear_download_caches()
        _report("[bold green]gracer database built successfully.[/bold green]")


@contextmanager
def _disk_full_is_an_error() -> Iterator[None]:
    """Report a full disk while the build stages its files (TMPDIR) as an
    error saying so, not a traceback. Other OS errors still propagate."""
    try:
        yield
    except OSError as exc:
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        where = exc.filename or tempfile.gettempdir()
        _fail(
            f"ran out of disk space while building ({where}). The build stages its "
            "files in the temporary directory; free space there, or point TMPDIR "
            "at a disk with room, and rebuild. The installed database was not changed."
        )


def _install_failed(exc: OSError, build_info: dict[str, str]) -> None:
    """Report an OSError from _install by what it left, which "The previous
    database was kept." claimed whatever happened: the swap may have
    completed (only its clean-up failed), or its rollback may not have."""
    if os.path.lexists(_INSTALL_MARKER):
        _fail(
            f"could not install the new database into {_DB_DIR}: {exc}. Putting the "
            "previous database back did not finish either, so the database is "
            "refused until the next `gracer db build` (or `db add`) puts it back."
        )
    if _same_hashes(build_info, _installed_lockfile()):
        _warn(f"installed the new database in {_DB_DIR}, but could not clean up after it: {exc}")
        return
    _fail(
        f"could not install the new database into {_DB_DIR}: {exc}. The previous database was kept."
    )


def _rerun_of_installed(cfg: dict[str, Any], cli_custom_fasta: list[str] | None) -> bool:
    """Whether *cfg* is the request the installed database was built from,
    judged without the build lock; reported when it is.

    An install in progress, or one that died mid-swap, leaves its marker:
    the build then goes through the lock, which refuses while another build
    holds it and recovers a dead one, and judges again."""
    if os.path.lexists(_INSTALL_MARKER) or not _HMM_DIR.exists():
        return False
    lock = _installed_lockfile()
    if not _matches_installed(cfg, lock, cli_custom_fasta) or not _installed_intact(lock):
        return False
    _report_rerun()
    return True


def _report_rerun() -> None:
    _report(
        f"[bold green]Already installed:[/bold green] the database at "
        f"{_DB_DIR} was built from this request; nothing to do."
    )


def _installed_lockfile() -> dict[str, Any] | None:
    """The installed database's lockfile as a mapping, None when it cannot be
    read (a database built before lockfiles, or a damaged one)."""
    text = _read_installed_lockfile()
    try:
        lock = yaml.safe_load(text) if text else None
    except yaml.YAMLError:
        return None
    return lock if isinstance(lock, dict) else None


def _installed_intact(lock: dict[str, Any] | None) -> bool:
    """Whether the installed files *lock* hashes still have its hashes, so a
    rerun of its request has nothing to do. A hash the lockfile lacks (one
    written before it was recorded) is not checked."""
    built = (lock or {}).get("build_info") or {}
    for key, rel in _HASHED_FILES:
        if not built.get(key):
            continue
        # Where the build stages the file, mapped to where install puts it.
        name, staged = next(
            (n, st) for n, st in _INSTALLED.items() if f"{rel}/".startswith(f"{st}/")
        )
        try:
            if _hash_file(_DB_DIR / name / rel[len(staged) :].lstrip("/")) != built[key]:
                return False
        except OSError:
            return False
    return True


def _same_hashes(build_info: dict[str, str], lock: dict[str, Any] | None) -> bool:
    """Whether *build_info* has the hashes of the database *lock* describes."""
    built = (lock or {}).get("build_info") or {}
    return all(
        build_info.get(key) and build_info.get(key) == built.get(key) for key, _ in _HASHED_FILES
    )


def _matches_installed(
    cfg: dict[str, Any], lock: dict[str, Any] | None, cli_custom_fasta: list[str] | None
) -> bool:
    """Whether the canonical request *cfg* is the one the installed database
    was built from, judged before anything is downloaded: the installed
    lockfile itself (its hashes), or the same pinned entries and filters, as a
    preset rerun asks for. Requests that need resolving (species, OGRDB sets
    not yet pinned, "latest", custom FASTA) never match here."""
    if not lock or cli_custom_fasta:
        return False
    if cfg.get("build_info"):
        return _same_hashes(cfg["build_info"], lock)
    if cfg.get("species") or cfg.get("custom_fasta"):
        return False
    installed = {k: v for k, v in lock.items() if k != "build_info"}
    try:
        _validate_build_config(installed)
    except DatabaseError:
        return False
    return _comparable(cfg) == _comparable(_canonical(installed, latest=False))


def _comparable(cfg: dict[str, Any]) -> tuple[Any, ...]:
    filters = cfg.get("filters") or {}
    return (
        filters.get("exclude_pseudogenes", True),
        _partial_mode(filters.get("exclude_partial", "5prime")),
        (cfg.get("ogrdb") or {}).get("version", "latest"),
        *(
            sorted(
                json.dumps(e, sort_keys=True, default=str)
                for e in (cfg.get(s) or {}).get("species") or []
            )
            for s in SOURCE_TITLES
        ),
    )


def _clear_download_caches() -> None:
    """Free the GENE-DB release a build cached (tens of MB), so a notebook
    that builds and then numbers does not keep it, and forget the release
    listings, so the next build in a long-lived process sees new releases."""
    genedb = sys.modules.get("gracer.germline_db.sources.genedb")
    if genedb is not None:
        genedb.download_nt_fasta.cache_clear()
    http = sys.modules.get("gracer.germline_db.sources._http")
    if http is not None:
        http.list_archive_dirs.cache_clear()


@contextmanager
def _exclusive_build() -> Iterator[None]:
    """Hold the database directory for this build alone, and find out before
    anything is downloaded whether it can be written at all.

    Two builds into one directory (a job array where every job builds on
    start-up) would otherwise clear each other's staged files mid-install. The
    lock is advisory and per open file, so the operating system drops it when
    the build exits, however it exits.
    """
    try:
        _DB_DIR.mkdir(parents=True, exist_ok=True)
        if not os.access(_DB_DIR, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        lock = _DB_DIR / _BUILD_LOCK
        try:
            fd = _open_regular(lock, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        except PermissionError:
            # Another user's lock file in a shared directory: flock takes a
            # read-only descriptor too (NFS, which emulates flock with write
            # locks, keeps the writable one above for whoever owns the file).
            fd = _open_regular(lock, os.O_RDONLY)
        handle = os.fdopen(fd, "rb")
    except OSError as exc:
        _fail(
            f"cannot write to the germline database directory {_DB_DIR} "
            f"({exc.strerror or exc}). Build into a directory you can write to by "
            "setting GRACER_DB_DIR (e.g. GRACER_DB_DIR=~/gracer-db), and set it for "
            "every gracer run that should use that database."
        )
    shared = shared_directory_warning(_DB_DIR)
    if shared:
        _warn(shared)
    with handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _fail(
                f"another `gracer db build` is writing to {_DB_DIR}. Wait for it "
                "to finish; it installs a complete database. Then rerun this "
                "command if you still want it (`db build` needs --force to "
                "replace that database)."
            )
        except OSError as exc:
            # Some network filesystems (Lustre, NFS) are mounted without
            # lock support and refuse the call outright. The build is as
            # safe there as it was before builds were locked: only two at
            # once into one directory can clash.
            _warn(
                f"the filesystem holding {_DB_DIR} "
                f"does not support file locking ({exc.strerror or exc}), so "
                "concurrent builds into it are not prevented; run one at a time."
            )
        yield


def _open_regular(path: Path, flags: int, mode: int = 0o644, dir_fd: int | None = None) -> int:
    """Open *path* in the database directory without following a symlink,
    refusing anything but a regular file. Anyone who can write the directory
    could otherwise point a write at a file of their choosing, or hang the
    build on a FIFO (O_NONBLOCK makes opening one return or fail at once)."""
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, mode, dir_fd=dir_fd)
    except OSError as exc:
        # ELOOP: a symlink. ENXIO: a FIFO opened for writing with no reader.
        if exc.errno in (errno.ELOOP, errno.ENXIO):
            raise OSError(exc.errno, f"{path} is not a regular file") from None
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(errno.EINVAL, f"{path} is not a regular file")
    return fd


def _forget_loaded_database() -> None:
    """Make this process read the database just installed.

    Numbering and germline calls cache what they read from the database for
    the life of the process, so without this a ``number()`` after
    ``build_database()`` in one session (a notebook, say) would go on using the
    replaced germlines. Only modules already imported can hold anything, and
    importing the rest here would cost the build pyhmmer and numpy for nothing.
    """
    for name in _DATABASE_CACHES:
        module = sys.modules.get(name)
        if module is not None:
            module._forget_database()


def _read_installed_lockfile() -> str | None:
    """The installed database's lockfile, read before a build replaces it."""
    try:
        return (_DB_DIR / _LOCKFILE_NAME).read_text(encoding="utf-8")
    except OSError:
        return None


def _keep_replaced_lockfile(text: str | None, new_build_info: dict[str, str]) -> None:
    """Save the lockfile of the database a build just replaced to the history
    directory, named by when that database was built, and say how to rebuild
    it. Nothing is kept when the replaced database is the one just built
    (same hashes), so rebuilding one database repeatedly adds no duplicates.

    Runs after the install: a build that fails keeps the old database live, so
    there is nothing to record. Failing to write the copy only warns, since
    the new database is already in place.
    """
    if not text:
        return
    try:
        old = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        old = {}
    old_info = (old.get("build_info") if isinstance(old, dict) else None) or {}
    if not isinstance(old_info, dict):
        old_info = {}
    if all(old_info.get(k) == new_build_info.get(k) for k in ("hmm_sha256", "database_sha256")):
        return
    # Its own date when that has the form gracer writes; else this build's,
    # which is when the replaced database stopped being the live one.
    stamps = (str(info.get("built_at")).replace(":", "-") for info in (old_info, new_build_info))
    stamp = next((s for s in stamps if _STAMP.fullmatch(s)), "unknown-date")
    dest = _HISTORY_DIR / f"gracer-build.{stamp}.lock.yml"
    try:
        _HISTORY_DIR.mkdir(exist_ok=True)
        # Opened without following links, so a history/ that is a symlink is
        # refused rather than written through, and the file is created new.
        dir_fd = os.open(_HISTORY_DIR, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            with os.fdopen(_open_regular(Path(dest.name), flags, dir_fd=dir_fd), "w") as f:
                f.write(text)
        except FileExistsError:
            # The same stamp is the same database, kept by an earlier build,
            # as long as what holds the name is a file.
            if not stat.S_ISREG(os.lstat(dest.name, dir_fd=dir_fd).st_mode):
                raise OSError(errno.EEXIST, f"{dest} is not a regular file") from None
        finally:
            os.close(dir_fd)
    except OSError as exc:
        _warn(f"could not keep the replaced database's lockfile in {_HISTORY_DIR}: {exc}")
        return
    _report(
        f"Previous database's lockfile kept at {dest}\n"
        f"  (rebuild it with: gracer db build --build-config {shlex.quote(str(dest))} --force)"
    )


def previous_lockfiles() -> list[Path]:
    """Lockfiles of the databases earlier builds replaced, oldest first."""
    if not _HISTORY_DIR.is_dir():
        return []
    return sorted(_HISTORY_DIR.glob("gracer-build.*.lock.yml"))


def _installed_contents() -> str:
    """What the installed database holds, from its lockfile, as one line ('' if
    that cannot be read: a database built before lockfiles, or a damaged one)."""
    try:
        sources = get_database_info().get("sources") or {}
    except (DatabaseError, OSError, yaml.YAMLError):
        return ""
    return "; ".join(
        f"{source}: {describe_source_entry(source, entry)}"
        for source, entries in sources.items()
        for entry in entries
    )


def describe_source_entry(source: str, entry: object) -> str:
    """One-line summary of a species or custom-FASTA entry from a lockfile."""
    if source == "custom_fasta":
        if isinstance(entry, dict):
            sha = entry.get("sha256")
            return f"{entry.get('path')} (sha256 {sha[:12]}…)" if sha else str(entry.get("path"))
        return str(entry)
    if not isinstance(entry, dict):
        return str(entry)
    label = entry.get("label", "?")
    qualifiers: list[str] = []
    strains = entry.get("strains")
    if strains:
        qualifiers.append(", ".join(strains))
    loci = entry.get("loci")
    if loci:
        qualifiers.append(", ".join(loci))
    version = entry.get("version")
    if version:
        qualifiers.append(str(version))
    return f"{label} ({'; '.join(qualifiers)})" if qualifiers else str(label)


def _backup(name: str) -> Path:
    """Where an install keeps the live entry *name* while it swaps in the new one."""
    return _DB_DIR / f".{name}.backup"


def _remove(path: Path) -> None:
    # A symlink is unlinked, not followed: rmtree refuses one, which left a
    # link planted at a backup name blocking every later install.
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _clear_backup(name: str) -> None:
    """Remove the backup of *name*, or set it aside under a name of its own.

    In a shared directory another user's files can be renamed but not deleted,
    so a backup can outlive _remove; left at the backup name, it would make
    every later swap fail (a directory cannot replace a non-empty one)."""
    path = _backup(name)
    _remove(path)
    if not os.path.lexists(path):
        return
    aside = Path(tempfile.mkdtemp(dir=_DB_DIR, prefix=f".{name}.stale-"))
    try:
        os.replace(path, aside / name)
    except OSError as exc:
        shutil.rmtree(aside, ignore_errors=True)
        _fail(
            f"cannot remove {path}, left by an earlier install ({exc.strerror or exc}). "
            "Ask its owner to delete it, then rerun."
        )
    _warn(f"could not delete {path}, so it was moved to {aside}; its owner can delete it.")


def _set_aside(live: Path, backup: Path, staging: Path) -> None:
    """``os.replace(live, backup)``, or where the filesystem refuses with
    EXDEV (overlayfs does not rename a directory from a lower layer, which is
    where the database baked into a container image lives), a copy put aside
    and the original removed.

    In an order recovery can undo: killed while copying, there is no backup
    and the live entry is whole; once the backup exists it is complete, and
    recovery puts it back over whatever is left of the live entry."""
    try:
        os.replace(live, backup)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV or live.is_symlink() or not live.is_dir():
            raise
    copy = staging / f"{live.name}.aside"
    shutil.copytree(live, copy, symlinks=True)
    os.replace(copy, backup)
    try:
        shutil.rmtree(live)
    except BaseException:
        # The swap's rollback restores only entries it saw set aside.
        _remove(live)
        os.replace(backup, live)
        raise


def _recover_interrupted_install() -> bool:
    """Put the previous database back if an earlier install died mid-swap, or
    its rollback failed partway; return whether there was one to recover.

    The backups are then the previous database and every other live entry is
    from the dead build. A backup is whatever the live entry was before the
    swap, and the marker names the entries the previous database lacked. The
    marker goes only after the loop, so dying here just repeats it next time.
    """
    if not os.path.lexists(_INSTALL_MARKER):
        return False
    # Bytes, decoded leniently: it lists entry names, which are ASCII, and a
    # damaged one raised UnicodeDecodeError on every later build and read.
    with os.fdopen(_open_regular(_INSTALL_MARKER, os.O_RDONLY), "rb") as f:
        added = f.read().decode("utf-8", errors="replace").split()
    for name in _INSTALLED:
        if _backup(name).exists():
            _remove(_DB_DIR / name)
            os.replace(_backup(name), _DB_DIR / name)
        elif name in added:
            _remove(_DB_DIR / name)
    _INSTALL_MARKER.unlink()
    return True


def _install(tmpdir: Path) -> None:
    """Move the built database and its metadata from *tmpdir* into the live
    database directory, all or nothing.

    Staged, then swapped by rename. Copying straight over the live database
    would leave it unusable-but-plausible if the copy died partway, and the
    pieces only make sense together: new HMMs with the previous database.json
    are as broken as no HMMs, and `db info` and `export-lock` read
    build_info.yml and the lockfile, so new germlines under the previous
    metadata report a build that is not on disk. The slow copies happen off to
    the side, in a directory of this install's own (mkdtemp: a random name,
    mode 0700), so nothing another user plants in the database directory can
    redirect them; the live database is only touched by the same-filesystem
    renames in the swap block, and a failure there is rolled back.
    """
    # (name in the live directory, where the build left it)
    entries = [(name, tmpdir / staged) for name, staged in _INSTALLED.items()]
    _DB_DIR.mkdir(parents=True, exist_ok=True)

    # A build has already recovered; this is for any other caller, since the
    # clean-up below would otherwise delete the previous database's backups.
    _recover_interrupted_install()
    # Without a marker the last swap or rollback completed, so whatever is
    # left beside the live database is stale.
    for name, _ in entries:
        _clear_backup(name)
    staging = Path(tempfile.mkdtemp(dir=_DB_DIR, prefix=".staging-"))

    def incoming(name: str) -> Path:
        return staging / name

    try:
        for name, source in entries:
            if not source.exists():
                continue
            if source.is_dir():
                shutil.copytree(source, incoming(name))
            else:
                shutil.copy(source, incoming(name))
        # Marks the swap below: if the process dies partway (a kill, a power
        # cut), live entries from two builds sit side by side, and numbering
        # refuses to read them until the next install has put the previous
        # database back (_recover_interrupted_install). It lists the entries
        # the swap adds, which that has to remove rather than restore.
        added = "".join(f"{name}\n" for name, _ in entries if not (_DB_DIR / name).exists())
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(_open_regular(_INSTALL_MARKER, flags), "w") as marker:
            marker.write(added)
        for name, _ in entries:
            live = _DB_DIR / name
            if live.exists():
                _set_aside(live, _backup(name), staging)
            if incoming(name).exists():
                os.replace(incoming(name), live)
    except BaseException:
        # Undone from what is on disk, as crash recovery does. Lists of the
        # entries moved missed one when Ctrl-C landed between a rename and
        # its append, and the marker was then removed with that entry still
        # set aside. No marker yet means nothing live was touched.
        _recover_interrupted_install()
        raise
    else:
        # Only once the swap has succeeded: if the rollback above fails
        # partway, the backups are the previous database and must survive.
        _INSTALL_MARKER.unlink()
        for name, _ in entries:
            _clear_backup(name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _build_igblast_dbs(tmpdir: Path) -> None:
    """Step 5 (optional): IgBLAST BLAST databases from the staged
    database.json, built into *tmpdir* for _install to swap in with the rest,
    the protein one and the nucleotide one each on its own. A failure only
    warns and stages none of that database: the HMM database is complete.

    Built off to the side so the live directory never holds BLAST databases
    from two builds, or a partial one: a database missing its J genes still
    runs (V-only, with no J calls), so a build interrupted here used to leave
    one the igblast backends ran without complaint. A skipped or failed build
    stages none, and the install then removes the previous build's, which were
    made from different germlines."""
    had_igblast = _IGBLAST_DB_DIR.exists() or _IGBLAST_NT_DB_DIR.exists()
    if not _ncbi.find_tool("makeblastdb"):
        if had_igblast:
            _warn(
                "removing the previous IgBLAST databases, "
                "which were built from the replaced germlines, and cannot rebuild "
                "them: makeblastdb is not on PATH. They are needed only for the "
                "igblastp/igblastn backends; put NCBI BLAST+ on PATH and rebuild to "
                "restore them."
            )
        else:
            _report(
                "[dim]IgBLAST databases not built (makeblastdb not on PATH); they are "
                "needed only for the igblastp/igblastn backends.[/dim]"
            )
        return
    _report("[bold cyan]\\[5/5][/bold cyan] Building IgBLAST databases...")
    db_json = tmpdir / "alignments" / "database.json"
    from gracer.germline_db.builder import igblast

    def build_nt(db_json: Path, out_dir: Path) -> None:
        # A frameshifted V's region annotation needs its gapped nucleotides.
        igblast.build_nt(db_json, out_dir, tmpdir / "germlines" / "gracer")

    for kind, build, out_dir in (
        ("protein", igblast.build, tmpdir / "igblast"),
        ("nucleotide", build_nt, tmpdir / "igblast_nt"),
    ):
        try:
            build(db_json, out_dir)
        except Exception as exc:
            # A gene type can fail after others were written; stage none of
            # this database rather than a partial one. igblastp reads only the
            # protein database and igblastn only the nucleotide one, so a
            # failure drops just its own.
            shutil.rmtree(out_dir, ignore_errors=True)
            live = _IGBLAST_DB_DIR if kind == "protein" else _IGBLAST_NT_DB_DIR
            # Said, since the install then removes the previous build's (made
            # from other germlines), which it used to do without a word.
            dropped = (
                f"; the previous {kind} IgBLAST database is removed with this install, "
                f"so {'igblastp' if kind == 'protein' else 'igblastn'} will not run "
                "until a build makes it"
                if live.exists()
                else ""
            )
            _warn(f"IgBLAST {kind} database build failed: {exc}{dropped}")


def build_database(
    preset: "str | list[str] | None" = None,
    build_config: "str | Path | None" = None,
    custom_fasta: "str | Path | Sequence[str | Path] | None" = None,
    force: bool = False,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
    allow_mismatch: bool = False,
    species: "str | dict[str, Any] | Sequence[str | dict[str, Any]] | None" = None,
    add: bool = False,
) -> dict[str, Any]:
    """Build the HMM germline database from Python.

    Programmatic equivalent of ``gracer db build`` (and, with ``add=True``,
    ``gracer db add``). Takes presets, species, a build_config.yml or a
    previously-exported ``gracer-build.lock.yml``, and/or custom FASTA files, in
    any combination; at least one is required. To export the lockfile of the
    resulting database (or any already-built one), call :func:`export_lockfile`.

    Parameters
    ----------
    preset:
        Named preset(s): ``"antibody"``, ``"tcr"``, ``"vhh"``, ``"vnar"``,
        ``"vertebrate"``, or a list combining several.
    species:
        Species to build from whichever source has them: a label
        (``"Rattus norvegicus"``), a mapping with ``label`` and optional
        ``loci`` and ``source`` (``{"label": "Macaca mulatta", "source":
        "ogrdb"}``), or a list of either. Each locus comes from the first
        source, GENE-DB, OGRDB then V-QUEST (or ``source`` first), with both V
        and J genes for it.
    build_config:
        Path to a build_config.yml or gracer-build.lock.yml (same file format).
        Relative ``custom_fasta`` paths in it resolve against its directory.
        Presets, the config and species requests combine, each layered over
        the one before.
    custom_fasta:
        One or more IMGT-formatted FASTA paths to include in the build. When
        passed alone (no ``preset`` / ``build_config``), the build is
        custom-only with no remote downloads.
    force:
        Replace the installed database, even with an identical build (how it
        gets IgBLAST databases once ``makeblastdb`` is on PATH). A rerun of the
        presets or lockfile it was built from needs no ``force``: it does
        nothing.
    add:
        Add to the installed database: the request is layered over its
        lockfile, so the new database holds both. A species requested again
        is resolved afresh. Without an installed database, a plain build.
    latest:
        Resolve entries that name no version against the newest upstream
        release instead of the releases gracer pins. Explicit versions, and a
        lockfile's, are kept.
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
        On any build failure — nothing to build, invalid config, a species no
        source carries, unreachable source, missing or changed custom FASTA, an
        installed database built from a different request without
        ``force=True`` or ``add=True``, or a lockfile this build does not
        reproduce (unless ``allow_mismatch=True``).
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

    if species is None:
        requests: list[str | dict[str, Any]] | None = None
    elif isinstance(species, (str, dict)):
        requests = [species]
    else:
        requests = list(species)

    _build_database(
        force=force,
        build_config=str(build_config) if build_config else "",
        presets=presets,
        cli_custom_fasta=custom_paths,
        reporter=reporter,
        latest=latest,
        allow_mismatch=allow_mismatch,
        species=requests,
        add=add,
    )

    info = yaml.safe_load((_DB_DIR / "build_info.yml").read_text(encoding="utf-8"))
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
    try:
        shutil.copyfile(_PIPELINE_DIR / "build_config_template.yml", out)
    except OSError as exc:
        _fail(f"could not write the build config to {str(out)!r}: {exc.strerror or exc}.")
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
        When no database has been built (``build_info.yml`` is missing), or
        while a build is installing one or was interrupted doing so: the
        metadata may then describe a build that is not on disk.
    """
    info_path = _DB_DIR / "build_info.yml"
    require_database(_DB_DIR, info_path)
    info = _read_installed(info_path, "installed build_info.yml")

    lock_file = _DB_DIR / _LOCKFILE_NAME
    if lock_file.exists():
        cfg = _read_installed(lock_file, "installed lockfile")
        if cfg.get("filters"):
            info["filters"] = cfg["filters"]
        sources: dict[str, Any] = {}
        for src in ("ogrdb", "gene_db", "v_quest"):
            src_cfg = cfg.get(src) or {}
            if src_cfg.get("enabled") is not False and src_cfg.get("species"):
                sources[src] = src_cfg["species"]
        custom = cfg.get("custom_fasta") or []
        if custom:
            sources["custom_fasta"] = custom
        if sources:
            info["sources"] = sources
    # Which igblast backends the database can serve: nothing said so, and the
    # backends found out only when run.
    info["igblast"] = {
        "protein": any((_IGBLAST_DB_DIR / f"V.{ext}").exists() for ext in ("pin", "pdb")),
        "nucleotide": any((_IGBLAST_NT_DB_DIR / f"V.{ext}").exists() for ext in ("nin", "ndb")),
    }
    return info
