from __future__ import annotations

import re
import shlex
import stat
from pathlib import Path
from typing import TYPE_CHECKING

from ..paths import INSTALL_MARKER

if TYPE_CHECKING:
    from ..exceptions import DatabaseError

# A species key becomes a path component (``{key}_{chain}{gene}.fasta``), so it
# has to stay a single, ordinary filename. Real species labels are binomial
# names — no separator has ever appeared in one — so anything outside this set
# is corruption or a crafted header rather than a name worth preserving.
_SAFE_SPECIES_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def label_to_key(label: str) -> str:
    """Convert a species label to its underscore key form: 'Homo sapiens' → 'Homo_sapiens'."""
    return label.replace(" ", "_")


def key_to_label(key: str) -> str:
    """Convert an underscore species key back to a label: 'Homo_sapiens' → 'Homo sapiens'."""
    return key.replace("_", " ")


def is_safe_species_key(key: str) -> bool:
    """True if *key* is usable as a single filename component.

    Rejects path separators, ``..``, absolute paths, leading dots, null bytes
    and other control characters. Deliberately a reject rather than a sanitise:
    rewriting a bad label would invent a species name the user never supplied
    and then carry it into their AIRR output.
    """
    if not key or len(key) > 128:
        return False
    return bool(_SAFE_SPECIES_KEY.fullmatch(key))


def database_error(db_dir: Path) -> DatabaseError:
    """Why the database at *db_dir* cannot be read: a build is swapping a
    new one in, or died doing so, while its install marker is there; else
    none has been built."""
    from ..exceptions import DatabaseError
    from .builder.config import interrupted_install_message, missing_database_message

    if (db_dir / INSTALL_MARKER.name).exists():
        return DatabaseError(interrupted_install_message(db_dir))
    return DatabaseError(missing_database_message(db_dir))


def require_database(db_dir: Path, artifact: Path | None = None) -> None:
    """Raise ``database_error(db_dir)`` unless the database there can be read:
    no build is installing one or was interrupted doing so (its files may come
    from two builds), and *artifact*, the file the caller reads, exists. The
    marker comes first: an interrupted install can also leave the artifact
    missing, and its message is then the accurate one.

    *db_dir* is the caller's own, not read from ``gracer.paths`` here, so a
    test that points a module at another database checks that one.
    """
    if (db_dir / INSTALL_MARKER.name).exists() or (artifact is not None and not artifact.exists()):
        raise database_error(db_dir)


def shared_directory_warning(db_dir: Path) -> str | None:
    """A warning when *db_dir* is writable by its group or by everyone (POSIX
    mode bits), else None. Whoever can write it can change the germlines and
    HMMs every run reads, and plant links or FIFOs where a build writes."""
    try:
        mode = db_dir.stat().st_mode
    except OSError:
        return None  # no database yet: the build creates it, numbering errors
    who = [
        name
        for bit, name in ((stat.S_IWGRP, "its group"), (stat.S_IWOTH, "all users"))
        if mode & bit
    ]
    if not who:
        return None
    return (
        f"the germline database directory {db_dir} is writable by {' and '.join(who)}, "
        "so other users can change the germlines and HMMs gracer reads from it. "
        f"Unless everyone who can write it is trusted, run: chmod go-w {shlex.quote(str(db_dir))}"
    )
