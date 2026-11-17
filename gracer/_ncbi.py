"""Running NCBI BLAST+ / IgBLAST tools without trusting the working directory.

The NCBI toolkit looks for its configuration (``<tool>.ini``, then
``.ncbirc``) in ``.`` before anywhere else (``CMetaRegistry::
GetDefaultSearchPath``), and IgBLAST reads ``internal_data`` from ``.``
before ``$IGDATA``. A config planted in the directory gracer runs from can
log the environment, secrets included, to a file of the planter's choosing;
a planted ``internal_data`` shifts IgBLAST's region calls. :func:`run` starts
every tool in a private, empty temporary directory, with only the
environment the tools need, and :func:`find_tool` skips relative ``PATH``
entries (an empty one is the cwd).
"""

import contextlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

# What the tools read from the environment. IGDATA locates IgBLAST's
# internal_data and optional_file (bioconda's wrappers set it); NCBI and
# NCBI_CONFIG_PATH are where a user keeps their own config. Everything else,
# tokens and cloud credentials included, stays out of reach of a config's
# LogEnvironment.
_KEPT_ENV = ("PATH", "HOME", "TMPDIR", "LANG", "IGDATA", "NCBI", "NCBI_CONFIG_PATH")


def _search_path() -> str:
    return os.pathsep.join(
        p for p in os.environ.get("PATH", os.defpath).split(os.pathsep) if os.path.isabs(p)
    )


def find_tool(name: str) -> str | None:
    """Absolute path of *name* on ``PATH``, ignoring relative entries."""
    return shutil.which(name, path=_search_path())


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _KEPT_ENV or k.startswith("LC_")}
    env["PATH"] = _search_path()
    return env


def run(cmd: Sequence[str | Path], cwd: Path | None = None) -> "subprocess.CompletedProcess[str]":
    """Run an NCBI tool from a private empty directory, capturing its output.

    ``cmd[0]`` must be an absolute path (from :func:`find_tool`). Every
    ``Path`` argument is made absolute against the caller's cwd before the
    tool starts elsewhere, so pass file arguments as ``Path``, never ``str``.

    *cwd* runs the tool in a directory of gracer's own making instead (one
    nothing else can write to), for a ``str`` argument naming a file in it:
    an alias database records such a name as given, and BLAST resolves it
    from the alias file's own directory, wherever that is reached from.
    """
    tool = str(cmd[0])
    if not os.path.isabs(tool):
        raise ValueError(f"NCBI tool path must be absolute, got {tool!r}")
    with contextlib.ExitStack() as stack:
        where = cwd or Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="gracer_ncbi_")))
        args = [tool] + [_argument(a, where) for a in cmd[1:]]
        return subprocess.run(args, cwd=where, env=_env(), capture_output=True, text=True)


def _argument(arg: str | Path, cwd: Path) -> str:
    """*arg* as the tool should see it, from *cwd*.

    BLAST splits database names on whitespace (several databases can be given
    in one argument), even within one argv entry, so a path with a space in a
    directory name is reached through a link in *cwd* instead: a relative
    database name is looked up from the working directory first."""
    if not isinstance(arg, Path):
        return arg
    path = arg.absolute()
    if not any(c.isspace() for c in str(path.parent)):
        return str(path)
    # One link per directory: igblastn crashes when one database is reached
    # under two names (one passed as two segments' database, say).
    for link in cwd.iterdir():
        if link.is_symlink() and link.readlink() == path.parent:
            break
    else:
        link = cwd / f"p{len(list(cwd.iterdir()))}"
        link.symlink_to(path.parent, target_is_directory=True)
    return f"{link.name}/{path.name}"
