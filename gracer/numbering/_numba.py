"""Refusing a working directory that would configure numba.

numba reads ``.numba_config.yaml`` from the cwd when it is imported (by
relative path, with no switch to turn that off in numba 0.66) and turns each
key into a ``NUMBA_*`` setting. ``cache_dir`` there would point the
``cache=True`` kernels at a directory of the planter's choosing, whose index
numba loads with ``pickle``: running gracer from a dataset folder holding
both would run their code. ``profile_nw``, the only module that imports numba,
calls :func:`refuse_numba_config` first, so pool workers (which start in the
parent's cwd) are covered too. A hmmer/nw run also calls it at its start
(``runner.core._prepare_run``): the default backend imports numba only once a
run outgrows the numpy pre-classifier, which would otherwise fail it midway.
"""

import os

from ..exceptions import GracerError

_CONFIG_FILE = ".numba_config.yaml"


def refuse_numba_config() -> None:
    """Raise GracerError when a ``.numba_config.yaml`` is in the cwd."""
    if os.path.isfile(_CONFIG_FILE):
        raise GracerError(
            f"Refusing to load numba: {os.path.abspath(_CONFIG_FILE)} would configure it, "
            "including where it loads cached compiled code from. Run gracer from another "
            "directory, or remove the file and set NUMBA_* environment variables instead."
        )
