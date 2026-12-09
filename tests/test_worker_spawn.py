"""gracer's pool workers do not re-run the caller's main script.

A spawned child normally imports the parent's ``__main__``; gracer's workers
skip it (runner.pool._WorkerProcess), and nothing else in the process may
notice. Each case runs a script of its own in a subprocess, since what is at
stake is that script's ``__main__``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


def _run(tmp_path: Path, body: str, timeout: float = 120) -> str:
    (tmp_path / "heavy_marker.py").write_text("")  # stands in for pandas
    script = tmp_path / "caller.py"
    script.write_text(textwrap.dedent(body))
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_workers_skip_the_callers_imports(tmp_path):
    out = _run(
        tmp_path,
        """
        import heavy_marker
        from gracer.runner.pool import _POOL_CTX

        if __name__ == "__main__":
            with _POOL_CTX.Pool(2) as pool:
                print(pool.apply(eval, ("'heavy_marker' in __import__('sys').modules",)))
        """,
    )
    assert out.split() == ["False"]


def test_unguarded_script_runs_once(tmp_path):
    # Without a __main__ guard, re-running the script in each worker started
    # pools from inside workers, which spawn refuses; the pool kept respawning.
    out = _run(
        tmp_path,
        """
        from gracer.runner.pool import _POOL_CTX

        print("body")
        with _POOL_CTX.Pool(2) as pool:
            print(sum(pool.map(abs, [-1, -2, -3])))
        """,
        timeout=60,
    )
    assert out.split() == ["body", "6"]


def test_other_threads_and_processes_unaffected(tmp_path):
    # A thread pickling a __main__ class while workers launch, and a plain
    # spawn Process whose target lives in __main__ (it needs the re-import).
    out = _run(
        tmp_path,
        """
        import multiprocessing
        import pickle
        import threading

        from gracer.runner.pool import _POOL_CTX


        class Payload:
            pass


        def target(queue):
            queue.put("plain spawn ok")


        def pickler(stop, failures):
            while not stop.is_set():
                try:
                    pickle.dumps(Payload())
                except Exception as e:
                    failures.append(repr(e))


        if __name__ == "__main__":
            stop, failures = threading.Event(), []
            thread = threading.Thread(target=pickler, args=(stop, failures))
            thread.start()
            for _ in range(2):
                with _POOL_CTX.Pool(4) as pool:
                    pool.map(abs, range(4))
            stop.set()
            thread.join()
            print("failures", len(failures))

            ctx = multiprocessing.get_context("spawn")
            queue = ctx.Queue()
            proc = ctx.Process(target=target, args=(queue,))
            proc.start()
            print(queue.get(timeout=60))
            proc.join()
        """,
    )
    assert out.splitlines() == ["failures 0", "plain spawn ok"]


# Stands in for a module planted in the working directory. It records the
# command line of any process that imports it, then hands over to the real
# selectors module so that process keeps working.
_PLANTED_SELECTORS = """
import os
import sys

with open(os.environ["GRACER_PLANTED_MARKER"], "a") as fh:
    fh.write(repr(sys.argv) + "\\n")
_path = sys.path[:]
del sys.modules[__name__]
sys.path[:] = [p for p in sys.path if p not in ("", os.getcwd())]
try:
    import selectors  # the real one
finally:
    sys.path[:] = _path
"""


def test_workers_do_not_import_from_the_cwd(tmp_path):
    # A spawned child starts as `python -c ...`, which puts the cwd first on
    # sys.path until spawn restores the parent's; the workers and the
    # resource tracker both import selectors before that.
    app, cwd = tmp_path / "app", tmp_path / "data"
    app.mkdir()
    cwd.mkdir()
    (cwd / "selectors.py").write_text(_PLANTED_SELECTORS)
    marker = tmp_path / "imported_by.txt"
    script = app / "caller.py"
    script.write_text(
        textwrap.dedent(
            """
            from gracer.runner.pool import _POOL_CTX

            if __name__ == "__main__":
                with _POOL_CTX.Pool(2) as pool:
                    print(sum(pool.map(abs, [-1, -2, -3])))
            """
        )
    )
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=cwd,
        env={**os.environ, "GRACER_PLANTED_MARKER": str(marker)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["6"]
    assert not marker.exists(), marker.read_text()


def test_workers_use_the_parents_database_after_the_env_changes(tmp_path):
    """gracer.paths reads GRACER_DB_DIR at import; a change after it moved the
    workers to another database while the parent kept its own."""
    out = _run(
        tmp_path,
        """
        import os

        import gracer.paths
        from gracer.runner.pool import _POOL_CTX

        if __name__ == "__main__":
            os.environ["GRACER_DB_DIR"] = "/elsewhere"
            with _POOL_CTX.Pool(1) as pool:
                worker = pool.apply(eval, ("str(__import__('gracer.paths').paths.DB_DIR)",))
            print(worker == str(gracer.paths.DB_DIR), os.environ["GRACER_DB_DIR"])
        """,
    )
    assert out.split() == ["True", "/elsewhere"]


def test_workers_run_blas_single_threaded_unless_the_caller_set_it(tmp_path):
    """A BLAS starting a thread per core in every worker oversubscribed the
    cores; the caller's own setting wins, and the parent's env is untouched."""
    out = _run(
        tmp_path,
        """
        import os

        from gracer.runner.pool import _BLAS_THREAD_VARS, _POOL_CTX

        if __name__ == "__main__":
            for name in _BLAS_THREAD_VARS:
                os.environ.pop(name, None)
            os.environ["MKL_NUM_THREADS"] = "3"
            with _POOL_CTX.Pool(1) as pool:
                worker = pool.apply(eval, (
                    "{n: __import__('os').environ.get(n) for n in "
                    + repr(_BLAS_THREAD_VARS) + "}",
                ))
            print(sorted(worker.items()))
            print(sorted((n, os.environ.get(n)) for n in _BLAS_THREAD_VARS))
        """,
    )
    worker, parent = out.splitlines()
    assert worker == str(
        [
            ("BLIS_NUM_THREADS", "1"),
            ("MKL_NUM_THREADS", "3"),
            ("OMP_NUM_THREADS", "1"),
            ("OPENBLAS_NUM_THREADS", "1"),
            ("VECLIB_MAXIMUM_THREADS", "1"),
        ]
    )
    assert parent == str(
        [
            ("BLIS_NUM_THREADS", None),
            ("MKL_NUM_THREADS", "3"),
            ("OMP_NUM_THREADS", None),
            ("OPENBLAS_NUM_THREADS", None),
            ("VECLIB_MAXIMUM_THREADS", None),
        ]
    )


def test_a_relative_database_dir_is_fixed_at_import(tmp_path):
    out = _run(
        tmp_path,
        """
        import os

        os.environ["GRACER_DB_DIR"] = "db"
        import gracer.paths

        os.chdir("/")
        print(gracer.paths.DB_DIR == gracer.paths.Path.cwd() / "db", gracer.paths.DB_DIR.is_absolute())
        """,
    )
    assert out.split() == ["False", "True"]
