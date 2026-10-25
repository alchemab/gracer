"""gracer's pool workers do not re-run the caller's main script.

A spawned child normally imports the parent's ``__main__``; gracer's workers
skip it (runner.pool._WorkerProcess), and nothing else in the process may
notice. Each case runs a script of its own in a subprocess, since what is at
stake is that script's ``__main__``.
"""

from __future__ import annotations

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
