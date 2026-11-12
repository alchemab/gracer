"""A pooled run fails, instead of hanging, when a worker dies.

``multiprocessing.Pool`` replaces a dead worker without failing the task it
held, and retries a failing initializer forever, so a wait on either never
returned. runner.pool._WatchedPool polls its workers while it waits. Each
wait here runs under a deadline, so a regression fails the test rather than
stalling the suite.
"""

from __future__ import annotations

import itertools
import os
import signal
import threading
import time
from typing import Any, Callable

import pytest
from _data import VH

import gracer.runner.core as core
import gracer.runner.pool as gracer_pool
from gracer import WorkerError, annotate, number
from gracer.output import parallel_writer
from gracer.runner.pool import _POOL_CTX, _GrowingPool

_DEADLINE_S = 60


def _within(fn: Callable[[], Any]) -> Any:
    """``fn()``, failing the test if it has not returned in _DEADLINE_S."""
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["value"] = fn()
        except BaseException as e:
            out["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(_DEADLINE_S)
    if t.is_alive():
        pytest.fail(f"still waiting after {_DEADLINE_S}s: the pool hung")
    if "error" in out:
        raise out["error"]
    return out.get("value")


# Run in the workers, which import them from this module.
def _failing_init(*_: Any) -> None:
    raise RuntimeError("initializer failed")


def _exit_worker(_: Any) -> None:
    os._exit(3)


def _raise_in_task(_: Any) -> None:
    raise ValueError("task failed")


def _slow_square(x: int) -> int:
    time.sleep(0.2)
    return x * x


def _kill_first_worker(pool: Any, delay: float = 0.5) -> None:
    """SIGKILL one of ``pool``'s workers once it is running a task."""

    def go() -> None:
        time.sleep(delay)
        os.kill(pool._started[0].pid, signal.SIGKILL)

    threading.Thread(target=go, daemon=True).start()


class TestWatchedPool:
    def test_failing_initializer_raises(self):
        with _POOL_CTX.Pool(2, initializer=_failing_init) as pool:
            handle = pool.map_async(abs, [-1, -2])
            with pytest.raises(WorkerError, match="exited with code 1"):
                _within(lambda: pool.collect(handle))

    def test_killed_worker_raises(self):
        with _POOL_CTX.Pool(2) as pool:
            pool.map(abs, [-1, -2])  # workers are up
            handle = pool.map_async(_slow_square, range(40), chunksize=1)
            _kill_first_worker(pool)
            with pytest.raises(WorkerError, match="SIGKILL"):
                _within(lambda: pool.collect(handle))

    def test_killed_worker_after_close_raises(self):
        """close() stops new work, but the tasks already queued keep running;
        a worker dying then must still raise, not hang the wait."""
        with _POOL_CTX.Pool(2) as pool:
            pool.map(abs, [-1, -2])  # workers are up
            handle = pool.map_async(_slow_square, range(40), chunksize=1)
            pool.close()
            _kill_first_worker(pool)
            with pytest.raises(WorkerError, match="SIGKILL"):
                _within(lambda: pool.collect(handle))

    def test_worker_exiting_in_imap_raises(self):
        with _POOL_CTX.Pool(2) as pool:
            results = pool.imap_collect(_exit_worker, [1, 2, 3])
            with pytest.raises(WorkerError, match="exited with code 3"):
                _within(lambda: list(results))

    def test_task_exception_is_not_a_worker_error(self):
        with _POOL_CTX.Pool(2) as pool:
            handle = pool.map_async(_raise_in_task, [1, 2])
            with pytest.raises(ValueError, match="task failed"):
                _within(lambda: pool.collect(handle))

    def test_results_unchanged(self):
        with _POOL_CTX.Pool(2) as pool:
            assert pool.collect(pool.map_async(abs, [-1, -2, -3])) == [1, 2, 3]
            assert list(pool.imap_collect(abs, [-4, -5])) == [4, 5]

    def test_worker_killed_while_idle_does_not_hang_teardown(self):
        # An idle worker waits for a task holding the task queue's read lock,
        # which CPython's terminate() acquires with no timeout. The teardown
        # runs inside the deadline here.
        def run() -> None:
            with _POOL_CTX.Pool(2) as pool:
                pool.collect(pool.map_async(abs, [-1, -2]))  # workers are up
                for proc in list(pool._pool):
                    proc.kill()
                    proc.join()
                pool.collect(pool.map_async(_slow_square, [1, 2]))

        with pytest.raises(WorkerError):
            _within(run)

    def test_long_task_is_not_cut_off(self, monkeypatch):
        # The liveness poll bounds how late a death is noticed, never how
        # long a task may run.
        monkeypatch.setattr(gracer_pool, "_LIVENESS_POLL_S", 0.05)
        with _POOL_CTX.Pool(2) as pool:
            assert pool.collect(pool.map_async(_slow_square, [3])) == [9]

    def test_growing_pool_segment_death_raises(self):
        pool = _GrowingPool(_POOL_CTX, 1)
        try:
            pool.grow_to(2)
            pool.map_async(abs, [-1, -2])()  # the new segment has warmed
            collect = pool.map_async(_slow_square, list(range(40)))
            _kill_first_worker(pool._segments[1][0])
            with pytest.raises(WorkerError, match="SIGKILL"):
                _within(collect)
        finally:
            pool.terminate()
            pool.join()


def _distinct(n: int) -> list[str]:
    """``n`` distinct sequences, so ``number``'s dedup leaves a pool's worth."""
    tails = ("".join(t) for t in itertools.product("ACDEFGHIKLMNPQRSTVWY", repeat=3))
    return [VH + t for t in itertools.islice(tails, n)]


class TestPipelineSurfacesWorkerFailure:
    # 2,600 inputs at ncpu=2 spawn a two-worker hmmer pool (one per 1,250).
    SEQS = _distinct(2600)

    def test_number_initializer_failure(self, monkeypatch):
        monkeypatch.setattr(core, "_pool_init_for", lambda *_: (_failing_init, ()))
        with pytest.raises(WorkerError):
            _within(lambda: number(self.SEQS, ncpu=2, backend="hmmer"))

    def test_annotate_initializer_failure(self, monkeypatch, tmp_path):
        monkeypatch.setattr(core, "_pool_init_for", lambda *_: (_failing_init, ()))
        with pytest.raises(WorkerError):
            _within(lambda: annotate(self.SEQS, str(tmp_path / "out.tsv"), ncpu=2))

    @pytest.mark.parametrize("name", ["out.tsv", "out.parquet"])
    def test_annotate_formatting_worker_death(self, monkeypatch, tmp_path, name):
        monkeypatch.setattr(parallel_writer, "_format_part_job", _exit_worker)
        with pytest.raises(WorkerError, match="exited with code 3"):
            _within(lambda: annotate(self.SEQS, str(tmp_path / name), ncpu=2))
        # The part-written output is removed, since a header and some rows
        # would pass for a finished run. (Parquet collects every part before it
        # opens the file, so only the text formats ever left one.)
        assert not (tmp_path / name).exists()
