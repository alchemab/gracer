"""Worker-pool plumbing shared by the entry points: how wide a pool to spawn,
a pool that can grow without discarding warm workers, and the garbage
collector tuning that pooled runs need.
"""

import contextlib
import gc
import os
import signal
import threading
from collections.abc import Iterable, Sized
from multiprocessing import TimeoutError as MPTimeoutError
from multiprocessing import spawn
from multiprocessing import util as mp_util
from multiprocessing.context import SpawnContext, SpawnProcess
from multiprocessing.pool import TERMINATE, AsyncResult
from multiprocessing.pool import Pool as MPPool
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

from ..annotation.germline import _ensure_loaded
from ..exceptions import WorkerError
from ..io import _FASTA_SUFFIXES

_T = TypeVar("_T")

# Set on a thread while it launches a gracer worker (see _WorkerProcess).
_launching = threading.local()
_hook_lock = threading.Lock()
_preparation_data: Callable[[str], dict[str, Any]] | None = None
_interpreter_flags: Callable[[], list[str]] | None = None


def _worker_preparation_data(name: str) -> dict[str, Any]:
    """spawn's preparation data, without the caller's main module when the
    launch is a gracer worker's."""
    assert _preparation_data is not None
    data = _preparation_data(name)
    if getattr(_launching, "worker", False):
        data.pop("init_main_from_name", None)
        data.pop("init_main_from_path", None)
    return data


def _worker_interpreter_flags() -> list[str]:
    """The interpreter flags a child is started with, plus ``-P`` when the
    child is a gracer worker or the resource tracker its pool starts.

    Both start as ``python -c ...``, which puts the cwd first on ``sys.path``;
    the worker keeps it until ``spawn.prepare()`` restores the parent's path,
    and the tracker for good. Both import ``selectors``, ``socket`` and others
    before that, so a ``selectors.py`` in the cwd ran in every one. ``-P``
    (3.11+) leaves the cwd off; the parent's own path is still restored.
    """
    assert _interpreter_flags is not None
    args = _interpreter_flags()
    if getattr(_launching, "worker", False) and not {"-P", "-I"} & set(args):
        args.append("-P")
    return args


def _install_preparation_hook() -> None:
    """Wrap ``spawn.get_preparation_data`` and
    ``util._args_from_interpreter_flags`` once, keeping whatever is there.
    spawn and the resource tracker both look the latter up when called."""
    global _preparation_data, _interpreter_flags
    with _hook_lock:
        if _preparation_data is None:
            _preparation_data = spawn.get_preparation_data
            spawn.get_preparation_data = _worker_preparation_data
            _interpreter_flags = mp_util._args_from_interpreter_flags  # type: ignore[attr-defined]
            mp_util._args_from_interpreter_flags = _worker_interpreter_flags  # type: ignore[attr-defined]


@contextlib.contextmanager
def _launching_workers() -> Iterator[None]:
    """Mark this thread as launching gracer workers while the block runs."""
    previous = getattr(_launching, "worker", False)
    _install_preparation_hook()
    _launching.worker = True
    try:
        yield
    finally:
        _launching.worker = previous


@contextlib.contextmanager
def _parent_database_dir() -> Iterator[None]:
    """Launch a worker with ``GRACER_DB_DIR`` set to this process's database.

    gracer.paths reads it once, at import; a worker imports gracer afresh and
    reads it from the environment it was started with. Changed after import
    (``os.environ[...] = ...`` in a notebook), the parent kept numbering
    against its database and the workers against the new one."""
    from gracer.paths import DB_DIR

    previous = os.environ.get("GRACER_DB_DIR")
    os.environ["GRACER_DB_DIR"] = str(DB_DIR)
    try:
        yield
    finally:
        if previous is None:
            del os.environ["GRACER_DB_DIR"]
        else:
            os.environ["GRACER_DB_DIR"] = previous


# The thread-count variables of the BLAS libraries numpy links against.
_BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",  # OpenMP builds (conda-forge OpenBLAS, MKL)
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",  # Apple Accelerate
    "BLIS_NUM_THREADS",
)


@contextlib.contextmanager
def _single_threaded_blas() -> Iterator[None]:
    """Launch a worker with each BLAS thread count the caller left unset at 1.

    A pool already runs one worker per core, and a BLAS library starts one
    thread per core in every worker for germline matching's matrix products,
    so 10 workers ran 100 threads on 10 cores. With OpenBLAS, the BLAS of
    pip's numpy on Linux and of conda-forge's, number() took twice as long
    on 50k sequences and annotate() 5-35 times as long
    (docs/how_it_works.md#workers). BLAS reads these
    variables when it loads, which in a spawned worker is after launch, so
    they are set only while the worker starts; a value the caller set is
    kept."""
    unset = [name for name in _BLAS_THREAD_VARS if name not in os.environ]
    for name in unset:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name in unset:
            os.environ.pop(name, None)


class _WorkerProcess(SpawnProcess):
    """A spawned worker that does not re-run the caller's main script.

    A spawned child normally imports the parent's ``__main__`` (or re-runs it
    as ``__mp_main__``), so that functions defined there can be unpickled.
    gracer sends its workers only functions of its own modules, so that import
    buys nothing and costs every worker whatever the script imports: a caller
    importing pandas added ~0.4 s and ~30 MB of footprint per worker on 100k
    sequences at ncpu=10, and the ``gracer`` console script brings typer, rich
    and Biopython. It also made an unguarded script (no ``__main__`` guard)
    re-run itself in each worker.

    spawn decides what the child imports from the preparation data it builds
    at launch (``spawn.get_preparation_data``, looked up when called). That
    function is wrapped once, on the first worker launch, to drop the
    main-module entries only while this thread launches a gracer worker; it
    passes everything else through. ``__main__`` itself is never touched, so
    other threads, and processes other code spawns, behave as usual. The
    same flag starts the worker with ``-P`` (``_worker_interpreter_flags``).
    """

    @staticmethod
    def _Popen(process_obj: Any) -> Any:
        with _launching_workers(), _parent_database_dir(), _single_threaded_blas():
            return SpawnProcess._Popen(process_obj)


# How often a wait on a pool checks that its workers are still alive. A wait
# returns as soon as its result is ready; this only bounds how long a dead
# worker goes unnoticed.
_LIVENESS_POLL_S = 0.5


def _describe_exit(code: int) -> str:
    """A worker's exit code in words, with the likely cause."""
    if code >= 0:
        return f"exited with code {code}; its traceback, if it printed one, is above"
    try:
        name = signal.Signals(-code).name
    except ValueError:
        name = f"signal {-code}"
    if -code == signal.SIGKILL:
        return f"was killed by {name}, usually the out-of-memory killer; a lower ncpu needs less memory"
    return f"was killed by {name}"


class _WatchedPool(MPPool):
    """A Pool whose waits raise, rather than block forever, when a worker dies.

    ``multiprocessing.Pool`` replaces a dead worker but never fails the task
    it was running, so a wait on that task never returns; a worker whose
    initializer raises is replaced by another that raises, without end.
    gracer's workers never exit on their own (no ``maxtasksperchild``), so
    any exit while the pool is running is a failure: :meth:`collect` and
    :meth:`imap_collect` poll the workers while they wait and raise
    :class:`WorkerError` on the first one found dead. That is conservative:
    an idle worker killed between tasks fails the run too, since the pool
    cannot say whether it held a task.

    :meth:`terminate` relies on CPython's Pool internals, declared below for
    mypy because typeshed leaves them out: ``_pool`` (the live workers),
    ``_worker_handler`` and its ``_state``, ``_change_notifier``,
    ``_inqueue._rlock`` and ``_outqueue._wlock``, and
    ``multiprocessing.pool.TERMINATE``. They are unchanged from 3.8 to 3.14;
    tests/test_worker_failure.py would catch a change.
    """

    _pool: list[Any]
    _worker_handler: Any
    _change_notifier: Any
    _inqueue: Any
    _outqueue: Any

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Every worker the pool has started, replacements included, so a
        # death is seen even after the pool has replaced the worker.
        self._started: list[Any] = []
        self._stopping = False
        super().__init__(*args, **kwargs)

    def close(self) -> None:
        self._stopping = True
        super().close()

    def terminate(self) -> None:
        self._stopping = True
        if any(p.exitcode is not None for p in self._started):
            # A worker waiting for a task holds the task queue's read lock, and
            # one sending a result the result queue's write lock;
            # CPython's terminate() takes both with no timeout, so a worker
            # that died holding one would hang the cleanup too. Stop the
            # respawning and kill every worker: a lock still held is then a
            # dead one's to release (ValueError: it was free).
            self._worker_handler._state = TERMINATE
            self._change_notifier.put(None)
            self._worker_handler.join()
            for p in self._pool:
                p.kill()
                p.join()
            for lock in (self._inqueue._rlock, self._outqueue._wlock):
                with contextlib.suppress(ValueError):
                    lock.release()
        super().terminate()

    # Pool starts every worker, replacements included, through self.Process.
    def Process(self, ctx: Any, *args: Any, **kwds: Any) -> Any:  # type: ignore[override]
        process = ctx.Process(*args, **kwds)
        self._started.append(process)
        return process

    def _check_workers(self) -> None:
        if self._stopping:  # closing or terminating: workers exit by design
            return
        for process in self._started:
            code = process.exitcode
            if code is not None:
                raise WorkerError(
                    f"A gracer worker process {_describe_exit(code)}. "
                    "Its work was lost, so the run was stopped."
                )

    def collect(self, handle: "AsyncResult[Any]") -> Any:
        """``handle.get()``, raising :class:`WorkerError` if a worker dies."""
        while True:
            try:
                return handle.get(_LIVENESS_POLL_S)
            except MPTimeoutError:
                self._check_workers()

    def imap_collect(self, fn: Callable[[Any], _T], jobs: Iterable[Any]) -> Iterator[_T]:
        """``imap(fn, jobs, chunksize=1)``, raising :class:`WorkerError` if a
        worker dies. The jobs are queued now, not on first iteration."""
        results = self.imap(fn, jobs, chunksize=1)

        def drain() -> Iterator[_T]:
            while True:
                try:
                    yield results.next(_LIVENESS_POLL_S)
                except StopIteration:
                    return
                except MPTimeoutError:
                    self._check_workers()

        return drain()


class _WorkerContext(SpawnContext):
    Process = _WorkerProcess

    def Pool(
        self,
        processes: int | None = None,
        initializer: Callable[..., object] | None = None,
        initargs: Iterable[Any] = (),
        maxtasksperchild: int | None = None,
    ) -> _WatchedPool:
        # The pool's queues start the resource tracker, if nothing has yet;
        # it too gets -P (_worker_interpreter_flags).
        with _launching_workers():
            return _WatchedPool(processes, initializer, initargs, maxtasksperchild, context=self)


_POOL_CTX = _WorkerContext()


# ── Pool sizing ──────────────────────────────────────────────────────────────
# A worker costs ~41 MB of physical footprint on `hmmer` and ~89 MB on `nw`
# (numba, and the NW kernel loaded per worker), almost none of it gracer data,
# so ten workers cost 0.4-0.9 GB before any sequence is aligned. Speed saturates early on small inputs:
# at 1k sequences a full pool was slower than serial. _pool_width therefore
# scales the width with the input and returns 1 ("no pool") below the point where
# a second worker pays for itself: one worker per 1,250 sequences on `hmmer`, per
# 2,500 on `nw`. Measurements: docs/how_it_works.md#pool-sizing.
_POOL_SEQS_PER_WORKER_HMMER = 1_250
_POOL_SEQS_PER_WORKER_NW = 2_500


def _pool_width(n_unique: int, ncpu: int, backend: str) -> int:
    """Workers to use for ``n_unique`` sequences; 1 means run serially.

    Streaming callers apply it to the larger of the counted total and the
    sequences seen so far, and widen with ``_grow_stream_pool``.
    """
    if ncpu <= 1:
        return 1
    per = _POOL_SEQS_PER_WORKER_NW if backend == "nw" else _POOL_SEQS_PER_WORKER_HMMER
    return max(1, min(ncpu, n_unique // per))


class _GrowingPool:
    """A worker pool that can gain workers without discarding the ones it has.

    ``multiprocessing.Pool`` has a fixed width, which left ``stream()`` with
    only bad options: spawn at full width the moment a pool is justified (ten
    hmmer workers cost ~0.4 GB, and a 2,500-sequence stream is served by two),
    or size once from the first few batches and stay there for the rest of a
    long stream. Growing by *adding* a pool keeps the already-warm workers and
    pays only for the new ones.

    All segments share one initializer and the worker functions are stateless,
    so which segment runs a chunk cannot affect the result. Work is split
    across segments in proportion to their width.
    """

    __slots__ = ("_ctx", "_initializer", "_initargs", "_segments", "_warming")

    def __init__(
        self,
        ctx: Any,
        width: int,
        initializer: Any = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        self._ctx = ctx
        self._initializer = initializer
        self._initargs = initargs
        self._segments: list[tuple[_WatchedPool, int]] = []
        # Segments added by grow_to() are still importing gracer in their
        # workers. Handing them a proportional share of the very next batch
        # would block that batch on a cold interpreter, which is most of what
        # a spawn costs. They sit out one dispatch and warm up in the
        # background instead; from the batch after, they carry full weight.
        self._warming: set[int] = set()
        self._add(width)

    def _add(self, width: int) -> None:
        if width <= 0:
            return
        pool = self._ctx.Pool(
            width,
            initializer=self._initializer,
            initargs=self._initargs,
        )
        self._segments.append((pool, width))

    @property
    def width(self) -> int:
        return sum(w for _, w in self._segments)

    def grow_to(self, target: int) -> None:
        """Add workers until the pool is ``target`` wide. Never shrinks."""
        if target <= self.width:
            return
        self._add(target - self.width)
        self._warming.add(len(self._segments) - 1)

    def _weights(self) -> list[int]:
        """Per-segment share, counting a warming segment as zero."""
        return [0 if i in self._warming else w for i, (_, w) in enumerate(self._segments)]

    def _split(self, items: list[Any]) -> list[list[Any]]:
        """Deal ``items`` out to segments in proportion to their weight."""
        weights = self._weights()
        total = sum(weights)
        if total == 0:  # every segment is still warming
            weights = [w for _, w in self._segments]
            total = sum(weights)
        out: list[list[Any]] = []
        start = 0
        last = max(i for i, w in enumerate(weights) if w)
        for i, w in enumerate(weights):
            end = len(items) if i == last else start + (len(items) * w) // total
            out.append(items[start:end] if w else [])
            start = end if w else start
        return out

    def map_async(self, fn: Any, args: list[Any]) -> Callable[[], list[Any]]:
        """Queue ``fn`` over ``args`` and return a zero-argument collector
        that blocks for the results, in order. Lets a caller queue the next
        batch before collecting this one, so the workers never wait on the
        caller's own per-batch work."""
        if len(self._segments) == 1:
            pool = self._segments[0][0]
            handle = pool.map_async(fn, args)
            return lambda: list(pool.collect(handle))
        parts = self._split(list(args))
        handles = [
            (pool, pool.map_async(fn, part))
            for (pool, _), part in zip(self._segments, parts)
            if part
        ]
        # A segment that was warming has now been handed work of its own.
        self._warming.clear()

        def collect() -> list[Any]:
            out: list[Any] = []
            for pool, h in handles:
                out.extend(pool.collect(h))
            return out

        return collect

    def terminate(self) -> None:
        for pool, _ in self._segments:
            pool.terminate()

    def join(self) -> None:
        for pool, _ in self._segments:
            pool.join()


def _count_input_sequences(input: Any) -> int | None:
    """Cheap upper bound on how many sequences ``input`` holds, or None.

    Free for an already-materialised collection; for a seekable,
    uncompressed path it costs one scan of a file the run is about to read
    anyway. Knowing the total turns the
    streaming pool from a ramp into the same one-shot sizing number() does, so
    annotate() on a file neither over-provisions at 5k nor spends the first
    20k sequences climbing to full width. A gzip member would have to be
    decompressed to be counted, which is not cheap, so it returns None and the
    ramp takes over.

    Duplicates are not discounted — dedup happens per batch — so this is an
    upper bound, the same direction the old full-width spawn erred in.
    """
    if isinstance(input, Sized) and not isinstance(input, (str, bytes, Path)):
        # Already materialised (a list, a pandas Series, a numpy array), so
        # the total is free. A generator has no length and keeps the ramp.
        return len(input)
    if not isinstance(input, (str, Path)):
        return None
    path = Path(input)
    suffix = path.suffix.lower()
    if suffix == ".gz" or not path.is_file():
        return None
    try:
        if suffix == ".parquet":
            import pyarrow.parquet as pq

            return int(pq.ParquetFile(path).metadata.num_rows)
        if suffix in _FASTA_SUFFIXES:
            # Records are "\n>", counting one at byte 0. Carry the last byte
            # between chunks so a delimiter split across the boundary counts.
            total, prev = 0, b"\n"
            for chunk in _read_chunks(path):
                total += (prev + chunk).count(b"\n>")
                prev = chunk[-1:]
            return total
        if suffix in (".csv", ".tsv"):  # what the reader takes
            total, last = 0, b"\n"
            for chunk in _read_chunks(path):
                total += chunk.count(b"\n")
                last = chunk[-1:]
            # Plus an unterminated final line, less the header.
            return max(0, total + (last != b"\n") - 1)
    except Exception:
        return None
    return None


def _read_chunks(path: Path) -> Iterator[bytes]:
    """``path``'s bytes, 1 MiB at a time."""
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            yield chunk


def _grow_stream_pool(
    pool: _GrowingPool,
    seen_unique: int,
    ncpu: int,
    backend: str,
) -> None:
    """Widen a streaming pool if the work seen so far now justifies it.

    Used when the input's total is unknown or undercounted, so the pool is
    spawned at two workers (2,500 sequences on `hmmer`, 5,000 on `nw`) and
    grows with the stream. Spawning at full width there instead put a ~1 GB
    cliff in the memory curve; see docs/how_it_works.md#pool-sizing.

    Growth is staged at doublings, plus a final step to full width. Following
    _pool_width() exactly would add one worker at a time — eight spawn events
    between the hmmer gate and full width — and each spawn pays a fresh
    interpreter import. Doubling costs three, and the width is never worse
    than half the ideal.
    """
    target = _pool_width(seen_unique, ncpu, backend)
    current = pool.width
    if target >= ncpu > current:
        pool.grow_to(ncpu)
    elif target >= current * 2:
        pool.grow_to(target)


# Pool workers raise the young-generation threshold from CPython's 700: they
# allocate ~30K short-lived containers per 100K sequences, and at 700 they paid
# for ~30K young collections (~1 s of worker time per 100K on hmmer). Workers
# are gracer's own processes, so tuning their collector affects nobody else.
_WORKER_GC_THRESHOLD0 = 10_000


@contextlib.contextmanager
def _gc_paused() -> Iterator[None]:
    """Hold off cyclic garbage collection while the parent gathers pooled
    results.

    Unpickling 100K SequenceResults grows the parent's heap quickly, and each
    growth step triggered a full collection over everything already received:
    ~2.5 s of generation-2 passes per 100K, most of it after the workers had
    finished. The results form no reference cycles, so nothing is lost by
    deferring; the collector is restored (if it was on) on exit, and its next
    pass sees the whole heap once.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def _freeze_worker_heap() -> None:
    """Load the germline data, then move everything the worker holds so far
    into the collector's permanent generation.

    A worker's long-lived state (imports, HMMs or profiles, the germline
    tables) never becomes garbage, but every full collection re-traversed it:
    ~0.25 s of each worker's time per 100K sequences went to generation-2
    passes. Freezing takes it out of those passes. Loading the germline data
    here rather than lazily in the first task is what puts it under the
    freeze.
    """
    _ensure_loaded()
    gc.freeze()
    gc.set_threshold(_WORKER_GC_THRESHOLD0, *gc.get_threshold()[1:])
