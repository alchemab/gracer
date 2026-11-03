"""Pool sizing for the streaming entry points.

The streaming path used to spawn at full width the moment a cumulative gate
was crossed, which put a cliff in the memory curve (12 MB at 2,000 hmmer
sequences against 1,128 MB at 2,500). These pin the two mechanisms that
replaced it: counting the input when that is cheap, and growing the pool when
it is not.
"""

from __future__ import annotations

import operator
import os
import threading
import time

import pytest
from _data import BLV1H12_VH, BOV2_VH, LYSOZYME, VH, VL, point_mutants

import gracer.runner.core as runner
import gracer.runner.pool as gracer_pool
import gracer.runner.workers as workers
from gracer import GracerError, number
from gracer.output import parallel_writer
from gracer.runner.pool import (
    _POOL_CTX,
    _count_input_sequences,
    _GrowingPool,
    _pool_width,
)


def _square(x: int) -> int:
    return x * x


def _nap(seconds: float) -> list[float]:
    # A list, as _collector chains the lists the numbering workers return.
    time.sleep(seconds)
    return [seconds]


class TestCountInputSequences:
    def test_list_and_tuple_are_free(self):
        assert _count_input_sequences(["A", "B", "C"]) == 3
        assert _count_input_sequences(("A",)) == 1

    def test_generator_is_uncountable(self):
        assert _count_input_sequences(iter(["A", "B"])) is None

    @pytest.mark.parametrize("n", [1, 2, 500])
    def test_fasta(self, tmp_path, n):
        fa = tmp_path / "in.fasta"
        fa.write_text("".join(f">s{i}\nACDEFG\n" for i in range(n)))
        assert _count_input_sequences(fa) == n
        assert _count_input_sequences(str(fa)) == n

    def test_fasta_without_trailing_newline(self, tmp_path):
        fa = tmp_path / "in.fasta"
        fa.write_text(">a\nACDE\n>b\nWXYZ")
        assert _count_input_sequences(fa) == 2

    def test_fasta_across_read_chunks(self, tmp_path):
        """A record delimiter must still count when it straddles a 1 MiB read."""
        fa = tmp_path / "big.fasta"
        fa.write_text("".join(f">s{i}\n{'A' * 300}\n" for i in range(20_000)))
        assert fa.stat().st_size > (1 << 20)
        assert _count_input_sequences(fa) == 20_000

    def test_csv_counts_rows_not_lines(self, tmp_path):
        csv = tmp_path / "in.csv"
        csv.write_text("sequence_aa\nAAA\nBBB\n")
        assert _count_input_sequences(csv) == 2
        csv2 = tmp_path / "in2.csv"
        csv2.write_text("sequence_aa\nAAA\nBBB")  # no trailing newline
        assert _count_input_sequences(csv2) == 2

    def test_uncountable_inputs_return_none(self, tmp_path):
        assert _count_input_sequences(tmp_path / "missing.fasta") is None
        # gzip would have to be decompressed to be counted
        gz = tmp_path / "in.fasta.gz"
        gz.write_bytes(b"\x1f\x8b\x08\x00")
        assert _count_input_sequences(gz) is None


class TestPoolWidth:
    """A worker costs ~96-127 MB resident and speed saturates early, so the
    pool is sized to the input rather than jumping to ncpu. At the old gate
    (1,000 for hmmer) a full pool was measurably *slower* than running serially
    and cost ~1 GB extra.
    """

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_serial_below_one_worker(self, backend):
        assert _pool_width(1, 10, backend) == 1
        assert _pool_width(1_000, 10, backend) == 1
        assert _pool_width(4_000, 10, "nw") == 1

    def test_scales_then_caps(self):
        widths = [_pool_width(n, 10, "hmmer") for n in (1_000, 2_500, 5_000, 12_500, 50_000)]
        assert widths == sorted(widths), widths
        assert widths[0] == 1 and widths[1] == 2 and widths[-1] == 10

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_never_exceeds_ncpu(self, backend):
        assert _pool_width(10_000_000, 4, backend) == 4
        assert _pool_width(10_000_000, 10, backend) == 10

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_single_cpu_never_pools(self, backend):
        assert _pool_width(10_000_000, 1, backend) == 1

    def test_nw_needs_more_work_per_worker_than_hmmer(self):
        # NW workers JIT-compile the kernel, so they cost more to start and its
        # serial path is faster; it should stay narrower at the same input.
        for n in (5_000, 10_000):
            assert _pool_width(n, 10, "nw") <= _pool_width(n, 10, "hmmer")


class TestPooledNumberMatchesSerial:
    """Whatever width is chosen, the output must not change.

    number() deduplicates before sizing the pool, so repeating a couple of
    sequences never leaves the serial path. The per-worker threshold is lowered
    instead, which lets 40 unique sequences exercise a real 4-worker pool.
    """

    SEQS = point_mutants(VH, "RRDYRFDMGFDY", 20) + point_mutants(VL, "QHSRDLPLT", 20)

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_results_identical_across_widths(self, monkeypatch, backend):
        assert len(set(self.SEQS)) == 40
        serial = number(self.SEQS, ncpu=1, backend=backend)

        monkeypatch.setattr(gracer_pool, "_POOL_SEQS_PER_WORKER_HMMER", 10)
        monkeypatch.setattr(gracer_pool, "_POOL_SEQS_PER_WORKER_NW", 10)
        widths: list[int] = []

        def recording_pool_width(*args):
            widths.append(_pool_width(*args))
            return widths[-1]

        monkeypatch.setattr(runner, "_pool_width", recording_pool_width)
        pooled = number(self.SEQS, ncpu=4, backend=backend)
        assert widths == [4], f"expected one 4-worker pool, got widths {widths}"

        assert len(serial) == len(pooled)
        for a, b in zip(serial, pooled):
            assert a.domains, "every input is an antibody chain"
            assert [(d.chain_type, d.species) for d in a.domains] == [
                (d.chain_type, d.species) for d in b.domains
            ]
            assert [list(d.numbering) for d in a.domains] == [list(d.numbering) for d in b.domains]


class TestGrowingPool:
    def test_grows_without_losing_results(self):
        pool = _GrowingPool(_POOL_CTX, 2)
        try:
            assert pool.width == 2
            assert pool.map_async(_square, list(range(20)))() == [i * i for i in range(20)]
            pool.grow_to(4)
            assert pool.width == 4
            # order must survive the split across segments
            assert pool.map_async(_square, list(range(50)))() == [i * i for i in range(50)]
        finally:
            pool.terminate()
            pool.join()

    def test_grow_to_never_shrinks(self):
        pool = _GrowingPool(_POOL_CTX, 3)
        try:
            pool.grow_to(2)
            assert pool.width == 3
        finally:
            pool.terminate()
            pool.join()

    def test_empty_workload(self):
        pool = _GrowingPool(_POOL_CTX, 2)
        try:
            pool.grow_to(4)
            assert pool.map_async(_square, [])() == []
        finally:
            pool.terminate()
            pool.join()


def _outcome(fn, timeout: float = 60):
    """Run ``fn`` on a daemon thread and return the exception it raised, or
    None. A pool that never reports back fails the test rather than stalling
    the suite."""
    outcome: list[BaseException | None] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:
            outcome.append(exc)
        else:
            outcome.append(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert outcome, f"still waiting after {timeout} s"
    return outcome[0]


@pytest.mark.offline
class TestWorkerDeath:
    """multiprocessing.Pool replaces a worker that exits but never fails the
    task it held, and respawns forever when the initializer raises, so a
    killed worker (an OOM kill) used to hang the run. Each timed call includes
    the pool's teardown, which could hang on a queue lock the dead worker held.
    """

    def test_dead_worker_fails_the_number_pool(self):
        def run() -> None:
            with _POOL_CTX.Pool(2) as pool:
                workers._collector(pool, os._exit, [3], None)()

        exc = _outcome(run)
        assert isinstance(exc, GracerError) and "exit code 3" in str(exc), exc

    def test_dead_worker_fails_a_growing_pool(self):
        def run() -> None:
            pool = _GrowingPool(_POOL_CTX, 1)
            try:
                pool.grow_to(2)
                pool.map_async(_square, [1, 2])()  # the new segment has warmed
                pool.map_async(os._exit, [3, 3])()
            finally:
                pool.terminate()
                pool.join()

        assert isinstance(_outcome(run), GracerError)

    def test_failing_initializer_fails_the_run(self):
        # The workers print the ZeroDivisionError to stderr as they exit.
        def run() -> None:
            pool = _GrowingPool(_POOL_CTX, 2, operator.truediv, (1, 0))
            try:
                pool.map_async(_square, [1])()
            finally:
                pool.terminate()
                pool.join()

        exc = _outcome(run)
        assert isinstance(exc, GracerError) and "exit code 1" in str(exc), exc

    def test_dead_worker_fails_formatting(self):
        def run() -> None:
            with _POOL_CTX.Pool(2) as pool:
                list(parallel_writer._windowed_imap(pool, os._exit, [5, 5, 5]))

        assert isinstance(_outcome(run), GracerError)

    def test_worker_killed_while_idle_does_not_hang_teardown(self):
        # An idle worker waits for a task holding the task queue's read lock,
        # which CPython's terminate() acquires with no timeout.
        def run() -> None:
            with _POOL_CTX.Pool(2) as pool:
                workers._collector(pool, _nap, [0, 0], None)()
                for proc in list(pool._pool):
                    proc.kill()
                    proc.join()
                workers._collector(pool, _nap, [0, 0], None)()

        assert isinstance(_outcome(run), GracerError)

    def test_long_task_is_not_cut_off(self, monkeypatch):
        # The liveness check bounds how late a death is noticed, never how
        # long a task may run.
        monkeypatch.setattr(gracer_pool, "_WORKER_CHECK_INTERVAL_S", 0.05)
        with _POOL_CTX.Pool(2) as pool:
            assert workers._collector(pool, _nap, [0.5], None)() == [0.5]


class _RecordingPool(_GrowingPool):
    """_GrowingPool that logs its spawn width, growth and teardown."""

    events: list[tuple[str, int]] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _RecordingPool.events.append(("spawn", self.width))

    def grow_to(self, target: int) -> None:
        super().grow_to(target)
        _RecordingPool.events.append(("grow", self.width))

    def terminate(self) -> None:
        super().terminate()
        _RecordingPool.events.append(("terminate", self.width))


@pytest.fixture
def small_stream_pool(monkeypatch):
    """Let a few dozen sequences drive stream()/annotate() into a real pool:
    the spawn gates and per-worker sizes drop from thousands to 10, and every
    pool the stream builds is recorded."""
    # The gates are read by runner's stream loop, the per-worker sizes by
    # pool._pool_width.
    for name in ("_POOL_THRESHOLD_HMMER_STREAM", "_POOL_THRESHOLD_PROFILE_STREAM"):
        monkeypatch.setattr(runner, name, 10)
    for name in ("_POOL_SEQS_PER_WORKER_HMMER", "_POOL_SEQS_PER_WORKER_NW"):
        monkeypatch.setattr(gracer_pool, name, 10)
    monkeypatch.setattr(runner, "_GrowingPool", _RecordingPool)
    _RecordingPool.events = []
    return _RecordingPool.events


# ~60 unique antibody chains (each mutant set also contains its unmutated
# parent, so VH recurs as a duplicate), plus the shapes the row writer
# special-cases: an unannotated protein and a two-domain scFv.
_STREAM_SEQS = (
    point_mutants(VH, "RRDYRFDMGFDY", 20)
    + point_mutants(VH, "RRDYRFDMGFDY", 20, offset=5)
    + point_mutants(VL, "QHSRDLPLT", 20)
    + [VH, LYSOZYME, VH + "GGGGSGGGGSGGGGS" + VL]
)


class TestPooledStreamMatchesSerial:
    """stream()/annotate() over a pool must produce exactly what ncpu=1 does.

    This is the path the CLI takes above 2,500 sequences: rows are built inside
    the workers and only merged by the writer, so a worker-side bug (the
    per-call layout cache was one) shows up nowhere else.
    """

    @pytest.mark.parametrize("annotate_regions", [False, True])
    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_annotate_counted_input(self, tmp_path, small_stream_pool, backend, annotate_regions):
        from gracer import annotate

        kw = dict(
            backend=backend, annotate_regions=annotate_regions, assign_germline=True, batch_size=25
        )
        serial, pooled = tmp_path / "serial.tsv", tmp_path / "pooled.tsv"
        annotate(_STREAM_SEQS, str(serial), ncpu=1, **kw)
        assert small_stream_pool == []
        annotate(_STREAM_SEQS, str(pooled), ncpu=4, **kw)

        # A list is counted, so the pool is sized once from the total.
        assert small_stream_pool == [("spawn", 4), ("terminate", 4)]
        assert pooled.read_bytes() == serial.read_bytes()

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_annotate_generator_grows_the_pool(self, tmp_path, small_stream_pool, backend):
        from gracer import annotate

        serial, pooled = tmp_path / "serial.tsv", tmp_path / "pooled.tsv"
        annotate(_STREAM_SEQS, str(serial), ncpu=1, backend=backend, batch_size=10)
        annotate(iter(_STREAM_SEQS), str(pooled), ncpu=4, backend=backend, batch_size=10)

        # Uncountable input: spawn at the gate sized to what has been seen,
        # then grow at doublings up to ncpu.
        assert small_stream_pool[0] == ("spawn", 1)
        assert [w for e, w in small_stream_pool if e == "grow"] == [2, 4]
        assert small_stream_pool[-1] == ("terminate", 4)
        assert pooled.read_bytes() == serial.read_bytes()

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_annotate_long_cdr3_under_chothia(
        self,
        tmp_path,
        small_stream_pool,
        backend,
    ):
        """Workers drop the domain Chothia declines (BLV1H12, 63-residue CDR3)
        and number BOV2's 61 with two-letter codes, exactly as ncpu=1 does,
        and the main process still hears about the dropped domain."""
        from gracer import GracerWarning, annotate

        seqs = _STREAM_SEQS + [BOV2_VH, BLV1H12_VH]
        kw = dict(backend=backend, scheme="chothia", assign_germline=True, batch_size=25)
        serial, pooled = tmp_path / "serial.tsv", tmp_path / "pooled.tsv"
        with pytest.warns(GracerWarning, match="could not number"):
            annotate(seqs, str(serial), ncpu=1, **kw)
        with pytest.warns(GracerWarning) as caught:
            annotate(seqs, str(pooled), ncpu=4, **kw)

        assert sum("could not number" in str(w.message) for w in caught) == 1
        assert ("spawn", 4) in small_stream_pool
        assert pooled.read_bytes() == serial.read_bytes()
        last = serial.read_text().splitlines()[-1].split("\t")
        header = serial.read_text().splitlines()[0].split("\t")
        assert last[header.index("annotated")] == "F"
        assert "100YY" in header

    def test_repeated_pooled_annotate_calls_agree(self, tmp_path, small_stream_pool):
        """The worker-side layout cache must be keyed per annotate() call; a
        process-wide key made later calls drop position columns."""
        from gracer import annotate

        ref = tmp_path / "ref.tsv"
        annotate(_STREAM_SEQS, str(ref), ncpu=1, backend="nw", batch_size=25)
        for i in range(3):
            out = tmp_path / f"call{i}.tsv"
            annotate(_STREAM_SEQS, str(out), ncpu=4, backend="nw", batch_size=25)
            assert out.read_bytes() == ref.read_bytes(), f"pooled call {i} diverged"

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_stream_pairs_generator(self, small_stream_pool, backend):
        from gracer import stream

        pairs = [(f"s{i}", s) for i, s in enumerate(_STREAM_SEQS)]
        serial = list(stream(pairs, ncpu=1, backend=backend, batch_size=10))
        pooled = list(stream(iter(pairs), ncpu=4, backend=backend, batch_size=10))

        assert ("grow", 4) in small_stream_pool
        assert [r.sequence_id for r in pooled] == [i for i, _ in pairs]
        for a, b in zip(serial, pooled):
            assert [(d.chain_type, d.start, d.end, list(d.numbering)) for d in a.domains] == [
                (d.chain_type, d.start, d.end, list(d.numbering)) for d in b.domains
            ]

    def test_abandoned_stream_terminates_its_pool(self, small_stream_pool):
        from gracer import stream

        gen = stream(iter(_STREAM_SEQS), ncpu=4, backend="nw", batch_size=10)
        next(gen)
        assert small_stream_pool and small_stream_pool[0][0] == "spawn"
        gen.close()
        assert small_stream_pool[-1][0] == "terminate"
