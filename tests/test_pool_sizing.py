"""Pool sizing for the streaming entry points.

The streaming path used to spawn at full width the moment a cumulative gate
was crossed, which put a cliff in the memory curve (12 MB at 2,000 hmmer
sequences against 1,128 MB at 2,500). These pin the two mechanisms that
replaced it: counting the input when that is cheap, and growing the pool when
it is not.
"""
from __future__ import annotations

import pytest

import gracer.runner as runner
from gracer import number
from gracer.runner import (
    _POOL_CTX,
    _GrowingPool,
    _count_input_sequences,
    _pool_width,
)

from _data import VH, VL


def _square(x: int) -> int:
    return x * x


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
        csv2.write_text("sequence_aa\nAAA\nBBB")       # no trailing newline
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


def _point_mutants(seq: str, motif: str, n: int) -> list[str]:
    """``n`` distinct variants of ``seq`` with one residue of ``motif`` substituted."""
    i = seq.index(motif) + 2
    return [seq[:i] + aa + seq[i + 1:] for aa in "ACDEFGHIKLMNPQRSTVWY"[:n]]


class TestPooledNumberMatchesSerial:
    """Whatever width is chosen, the output must not change.

    number() deduplicates before sizing the pool, so repeating a couple of
    sequences never leaves the serial path. The per-worker threshold is lowered
    instead, which lets 40 unique sequences exercise a real 4-worker pool.
    """

    SEQS = _point_mutants(VH, "RRDYRFDMGFDY", 20) + _point_mutants(VL, "QHSRDLPLT", 20)

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_results_identical_across_widths(self, monkeypatch, backend):
        assert len(set(self.SEQS)) == 40
        serial = number(self.SEQS, ncpu=1, backend=backend)

        monkeypatch.setattr(runner, "_POOL_SEQS_PER_WORKER_HMMER", 10)
        monkeypatch.setattr(runner, "_POOL_SEQS_PER_WORKER_NW", 10)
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
            assert [(d.chain_type, d.species) for d in a.domains] == \
                [(d.chain_type, d.species) for d in b.domains]
            assert [list(d.numbering) for d in a.domains] == \
                [list(d.numbering) for d in b.domains]


class TestGrowingPool:
    def test_grows_without_losing_results(self):
        pool = _GrowingPool(_POOL_CTX, 2)
        try:
            assert pool.width == 2
            assert pool.map(_square, list(range(20))) == [i * i for i in range(20)]
            pool.grow_to(4)
            assert pool.width == 4
            # order must survive the split across segments
            assert pool.map(_square, list(range(50))) == [i * i for i in range(50)]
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

    def test_imap_is_ordered_across_segments(self):
        pool = _GrowingPool(_POOL_CTX, 2)
        try:
            pool.grow_to(4)
            got = list(pool.imap(_square, list(range(37)), chunksize=1))
            assert got == [i * i for i in range(37)]
        finally:
            pool.terminate()
            pool.join()

    def test_empty_workload(self):
        pool = _GrowingPool(_POOL_CTX, 2)
        try:
            pool.grow_to(4)
            assert pool.map(_square, []) == []
            assert list(pool.imap(_square, [])) == []
        finally:
            pool.terminate()
            pool.join()
