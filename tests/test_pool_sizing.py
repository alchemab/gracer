"""Pool sizing for the streaming entry points.

The streaming path used to spawn at full width the moment a cumulative gate
was crossed, which put a cliff in the memory curve (12 MB at 2,000 hmmer
sequences against 1,128 MB at 2,500). These pin the two mechanisms that
replaced it: counting the input when that is cheap, and growing the pool when
it is not.
"""
from __future__ import annotations

import multiprocessing

import pytest

from gracer.runner import (
    _POOL_CTX,
    _GrowingPool,
    _count_input_sequences,
    _pool_width,
)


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
    def test_serial_below_one_worker(self):
        assert _pool_width(1_000, 10, "hmmer") == 1
        assert _pool_width(4_000, 10, "nw") == 1

    def test_scales_then_caps(self):
        assert _pool_width(2_500, 10, "hmmer") == 2
        assert _pool_width(12_500, 10, "hmmer") == 10
        assert _pool_width(10_000_000, 10, "hmmer") == 10

    def test_single_cpu_never_pools(self):
        assert _pool_width(10_000_000, 1, "hmmer") == 1


@pytest.mark.skipif(
    multiprocessing.get_start_method(allow_none=True) not in (None, "spawn"),
    reason="pool test assumes the spawn context gracer uses",
)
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
