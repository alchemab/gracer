"""Chunked thread fan-out shared by the NW kernel and the igblast runners.

Leaf module: imports nothing from gracer.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")


def map_chunks(
    fn: Callable[[list[_T]], _R],
    items: list[_T],
    ncpu: int | None,
) -> list[_R]:
    """``fn`` over ``ncpu`` contiguous chunks of ``items`` in a thread pool,
    one result per chunk, in order.

    One task per chunk rather than per item keeps dispatch overhead flat at
    scale. Threads only help when ``fn`` releases the GIL (numba ``nogil``
    kernels, subprocesses). With ``ncpu`` <= 1 or fewer than two items, ``fn``
    runs once, inline, on the whole list.
    """
    if not ncpu or ncpu <= 1 or len(items) < 2:
        return [fn(items)]
    size = math.ceil(len(items) / ncpu)
    chunks = [items[i : i + size] for i in range(0, len(items), size)]
    with ThreadPoolExecutor(max_workers=ncpu) as ex:
        return list(ex.map(fn, chunks))
