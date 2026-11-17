"""Chunked thread fan-out shared by the NW kernel and the igblast runners,
and the CPU count every "use all cores" default sizes itself from.

Leaf module: imports nothing from gracer.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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


def available_cpus(
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_cgroup: Path = Path("/proc/self/cgroup"),
) -> int:
    """CPUs this process can actually run on: its affinity mask, capped by
    a cgroup CPU quota.

    ``os.cpu_count()`` counts the host's cores, so a container limited with
    ``docker --cpus 2`` (or a Kubernetes CPU limit, or a Slurm job's cgroup)
    on a 64-core host started 64 workers that the quota then throttled.
    """
    affinity = getattr(os, "sched_getaffinity", None)  # absent on macOS
    n = len(affinity(0)) if affinity else (os.cpu_count() or 1)
    quota = _cgroup_cpu_quota(cgroup_root, proc_cgroup)
    if quota is not None:
        n = min(n, max(1, math.ceil(quota)))
    return max(1, n)


def _cgroup_cpu_quota(root: Path, proc_cgroup: Path) -> float | None:
    """The tightest CPU quota, in CPUs, on this process's cgroup or its
    ancestors; None when there is none or no cgroup filesystem (macOS)."""
    try:
        entries = proc_cgroup.read_text().splitlines()
    except OSError:
        return None
    limits: list[float] = []
    for entry in entries:
        hierarchy, controllers, path = entry.split(":", 2)
        rel = Path(path.lstrip("/"))
        if hierarchy == "0" and controllers == "":
            # cgroup v2: "max 100000" (none) or "<quota> <period>" in cpu.max,
            # on this cgroup and each parent up to the mount root.
            for d in [root / rel, *(root / p for p in rel.parents)]:
                limits += _ratio(d / "cpu.max")
        elif "cpu" in controllers.split(","):
            # cgroup v1: cfs_quota_us (-1 = none) over cfs_period_us. In a
            # container the hierarchy is mounted at the container's own
            # cgroup, so the host path in /proc/self/cgroup may not exist.
            for base in (root / "cpu,cpuacct", root / "cpu"):
                for d in (base / rel, base):
                    limits += _ratio(d / "cpu.cfs_quota_us", d / "cpu.cfs_period_us")
    return min(limits) if limits else None


def _ratio(quota_file: Path, period_file: Path | None = None) -> list[float]:
    """[quota / period] from cgroup files, or [] when absent or unlimited.
    Without *period_file*, both come from *quota_file* (v2's cpu.max)."""
    try:
        if period_file is None:
            quota, period = quota_file.read_text().split()
        else:
            quota = quota_file.read_text().strip()
            period = period_file.read_text().strip()
        q, p = int(quota), int(period)
    except (OSError, ValueError):  # missing file, "max", or malformed
        return []
    return [q / p] if q > 0 and p > 0 else []
