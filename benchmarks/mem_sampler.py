"""Out-of-process memory sampler for ``utils.peak_memory_mb``.

Run as ``python mem_sampler.py <pid> <interval_s>``. It takes a baseline of
the process tree rooted at ``pid``, prints ``ready``, samples until a line
arrives on stdin, then prints one JSON line with the baseline and peaks in
bytes.

Sampling from a separate process is the point. A thread inside the measured
process only runs when the tool releases the GIL, and AntPack holds it for
the whole of ``analyze_seqs``: an in-process sampler took 4 samples in a 29 s
run and so recorded end-of-run memory, not the peak.

Two quantities are summed over the tree:

- ``footprint``: memory each process has dirtied and still holds, counting
  pages the OS has compressed or swapped out. On macOS this is the kernel's
  ``phys_footprint`` (what Activity Monitor reports as Memory); elsewhere
  USS + swap. RSS drops pages that are compressed or swapped, so a large
  tool on a machine under memory pressure reads far below its real demand.
  Footprint also counts a shared library page once rather than once per
  process, so a pool of workers is not over-counted the way summed RSS is.
- ``rss``: kept for comparison with earlier results.
"""

from __future__ import annotations

import ctypes
import json
import os
import select
import sys

import psutil

_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib") if sys.platform == "darwin" else None
_RUSAGE_INFO_V2 = 2
_PHYS_FOOTPRINT = 7  # index of ri_phys_footprint after the 16-byte uuid


class _RUsageInfoV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("fields", ctypes.c_uint64 * 18)]


def footprint_bytes(proc: psutil.Process) -> int:
    """Physical footprint of one process: phys_footprint on macOS, else USS + swap."""
    if _LIBPROC is not None:
        info = _RUsageInfoV2()
        if _LIBPROC.proc_pid_rusage(proc.pid, _RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
            raise psutil.NoSuchProcess(proc.pid)
        return int(info.fields[_PHYS_FOOTPRINT])
    full = proc.memory_full_info()
    return int(full.uss + getattr(full, "swap", 0))


def _snapshot(root: psutil.Process, me: int) -> tuple[int, int]:
    footprint = rss = 0
    try:
        procs = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0, 0
    for p in procs:
        if p.pid == me:
            continue
        try:
            rss += p.memory_info().rss
            footprint += footprint_bytes(p)
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            pass
    return footprint, rss


def main() -> None:
    root = psutil.Process(int(sys.argv[1]))
    interval = float(sys.argv[2])
    me = os.getpid()

    base_fp, base_rss = _snapshot(root, me)
    peak_fp, peak_rss = base_fp, base_rss
    n_samples = 0
    print("ready", flush=True)

    while True:
        fp, rss = _snapshot(root, me)
        peak_fp, peak_rss = max(peak_fp, fp), max(peak_rss, rss)
        n_samples += 1
        if select.select([sys.stdin], [], [], interval)[0]:
            break

    print(
        json.dumps(
            {
                "baseline_footprint": base_fp,
                "peak_footprint": peak_fp,
                "baseline_rss": base_rss,
                "peak_rss": peak_rss,
                "samples": n_samples,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
