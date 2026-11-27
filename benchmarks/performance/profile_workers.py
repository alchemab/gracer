"""
Pipeline profiler that sees inside the pool workers.

``profile_pipeline.py`` uses cProfile, which only sees the process it runs in,
so it has to keep ``ncpu=1``. This script instead wraps the pipeline's
functions in wall-clock timers at import time. Spawned workers re-import the
main script as ``__mp_main__`` (this script puts back plain spawn, which gracer's
own pools avoid), so the same wrappers run inside every worker,
and each process dumps its totals to a JSON file after every top-level task.
The parent then merges them into:

- per-component time, summed over the workers and shown for the parent;
- a timeline: when the pool starts working, when it stops, and the
  formatting tail of ``annotate()``;
- how busy the workers were over the pooled span, and the spread between the
  first and last worker to finish (the straggler tail);
- time the parent spends blocked on the workers, and in garbage collection.

Timers are inclusive, so nested rows do not add up. Worker task timers stop
when the task function returns, so they miss pickling its result; the process
CPU figure includes it. The parent's own wrappers (``_for_input`` alone is
called once per sequence) and the GC callback add allocation, which shows up
as extra parent-side collections after the pool finishes. Wrapping costs ~1 µs per
call; the nw kernel is called once per (sequence, profile), so at defaults
that is ~0.5 s of CPU per 100K sequences. Use cProfile (``--parent-cprofile``)
for call structure in the parent, and these timers for proportions.

Usage (from the repository root, with gracer installed editable):
    python -m benchmarks.performance profile-workers --inputs oas_heavy:20000
    python -m benchmarks.performance profile-workers --entry annotate -a -r \\
        --inputs oas_heavy:100000 --restrict H --species "Homo sapiens"
    python -m benchmarks.performance profile-workers --backend nw \\
        --inputs oas_heavy:50000 oas_kappa:25000 oas_lambda:25000
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import multiprocessing
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).parent.parent))

import gracer.annotation.germline as _germline
import gracer.numbering.hmm as _hmm
import gracer.numbering.profile_nw as _nw
import gracer.output.parallel_writer as _parallel_writer
import gracer.runner.core as _runner
import gracer.runner.domains as _domains
import gracer.runner.pool as _pool
import gracer.runner.workers as _workers


class _PlainSpawnContext(multiprocessing.context.SpawnContext):
    """gracer's pool context stops its workers from re-running the caller's
    main script; the timers reach the workers only through that re-run, so
    this script's pools use plain spawn workers. They are still gracer's
    _WatchedPool, whose waits the collectors and the writer call.

    ``_WorkerContext.Pool`` is not reused: it builds the pool inside
    ``_launching_workers()``, which strips the main module from every process
    launched in that block, these plain spawn workers included, so they
    never re-ran this script and reported no timers."""

    def Pool(
        self,
        processes: int | None = None,
        initializer: Callable[..., object] | None = None,
        initargs: Any = (),
        maxtasksperchild: int | None = None,
    ) -> _pool._WatchedPool:
        return _pool._WatchedPool(processes, initializer, initargs, maxtasksperchild, context=self)


_pool._POOL_CTX = _runner._POOL_CTX = _PlainSpawnContext()

_IS_WORKER = __name__ == "__mp_main__"
_ROLE = "worker" if _IS_WORKER else "parent"
_DUMP_DIR = os.environ.get("GRACER_PROFILE_WORKERS_DIR")

# name -> [calls, seconds]; name -> [first start, last end] (epoch seconds)
_TOTALS: dict[str, list[float]] = {}
_MARKS: dict[str, list[float]] = {}


def _record(key: str, start: float, dt: float) -> None:
    tot = _TOTALS.setdefault(key, [0, 0.0])
    tot[0] += 1
    tot[1] += dt
    mark = _MARKS.setdefault(key, [start, start + dt])
    mark[0] = min(mark[0], start)
    mark[1] = max(mark[1], start + dt)


def _dump() -> None:
    if not _DUMP_DIR:
        return
    path = Path(_DUMP_DIR) / f"{_ROLE}-{os.getpid()}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"role": _ROLE, "totals": _TOTALS, "marks": _MARKS, "cpu_s": time.process_time()}
        )
    )
    tmp.replace(path)


def _wrap(module: Any, attr: str, key: str, *, task: bool = False) -> None:
    """Time ``module.attr`` wherever it is looked up through the module.

    ``task`` marks a function a pool runs by name (a worker, an initializer,
    the part formatter): it keeps the original's qualname so pickle still
    resolves it, and dumps the process totals when it returns, because pools
    are terminated and atexit never runs.
    """
    orig = getattr(module, attr, None)
    if orig is None:
        # Renamed or removed: say so rather than leave a row silently missing.
        if not _IS_WORKER:
            print(
                f"{getattr(module, '__name__', module)}.{attr} not found; not timed",
                file=sys.stderr,
            )
        return

    def timed(*args: Any, **kwargs: Any) -> Any:
        start, t0 = time.time(), time.perf_counter()
        try:
            return orig(*args, **kwargs)
        finally:
            _record(key, start, time.perf_counter() - t0)
            if task:
                _dump()

    if task:
        timed = functools.wraps(orig)(timed)
    setattr(module, attr, timed)


def _wrap_collector() -> None:
    """Time how long the parent blocks on each queued batch's results."""
    orig = getattr(_workers, "_collector", None)
    if orig is None:
        return

    def collector(*args: Any, **kwargs: Any) -> Callable[[], Any]:
        collect = orig(*args, **kwargs)

        def timed() -> Any:
            start, t0 = time.time(), time.perf_counter()
            try:
                return collect()
            finally:
                _record("parent: blocked on workers", start, time.perf_counter() - t0)

        return timed

    _workers._collector = collector


_GC_START: list[float] = []


def _gc_callback(phase: str, info: dict[str, Any]) -> None:
    if phase == "start":
        _GC_START[:] = [time.time(), time.perf_counter()]
    elif _GC_START:
        _record(
            f"gc (generation {info.get('generation')})",
            _GC_START[0],
            time.perf_counter() - _GC_START[1],
        )


def _install() -> None:
    # Pool tasks: busy time and the timeline come from these.
    _wrap(_workers, "_hmm_align_and_number_worker", "task: hmmer align+number", task=True)
    _wrap(_workers, "_nw_shared_worker", "task: nw align+number", task=True)
    _wrap(_parallel_writer, "_format_part_job", "task: format part", task=True)
    _wrap(_workers, "_hmm_pool_init", "task: pool init", task=True)
    _wrap(_workers, "_nw_pool_init", "task: pool init", task=True)
    # Alignment.
    _wrap(_workers, "run_hmmer", "run_hmmer (hmmscan + parse)")
    _wrap(_hmm, "_select_domains", "· _select_domains")
    _wrap(_hmm, "_finish_queries", "· _finish_queries (state vectors)")
    _wrap(_nw, "_process_sequence", "_process_sequence (nw)")
    _wrap(_nw, "_nw_jit", "· _nw_jit kernel")
    _wrap(_nw, "_narrow_encoded", "· _narrow_encoded")
    # Phase 2 and rows.
    _wrap(_domains, "number_batch", "number_batch (Phase 2 numbering)")
    _wrap(_domains, "_batch_germline_assignment", "_batch_germline_assignment")
    _wrap(_germline, "_score_d_genes", "· _score_d_genes")
    _wrap(_workers, "_rows_from_results", "_rows_from_results")
    _wrap(_runner, "_rows_from_results", "_rows_from_results")
    # Parent-side.
    _wrap(_workers, "scan_targets", "scan_targets (pre-classifier)")
    _wrap(_runner, "_dedup_batch", "_dedup_batch")
    _wrap(_runner, "_row_batch", "_row_batch")
    _wrap(_runner, "_for_input", "_for_input")
    _wrap(_runner, "_maybe_notify_unnumbered", "_maybe_notify_unnumbered")
    _wrap(_runner, "_hmm_pool_batch", "parent: hmmer dispatch")
    _wrap(_runner, "_nw_pool_batch", "parent: nw dispatch")
    _wrap_collector()
    if not _IS_WORKER:
        import multiprocessing.pool as _mp_pool

        _wrap(_mp_pool.Pool, "terminate", "parent: pool terminate")
        _wrap(_mp_pool.Pool, "join", "parent: pool join")
    gc.callbacks.append(_gc_callback)


if _DUMP_DIR:
    _install()


# ── Driver (parent only) ─────────────────────────────────────────────────────


def _load(inputs: list[str], seed: int) -> list[str]:
    from utils import load_sequences

    seqs: list[str] = []
    for spec in inputs:
        name, _, n = spec.partition(":")
        seqs += load_sequences(name, int(n) if n else None)
    random.Random(seed).shuffle(seqs)
    return seqs


def _merge(dump_dir: Path) -> dict[str, Any]:
    procs = [json.loads(p.read_text()) for p in sorted(dump_dir.glob("*.json"))]
    workers = [p for p in procs if p["role"] == "worker"]
    parent = next(p for p in procs if p["role"] == "parent")
    return {"parent": parent, "workers": workers}


def _report(data: dict[str, Any], t_start: float, wall: float, label: str) -> dict[str, Any]:
    parent, workers = data["parent"], data["workers"]
    keys = sorted({k for w in workers for k in w["totals"]} | set(parent["totals"]))
    rows = []
    for k in keys:
        w_calls = sum(w["totals"].get(k, [0, 0])[0] for w in workers)
        w_s = sum(w["totals"].get(k, [0, 0])[1] for w in workers)
        p_calls, p_s = parent["totals"].get(k, [0, 0])
        rows.append((k, w_s, w_calls, p_s, p_calls))

    align_keys = ("task: hmmer align+number", "task: nw align+number")
    task_keys = align_keys + ("task: format part",)

    def span(ws: list[dict[str, Any]], names: tuple[str, ...]) -> tuple[float, float] | None:
        ms = [w["marks"][k] for w in ws for k in names if k in w["marks"]]
        return (min(m[0] for m in ms), max(m[1] for m in ms)) if ms else None

    pooled = span(workers, task_keys)
    align = span(workers, align_keys)
    fmt = span(workers, ("task: format part",))
    busy = [sum(w["totals"].get(k, [0, 0])[1] for k in task_keys) for w in workers]
    cpu = [w.get("cpu_s", 0.0) for w in workers]
    ends = [w["marks"][k][1] for w in workers for k in align_keys if k in w["marks"]]

    print(f"\n{'=' * 78}\n  {label}\n{'=' * 78}")
    print(f"  wall {wall:.2f} s   workers {len(workers)}")
    rel = lambda t: t - t_start  # noqa: E731
    if pooled:
        span_s = pooled[1] - pooled[0]
        print(
            f"  pool busy span  {rel(pooled[0]):6.2f} – {rel(pooled[1]):6.2f} s "
            f"({span_s:.2f} s); workers busy {sum(busy) / max(1, len(busy)):.2f} s "
            f"each = {100 * sum(busy) / max(1e-9, len(busy) * span_s):.0f}% of it; "
            f"process CPU {sum(cpu) / max(1, len(cpu)):.2f} s each "
            f"(includes result pickling and IPC, which task timers miss)"
        )
    if align:
        print(f"  align tasks     {rel(align[0]):6.2f} – {rel(align[1]):6.2f} s")
    if ends:
        print(
            f"  straggler tail  last align task per worker ends "
            f"{rel(min(ends)):.2f} – {rel(max(ends)):.2f} s (spread {max(ends) - min(ends):.2f} s)"
        )
    if fmt:
        print(
            f"  format tail     {rel(fmt[0]):6.2f} – {rel(fmt[1]):6.2f} s "
            f"({fmt[1] - fmt[0]:.2f} s = {100 * (fmt[1] - fmt[0]) / wall:.0f}% of wall)"
        )
    print(
        f"\n  {'component (inclusive)':<38}{'workers s':>10}{'calls':>10}{'parent s':>10}{'calls':>9}"
        f"{'parent span s':>16}"
    )
    for k, w_s, w_c, p_s, p_c in rows:
        m = parent["marks"].get(k)
        span_txt = f"{rel(m[0]):6.2f} – {rel(m[1]):5.2f}" if m else ""
        print(f"  {k:<38}{w_s:>10.2f}{w_c:>10.0f}{p_s:>10.2f}{p_c:>9.0f}{span_txt:>16}")
    return {
        "label": label,
        "wall": wall,
        "n_workers": len(workers),
        "pooled_span": [rel(x) for x in pooled] if pooled else None,
        "worker_busy_s": busy,
        "straggler_spread_s": (max(ends) - min(ends)) if ends else None,
        "format_tail_s": (fmt[1] - fmt[0]) if fmt else None,
        "components": [
            dict(zip(("name", "workers_s", "workers_calls", "parent_s", "parent_calls"), r))
            for r in rows
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=["oas_heavy:20000"],
        metavar="DATASET:N",
        help="datasets to concatenate and shuffle, each as name:count",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--entry", choices=["number", "stream", "annotate"], default="annotate")
    ap.add_argument("--backend", choices=["hmmer", "nw"], default="hmmer")
    ap.add_argument("--ncpu", type=int, default=10)
    ap.add_argument("--restrict", nargs="*", default=None, help="chain types, e.g. H or K L")
    ap.add_argument("--species", nargs="*", default=None)
    ap.add_argument("-a", "--assign-germline", action="store_true")
    ap.add_argument("-d", "--assign-d-gene", action="store_true")
    ap.add_argument("-r", "--annotate-regions", action="store_true")
    ap.add_argument(
        "--parent-cprofile",
        action="store_true",
        help="also cProfile the parent and print its top 30 by cumulative time",
    )
    ap.add_argument("--out", type=Path, default=None, help="JSON summary path")
    args = ap.parse_args()

    seqs = _load(args.inputs, args.seed)
    kw: dict[str, Any] = dict(
        ncpu=args.ncpu,
        backend=args.backend,
        restrict=args.restrict,
        species=args.species,
        assign_germline=args.assign_germline,
        assign_d_gene=args.assign_d_gene,
    )
    with tempfile.TemporaryDirectory(prefix="gracer_profile_") as tmp:
        dump_dir = Path(tmp) / "dumps"
        dump_dir.mkdir()
        fasta = Path(tmp) / "in.fasta"
        fasta.write_text("".join(f">seq{i}\n{s}\n" for i, s in enumerate(seqs)))
        # Workers inherit the environment, so setting it and installing here
        # makes the re-imported script instrument them too.
        os.environ["GRACER_PROFILE_WORKERS_DIR"] = str(dump_dir)
        global _DUMP_DIR
        _DUMP_DIR = str(dump_dir)
        _install()

        import gracer

        prof = None
        if args.parent_cprofile:
            import cProfile

            prof = cProfile.Profile()
            prof.enable()
        t_start, t0 = time.time(), time.perf_counter()
        if args.entry == "number":
            gracer.number(seqs, **kw)
        elif args.entry == "stream":
            for _ in gracer.stream(str(fasta), **kw):
                pass
        else:
            gracer.annotate(
                str(fasta), str(Path(tmp) / "out.tsv"), annotate_regions=args.annotate_regions, **kw
            )
        wall = time.perf_counter() - t0
        if prof is not None:
            prof.disable()
        _dump()
        label = (
            f"{args.entry} backend={args.backend} n={len(seqs)} ncpu={args.ncpu} "
            f"restrict={args.restrict} species={args.species} "
            f"-a={args.assign_germline} -d={args.assign_d_gene} -r={args.annotate_regions}"
        )
        summary = _report(_merge(dump_dir), t_start, wall, label)
    if prof is not None:
        import pstats

        print("\n  parent cProfile (cumulative, top 30)")
        pstats.Stats(prof).sort_stats("cumulative").print_stats(30)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=1))
        print(f"\n  summary written to {args.out}")


if __name__ == "__main__":
    main()
