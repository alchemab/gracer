"""Pool workers, their initializers, and the per-batch dispatch that feeds
them, for the hmmer and nw backends; plus the serial path that does the same
work on the main process.

Everything a worker runs lives here, so a spawned worker imports this module
and what it needs, never the entry points in runner.py.
"""
import gc
import math
import pickle
import zlib
from collections import defaultdict
from itertools import chain as _chain
from typing import Any, Callable, NamedTuple

from ..output.parallel_writer import _RowBatch
from ..output.rows import (
    _build_result_rows,
    _layout_key,
    _meta_candidates,
    _positions_in_order,
    _scan_meta,
)
from .domains import number_sequences_from_alignment
from ..models import SequenceResult
from .notices import _nw_truncation_message
from ..numbering.hmm import _get_hmms, run_hmmer, species_filter
# Numba-free: safe to import eagerly. The three names that do need numba
# (predict_chain_types, _process_sequence, run_profile_nw) are imported inside
# the functions that call them, so a process that never touches an NW kernel
# never pays numba's ~44 MB. hmmer pool workers are exactly that case —
# pre-classification runs in the parent — which saves ~395 MB at ncpu=10.
from ..numbering.profiles import (
    CHAIN_BUCKETS,
    Profile,
    ProfileBuckets,
    bucket_profiles,
    get_filtered_profiles,
)
from .pool import _freeze_worker_heap, _GrowingPool


# ── Combined HMM-scan + numbering worker ─────────────────────────────────────
# Each worker both scans and numbers its own chunk, as on the NW path, so
# alignments (~1.6 KB/seq pickled) never cross IPC. Pickling them through the
# main process capped Pool(10) at ~2.3x.

def _hmm_pool_init(
    database: str,
    user_restrict: frozenset[str],
    species: frozenset[str] | None,
) -> None:
    """Pre-warm the worker-local HMM cache for every restrict a worker can
    see: the user's full restrict plus each bucket-narrowed intersection. Any
    run_hmmer call inside the worker then hits the module-level cache instead
    of disk."""
    warmed: set[frozenset[str]] = set()
    for r in (user_restrict, *(user_restrict & b for b in CHAIN_BUCKETS.values())):
        if r and r not in warmed:
            warmed.add(r)
            _get_hmms(database, r, species)
    _freeze_worker_heap()


def _spans_buckets(restrict: frozenset[str] | set[str]) -> bool:
    """Whether *restrict* reaches more than one chain-class bucket, the only
    case where pre-classification can narrow the HMMER search. Inside a
    single bucket (e.g. restrict={'H'} or {'A','B'}) it would add NW
    overhead without removing a single HMM."""
    return sum(1 for b in CHAIN_BUCKETS.values() if restrict & b) > 1


def _effective_hmm_restrict(pred: str | None, user: frozenset[str]) -> frozenset[str]:
    """Narrow ``user`` restrict to the pre-classifier's winning bucket. Falls
    back to ``user`` unchanged when the prediction is None (unclassifiable or
    multi-bucket) or when the bucket intersects nothing in ``user``."""
    if pred is None:
        return user
    narrowed = user & CHAIN_BUCKETS[pred]
    return narrowed if narrowed else user


# ── AIRR rows built in the worker ────────────────────────────────────────────
# annotate() asks the pool workers for AIRR row dicts instead of
# SequenceResults (see parallel_writer.write_row_batches for why). Each producer keeps
# the numbering layouts it has already reported so repeats cost nothing.
#
# The cache is keyed by the annotate() call that owns it and reset when a new
# call arrives: a worker survives every batch of one call (where suppressing
# repeats is the point), but the serial path runs in the *main* process, whose
# globals outlive the call. Without the key, a second annotate() in the same
# process would withhold layouts its writer had never seen and emit the wrong
# position columns.
_LAYOUT_CACHE_CALL: str | None = None
_LAYOUTS_SEEN: set[tuple[bytes, bytes, bytes]] = set()


def _layouts_seen_for(call_id: str) -> set[tuple[bytes, bytes, bytes]]:
    global _LAYOUT_CACHE_CALL, _LAYOUTS_SEEN
    if _LAYOUT_CACHE_CALL != call_id:
        _LAYOUT_CACHE_CALL = call_id
        _LAYOUTS_SEEN = set()
    return _LAYOUTS_SEEN

_Layout = tuple[tuple[bytes, bytes, bytes], list[tuple[int, str, bool]]]


class _RowOutput(NamedTuple):
    """One producer's AIRR rows for its unique sequences, plus the writer's
    column bookkeeping; the per-unique-sequence half of parallel_writer._RowBatch.

    Each blob is one producer's rows_per_unique, pickled and zlib-compressed
    in the producer, so the main process never unpickles or re-pickles a row:
    it only records where each input's rows live.
    """

    blobs: list[bytes]
    offsets: list[int]        # first unique index held by each blob
    row_counts: list[int]     # rows per unique sequence
    layouts: list[_Layout]    # numbering layouts this producer had not seen
    present: set[str]         # meta columns that carried a value
    nw_truncation_msg: str | None
    unnumbered: bool          # whether the scheme left any domain unnumbered


def _rows_from_results(
    results: list[SequenceResult],
    emit_rows: tuple[bool, str],
    check_nw_truncation: bool = False,
) -> _RowOutput:
    """Build AIRR rows for ``results`` (sequence_id left empty; the main
    process fills it in input order) plus the column bookkeeping the writer
    needs: first-seen numbering layouts and the meta-column scan. ``emit_rows``
    is ``(annotate_regions, call_id)``. With ``check_nw_truncation`` the NW
    single-domain warning text is returned too, for the main process to print
    once. The last item says whether the scheme left any domain unnumbered,
    for the same reason."""
    annotate_regions, call_id = emit_rows
    seen = _layouts_seen_for(call_id)
    rows_per_unique: list[list[dict[str, Any]]] = []
    layouts: list[_Layout] = []
    flat: list[dict[str, Any]] = []
    for res in results:
        rows: list[dict[str, Any]] = []
        for row, numbering in _build_result_rows(res, "", annotate_regions, compact_positions=True):
            rows.append(row)
            if numbering is None:
                continue
            key = _layout_key(numbering)
            if key not in seen:
                seen.add(key)
                layouts.append((key, _positions_in_order(numbering)))
        rows_per_unique.append(rows)
        flat.extend(rows)
    present = _scan_meta(flat, _meta_candidates(annotate_regions))
    msg = _nw_truncation_message(results) if check_nw_truncation else None
    unnumbered = any(r.unnumbered_domains for r in results)
    blob = zlib.compress(pickle.dumps(rows_per_unique, protocol=pickle.HIGHEST_PROTOCOL), 1)
    counts = [len(r) for r in rows_per_unique]
    return _RowOutput([blob], [0], counts, layouts, present, msg, unnumbered)


def _combine_row_outputs(outputs: list[_RowOutput]) -> _RowOutput:
    combined = _RowOutput(
        [], [], [], [], set(),
        next((o.nw_truncation_msg for o in outputs if o.nw_truncation_msg), None),
        any(o.unnumbered for o in outputs),
    )
    for out in outputs:
        combined.blobs.extend(out.blobs)
        combined.offsets.extend(len(combined.row_counts) + x for x in out.offsets)
        combined.row_counts.extend(out.row_counts)
        combined.layouts.extend(out.layouts)
        combined.present.update(out.present)
    return combined


def _row_batch(
    out: _RowOutput, ids: list[str], batch_to_unique: list[int],
) -> _RowBatch:
    """Map each input sequence, in input order, to its ID and its unique
    sequence's rows. The rows stay in their blobs; the part reader assigns
    IDs and copies duplicates (see parallel_writer._read_part)."""
    return _RowBatch(
        out.blobs, out.offsets, list(zip(ids, batch_to_unique)),
        [out.row_counts[u] for u in batch_to_unique],
        out.layouts, out.present, out.nw_truncation_msg, len(ids), out.unnumbered,
    )


class _NumberOpts(NamedTuple):
    """How to number and annotate aligned domains: the arguments of
    :func:`number_sequences_from_alignment` after the alignments, in its
    order. One picklable value, so it travels to pool workers intact."""

    scheme: str
    restrict: frozenset[str] | set[str]
    assign_germline: bool
    assign_d_gene: bool
    assign_c_gene: bool
    species: list[str] | None
    fill_fwr1: bool


def _run_hmmer_grouped(
    seqs: list[tuple[str, str]],
    preds: list[str | None],
    user_restrict: frozenset[str],
    ncpu: int,
    database: str,
    score_threshold: float,
    species: list[str] | None,
) -> list[Any]:
    """HMMER scan of *seqs*, one scan per predicted chain-class bucket with
    the profile set narrowed to it, reassembled in input order.

    ``preds`` comes from the pre-classifier (keys of :data:`CHAIN_BUCKETS`,
    or None). A None prediction keeps ``user_restrict`` unchanged, so with
    every prediction None this is one plain scan. HMMER multi-domain
    detection is unaffected: narrowing only drops profiles of the wrong
    chain class.
    """
    groups: dict[frozenset[str], list[tuple[int, tuple[str, str]]]] = defaultdict(list)
    for i, (pred, named_seq) in enumerate(zip(preds, seqs)):
        groups[_effective_hmm_restrict(pred, user_restrict)].append((i, named_seq))
    alignments: list[Any] = [None] * len(seqs)
    for eff_restrict, members in groups.items():
        group_alns = run_hmmer(
            [ns for _, ns in members], hmm_database=database, ncpu=ncpu,
            score_threshold=score_threshold,
            hmmer_species=species, restrict=eff_restrict,
        )
        for (orig_idx, _), aln in zip(members, group_alns):
            alignments[orig_idx] = aln
    return alignments


def _hmm_align_and_number_worker(
    args: tuple[list[tuple[str, str]], list[str | None], str, float, _NumberOpts,
                "tuple[bool, str] | None"],
) -> Any:
    """Combined worker: HMM scan (grouped by pre-classification prediction, if
    supplied) then numbering on the chunk, all in-process. Returns
    list[SequenceResult], or the AIRR-row output when ``emit_rows`` is set."""
    chunk_seqs, chunk_preds, database, score_threshold, opts, emit_rows = args
    alignments = _run_hmmer_grouped(
        chunk_seqs, chunk_preds, frozenset(opts.restrict), 1,
        database, score_threshold, opts.species,
    )
    # pyhmmer's TopHits/Hit/Domain/Alignment objects reference each other, so
    # each scan leaves its hits as cyclic garbage holding C-side alignment
    # memory. Under the raised worker threshold (_WORKER_GC_THRESHOLD0) few
    # young collections run per task, and that garbage piled up to ~20 MB a
    # worker. The alignments hold none of it, so collect it here.
    gc.collect(1)
    results = number_sequences_from_alignment(chunk_seqs, alignments, *opts)
    if emit_rows is not None:
        return _rows_from_results(results, emit_rows)
    return results


def _hmm_pool_batch(
    batch_seqs: list[tuple[str, str]],
    pool: Any,
    ncpu: int,
    n_chunks: int,
    pre_profiles: list[Profile] | None,
    database: str,
    score_threshold: float,
    opts: _NumberOpts,
    emit_rows: tuple[bool, str] | None = None,
) -> Callable[[], Any]:
    """Queue one batch on the combined-worker HMMer path. Runs
    pre-classification on the main thread when ``pre_profiles`` is given (see
    :func:`_preclass_profiles`), then fans (chunk_seqs, chunk_preds) out to
    workers. Returns a
    collector (see :func:`_collector`); calling it blocks for the results.

    ``ncpu`` sizes the pre-classification scan; ``n_chunks`` is how many pieces
    the batch is cut into for ``pool.map``. They are separate because callers
    disagree on the second: :func:`number` over-subscribes (4× the pool width)
    so dynamic work-stealing masks per-chunk variance from long CDR3s, while
    the streaming path asks for one chunk per ``ncpu``. Whether the streaming
    path should over-subscribe too is an open question — it needs an A/B, not
    an assumption, so the policy stays at the call sites.
    """
    if pre_profiles is not None:
        # Imported here, not at module scope: this pulls numba (~44 MB),
        # which nothing else on the hmmer path needs.
        from ..numbering.profile_nw import predict_chain_types

        preds: list[str | None] = predict_chain_types(
            [s for _, s in batch_seqs], pre_profiles, ncpu,
        )
    else:
        preds = [None] * len(batch_seqs)
    chunksize = max(1, math.ceil(len(batch_seqs) / n_chunks))
    chunk_args = [
        (
            batch_seqs[i:i + chunksize],
            preds[i:i + chunksize],
            database, score_threshold, opts, emit_rows,
        )
        for i in range(0, len(batch_seqs), chunksize)
    ]
    return _collector(pool, _hmm_align_and_number_worker, chunk_args, emit_rows)


def _collector(
    pool: Any, fn: Any, chunk_args: list[Any], emit_rows: "tuple[bool, str] | None",
) -> Callable[[], Any]:
    """Queue ``chunk_args`` on ``pool`` and return a collector that merges the
    per-chunk outputs: list[SequenceResult], or a combined _RowOutput when
    ``emit_rows`` is set."""
    if isinstance(pool, _GrowingPool):
        get = pool.map_async(fn, chunk_args)
    else:
        handle = pool.map_async(fn, chunk_args)
        get = handle.get

    def collect() -> Any:
        outputs = get()
        if emit_rows is not None:
            return _combine_row_outputs(outputs)
        return list(_chain.from_iterable(outputs))
    return collect


# Worker-local sp_profiles cache, set once per worker via Pool initializer so
# it isn't pickled into every pool.map call (see _nw_shared_worker). The
# bucket grouping for per-sequence narrowing is derived once alongside it.
_WORKER_SP_PROFILES: list[Profile] | None = None
_WORKER_NW_BUCKETS: ProfileBuckets | None = None


def _nw_pool_init(
    database: str, species: list[str] | None, restrict: frozenset[str] | set[str],
) -> None:
    """Build the profile set inside the worker rather than receiving it.

    Building costs ~5 ms per worker, paid in parallel. Passing the profiles as
    initargs (~230 KB pickled) cost ~1.6 s of blocked parent at ncpu=10: spawn
    writes each child's payload into a pipe, and past the pipe buffer that
    write waits for the child to import numpy and unpickle, so the children
    started one after another.
    """
    global _WORKER_SP_PROFILES, _WORKER_NW_BUCKETS
    _WORKER_SP_PROFILES = get_filtered_profiles(database, species, restrict)
    _WORKER_NW_BUCKETS = bucket_profiles(_WORKER_SP_PROFILES)
    _freeze_worker_heap()


def _nw_shared_worker(
    args: tuple[list[tuple[str, str]], float, _NumberOpts, "tuple[bool, str] | None"],
) -> Any:
    """profile-NW worker that reads sp_profiles from the worker-init global.

    Avoids re-pickling sp_profiles into every pool.map call; the initializer
    broadcasts the profiles once at Pool spawn time. Returns
    list[SequenceResult], or the AIRR-row output when ``emit_rows`` is set.
    """
    # Imported here, not at module scope: this pulls numba (~44 MB).
    from ..numbering.profile_nw import _process_sequence

    chunk_seqs, score_threshold, opts, emit_rows = args
    sp_profiles = _WORKER_SP_PROFILES
    assert sp_profiles is not None, "_nw_pool_init must set _WORKER_SP_PROFILES"
    alignments = [
        _process_sequence(seq, sp_profiles, score_threshold, _WORKER_NW_BUCKETS)
        for _, seq in chunk_seqs
    ]
    results = number_sequences_from_alignment(chunk_seqs, alignments, *opts)
    if emit_rows is not None:
        return _rows_from_results(results, emit_rows, check_nw_truncation=True)
    return results


def _nw_pool_batch(
    batch_seqs: list[tuple[str, str]],
    pool: Any,
    n_chunks: int,
    score_threshold: float,
    opts: _NumberOpts,
    emit_rows: tuple[bool, str] | None = None,
) -> Callable[[], Any]:
    """Queue one batch on the profile-NW pool (workers set up by
    :func:`_nw_pool_init`), cut into ``n_chunks`` pieces. Callers
    over-subscribe (4× the pool width) so dynamic work-stealing masks the
    per-chunk variance long CDR3s cause. Returns a collector (see
    :func:`_collector`); calling it blocks for the results."""
    chunksize = max(1, math.ceil(len(batch_seqs) / n_chunks))
    chunk_args = [
        (batch_seqs[i:i + chunksize], score_threshold, opts, emit_rows)
        for i in range(0, len(batch_seqs), chunksize)
    ]
    return _collector(pool, _nw_shared_worker, chunk_args, emit_rows)


def _hmmer_scan_batch(
    batch_seqs: list[tuple[str, str]],
    pre_profiles: list[Profile],
    ncpu: int,
    database: str,
    score_threshold: float,
    hmmer_species: list[str] | None,
    user_restrict: frozenset[str] | set[str],
) -> list[Any]:
    """HMMER scan on the main process, narrowed per sequence by the
    ungapped pre-classifier when ``user_restrict`` spans more than one
    chain-class bucket (see :func:`_run_hmmer_grouped`)."""
    if not _spans_buckets(user_restrict):
        return run_hmmer(
            batch_seqs,
            hmm_database=database,
            ncpu=ncpu,
            score_threshold=score_threshold,
            hmmer_species=hmmer_species,
            restrict=user_restrict,
        )

    # Imported here, not at module scope: this pulls numba (~44 MB). Only the
    # multi-bucket path reaches it; a single-bucket restrict returns above and
    # never loads numba at all.
    from ..numbering.profile_nw import predict_chain_types

    predictions = predict_chain_types([seq for _, seq in batch_seqs], pre_profiles, ncpu)
    return _run_hmmer_grouped(
        batch_seqs, predictions, frozenset(user_restrict), ncpu,
        database, score_threshold, hmmer_species,
    )


def _align_and_number_serial(
    batch_seqs: list[tuple[str, str]],
    backend: str,
    pre_profiles: list[Profile] | None,
    ncpu: int,
    database: str,
    score_threshold: float,
    opts: _NumberOpts,
) -> list[SequenceResult]:
    """Align one batch on the main process, then number it — the no-pool path.

    Both :func:`number` and :func:`_stream_iter` reach this when the input is
    too small to pay for a worker, or ncpu == 1. ``ncpu`` is honoured only by
    the hmmer branch, where pyhmmer threads its own scan; the nw kernel is
    single-threaded per call, so it always runs at ncpu=1 here.
    """
    alignments: list[Any]
    if backend == "hmmer":
        alignments = _hmmer_scan_batch(
            batch_seqs, pre_profiles or [], ncpu, database,
            score_threshold, opts.species, opts.restrict,
        )
    else:
        # Imported here, not at module scope: this pulls numba (~44 MB).
        from ..numbering.profile_nw import run_profile_nw
        alignments = run_profile_nw(
            batch_seqs, ncpu=1, hmm_database=database,
            score_threshold=score_threshold,
            hmmer_species=opts.species, restrict=opts.restrict,
        )
    return number_sequences_from_alignment(batch_seqs, alignments, *opts)


def _preclass_profiles(
    backend: str, database: str, species: list[str] | None, restrict: frozenset[str] | set[str],
) -> list[Profile] | None:
    """Profiles for the hmmer pre-classifier, or None when it would not run.

    It narrows the hmmer scan only when ``restrict`` spans more than one
    chain-class bucket; nw narrows inside its own kernel call."""
    if backend != "hmmer" or not _spans_buckets(restrict):
        return None
    return get_filtered_profiles(database, species, restrict=None)


def _pool_init_for(
    backend: str, database: str, species: list[str] | None, restrict: frozenset[str] | set[str],
) -> tuple[Callable[..., None], tuple[Any, ...]]:
    """The worker initializer and its arguments for ``backend``'s pool. Each
    worker loads its HMMs or builds its profiles itself; see _hmm_pool_init
    and _nw_pool_init."""
    if backend == "hmmer":
        return _hmm_pool_init, (database, restrict, species_filter(species))
    return _nw_pool_init, (database, species, restrict)
