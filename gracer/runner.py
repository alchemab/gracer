import contextlib
import gc
import logging
import math
import os
import pickle
import sys
import time
import zlib
from collections import defaultdict
from itertools import chain as _chain
from itertools import islice
import multiprocessing
from uuid import uuid4
from multiprocessing.pool import Pool as MPPool
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, NamedTuple, TypeVar

_POOL_CTX = multiprocessing.get_context("spawn")

from .exceptions import SchemeError
from .io import (
    _FASTA_SUFFIXES,
    _infer_output_format,
    _iter_id_seq_pairs,
    _stream_id_seq_from_file,
    _stream_sequences_from_file,
)
from .annotation.germline import (
    _batch_germline_assignment,
    _DomainSpec,
    _ensure_loaded,
    all_species,
    has_c_references,
    j_cdr3_end_motifs,
)
from .loci import ALL_CHAINS, IG_CHAINS
from .numbering import StateVector
from .numbering.cdr3_tail import extend_cdr3_to_j_motif
from .numbering.compact import _CompactNumbering
from .numbering.hmm import _get_hmms, run_hmmer, species_key_prefixes
# Numba-free: safe to import eagerly. The three names that do need numba
# (predict_chain_types, _process_sequence, run_profile_nw) are imported inside
# the functions that call them, so a process that never touches an NW kernel
# never pays numba's ~44 MB. hmmer pool workers are exactly that case —
# pre-classification runs in the parent — which saves ~395 MB at ncpu=10.
from .numbering.profiles import (
    CHAIN_BUCKETS,
    NW_TRUNCATION_FLANK_RESIDUES,
    Profile,
    ProfileBuckets,
    _get_profiles,
    bucket_profiles,
    get_filtered_profiles,
)
from .models import DomainResult, GracerResults, SequenceResult
from .annotation.output import to_dataframe as to_dataframe
from .annotation.output import (
    _RowBatch,
    airr_csv_output,
    airr_parquet_output,
    airr_tsv_output,
    _build_result_rows,
    _layout_key,
    _meta_candidates,
    _positions_in_order,
    _scan_meta,
    write_row_batches,
)
from .numbering.schemes import (
    number_aho,
    number_chothia_heavy,
    number_chothia_light,
    number_imgt,
    number_imgt_compact,
    number_kabat_heavy,
    number_kabat_light,
    number_martin_heavy,
    number_martin_light,
)

_Numbering = list[tuple[tuple[int, str], str]]
_NumberFn = Callable[
    [StateVector, str],
    tuple[_Numbering, int | None, int | None],
]

# `chothia_legacy` numbers identically to `chothia` and differs only in its CDR
# region boundaries (the pre-2021 bioinf.org.uk interpretation), so it shares
# the chothia numbering functions below and diverges only in _REGION_DEFS.
valid_schemes = frozenset(["imgt", "chothia", "chothia_legacy", "kabat", "martin", "aho"])
valid_backends = frozenset(["nw", "hmmer", "igblastp", "igblastn"])

# Shark IgNAR/VNAR heavy-chain-only domains have a non-canonical framework
# (deleted CDR2, extra type-1 CDR1–CDR3 disulfide, shorter FR). The Chothia,
# Kabat, Martin, and AHo schemes all assume a conventional V-Ig CDR1/CDR2/CDR3
# framework and produce meaningless positions when applied to VNAR. IMGT's
# gapped position system tolerates the shorter framework enough to give a
# useful (though still approximate) numbering, so we hard-fail non-IMGT
# schemes for shark-species hits rather than emit misleading output.
_VNAR_SPECIES_LABELS = frozenset({
    "Ginglymostoma cirratum",
    "Carcharhinus leucas",
    "Carcharhinus plumbeus",
    "Heterodontus francisci",
    "Hydrolagus colliei",
    "Leucoraja erinacea",
    "Orectolobus maculatus",
    "Raja eglanteria",
})

# (heavy, light) numbering functions for the schemes that branch on chain
# class. IMGT and AHo are chain-class-agnostic and are called directly in
# _number_sequence_from_alignment.
_scheme_dispatch: dict[str, tuple[_NumberFn, _NumberFn]] = {
    "chothia": (number_chothia_heavy, number_chothia_light),
    "chothia_legacy": (number_chothia_heavy, number_chothia_light),
    "kabat": (number_kabat_heavy, number_kabat_light),
    "martin": (number_martin_heavy, number_martin_light),
}


_T = TypeVar("_T")


# ── Pool sizing ──────────────────────────────────────────────────────────────
# A worker costs ~86 MB of physical footprint on `hmmer` and ~111 MB on `nw`
# (the NW kernel JIT-compiles per worker), almost none of it gracer data, so ten
# workers cost ~1 GB before any sequence is aligned. Speed saturates early on small inputs:
# at 1k sequences a full pool was slower than serial. _pool_width therefore
# scales the width with the input and returns 1 ("no pool") below the point where
# a second worker pays for itself: one worker per 1,250 sequences on `hmmer`, per
# 2,500 on `nw`. Measurements: docs/how_it_works.md#python-pool-parallelism.
_POOL_SEQS_PER_WORKER_HMMER = 1_250
_POOL_SEQS_PER_WORKER_NW    = 2_500


def _pool_width(n_unique: int, ncpu: int, backend: str) -> int:
    """Workers to use for ``n_unique`` sequences; 1 means run serially.

    Only callers that know the whole input can use this — see the streaming
    gates below for the case where the total is unknowable.
    """
    if ncpu <= 1:
        return 1
    per = _POOL_SEQS_PER_WORKER_NW if backend == "nw" else _POOL_SEQS_PER_WORKER_HMMER
    return max(1, min(ncpu, n_unique // per))


class _GrowingPool:
    """A worker pool that can gain workers without discarding the ones it has.

    ``multiprocessing.Pool`` has a fixed width, which left ``stream()`` with
    only bad options: spawn at full width the moment a pool is justified (ten
    hmmer workers cost ~1.1 GB, and a 2,500-sequence stream is served by two),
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
        self._segments: list[tuple[MPPool, int]] = []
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
            width, initializer=self._initializer, initargs=self._initargs,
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
        return [0 if i in self._warming else w
                for i, (_, w) in enumerate(self._segments)]

    def _split(self, items: list[Any]) -> list[list[Any]]:
        """Deal ``items`` out to segments in proportion to their weight."""
        weights = self._weights()
        total = sum(weights)
        if total == 0:                      # every segment is still warming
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

    def map(self, fn: Any, args: list[Any]) -> list[Any]:
        return self.map_async(fn, args)()

    def map_async(self, fn: Any, args: list[Any]) -> Callable[[], list[Any]]:
        """Queue ``fn`` over ``args`` and return a zero-argument collector
        that blocks for the results, in order. Lets a caller queue the next
        batch before collecting this one, so the workers never wait on the
        caller's own per-batch work."""
        if len(self._segments) == 1:
            handle = self._segments[0][0].map_async(fn, args)
            return lambda: list(handle.get())
        parts = self._split(list(args))
        handles = [
            pool.map_async(fn, part)
            for (pool, _), part in zip(self._segments, parts) if part
        ]
        # A segment that was warming has now been handed work of its own.
        self._warming.clear()

        def collect() -> list[Any]:
            out: list[Any] = []
            for h in handles:
                out.extend(h.get())
            return out
        return collect

    def imap(self, fn: Any, jobs: Any, chunksize: int = 1) -> Iterator[Any]:
        """Ordered, streaming, like ``Pool.imap``.

        Jobs are dealt round-robin so every segment starts working
        immediately, then yielded back in their original order.
        """
        job_list = list(jobs)
        self._warming.clear()   # imap is the tail of a run; every worker is warm
        if len(self._segments) == 1:
            yield from self._segments[0][0].imap(fn, job_list, chunksize=chunksize)
            return
        n = len(self._segments)
        buckets: list[list[Any]] = [[] for _ in range(n)]
        for i, job in enumerate(job_list):
            buckets[i % n].append(job)
        iters = [
            iter(pool.imap(fn, bucket, chunksize=chunksize))
            for (pool, _), bucket in zip(self._segments, buckets)
        ]
        for i in range(len(job_list)):
            yield next(iters[i % n])

    def terminate(self) -> None:
        for pool, _ in self._segments:
            pool.terminate()

    def join(self) -> None:
        for pool, _ in self._segments:
            pool.join()


# stream()/annotate() spawn lazily, once the cumulative unique count crosses a
# gate where a pool first beats serial: ~2.5k for `hmmer`, ~5k for `nw`. Width is
# _pool_width() of the counted total when _count_input_sequences has one. For a
# generator or .gz file it is the count seen so far, and a _GrowingPool adds
# workers at doublings rather than spawning full width at the gate, which put a
# ~1 GB cliff in the memory curve. See docs/performance.md.
_POOL_THRESHOLD_HMMER_STREAM   = 2_500
_POOL_THRESHOLD_PROFILE_STREAM = 5_000


def _count_input_sequences(input: Any) -> int | None:
    """Cheap upper bound on how many sequences ``input`` holds, or None.

    Free for an already-materialised list or tuple; for a seekable,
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
    if isinstance(input, (list, tuple)):
        # Already materialised, so the total is free. A generator has no
        # length and keeps the ramp.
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
            # Records are "\n>" plus the one at byte 0. Carry the last byte
            # between chunks so a delimiter split across the boundary counts.
            total = 0
            with open(path, "rb") as fh:
                prev = b""
                first = True
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    if first and chunk.startswith(b">"):
                        total += 1
                    first = False
                    total += (prev + chunk).count(b"\n>")
                    prev = chunk[-1:]
            return total
        if suffix in (".csv", ".tsv", ".txt"):
            total = 0
            with open(path, "rb") as fh:
                last = b""
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    total += chunk.count(b"\n")
                    last = chunk[-1:]
            if last and last != b"\n":       # unterminated final line
                total += 1
            return max(0, total - 1)          # header
    except Exception:
        return None
    return None


def _grow_stream_pool(
    pool: _GrowingPool, seen_unique: int, ncpu: int, backend: str,
) -> None:
    """Widen a streaming pool if the work seen so far now justifies it.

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

# Backend-specific score-threshold defaults. HMMER bit-scores and NW log2-odds
# are on ~18 bits apart in on-target hits (see docs/score_threshold_calibration.md);
# rather than papering that over with a score-time correction, each backend
# gets its own default so `--score-threshold` is comparable in stringency:
# 80 on HMMER corresponds to roughly 98 on NW for typical human IG.
_DEFAULT_SCORE_THRESHOLD_HMMER = 80.0
_DEFAULT_SCORE_THRESHOLD_NW    = 98.0


def _resolve_score_threshold(threshold: float | None, backend: str) -> float:
    """Return backend-appropriate default when ``threshold`` is ``None``.
    igblast backends ignore the threshold; callers on those paths should not
    invoke this."""
    if threshold is not None:
        return float(threshold)
    if backend == "hmmer":
        return _DEFAULT_SCORE_THRESHOLD_HMMER
    return _DEFAULT_SCORE_THRESHOLD_NW


# ── NW truncation warning (one per process) ─────────────────────────────────
# The NW backend is single-domain by design; when a returned domain leaves a
# long unaligned flank, the user is probably feeding a multi-domain construct
# (scFv, bispecific) and should switch to --backend hmmer. Scanned on the
# parent after result aggregation so the module-level flag survives across
# multiple gracer.number()/stream() calls in the same process.
_nw_truncation_notified = False


def _nw_truncation_message(results: list[SequenceResult]) -> str | None:
    """The warning text for the first suspiciously truncated NW domain in
    ``results``, or None. Pure, so pool workers can run it and hand the
    message back for the main process to print once."""
    for r in results:
        if not r.domains:
            continue
        d = r.domains[0]
        seq_len = len(r.sequence)
        if d.start is None or d.end is None:
            continue
        left = d.start
        right = seq_len - (d.end + 1)
        if max(left, right) >= NW_TRUNCATION_FLANK_RESIDUES:
            return (
                f"gracer: NW backend aligned only residues {d.start}-{d.end} of a "
                f"{seq_len}-residue sequence (left flank={left}, right flank={right}). "
                "The NW backend returns a single domain per sequence; if your input "
                "contains scFvs, bispecifics, or other multi-domain constructs, "
                "re-run with --backend hmmer for full multi-domain output."
            )
    return None


def _notify_nw_truncation(message: str | None) -> None:
    """Print *message* to stderr, once per process."""
    global _nw_truncation_notified
    if message is None or _nw_truncation_notified:
        return
    _nw_truncation_notified = True
    print(message, file=sys.stderr, flush=True)


def _maybe_notify_nw_truncation(results: list[SequenceResult]) -> None:
    if not _nw_truncation_notified:   # skip the scan once the notice is out
        _notify_nw_truncation(_nw_truncation_message(results))


# ── Domains the scheme could not number (one per process) ───────────────────
# A domain whose CDR needs more insertion codes than the scheme has is dropped
# (counted in SequenceResult.unnumbered_domains). Like the NW notice, the main
# process prints it: annotate()'s pool workers build the rows and hand back a
# flag instead.
_unnumbered_notified = False

# Longest heavy CDR3 (IMGT definition) each scheme can number. Light chains get
# one residue less under Chothia/Kabat/Martin, whose CDR-L3 has 9 base positions.
_CDR3_LIMIT = {"chothia": 62, "kabat": 62, "martin": 62, "aho": 84, "imgt": 117}


def _notify_unnumbered(found: bool, scheme: str) -> None:
    global _unnumbered_notified
    if not found or _unnumbered_notified:
        return
    _unnumbered_notified = True
    scheme = scheme.lower()
    hint = (
        "" if scheme == "imgt"
        else f" Re-run with -s imgt, which numbers CDR3s up to {_CDR3_LIMIT['imgt']} residues."
    )
    print(
        f"gracer: the {scheme} scheme could not number some domains, so they were "
        "left out; a sequence with no other domain is reported as not annotated. "
        f"A CDR needed more insertion codes than {scheme} has (A-Z, then AA-ZZ): "
        f"it numbers a heavy CDR3 of up to {_CDR3_LIMIT.get(scheme, '?')} residues "
        f"(IMGT definition).{hint}",
        file=sys.stderr, flush=True,
    )


def _maybe_notify_unnumbered(results: list[SequenceResult], scheme: str) -> None:
    if not _unnumbered_notified:   # skip the scan once the notice is out
        _notify_unnumbered(any(r.unnumbered_domains for r in results), scheme)


# ── Missing C-gene references (one per process) ──────────────────────────────
# IMGT/GENE-DB — the default source — carries V/J/D only, so assign_c_gene on a
# default build returns an empty c_call for every sequence with nothing to say
# why. Fires at most once per process, like the warnings around it.
_no_c_genes_notified = False


def _maybe_warn_no_c_genes(assign_c_gene: bool, species: list[str] | None) -> None:
    global _no_c_genes_notified
    if not assign_c_gene or _no_c_genes_notified or has_c_references(species):
        return
    _no_c_genes_notified = True
    scope = f" for species {sorted(species)!r}" if species else ""
    print(
        f"gracer: C-gene assignment was requested but the germline database has "
        f"no C-gene references{scope}, so c_call will be empty. IMGT/GENE-DB "
        "builds carry V/J/D genes only; add an OGRDB source or a custom FASTA "
        "with C-REGION records to the build config.",
        file=sys.stderr, flush=True,
    )


# ── Empty-filter warning (one per process) ───────────────────────────────────
# A ``restrict`` and/or ``species`` combination that intersects nothing in the
# loaded HMM database yields silent zero-domain output. That is intentional
# (better than silently falling back to profiles the user didn't ask for; see
# the docstring on ``get_filtered_profiles``), but with no signal, users blame
# the sequences instead of the filter. Fires at most once per process, matching
# the ``_nw_truncation_notified`` pattern.
_empty_filter_notified = False


def _maybe_warn_empty_filter(
    database: str,
    hmmer_species: list[str] | None,
    restrict: frozenset[str] | set[str],
) -> None:
    global _empty_filter_notified
    if _empty_filter_notified:
        return
    if get_filtered_profiles(database, hmmer_species, restrict):
        return
    all_profiles = _get_profiles(database)
    if not all_profiles:
        return  # empty DB — surfaced by DatabaseError paths, not this warning
    _empty_filter_notified = True
    db_chains  = sorted({p.chain_type for p in all_profiles})
    db_species = sorted({p.species    for p in all_profiles})
    reasons: list[str] = []
    if hmmer_species and not get_filtered_profiles(database, hmmer_species, None):
        reasons.append(
            f"species={sorted(hmmer_species)!r} matches no profile "
            f"(DB species: {db_species!r})"
        )
    if restrict and not get_filtered_profiles(database, None, restrict):
        reasons.append(
            f"restrict={sorted(restrict)!r} matches no profile "
            f"(DB chain_types: {db_chains!r})"
        )
    if not reasons:
        reasons.append(
            f"species={sorted(hmmer_species or [])!r} × "
            f"restrict={sorted(restrict)!r} intersection is empty in DB "
            f"(DB has species={db_species!r}, chain_types={db_chains!r})"
        )
    print(
        "gracer: profile filter eliminated every HMM in the database — every "
        "sequence will return 0 domains. " + "; ".join(reasons) +
        ". Rebuild the DB to include the missing profiles, or drop the filter.",
        file=sys.stderr, flush=True,
    )


def _grouper(n: int, iterable: Iterable[_T]) -> Iterator[list[_T]]:
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


# ── Combined HMM-scan + numbering worker ─────────────────────────────────────
# Each worker both scans and numbers its own chunk, as on the NW path, so
# alignments (~1.6 KB/seq pickled) never cross IPC. Pickling them through the
# main process capped Pool(10) at ~2.3x.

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


def _hmm_pool_init(
    database: str,
    user_restrict: frozenset[str],
    species_prefix: tuple[str, ...] | None,
) -> None:
    """Pre-warm the worker-local HMM cache for every restrict a worker can
    see: the user's full restrict plus each bucket-narrowed intersection. Any
    run_hmmer call inside the worker then hits the module-level cache instead
    of disk."""
    warmed: set[frozenset[str]] = set()
    for r in (user_restrict, *(user_restrict & b for b in CHAIN_BUCKETS.values())):
        if r and r not in warmed:
            warmed.add(r)
            _get_hmms(database, r, species_prefix)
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
# SequenceResults (see output.write_row_batches for why). Each producer keeps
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
    column bookkeeping; the per-unique-sequence half of output._RowBatch.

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
    IDs and copies duplicates (see output._read_part)."""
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
        from .numbering.profile_nw import predict_chain_types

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
    from .numbering.profile_nw import _process_sequence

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
    from .numbering.profile_nw import predict_chain_types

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
        from .numbering.profile_nw import run_profile_nw
        alignments = run_profile_nw(
            batch_seqs, ncpu=1, hmm_database=database,
            score_threshold=score_threshold,
            hmmer_species=opts.species, restrict=opts.restrict,
        )
    return number_sequences_from_alignment(batch_seqs, alignments, *opts)


def _number_sequence_from_alignment(
    state_vector: StateVector,
    sequence: str,
    scheme: str = "imgt",
    chain_type: str | None = None,
) -> tuple[_Numbering, int | None, int | None]:
    """Number one aligned domain under ``scheme``.

    ``state_vector`` is the backend's IMGT state path (CDR3 not yet
    renumbered). ``chain_type`` selects the heavy or light variant for the
    schemes that branch on it; IMGT and AHo ignore it.

    Returns ``(numbering, start, end)``: the ``((position, insertion), aa)``
    pairs, and the 0-based inclusive start and end of the numbered stretch in
    ``sequence``.
    """
    scheme = scheme.lower()
    if scheme == "imgt":
        return number_imgt(state_vector, sequence)
    if scheme == "aho":
        return number_aho(state_vector, sequence, chain_type)
    fns = _scheme_dispatch.get(scheme)
    if fns is None or chain_type not in IG_CHAINS:
        raise SchemeError(
            f"Unimplemented numbering scheme {scheme!r} for chain {chain_type!r}"
        )
    heavy, light = fns
    return (heavy if chain_type == "H" else light)(state_vector, sequence)


# Every chain type gracer can number. Public entry points default `restrict`
# to None ("unspecified") and resolve it through _resolve_restrict, which picks
# this or the IG subset depending on the scheme.
_DEFAULT_ALLOW = frozenset(ALL_CHAINS)

# Schemes whose position definitions cover TCR as well as immunoglobulin.
_TCR_CAPABLE_SCHEMES = frozenset({"imgt", "aho"})


def available_species() -> list[str]:
    """Species present in the loaded germline database, loading it if needed.

    The CLI validates ``--restrict-species`` against this before starting work;
    exposing it publicly saves callers reaching for the private loader that
    populates ``all_species``.
    """
    _ensure_loaded()
    return list(all_species)


def scheme_supports_species(scheme: str, species: str) -> bool:
    """Whether ``scheme`` can number domains from ``species``.

    Only shark VNAR is restricted, to IMGT: it has a deleted CDR2 and a
    non-canonical framework, so Chothia/Kabat/Martin/AHo positions are
    undefined for it and :func:`number` hard-fails on such a hit. Callers that
    know the species up front (the CLI does, from --restrict-species) can
    check first and give a better error than a mid-run exception.
    """
    return species not in _VNAR_SPECIES_LABELS or scheme.lower() == "imgt"


def _as_chain_set(restrict: Iterable[str] | None) -> frozenset[str] | None:
    """``restrict`` as given by a caller — any array-like of chain letters
    (list, tuple, set, numpy array, pandas Series) — as a frozenset.

    Everything past the public entry points does set algebra on it
    (``restrict & IG_CHAINS``), which a list does not support. A bare string
    is rejected rather than read letter by letter: ``"heavy"`` would silently
    become {h, e, a, v, y} and match nothing.
    """
    if restrict is None:
        return None
    if isinstance(restrict, (str, bytes)):
        raise TypeError(
            f"restrict must be a collection of chain types such as ['H', 'K'], "
            f"not a string ({restrict!r})"
        )
    return frozenset(restrict)


def _resolve_restrict(restrict: Iterable[str] | None, scheme: str) -> frozenset[str]:
    """Pick the chain types to accept when the caller did not say.

    ``None`` means unspecified, and narrows to immunoglobulin under a scheme
    that cannot number TCR chains.

    Chothia, Kabat and Martin define positions for IG only, so a TCR domain has
    nowhere to go under them. Left at the full default, such a domain used to
    reach the scheme dispatch and raise SchemeError, failing the whole run
    because of one off-target hit. Skipping those chains matches what the CLI
    has always done and treats the scheme choice as the statement of intent it
    is. An explicit ``restrict`` is always honoured — asking for a TCR chain
    under Chothia still raises, which is the right answer for a direct request.
    """
    chains = _as_chain_set(restrict)
    if chains is not None:
        return chains
    return _DEFAULT_ALLOW if scheme.lower() in _TCR_CAPABLE_SCHEMES else IG_CHAINS


def number_sequences_from_alignment(
    sequences: list[tuple[str, str]],
    alignments: list[Any],
    scheme: str = "imgt",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    fill_fwr1: bool = False,
) -> list[SequenceResult]:
    """
    Apply a numbering scheme to sequences already aligned by run_hmmer.
    Returns list[SequenceResult].

    ``assign_d_gene``, ``assign_c_gene`` and ``fill_fwr1`` imply
    ``assign_germline``: D and C calls are scored against the species of the
    winning V gene, and the FWR1 fill is read from the V call, so they need
    V/J assignment to run first.
    """
    assign_germline = assign_germline or assign_d_gene or assign_c_gene or fill_fwr1
    results: list[SequenceResult] = []
    # (result index, domain index, germline input) for each domain to assign.
    pending_germline: list[tuple[int, int, _DomainSpec]] = []
    # IMGT builds the compact store directly from the region lists; the other
    # schemes go through the list-of-tuples form and are packed afterwards.
    imgt_direct = scheme.lower() == "imgt"

    for (name, seq), (hit_table, state_vectors, details_list, top_score) in zip(
        sequences, alignments
    ):
        domains = []
        unnumbered = 0
        for d_idx, (state_vector, details) in enumerate(zip(state_vectors, details_list)):
            details["scheme"] = scheme

            if state_vector and details["chain_type"] in restrict:
                if not scheme_supports_species(scheme, details.get("species")):
                    raise SchemeError(
                        f"Shark VNAR domain (top HMM hit: "
                        f"{details['species']!r}) can only be numbered with the "
                        f"IMGT scheme; requested {scheme!r}. VNAR has a deleted "
                        "CDR2 and non-canonical framework, so Chothia/Kabat/"
                        "Martin/AHo positions are undefined for it. Re-run with "
                        "-s imgt, or filter shark sequences out of the input."
                    )
                ct = details["chain_type"]
                # Heavy reads that stop inside CDR3 (no FWR4 to anchor on) get
                # their CDR3 tail back up to the J motif; see cdr3_tail. Only
                # the last domain owns the read's tail.
                if (ct == "H" and d_idx == len(state_vectors) - 1
                        and details["species"] not in _VNAR_SPECIES_LABELS):
                    extended = extend_cdr3_to_j_motif(
                        state_vector, seq, j_cdr3_end_motifs(ct, details["species"]),
                    )
                    if extended is not None:
                        state_vector = extended
                numbering: Any
                if imgt_direct:
                    numbering, start, end = number_imgt_compact(state_vector, seq)
                else:
                    numbering, start, end = _number_sequence_from_alignment(
                        state_vector,
                        seq,
                        scheme=scheme,
                        chain_type=ct,
                    )
                    if numbering:
                        numbering = _CompactNumbering.from_pairs(numbering)
                if not numbering:
                    # The scheme declined the domain: a CDR needs more
                    # insertion codes than it has. Drop it rather than report
                    # an empty domain as annotated.
                    unnumbered += 1
                    continue

                domains.append(
                    DomainResult(
                        numbering=numbering,
                        start=start,
                        end=end,
                        chain_type=ct,
                        species=details["species"],
                        scheme=scheme,
                        evalue=details["evalue"],
                        bitscore=details["bitscore"],
                        top_score=top_score,
                        germlines={},
                    )
                )
                if assign_germline:
                    pending_germline.append((len(results), len(domains) - 1, _DomainSpec(
                        state_vector, seq, ct,
                        cdr3_aa=domains[-1].cdr3_aa or "",
                        c_tail_aa=seq[end + 1:] if end is not None else "",
                        sp_hint=details["species"],
                        domain_aa=seq[start:end + 1] if fill_fwr1 and end is not None else "",
                    )))

        results.append(
            SequenceResult(
                sequence=seq,
                domains=domains,
                top_score=top_score,
                hit_table=hit_table,
                unnumbered_domains=unnumbered,
            )
        )

    # Phase 2: batch germline assignment across all collected domains at once
    if pending_germline:
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(
            [spec for _, _, spec in pending_germline], species, assign_d_gene, assign_c_gene,
            fill_fwr1,
        )
        logging.debug("[timing] Germline assignment (%d domains): %.3fs", len(pending_germline), time.perf_counter() - _t_germ)
        for (res_idx, dom_idx, _), germlines in zip(pending_germline, germline_results):
            results[res_idx].domains[dom_idx].germlines = germlines

    return results


def _validate_backend(backend: str) -> None:
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )


def _validate_scheme(scheme: str) -> str:
    """*scheme* lower-cased, or SchemeError if gracer does not implement it."""
    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    return scheme


def _resolve_ncpu(ncpu: int | None) -> int:
    """None or 0 both mean "use all cores", matching the CLI's ncpu=0."""
    return ncpu or os.cpu_count() or 1


def _igblast_runner(backend: str) -> Callable[..., list[SequenceResult]]:
    """run_igblastp or run_igblastn. The igblast backends bypass numbering and
    germline assignment entirely, so they share no code path with hmmer/nw."""
    from .annotation.igblast import run_igblastn, run_igblastp

    return run_igblastp if backend == "igblastp" else run_igblastn


def _for_input(result: SequenceResult, sequence: str) -> SequenceResult:
    """*result* as its own object for one input occurrence; duplicates in the
    input were aligned once and share their domains. Built directly rather
    than with dataclasses.replace, which costs ~3x as much per sequence."""
    return SequenceResult(
        sequence=sequence, domains=result.domains,
        top_score=result.top_score, hit_table=result.hit_table,
        unnumbered_domains=result.unnumbered_domains,
    )


def _dedup_batch(batch: list[str]) -> tuple[list[tuple[str, str]], list[int]]:
    """Deduplicate a batch of sequences.

    Returns (unique_pairs, batch_to_unique) where unique_pairs is the list of
    (name, seq) tuples passed to the scanner and batch_to_unique[i] is the
    index in unique_pairs that corresponds to batch[i].
    """
    seen: dict[str, int] = {}
    unique_seqs: list[tuple[str, str]] = []
    batch_to_unique: list[int] = []
    for s in batch:
        idx = seen.get(s)
        if idx is None:
            idx = len(unique_seqs)
            seen[s] = idx
            unique_seqs.append((str(idx), s))
        batch_to_unique.append(idx)
    return unique_seqs, batch_to_unique


def _prepare_run(
    backend: str,
    scheme: str,
    database: str,
    restrict: Iterable[str] | None,
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    species: list[str] | None,
    score_threshold: float | None,
    fill_fwr1: bool,
) -> tuple[_NumberOpts, float]:
    """Resolve a hmmer/nw run's options, load the germline data and issue the
    once-per-process filter warnings. Shared by :func:`number` and
    :func:`_stream_iter`; the igblast backends never reach it."""
    score_threshold = _resolve_score_threshold(score_threshold, backend)
    scheme = _validate_scheme(scheme)
    chains = _resolve_restrict(restrict, scheme)
    _ensure_loaded()
    # `species` filters the HMM/NW profile set as well as germline scoring.
    _maybe_warn_empty_filter(database, species, chains)
    _maybe_warn_no_c_genes(assign_c_gene, species)
    opts = _NumberOpts(
        scheme, chains, assign_germline, assign_d_gene, assign_c_gene, species, fill_fwr1,
    )
    return opts, score_threshold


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
        return _hmm_pool_init, (database, restrict, species_key_prefixes(species))
    return _nw_pool_init, (database, species, restrict)


def number(
    sequences: "list[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> GracerResults:
    """
    Accepts a list of amino-acid sequence strings, or a ``str`` / ``pathlib.Path``
    pointing to a FASTA (.fa/.fasta/.faa/.fna[.gz]), AIRR TSV (.tsv), CSV (.csv), or
    Parquet (.parquet) file. Returns GracerResults, one SequenceResult per
    input sequence in the same order.

    When a path is passed, per-sequence IDs are extracted from the FASTA
    description or the tabular ``id_column`` (falling back to row index) and
    threaded into the returned :class:`GracerResults`, so ``result.to_pandas()``
    populates ``sequence_id`` with them.

    backend selects the alignment engine:
      "hmmer"    – pyhmmer HMMER3 scan (default, supports multi-domain).
      "nw"       – profile Needleman-Wunsch (single domain only).
      "igblastp" – NCBI IgBLAST protein pipeline (AA input; scheme is ignored).
      "igblastn" – NCBI IgBLAST nucleotide pipeline (NT input; scheme is ignored).

    ``species=None`` considers every species present in the loaded database
    for both HMM/NW profile scanning and germline scoring. Pass an explicit
    list (e.g. ``["Homo sapiens"]``) to restrict both — the scan runs only
    against the matching profiles, which is faster for multi-species
    databases and prevents off-species classification.

    ``ncpu`` accepts ``None`` or ``0`` to use all available cores.

    ``score_threshold`` filters domain hits below the given score. HMMER bit-scores
    and NW log2-odds are on different scales, so the default is backend-dependent:
    80 for ``hmmer``, 98 for ``nw`` (equivalent stringency for typical human IG).
    Ignored by igblast backends. Pass an explicit value to override.

    ``fill_fwr1`` (implies ``assign_germline``) gives a domain that starts
    inside IMGT FWR1 (positions 2-26), as reads amplified with FR1 primers do,
    the missing residues from its V call: ``domain_aa_filled`` is the domain
    with them prepended. They are germline residues, not observed ones, so
    numbering, regions and identities leave them out. Where alleles tied for
    the call disagree, the most common residue among them is used and its
    index recorded in ``fwr1_fill_ambiguous``; positions no tied V reference
    reaches are left out and counted in ``fwr1_unfilled``. Ignored by igblast
    backends.

    ``batch_size`` controls how many unique sequences are passed to the scanner at once.
    """
    _validate_backend(backend)

    sequence_ids: list[str] | None = None
    if isinstance(sequences, (str, Path)):
        pairs = list(_stream_id_seq_from_file(
            sequences, sequence_column=sequence_column, id_column=id_column,
        ))
        sequence_ids = [i for i, _ in pairs]
        sequences = [s for _, s in pairs]

    ncpu = _resolve_ncpu(ncpu)

    if backend in ("igblastp", "igblastn"):
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(
            _igblast_runner(backend)(named, species=species,
                                     restrict=_as_chain_set(restrict), ncpu=ncpu),
            sequence_ids=sequence_ids,
        )

    opts, score_threshold = _prepare_run(
        backend, scheme, database, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species, score_threshold, fill_fwr1,
    )
    scheme, restrict = opts.scheme, opts.restrict

    # Global dedup distinguishes number() from stream() (which dedups
    # per batch only). Identical sequences across the full input are scanned once.
    all_named, original_to_unique = _dedup_batch(list(sequences))

    n_unique = len(all_named)
    logging.info(
        "[1/2] Scanning %d unique sequence(s) with HMM (batch_size=%d)...",
        n_unique,
        batch_size,
    )
    _t_hmm = time.perf_counter()
    unique_results: list[SequenceResult] = []
    pre_profiles = _preclass_profiles(backend, database, species, restrict)

    # number() knows the whole input, so it can size the pool to it rather than
    # gating a jump to ncpu; a width of 1 means the serial path below. With a
    # pool, every unique sequence goes out in a single dispatch: number() keeps
    # all results in memory anyway, so batching would only add serial pool.map
    # overhead (stream() still batches, for bounded memory). Chunks are
    # over-subscribed 4× the pool width; see _hmm_pool_batch.
    pool_width = _pool_width(n_unique, ncpu, backend)
    if pool_width <= 1:
        # pyhmmer threads its own scan, so hmmer takes the whole input in one
        # call; the nw kernel is single-threaded and runs batch by batch.
        serial_batch = max(1, n_unique) if backend == "hmmer" else batch_size
        for batch_seqs in _grouper(serial_batch, all_named):
            unique_results.extend(_align_and_number_serial(
                batch_seqs, backend, pre_profiles, ncpu,
                database, score_threshold, opts,
            ))
    else:
        initializer, initargs = _pool_init_for(backend, database, species, restrict)
        with _POOL_CTX.Pool(pool_width, initializer=initializer, initargs=initargs) as pool:
            if backend == "nw":
                with _gc_paused():
                    unique_results = _nw_pool_batch(
                        all_named, pool, pool_width * 4, score_threshold, opts,
                    )()
            else:
                # Pre-classify and queue one slice per worker in turn, rather
                # than classifying every sequence before queueing any: the
                # workers start on the first slice while the parent classifies
                # the rest. Four chunks per slice keeps the over-subscription.
                slice_len = max(1, math.ceil(len(all_named) / pool_width))
                collectors = [
                    _hmm_pool_batch(
                        all_named[i:i + slice_len], pool, ncpu, 4, pre_profiles,
                        database, score_threshold, opts,
                    )
                    for i in range(0, len(all_named), slice_len)
                ]
                with _gc_paused():
                    unique_results = [r for collect in collectors for r in collect()]

    logging.debug("[timing] Total HMM+numbering: %.3fs", time.perf_counter() - _t_hmm)

    if backend == "nw":
        _maybe_notify_nw_truncation(unique_results)
    _maybe_notify_unnumbered(unique_results, scheme)

    # Pooled results were all unpickled in this process; expanding them to
    # input order allocates as much again, so it gets the same GC guard.
    with _gc_paused() if pool_width > 1 else contextlib.nullcontext():
        return GracerResults([
            _for_input(unique_results[unique_idx], s)
            for s, unique_idx in zip(sequences, original_to_unique)
        ], sequence_ids=sequence_ids)


def stream(
    input: "Iterable[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
) -> Iterator[SequenceResult]:
    """
    Generator variant of :func:`number`. Yields one SequenceResult per input
    sequence in order, processing in batches of ``batch_size``.

    ``input`` may be:
      - an iterable of amino-acid sequence strings (list, generator,
        pandas Series, etc.), or
      - a ``str`` / ``pathlib.Path`` pointing to a FASTA (.fa/.fasta/.faa/.fna,
        optionally .gz), AIRR TSV (.tsv), CSV (.csv), or Parquet (.parquet)
        file. Tabular inputs must contain a ``sequence_column`` column
        (default ``sequence_aa``). FASTA is streamed record-by-record;
        tabular formats are loaded via pandas then iterated.

    Peak memory is O(``batch_size``) for FASTA and iterable inputs. Tabular
    inputs are limited by pandas' whole-file read.

    Trade-off vs :func:`number`: deduplication is per-batch only. Identical
    sequences that land in different batches are each scanned independently.
    Sequence IDs are not tracked — use :func:`stream_with_ids` if you need
    ``(id, result)`` pairs (e.g. to preserve FASTA record IDs).

    See :func:`number` for full parameter semantics.
    """
    _validate_backend(backend)
    if isinstance(input, (str, Path)):
        sequences: Iterable[str] = _stream_sequences_from_file(
            input, sequence_column=sequence_column
        )
    else:
        sequences = input
    return _stream_iter(
        sequences,
        ncpu=ncpu,
        scheme=scheme,
        database=database,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        fill_fwr1=fill_fwr1,
        species=species,
        score_threshold=score_threshold,
        batch_size=batch_size,
        backend=backend,
        # A path can be counted before the walk starts, which lets the pool be
        # sized once rather than ramped. An iterable or generator cannot, and
        # falls back to the ramp.
        _total_hint=_count_input_sequences(input),
    )


def _stream_iter(
    sequences: "Iterable[str] | Iterable[tuple[str, str]]",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    _emit_rows: tuple[bool, str] | None = None,
    _pool_holder: dict[str, Any] | None = None,
    _total_hint: int | None = None,
) -> Iterator[Any]:
    """Internal streaming implementation. Callers should use :func:`stream`.

    Two private modes serve :func:`annotate`: with ``_emit_rows`` set (to
    ``(annotate_regions, call_id)``) ``sequences`` must yield ``(id, sequence)``
    pairs and the generator yields one :class:`_RowBatch` per batch — AIRR
    rows built inside the pool workers — instead of SequenceResults. With
    ``_pool_holder`` given, any Pool this generator spawns is stored under
    ``"pool"`` and left running for the caller to reuse (for formatting the
    output parts) and terminate.
    """
    ncpu = _resolve_ncpu(ncpu)

    # The igblast backends never see the (id, sequence) rows mode — annotate()
    # routes only hmmer/nw there — so they take plain sequences.
    if backend in ("igblastp", "igblastn"):
        run_igblast = _igblast_runner(backend)
        chains = _as_chain_set(restrict)
        for ig_batch in _grouper(batch_size, sequences):
            named = [(str(i), str(s)) for i, s in enumerate(ig_batch)]
            yield from run_igblast(named, species=species, restrict=chains, ncpu=ncpu)
        return

    opts, score_threshold = _prepare_run(
        backend, scheme, database, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species, score_threshold, fill_fwr1,
    )
    scheme, restrict = opts.scheme, opts.restrict

    def _unpack(items: list[Any]) -> tuple[list[str] | None, list[str]]:
        """Rows mode carries (id, seq) pairs; the result mode plain sequences."""
        if _emit_rows is None:
            return None, items
        return [i for i, _ in items], [s for _, s in items]

    def _finish(
        unique_out: Any, batch: list[str], batch_to_unique: list[int], ids: list[str] | None,
    ) -> Iterator[Any]:
        """Expand one batch's unique results back to input order."""
        if _emit_rows is None:
            if backend == "nw":
                _maybe_notify_nw_truncation(unique_out)
            _maybe_notify_unnumbered(unique_out, scheme)
            for s, unique_idx in zip(batch, batch_to_unique):
                yield _for_input(unique_out[unique_idx], s)
        else:
            assert ids is not None
            rb = _row_batch(unique_out, ids, batch_to_unique)
            _notify_nw_truncation(rb.nw_truncation_msg)
            _notify_unnumbered(rb.unnumbered, scheme)
            yield rb

    pre_profiles = _preclass_profiles(backend, database, species, restrict)

    def _pool_dispatch(
        unique_seqs: list[tuple[str, str]], pool: _GrowingPool,
    ) -> Callable[[], Any]:
        if backend == "hmmer":
            # One chunk per ncpu here, where number() over-subscribes; see
            # _hmm_pool_batch for why the policy differs.
            return _hmm_pool_batch(
                unique_seqs, pool, ncpu, ncpu, pre_profiles,
                database, score_threshold, opts, _emit_rows,
            )
        return _nw_pool_batch(
            unique_seqs, pool, ncpu * 4,
            score_threshold, opts, _emit_rows,
        )

    gate = _POOL_THRESHOLD_HMMER_STREAM if backend == "hmmer" else _POOL_THRESHOLD_PROFILE_STREAM
    # A counted input that justifies a pool gets it before the first batch.
    # Waiting for the cumulative gate ran the first one or two batches on a
    # single core (2,000 sequences on hmmer, 4,000 on nw) with the total
    # already known. The count includes duplicates, as the width always has.
    spawn_now = _total_hint is not None and _pool_width(_total_hint, ncpu, backend) > 1
    # pyhmmer threads its own scan on the main process; the nw kernel call is
    # single-threaded, so the serial nw path always runs at ncpu=1.
    serial_ncpu = ncpu if backend == "hmmer" else 1
    pool: _GrowingPool | None = None
    keep = False
    seen_unique = 0
    # One pooled batch stays queued while the previous one is collected and
    # yielded, so reading, pre-classifying and dedup of the next batch, and
    # whatever the consumer does with this one (the writer's spill), overlap
    # the workers' compute instead of idling them. Batches still come out in
    # input order.
    pending: tuple[Callable[[], Any], list[str], list[int], list[str] | None] | None = None
    try:
        for items in _grouper(batch_size, sequences):
            ids, batch = _unpack(items)
            unique_seqs, batch_to_unique = _dedup_batch(batch)
            seen_unique += len(unique_seqs)
            if pool is None and ncpu > 1 and (spawn_now or seen_unique >= gate):
                # Spawned lazily once the cumulative unique count crosses the
                # backend's gate (or up front for a counted input), sized from
                # _total_hint when known and grown with the stream when not;
                # see _POOL_THRESHOLD_*.
                pool = _GrowingPool(
                    _POOL_CTX, _pool_width(_total_hint or seen_unique, ncpu, backend),
                    *_pool_init_for(backend, database, species, restrict),
                )
                if _pool_holder is not None:
                    # Hand the pool to the caller instead of terminating it on exit.
                    _pool_holder["pool"] = pool
                    keep = True
            elif pool is not None and _total_hint is None:
                _grow_stream_pool(pool, seen_unique, ncpu, backend)
            if pool is not None:
                queued = (_pool_dispatch(unique_seqs, pool), batch, batch_to_unique, ids)
                if pending is not None:
                    collect, p_batch, p_to_unique, p_ids = pending
                    yield from _finish(collect(), p_batch, p_to_unique, p_ids)
                pending = queued
                continue
            # The pool, once spawned, is never dropped, so nothing is ever
            # pending on the serial path.
            results = _align_and_number_serial(
                unique_seqs, backend, pre_profiles, serial_ncpu,
                database, score_threshold, opts,
            )
            unique_out = (
                results if _emit_rows is None
                else _rows_from_results(results, _emit_rows, backend == "nw")
            )
            yield from _finish(unique_out, batch, batch_to_unique, ids)
        if pending is not None:
            collect, p_batch, p_to_unique, p_ids = pending
            yield from _finish(collect(), p_batch, p_to_unique, p_ids)
    finally:
        # Generators can be abandoned mid-iteration; terminate() matches what
        # `with Pool(...)` would have done on exit. When the pool was handed
        # to a holder, its owner terminates it instead.
        if pool is not None and not keep:
            pool.terminate()
            pool.join()


def number_dataframe(
    df: Any,
    sequence_column: str = "sequence_aa",
    annotate_regions: bool = False,
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
) -> Any:
    """Number a pandas DataFrame and return a new DataFrame with the
    original columns joined to gracer's AIRR-style output columns.

    ``df`` must contain a column named ``sequence_column`` (default
    ``sequence_aa``) with amino-acid sequence strings. Rows are duplicated
    when a sequence yields multiple domains (relevant to the ``hmmer``
    backend); sequences with no domain hits produce one row with
    ``annotated=False``.

    Column name collisions between the input DataFrame and gracer's output
    are resolved by keeping the input value and dropping the duplicate.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    if sequence_column not in df.columns:
        raise ValueError(f"DataFrame must have a {sequence_column!r} column.")

    input_df = df.reset_index(drop=True).copy()
    _row_key = "__gracer_row_idx__"
    input_df[_row_key] = range(len(input_df))

    results = list(
        stream(
            input_df[sequence_column],
            ncpu=ncpu,
            scheme=scheme,
            database=database,
            restrict=restrict,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            fill_fwr1=fill_fwr1,
            species=species,
            score_threshold=score_threshold,
            batch_size=batch_size,
            backend=backend,
        )
    )
    annotated = to_dataframe(
        results,
        seq_ids=list(range(len(input_df))),
        annotate_regions=annotate_regions,
    )
    annotated = annotated.rename(columns={"sequence_id": _row_key})

    input_cols = set(input_df.columns)
    dupes = [c for c in annotated.columns if c in input_cols and c != _row_key]
    if dupes:
        annotated = annotated.drop(columns=dupes)

    merged = input_df.merge(annotated, on=_row_key, how="left")
    return merged.drop(columns=[_row_key])


def stream_with_ids(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> Iterator[tuple[str, SequenceResult]]:
    """Streaming variant of :func:`stream` that also yields per-sequence
    IDs, so results can be written to AIRR output without buffering an ID list
    up front.

    ``input`` accepts the same shapes as :func:`stream`, plus an iterable of
    ``(id, sequence)`` tuples. IDs come from:

    - FASTA: first whitespace-separated token of the record description.
    - Tabular: ``id_column`` value if present, else a 0-based row index.
    - Iterable of str: 0-based enumeration index.
    - Iterable of ``(id, seq)`` tuples: passed through unchanged.

    Peak memory remains O(``batch_size``) — IDs travel through a bounded
    in-memory queue matched to the streaming batch.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    from collections import deque

    id_seq_iter = _iter_id_seq_pairs(input, sequence_column, id_column)
    id_queue: deque[str] = deque()

    def _seq_gen() -> Iterator[str]:
        for id_, seq in id_seq_iter:
            id_queue.append(id_)
            yield seq

    for result in stream(
        _seq_gen(),
        ncpu=ncpu,
        scheme=scheme,
        database=database,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        fill_fwr1=fill_fwr1,
        species=species,
        score_threshold=score_threshold,
        batch_size=batch_size,
        backend=backend,
    ):
        yield id_queue.popleft(), result


# Ticks per batch: the hmmer/nw path hands the writer whole _RowBatch objects,
# so batch_size (default 2_000) is the natural granularity.
def _tick_batches(
    batches: "Iterator[_RowBatch]", progress: "Callable[[int], None]",
) -> "Iterator[_RowBatch]":
    for batch in batches:
        yield batch
        progress(batch.n_sequences)


# Ticks in fixed chunks so the callback overhead stays negligible on the
# per-result igblast path.
_PROGRESS_TICK = 500


def _tick_results(
    labelled: "Iterator[tuple[str, SequenceResult]]", progress: "Callable[[int], None]",
) -> "Iterator[tuple[str, SequenceResult]]":
    pending = 0
    for pair in labelled:
        yield pair
        pending += 1
        if pending >= _PROGRESS_TICK:
            progress(pending)
            pending = 0
    if pending:
        progress(pending)


def annotate(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    outfile: str,
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
    annotate_regions: bool = False,
    progress: "Callable[[int], None] | None" = None,
) -> None:
    """End-to-end file-in-file-out: reads ``input`` (FASTA/CSV/TSV/Parquet
    path, iterable of sequences, or iterable of ``(id, seq)`` tuples), streams
    through gracer, and writes AIRR-format ``outfile``.

    Output format is inferred from ``outfile``'s suffix:
    ``.tsv[.gz]`` → TSV, ``.csv[.gz]`` → CSV, ``.parquet`` → Parquet.
    Pass ``"-"`` to write TSV to stdout.

    Peak memory is O(``batch_size``) both for input reading and for gracer's
    compute; the writer's spilled row parts add O(50k) rows.

    ``progress``, if given, is called with the number of input sequences
    finished since the last call — once per batch on the hmmer/nw path, in
    fixed ticks on the igblast path. This is what lets the CLI show a progress
    display without rebuilding the pipeline.

    See :func:`number` for shared parameter semantics (``backend``, ``species``,
    ``score_threshold``, ``ncpu``, ``batch_size``, etc.).
    """
    fmt = _infer_output_format(outfile)

    if backend in ("hmmer", "nw"):
        # Rows are built inside the pool workers and only bookkeeping, a
        # pickle spill and the final (pooled) formatting run on the main
        # process; see output.write_row_batches. Output is byte-identical to
        # the SequenceResult path below, which igblast still uses.
        pool_holder: dict[str, Any] = {}
        batches = _stream_iter(
            _iter_id_seq_pairs(input, sequence_column, id_column),
            ncpu=ncpu,
            scheme=scheme,
            database=database,
            restrict=restrict,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            fill_fwr1=fill_fwr1,
            species=species,
            score_threshold=score_threshold,
            batch_size=batch_size,
            backend=backend,
            _emit_rows=(annotate_regions, uuid4().hex),
            _total_hint=_count_input_sequences(input),
            _pool_holder=pool_holder,
        )
        if progress is not None:
            batches = _tick_batches(batches, progress)
        try:
            write_row_batches(
                batches, outfile, fmt,
                annotate_regions=annotate_regions, pool_holder=pool_holder,
            )
        finally:
            pool = pool_holder.get("pool")
            if pool is not None:
                pool.terminate()
                pool.join()
        return

    writer = {
        "tsv": airr_tsv_output,
        "csv": airr_csv_output,
        "parquet": airr_parquet_output,
    }[fmt]

    labelled = stream_with_ids(
        input,
        ncpu=ncpu,
        scheme=scheme,
        database=database,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        fill_fwr1=fill_fwr1,
        species=species,
        score_threshold=score_threshold,
        batch_size=batch_size,
        backend=backend,
        sequence_column=sequence_column,
        id_column=id_column,
    )
    if progress is not None:
        labelled = _tick_results(labelled, progress)
    writer(labelled, outfile, annotate_regions=annotate_regions)
