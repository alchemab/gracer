import logging
import math
import os
import sys
import time
from collections import defaultdict
from itertools import chain as _chain
from itertools import islice
import multiprocessing
from uuid import uuid4
from multiprocessing import Pool
from multiprocessing.pool import Pool as MPPool
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

_POOL_CTX = multiprocessing.get_context("spawn")

from .exceptions import SchemeError
from .io import (
    _infer_output_format,
    _iter_id_seq_pairs,
    _stream_id_seq_from_file,
    _stream_sequences_from_file,
)
from .annotation.germline import IMGT_N_STATES  # noqa: F401 — re-exported for callers
from .annotation.germline import all_germlines  # noqa: F401 — re-exported; cli imports via runner
from .annotation.germline import _batch_germline_assignment, _DomainSpec, _ensure_loaded
from .annotation.germline import all_species as all_species  # noqa: F401 — re-exported; cli imports via runner
from .build_database import label_to_key
from .loci import ALL_CHAINS, IG_CHAINS, LOCUS_TO_CHAIN  # noqa: F401 — LOCUS_TO_CHAIN re-exported for cli
from .numbering import StateVector
from .numbering.compact import _CompactNumbering
from .numbering.hmm import HMM_path, _get_hmms, run_hmmer  # noqa: F401 — re-exported
# Numba-free: safe to import eagerly. The three names that do need numba
# (predict_chain_types, _process_sequence, run_profile_nw) are imported inside
# the functions that call them, so a process that never touches an NW kernel
# never pays numba's ~44 MB. hmmer pool workers are exactly that case —
# pre-classification runs in the parent — which saves ~395 MB at ncpu=10.
from .numbering.profiles import (
    CHAIN_BUCKETS,
    NW_TRUNCATION_FLANK_RESIDUES,
    Profile,
    _get_profiles,
    bucket_profiles,
    get_filtered_profiles,
)
from .models import DomainResult, GracerResults, SequenceResult  # noqa: F401 — re-exported
from .annotation.output import airr_csv_output as airr_csv_output  # noqa: F401 — re-exported for cli
from .annotation.output import airr_parquet_output as airr_parquet_output  # noqa: F401 — re-exported for cli
from .annotation.output import airr_tsv_output as airr_tsv_output  # noqa: F401 — re-exported for __init__ and cli
from .annotation.output import to_dataframe as to_dataframe
from .annotation.output import (
    _RowBatch,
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
    [StateVector, str, str | None],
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

chain_type_to_class = {
    "H": "H",
    "K": "L",
    "L": "L",
    "A": "A",
    "B": "B",
    "G": "G",
    "D": "D",
}

_scheme_dispatch: dict[tuple[str, str | None], _NumberFn] = {
    ("imgt", None): lambda sv, seq, ct: number_imgt(sv, seq),
    ("chothia", "H"): lambda sv, seq, ct: number_chothia_heavy(sv, seq),
    ("chothia", "K"): lambda sv, seq, ct: number_chothia_light(sv, seq),
    ("chothia", "L"): lambda sv, seq, ct: number_chothia_light(sv, seq),
    ("chothia_legacy", "H"): lambda sv, seq, ct: number_chothia_heavy(sv, seq),
    ("chothia_legacy", "K"): lambda sv, seq, ct: number_chothia_light(sv, seq),
    ("chothia_legacy", "L"): lambda sv, seq, ct: number_chothia_light(sv, seq),
    ("kabat", "H"): lambda sv, seq, ct: number_kabat_heavy(sv, seq),
    ("kabat", "K"): lambda sv, seq, ct: number_kabat_light(sv, seq),
    ("kabat", "L"): lambda sv, seq, ct: number_kabat_light(sv, seq),
    ("martin", "H"): lambda sv, seq, ct: number_martin_heavy(sv, seq),
    ("martin", "K"): lambda sv, seq, ct: number_martin_light(sv, seq),
    ("martin", "L"): lambda sv, seq, ct: number_martin_light(sv, seq),
    ("aho", None): lambda sv, seq, ct: number_aho(sv, seq, ct),
}


class HMMscanError(Exception):
    def __init__(self, message: str) -> None:
        super(HMMscanError, self).__init__(message)


_T = TypeVar("_T")


# ── Pool sizing ──────────────────────────────────────────────────────────────
# A worker is not free: ~96 MB resident for `hmmer` and ~127 MB for `nw` (the
# NW kernel JIT-compiles per worker), almost all of it interpreter, numba and
# numpy rather than gracer data — the germline database, HMMs and NW profiles
# together are ~1.5 MB. Ten workers therefore cost ~1 GB before any sequence is
# aligned, and that cost is flat in input size.
#
# Speed, by contrast, saturates early on small inputs. Measured on OAS heavy,
# 10-core M-series, restrict={"H"}, as (wall time / extra tree RSS):
#
#     N        1 worker        2            4            10
#     1 000    0.30s  36MB     0.45s 237MB  0.41s 411MB  0.48s  960MB
#     5 000    1.58s  61MB     1.06s 293MB  0.74s 490MB  0.64s 1089MB
#    10 000    3.27s  55MB     1.83s 347MB  1.15s 534MB  0.86s 1167MB
#    50 000   15.92s  95MB     7.91s 483MB  4.44s 708MB  2.63s 1495MB
#
# So at 1k sequences a full pool was *slower* than running serially and cost
# ~1 GB extra, and at 5k the last six workers bought 0.10s for 599 MB.
# _pool_width therefore scales the worker count with the input instead of
# jumping straight to ncpu, and returns 1 (meaning "no pool") below the point
# where a second worker pays for itself.
#
# The divisors are set from the table above: one worker per 1,250 sequences for
# `hmmer`, per 2,500 for `nw` (its workers cost more and its serial path is
# faster, so it needs more work to justify one). Both reach full width well
# before the sizes where throughput matters — 12.5k and 25k respectively.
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
        if len(self._segments) == 1:
            return list(self._segments[0][0].map(fn, args))
        parts = self._split(list(args))
        handles = [
            pool.map_async(fn, part)
            for (pool, _), part in zip(self._segments, parts) if part
        ]
        out: list[Any] = []
        for h in handles:
            out.extend(h.get())
        self._warming.clear()
        return out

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


# stream() never learns the total — that is the streaming contract — so it
# cannot size the pool from the input the way number() does. It spawns lazily
# once it has *seen* enough work to justify a pool, counting cumulatively
# across batches because the spawn is paid once per call and amortises over
# every batch after it.
#
# The gates are where a pool first beats the serial path: ~2.5k for `hmmer`
# (0.48s vs 0.63s at 2k) and ~5k for `nw`, whose pool is still a net loss at 2k
# (0.66s vs 0.38s serial). The previous values of 1_000 and 2_000 sat below
# their own break-even, so a stream of that size paid ~1 GB to run *slower*.
#
# Width is then the same _pool_width() rule number() uses, applied to the count
# seen so far and re-applied as the stream goes on: a _GrowingPool adds workers
# instead of being stuck at the width the first few batches suggested. Spawning
# at full width on the gate crossing used to put a cliff in the memory curve —
# 12 MB at 2,000 hmmer sequences against 1,128 MB at 2,500, ten workers doing
# two workers' work. Growth is staged at doublings rather than on every
# increment so a stream crossing the gate pays a handful of spawns, not one per
# batch; see docs/performance.md.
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
        if suffix in (".fa", ".fasta", ".fna", ".faa"):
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

# Bucket definitions live in numbering.profile_nw and are shared with the
# pre-classifier (see CHAIN_BUCKETS there); this module only consumes them.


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


def _notify_nw_truncation(message: str) -> None:
    global _nw_truncation_notified
    if _nw_truncation_notified:
        return
    _nw_truncation_notified = True
    print(message, file=sys.stderr, flush=True)


def _maybe_notify_nw_truncation(results: list[SequenceResult]) -> None:
    if _nw_truncation_notified:
        return
    message = _nw_truncation_message(results)
    if message:
        _notify_nw_truncation(message)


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
# The old parallel HMMer path ran the scan on the main thread and shipped
# alignments to workers for numbering. Alignment tuples pickle at ~1.6 KB/seq,
# and main-process pickle/unpickle capped Pool(N) speedup at ~2.3x on 10 cores.
# Mirroring the NW pattern — each worker does both scan and number on its own
# chunk — eliminates that IPC; only the SequenceResult return still crosses.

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


def _effective_hmm_restrict(pred: str | None, user: frozenset[str]) -> frozenset[str]:
    """Narrow ``user`` restrict to the pre-classifier's winning bucket. Falls
    back to ``user`` unchanged when the prediction is None (unclassifiable or
    multi-bucket) or when the bucket intersects nothing in ``user``. Mirrors
    the narrowing done inside ``_hmmer_scan_batch``."""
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

# (rows per unique sequence, new layouts, present meta columns, nw truncation message)
_RowOutput = tuple[
    list[list[dict[str, Any]]],
    list[tuple[tuple[bytes, bytes, bytes], list[tuple[int, str, bool]]]],
    set[str], "str | None",
]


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
    once."""
    annotate_regions, call_id = emit_rows
    seen = _layouts_seen_for(call_id)
    rows_per_unique: list[list[dict[str, Any]]] = []
    layouts: list[tuple[tuple[bytes, bytes, bytes], list[tuple[int, str, bool]]]] = []
    flat: list[dict[str, Any]] = []
    for res in results:
        rows: list[dict[str, Any]] = []
        for row, numbering in _build_result_rows(res, "", annotate_regions):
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
    return rows_per_unique, layouts, present, msg


def _combine_row_outputs(outputs: list[_RowOutput]) -> _RowOutput:
    rows_per_unique: list[list[dict[str, Any]]] = []
    layouts: list[tuple[tuple[bytes, bytes, bytes], list[tuple[int, str, bool]]]] = []
    present: set[str] = set()
    msg: str | None = None
    for r, l, p, m in outputs:
        rows_per_unique.extend(r)
        layouts.extend(l)
        present |= p
        msg = msg or m
    return rows_per_unique, layouts, present, msg


def _row_batch(
    out: _RowOutput, ids: list[str], batch_to_unique: list[int],
) -> _RowBatch:
    """Assign sequence IDs and expand per-batch duplicates, in input order."""
    rows_per_unique, layouts, present, msg = out
    used = [False] * len(rows_per_unique)
    rows: list[dict[str, Any]] = []
    for seq_id, u in zip(ids, batch_to_unique):
        rows_u = rows_per_unique[u]
        if used[u]:
            rows_u = [dict(r) for r in rows_u]
        else:
            used[u] = True
        for r in rows_u:
            r["sequence_id"] = seq_id
        rows.extend(rows_u)
    return _RowBatch(rows, layouts, present, msg, len(ids))


def _hmm_align_and_number_worker(args: tuple[Any, ...]) -> Any:
    """Combined worker: HMM scan (grouped by pre-classification prediction, if
    supplied) then numbering on the chunk, all in-process. Returns
    list[SequenceResult], or the AIRR-row output when ``emit_rows`` (the
    optional 12th element: annotate_regions flag) is not None."""
    (
        chunk_seqs, chunk_preds, database, score_threshold, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species, hmmer_species,
    ) = args[:11]
    emit_rows = args[11] if len(args) > 11 else None
    user_frozen = frozenset(restrict)

    if any(p is not None for p in chunk_preds):
        groups: dict[frozenset[str], list[tuple[int, tuple[str, str]]]] = defaultdict(list)
        for i, (pred, named_seq) in enumerate(zip(chunk_preds, chunk_seqs)):
            groups[_effective_hmm_restrict(pred, user_frozen)].append((i, named_seq))
        alignments: list[Any] = [None] * len(chunk_seqs)
        for eff_restrict, members in groups.items():
            group_seqs = [ns for _, ns in members]
            group_alns = run_hmmer(
                group_seqs, hmm_database=database, ncpu=1,
                score_threshold=score_threshold,
                hmmer_species=hmmer_species, restrict=eff_restrict,
            )
            for (orig_idx, _), aln in zip(members, group_alns):
                alignments[orig_idx] = aln
    else:
        alignments = run_hmmer(
            list(chunk_seqs), hmm_database=database, ncpu=1,
            score_threshold=score_threshold,
            hmmer_species=hmmer_species, restrict=user_frozen,
        )

    results = number_sequences_from_alignment(
        chunk_seqs, alignments, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    )
    if emit_rows is not None:
        return _rows_from_results(results, emit_rows)
    return results


def _hmm_pool_batch(
    batch_seqs: list[tuple[str, str]],
    pool: Any,
    ncpu: int,
    n_chunks: int,
    pre_profiles: list[Profile] | None,
    needs_preclass: bool,
    database: str,
    score_threshold: float,
    scheme: str,
    restrict: frozenset[str] | set[str],
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    species: list[str] | None,
    hmmer_species: list[str] | None,
    emit_rows: tuple[bool, str] | None = None,
) -> Any:
    """Dispatch one batch through the combined-worker HMMer path. Runs
    pre-classification on the main thread (needed only when user restrict spans
    H+KL), then fans (chunk_seqs, chunk_preds) out to workers. Returns
    list[SequenceResult], or a combined _RowOutput when ``emit_rows`` is set.

    ``ncpu`` sizes the pre-classification scan; ``n_chunks`` is how many pieces
    the batch is cut into for ``pool.map``. They are separate because callers
    disagree on the second: :func:`number` over-subscribes (4× the pool width)
    so dynamic work-stealing masks per-chunk variance from long CDR3s, while
    the streaming path asks for one chunk per ``ncpu``. Whether the streaming
    path should over-subscribe too is an open question — it needs an A/B, not
    an assumption, so the policy stays at the call sites.
    """
    if needs_preclass:
        # Imported here, not at module scope: this pulls numba (~44 MB),
        # which nothing else on the hmmer path needs.
        from .numbering.profile_nw import predict_chain_types

        assert pre_profiles is not None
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
            database, score_threshold, scheme, restrict,
            assign_germline, assign_d_gene, assign_c_gene, species,
            hmmer_species, emit_rows,
        )
        for i in range(0, len(batch_seqs), chunksize)
    ]
    outputs = pool.map(_hmm_align_and_number_worker, chunk_args)
    if emit_rows is not None:
        return _combine_row_outputs(outputs)
    return list(_chain.from_iterable(outputs))


# Worker-local sp_profiles cache, set once per worker via Pool initializer so
# it isn't pickled into every pool.map call (see _nw_shared_worker). The
# bucket grouping for per-sequence narrowing is derived once alongside it.
_WORKER_SP_PROFILES: list[Profile] | None = None
_WORKER_NW_BUCKETS: dict[str, list[Profile]] | None = None


def _nw_pool_init(sp_profiles: list[Profile]) -> None:
    global _WORKER_SP_PROFILES, _WORKER_NW_BUCKETS
    _WORKER_SP_PROFILES = sp_profiles
    _WORKER_NW_BUCKETS = bucket_profiles(sp_profiles)


def _nw_shared_worker(args: tuple[Any, ...]) -> Any:
    """profile-NW worker that reads sp_profiles from the worker-init global.

    Avoids re-pickling sp_profiles into every pool.map call; the initializer
    broadcasts the profiles once at Pool spawn time. Returns
    list[SequenceResult], or the AIRR-row output when ``emit_rows`` (the
    optional 9th element: annotate_regions flag) is not None.
    """
    # Imported here, not at module scope: this pulls numba (~44 MB).
    from .numbering.profile_nw import _process_sequence

    (
        chunk_seqs, score_threshold, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    ) = args[:8]
    emit_rows = args[8] if len(args) > 8 else None
    sp_profiles = _WORKER_SP_PROFILES
    assert sp_profiles is not None, "_nw_pool_init must set _WORKER_SP_PROFILES"
    alignments = [
        _process_sequence(seq, sp_profiles, score_threshold, _WORKER_NW_BUCKETS)
        for _, seq in chunk_seqs
    ]
    results = number_sequences_from_alignment(
        chunk_seqs, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species
    )
    if emit_rows is not None:
        return _rows_from_results(results, emit_rows, check_nw_truncation=True)
    return results


def _hmmer_scan_batch(
    batch_seqs: list[tuple[str, str]],
    pre_profiles: list[Profile],
    ncpu: int,
    database: str,
    score_threshold: float,
    hmmer_species: list[str] | None,
    user_restrict: frozenset[str] | set[str],
) -> list[Any]:
    """HMMER scan with score-only NW pre-classification to restrict profiles.

    Groups sequences by predicted chain-class bucket (keys of
    :data:`CHAIN_BUCKETS` — currently 'H', 'KL', 'TR' — or None) and runs a
    separate pyhmmer scan per group with a narrowed profile set, then reassembles
    results in input order. Sequences whose classification is uncertain
    (non-antibody, low score, or more than one bucket above threshold) fall
    back to user_restrict unchanged — identical behaviour to no pre-
    classification. HMMER multi-domain detection is fully preserved.
    """
    user_frozen = frozenset(user_restrict)

    # Only pre-classify when the user restrict spans more than one bucket.
    # If it is already inside a single bucket (e.g. restrict={'H'} or
    # restrict={'A','B'}), the classification step would add NW overhead
    # without reducing the HMMER search space, so skip it.
    active_buckets = sum(1 for b in CHAIN_BUCKETS.values() if user_frozen & b)
    if active_buckets < 2:
        return run_hmmer(
            batch_seqs,
            hmm_database=database,
            ncpu=ncpu,
            score_threshold=score_threshold,
            hmmer_species=hmmer_species,
            restrict=user_restrict,
        )

    # Imported here, not at module scope: this pulls numba (~44 MB). Only the
    # multi-bucket path above reaches it; a single-bucket restrict returns
    # before this line and never loads numba at all.
    from .numbering.profile_nw import predict_chain_types

    raw_seqs = [seq for _, seq in batch_seqs]
    predictions = predict_chain_types(raw_seqs, pre_profiles, ncpu)

    groups: dict[frozenset[str], list[tuple[int, tuple[str, str]]]] = defaultdict(list)
    for idx, (pred, named_seq) in enumerate(zip(predictions, batch_seqs)):
        groups[_effective_hmm_restrict(pred, user_frozen)].append((idx, named_seq))

    alignments: list[Any] = [None] * len(batch_seqs)
    for eff_restrict, members in groups.items():
        group_seqs = [ns for _, ns in members]
        group_alns = run_hmmer(
            group_seqs,
            hmm_database=database,
            ncpu=ncpu,
            score_threshold=score_threshold,
            hmmer_species=hmmer_species,
            restrict=eff_restrict,
        )
        for (orig_idx, _), aln in zip(members, group_alns):
            alignments[orig_idx] = aln
    return alignments


def _align_and_number_serial(
    batch_seqs: list[tuple[str, str]],
    backend: str,
    pre_profiles: list[Profile] | None,
    ncpu: int,
    database: str,
    score_threshold: float,
    scheme: str,
    restrict: frozenset[str] | set[str],
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    species: list[str] | None,
    hmmer_species: list[str] | None,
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
            score_threshold, hmmer_species, restrict,
        )
    else:
        # Imported here, not at module scope: this pulls numba (~44 MB).
        from .numbering.profile_nw import run_profile_nw
        alignments = run_profile_nw(
            batch_seqs, ncpu=1, hmm_database=database,
            score_threshold=score_threshold,
            hmmer_species=hmmer_species, restrict=restrict,
        )
    return number_sequences_from_alignment(
        batch_seqs, alignments, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    )


def _number_sequence_from_alignment(
    state_vector: StateVector,
    sequence: str,
    scheme: str = "imgt",
    chain_type: str | None = None,
) -> tuple[_Numbering, int | None, int | None]:
    """
    Given you have an alignment. Give back the numbering

    @param state_vector: List of states from the hmm. Effectively these are imgt columns but CDR3 has not been redone.
    @param sequence: The original sequence string or list.
    @param scheme: The numbering scheme to apply
    @param chain_type: The type of chain to apply numbering for. Some schemes do not require this (IMGT). Others (e.g. Chothia) do.

    @return: A list of numbering identifier / amino acids tuples over the domain that has been numbered. The indices of the start (inclusive) and end point (exclusive) in the sequence for the numbering
    """
    scheme = scheme.lower()

    # Schemes that don't depend on chain_type use a None key
    lookup_key = (scheme, None if scheme in ("imgt", "aho") else chain_type)
    fn = _scheme_dispatch.get(lookup_key)
    if fn is None:
        raise SchemeError(
            f"Unimplemented numbering scheme {scheme!r} for chain {chain_type!r}"
        )
    return fn(state_vector, sequence, chain_type)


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

    Only shark VNAR is restricted: it has a deleted CDR2 and a non-canonical
    framework, so Chothia/Kabat/Martin positions are undefined for it and
    :func:`number` hard-fails on such a hit. Callers that know the species up
    front (the CLI does, from --restrict-species) can check first and give a
    better error than a mid-run exception.
    """
    return not (species in _VNAR_SPECIES_LABELS and scheme.lower() not in _TCR_CAPABLE_SCHEMES)


def _resolve_restrict(
    restrict: "frozenset[str] | set[str] | None", scheme: str,
) -> "frozenset[str] | set[str]":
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
    if restrict is not None:
        return restrict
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
) -> list[SequenceResult]:
    """
    Apply a numbering scheme to sequences already aligned by run_hmmer.
    Returns list[SequenceResult].
    """
    results: list[SequenceResult] = []
    # (result_idx, domain_idx, state_vector, seq, chain_type, cdr3_aa, c_tail_aa, sp_hint)
    pending_germline: list[tuple[int, int, StateVector, str, str, str, str, str | None]] = []
    # IMGT builds the compact store directly from the region lists; the other
    # schemes go through the list-of-tuples form and are packed afterwards.
    imgt_direct = scheme.lower() == "imgt"

    for (name, seq), (hit_table, state_vectors, details_list, top_score) in zip(
        sequences, alignments
    ):
        domains = []
        for state_vector, details in zip(state_vectors, details_list):
            details["scheme"] = scheme

            if state_vector and details["chain_type"] in restrict:
                if (
                    scheme != "imgt"
                    and details.get("species") in _VNAR_SPECIES_LABELS
                ):
                    raise SchemeError(
                        f"Shark VNAR domain (top HMM hit: "
                        f"{details['species']!r}) can only be numbered with the "
                        f"IMGT scheme; requested {scheme!r}. VNAR has a deleted "
                        "CDR2 and non-canonical framework, so Chothia/Kabat/"
                        "Martin/AHo positions are undefined for it. Re-run with "
                        "-s imgt, or filter shark sequences out of the input."
                    )
                try:
                    ct = details["chain_type"]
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

                    domains.append(
                        DomainResult(
                            numbering=numbering,
                            start=start,
                            end=end,
                            chain_type=details["chain_type"],
                            species=details["species"],
                            scheme=scheme,
                            evalue=details["evalue"],
                            bitscore=details["bitscore"],
                            top_score=top_score,
                            germlines={},
                        )
                    )
                    if assign_germline:
                        domain = domains[-1]
                        cdr3 = domain.cdr3_aa or ""
                        c_tail = seq[end + 1:] if end is not None else ""
                        pending_germline.append(
                            (
                                len(results),
                                len(domains) - 1,
                                state_vector,
                                seq,
                                details["chain_type"],
                                cdr3,
                                c_tail,
                                details["species"],
                            )
                        )
                except Exception:
                    raise

        results.append(
            SequenceResult(
                sequence=seq,
                domains=domains,
                top_score=top_score,
                hit_table=hit_table,
            )
        )

    # Phase 2: batch germline assignment across all collected domains at once
    if pending_germline:
        domain_data = [_DomainSpec(sv, seq, ct, cdr3, c_tail, sp) for _, _, sv, seq, ct, cdr3, c_tail, sp in pending_germline]
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(domain_data, species, assign_d_gene, assign_c_gene)
        logging.debug("[timing] Germline assignment (%d domains): %.3fs", len(pending_germline), time.perf_counter() - _t_germ)
        for (res_idx, dom_idx, _, _, _, _, _, _), germlines in zip(
            pending_germline, germline_results
        ):
            results[res_idx].domains[dom_idx].germlines = germlines

    return results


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


def number(
    sequences: "list[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> GracerResults:
    """
    Accepts a list of amino-acid sequence strings, or a ``str`` / ``pathlib.Path``
    pointing to a FASTA (.fa/.fasta/.faa[.gz]), AIRR TSV (.tsv), CSV (.csv), or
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

    ``batch_size`` controls how many unique sequences are passed to the scanner at once.
    """
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )

    sequence_ids: list[str] | None = None
    if isinstance(sequences, (str, Path)):
        pairs = list(_stream_id_seq_from_file(
            sequences, sequence_column=sequence_column, id_column=id_column,
        ))
        sequence_ids = [i for i, _ in pairs]
        sequences = [s for _, s in pairs]

    if not ncpu:  # None or 0 both mean "use all cores" — align with CLI's ncpu=0 convention.
        ncpu = os.cpu_count() or 1

    # Resolve unconditionally so downstream code sees a plain float. igblast
    # branches early-return before touching the threshold; the resolved value
    # on that path is harmless.
    score_threshold = _resolve_score_threshold(score_threshold, backend)

    if backend == "igblastp":
        from .annotation.igblast import run_igblastp
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(
            run_igblastp(named, species=species, restrict=restrict, ncpu=ncpu),
            sequence_ids=sequence_ids,
        )

    if backend == "igblastn":
        from .annotation.igblast import run_igblastn
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(
            run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu),
            sequence_ids=sequence_ids,
        )

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    restrict = _resolve_restrict(restrict, scheme)
    _ensure_loaded()

    # Global dedup distinguishes number() from stream() (which dedups
    # per batch only). Identical sequences across the full input are scanned once.
    seen: dict[str, int] = {}
    unique_inputs: list[str] = []
    original_to_unique: list[int] = []
    for s in sequences:
        if s not in seen:
            seen[s] = len(unique_inputs)
            unique_inputs.append(s)
        original_to_unique.append(seen[s])

    n_unique = len(unique_inputs)
    logging.info(
        "[1/2] Scanning %d unique sequence(s) with HMM (batch_size=%d)...",
        n_unique,
        batch_size,
    )
    _t_hmm = time.perf_counter()
    unique_results: list[SequenceResult] = []
    # `species` filters both the HMM/NW profile set (scan efficiency + no
    # off-species classification) and germline scoring. Previously it was
    # gated on `assign_germline`, which made the scan filter a no-op for
    # users who wanted to restrict classification without paying for
    # germline assignment.
    _hmmer_species = species
    # The igblast backends returned above, so this is only ever the HMM/NW path.
    _maybe_warn_empty_filter(database, _hmmer_species, frozenset(restrict))

    # number() knows the whole input, so it can size the pool to it rather than
    # gating a jump to ncpu; a width of 1 means the serial path below.
    pool_width = _pool_width(n_unique, ncpu, backend)

    if backend == "nw" and pool_width > 1:
        # run_gracer accumulates all results anyway, so the per-batch loop only
        # adds serial pool.map overhead here (stream_gracer still batches for
        # bounded memory). Dispatch every unique sequence in a single pool.map;
        # sp_profiles is broadcast once via Pool initializer instead of being
        # re-pickled into each worker call.
        sp_profiles = get_filtered_profiles(database, _hmmer_species, restrict)
        all_named = [(str(i), s) for i, s in enumerate(unique_inputs)]
        # Over-subscribe chunks (4× ncpu) so Pool's dynamic work-stealing masks
        # per-chunk time variance. Single chunk-per-worker leaves the slowest
        # chunk (long CDR3s, harder sequences) on the critical path; finer
        # chunks let idle workers pick up more work while the slow one runs.
        n_chunks = pool_width * 4
        chunksize = max(1, math.ceil(len(all_named) / n_chunks))
        worker_args = [
            (
                all_named[i:i + chunksize],
                score_threshold,
                scheme,
                restrict,
                assign_germline,
                assign_d_gene,
                assign_c_gene,
                species,
            )
            for i in range(0, len(all_named), chunksize)
        ]
        with _POOL_CTX.Pool(pool_width, initializer=_nw_pool_init, initargs=(sp_profiles,)) as pool:
            unique_results = list(
                _chain.from_iterable(pool.map(_nw_shared_worker, worker_args))
            )
    elif backend == "hmmer":
        # Dispatch every unique sequence in a single pool.map — number() keeps
        # all results in memory anyway, so the per-batch loop only added serial
        # pool.map coordination overhead. stream() still batches for bounded
        # memory. See _hmm_pool_batch for the chunk over-subscription rationale.
        user_frozen = frozenset(restrict)
        needs_preclass = sum(1 for b in CHAIN_BUCKETS.values() if user_frozen & b) > 1
        all_named = [(str(i), s) for i, s in enumerate(unique_inputs)]
        if pool_width <= 1:
            # Too little work to pay for a worker; run serially on main.
            pre_profiles = (
                get_filtered_profiles(database, _hmmer_species, restrict=None)
                if needs_preclass else []
            )
            unique_results = _align_and_number_serial(
                all_named, backend, pre_profiles, ncpu,
                database, score_threshold, scheme, restrict,
                assign_germline, assign_d_gene, assign_c_gene, species,
                _hmmer_species,
            )
        else:
            species_prefix = (
                tuple(label_to_key(s) for s in _hmmer_species)
                if _hmmer_species else None
            )
            # Pre-classification profiles are only ever needed to build the
            # predictions, so they are fetched only when the pre-classifier runs.
            pre_profiles = (
                get_filtered_profiles(database, _hmmer_species, restrict=None)
                if needs_preclass else []
            )
            with _POOL_CTX.Pool(
                pool_width, initializer=_hmm_pool_init,
                initargs=(database, user_frozen, species_prefix),
            ) as pool:
                unique_results = _hmm_pool_batch(
                    all_named, pool, ncpu, pool_width * 4,
                    pre_profiles, needs_preclass,
                    database, score_threshold, scheme, restrict,
                    assign_germline, assign_d_gene, assign_c_gene, species,
                    _hmmer_species,
                )
    else:
        # Serial nw path: the `elif` above catches hmmer, so backend is "nw"
        # here and no pre-classification profiles are ever needed.
        for batch in _grouper(batch_size, unique_inputs):
            batch_seqs = [(str(i), s) for i, s in enumerate(batch)]
            unique_results.extend(_align_and_number_serial(
                batch_seqs, backend, None, 1,
                database, score_threshold, scheme, restrict,
                assign_germline, assign_d_gene, assign_c_gene, species,
                _hmmer_species,
            ))

    logging.debug("[timing] Total HMM+numbering: %.3fs", time.perf_counter() - _t_hmm)

    if backend == "nw":
        _maybe_notify_nw_truncation(unique_results)

    return GracerResults([
        SequenceResult(
            sequence=s,
            domains=unique_results[unique_idx].domains,
            top_score=unique_results[unique_idx].top_score,
            hit_table=unique_results[unique_idx].hit_table,
        )
        for s, unique_idx in zip(sequences, original_to_unique)
    ], sequence_ids=sequence_ids)


def stream(
    input: "Iterable[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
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
      - a ``str`` / ``pathlib.Path`` pointing to a FASTA (.fa/.fasta/.faa,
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
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )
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
    restrict: frozenset[str] | set[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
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
    if not ncpu:  # None or 0 both mean "use all cores" — align with CLI's ncpu=0 convention.
        ncpu = os.cpu_count() or 1

    # The igblast backends never see the (id, sequence) rows mode — annotate()
    # routes only hmmer/nw there — so they take plain sequences.
    if backend == "igblastp":
        from .annotation.igblast import run_igblastp
        for ig_batch in _grouper(batch_size, sequences):
            named = [(str(i), str(s)) for i, s in enumerate(ig_batch)]
            yield from run_igblastp(named, species=species, restrict=restrict, ncpu=ncpu)
        return

    if backend == "igblastn":
        from .annotation.igblast import run_igblastn
        for ig_batch in _grouper(batch_size, sequences):
            named = [(str(i), str(s)) for i, s in enumerate(ig_batch)]
            yield from run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu)
        return

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    restrict = _resolve_restrict(restrict, scheme)
    _ensure_loaded()

    score_threshold = _resolve_score_threshold(score_threshold, backend)

    # `species` filters both the HMM/NW profile set (scan efficiency + no
    # off-species classification) and germline scoring. Previously it was
    # gated on `assign_germline`, which made the scan filter a no-op for
    # users who wanted to restrict classification without paying for
    # germline assignment.
    _hmmer_species = species
    # The igblast backends returned above, so this is only ever the HMM/NW path.
    _maybe_warn_empty_filter(database, _hmmer_species, frozenset(restrict))

    def _yield_batch(
        unique_results: list[SequenceResult],
        batch: list[str],
        batch_to_unique: list[int],
    ) -> Iterator[SequenceResult]:
        if backend == "nw":
            _maybe_notify_nw_truncation(unique_results)
        for s, unique_idx in zip(batch, batch_to_unique):
            r = unique_results[unique_idx]
            yield SequenceResult(
                sequence=s,
                domains=r.domains,
                top_score=r.top_score,
                hit_table=r.hit_table,
            )

    # From here on the input is walked through a single loose-typed handle:
    # in rows mode it yields (id, sequence) pairs, otherwise plain sequences.
    seq_items: Iterable[Any] = sequences

    def _unpack(items: list[Any]) -> tuple[list[str] | None, list[str]]:
        """Rows mode carries (id, seq) pairs; the result mode plain sequences."""
        if _emit_rows is None:
            return None, items
        return [i for i, _ in items], [s for _, s in items]

    def _serial_out(unique_results: list[SequenceResult]) -> Any:
        """Main-process equivalent of what a worker returns in each mode."""
        if _emit_rows is None:
            return unique_results
        return _rows_from_results(unique_results, _emit_rows, backend == "nw")

    def _finish(
        unique_out: Any, batch: list[str], batch_to_unique: list[int], ids: list[str] | None,
    ) -> Iterator[Any]:
        if _emit_rows is None:
            yield from _yield_batch(unique_out, batch, batch_to_unique)
        else:
            assert ids is not None
            rb = _row_batch(unique_out, ids, batch_to_unique)
            if rb.nw_truncation_msg:
                _notify_nw_truncation(rb.nw_truncation_msg)
            yield rb

    def _keep_pool(pool: _GrowingPool) -> bool:
        """Hand the pool to the caller instead of terminating it on exit."""
        if _pool_holder is None:
            return False
        _pool_holder["pool"] = pool
        return True

    if backend == "nw" and ncpu > 1:
        # Streaming cannot know the total input size up front, so the Pool is
        # spawned lazily once enough unique sequences have been *seen* to
        # amortise it, rather than gated on len(unique_inputs) as number()
        # does. See _POOL_THRESHOLD_PROFILE_STREAM for why the count is
        # cumulative and why the value differs from number()'s.
        nw_pool: _GrowingPool | None = None
        keep = False
        seen_unique = 0
        try:
            for items in _grouper(batch_size, seq_items):
                ids, batch = _unpack(items)
                unique_seqs, batch_to_unique = _dedup_batch(batch)
                seen_unique += len(unique_seqs)
                if nw_pool is None and seen_unique >= _POOL_THRESHOLD_PROFILE_STREAM:
                    # Broadcast the profile set once at spawn instead of
                    # pickling it into every pool.map call, matching the
                    # hmmer branch below and number()'s nw path.
                    sp_profiles = get_filtered_profiles(database, _hmmer_species, restrict)
                    nw_pool = _GrowingPool(
                        _POOL_CTX,
                        _pool_width(_total_hint or seen_unique, ncpu, "nw"),
                        _nw_pool_init, (sp_profiles,),
                    )
                    keep = _keep_pool(nw_pool)
                elif nw_pool is not None and _total_hint is None:
                    _grow_stream_pool(nw_pool, seen_unique, ncpu, "nw")
                unique_out: Any
                if nw_pool is not None:
                    # Over-subscribe chunks (4× ncpu) so dynamic work-stealing
                    # masks per-chunk variance from long CDR3s.
                    n_chunks = max(ncpu, ncpu * 4)
                    chunksize = max(1, math.ceil(len(unique_seqs) / n_chunks))
                    worker_args = [
                        (
                            unique_seqs[i:i + chunksize],
                            score_threshold,
                            scheme,
                            restrict,
                            assign_germline,
                            assign_d_gene,
                            assign_c_gene,
                            species,
                            _emit_rows,
                        )
                        for i in range(0, len(unique_seqs), chunksize)
                    ]
                    outputs = nw_pool.map(_nw_shared_worker, worker_args)
                    unique_out = (
                        _combine_row_outputs(outputs) if _emit_rows is not None
                        else list(_chain.from_iterable(outputs))
                    )
                else:
                    unique_out = _serial_out(_align_and_number_serial(
                        unique_seqs, backend, None, 1,
                        database, score_threshold, scheme, restrict,
                        assign_germline, assign_d_gene, assign_c_gene, species,
                        _hmmer_species,
                    ))
                yield from _finish(unique_out, batch, batch_to_unique, ids)
        finally:
            # Generators can be abandoned mid-iteration; terminate() matches
            # what `with Pool(...)` would have done on exit. When the pool was
            # handed to a holder, its owner terminates it instead.
            if nw_pool is not None and not keep:
                nw_pool.terminate()
                nw_pool.join()
    elif backend == "hmmer" and ncpu > 1:
        user_frozen = frozenset(restrict)
        needs_preclass = sum(1 for b in CHAIN_BUCKETS.values() if user_frozen & b) > 1
        pre_profiles = (
            get_filtered_profiles(database, _hmmer_species, restrict=None)
            if needs_preclass else None
        )
        species_prefix = (
            tuple(label_to_key(s) for s in _hmmer_species)
            if _hmmer_species else None
        )
        # Spawned lazily on the same cumulative-count rule as the nw branch
        # below: a short stream should never pay for ten workers, which cost
        # ~1 GB and, under ~2.5k sequences, are slower than running serially.
        hmm_pool: _GrowingPool | None = None
        keep = False
        seen_unique_h = 0
        try:
            for items in _grouper(batch_size, seq_items):
                ids, batch = _unpack(items)
                unique_seqs, batch_to_unique = _dedup_batch(batch)
                seen_unique_h += len(unique_seqs)
                if hmm_pool is None and seen_unique_h >= _POOL_THRESHOLD_HMMER_STREAM:
                    hmm_pool = _GrowingPool(
                        _POOL_CTX,
                        _pool_width(_total_hint or seen_unique_h, ncpu, "hmmer"),
                        _hmm_pool_init, (database, user_frozen, species_prefix),
                    )
                    keep = _keep_pool(hmm_pool)
                elif hmm_pool is not None and _total_hint is None:
                    _grow_stream_pool(hmm_pool, seen_unique_h, ncpu, "hmmer")
                if hmm_pool is not None:
                    unique_out = _hmm_pool_batch(
                        unique_seqs, hmm_pool, ncpu, ncpu,
                        pre_profiles, needs_preclass,
                        database, score_threshold, scheme, restrict,
                        assign_germline, assign_d_gene, assign_c_gene, species,
                        _hmmer_species, _emit_rows,
                    )
                else:
                    unique_out = _serial_out(_align_and_number_serial(
                        unique_seqs, backend, pre_profiles, ncpu,
                        database, score_threshold, scheme, restrict,
                        assign_germline, assign_d_gene, assign_c_gene, species,
                        _hmmer_species,
                    ))
                yield from _finish(unique_out, batch, batch_to_unique, ids)
        finally:
            # `with Pool()` would terminate on exit; the holder's owner does
            # that instead when the pool is handed over.
            if hmm_pool is not None and not keep:
                hmm_pool.terminate()
                hmm_pool.join()
    else:
        # Serial: ncpu == 1.
        pre_profiles = (
            get_filtered_profiles(database, _hmmer_species, restrict=None)
            if backend == "hmmer" else []
        )
        for items in _grouper(batch_size, seq_items):
            ids, batch = _unpack(items)
            unique_seqs, batch_to_unique = _dedup_batch(batch)
            unique_out = _serial_out(_align_and_number_serial(
                unique_seqs, backend, pre_profiles, 1,
                database, score_threshold, scheme, restrict,
                assign_germline, assign_d_gene, assign_c_gene, species,
                _hmmer_species,
            ))
            yield from _finish(unique_out, batch, batch_to_unique, ids)


def number_dataframe(
    df: Any,
    sequence_column: str = "sequence_aa",
    annotate_regions: bool = False,
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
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
    restrict: frozenset[str] | set[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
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
    restrict: frozenset[str] | set[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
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
