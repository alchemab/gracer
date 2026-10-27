"""The numbering entry points, :func:`number` and :func:`stream`, and the
batch loop behind them: input dispatch, deduplication, pool spawning and
backend dispatch. :mod:`gracer.runner.tables` layers the AIRR-table entry points on
top.
"""

import contextlib
import copy
import logging
import math
import os
import time
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TypeVar

from ..annotation.germline import _ensure_loaded
from ..io import _iter_id_seq_pairs, _missing_input
from ..models import DomainResult, GracerResults, SequenceResult
from .domains import (
    _as_chain_set,
    _canonical_species,
    _resolve_restrict,
    _restrict_for_definition,
    _validate_cdr_definition,
    _validate_scheme,
)
from .notices import (
    _maybe_notify_unalignable,
    _maybe_notify_unnumbered,
    _maybe_warn_db_version,
    _maybe_warn_empty_filter,
    _maybe_warn_no_c_genes,
    _notify_unnumbered,
)
from .pool import (
    _POOL_CTX,
    _POOL_THRESHOLD_HMMER_STREAM,
    _POOL_THRESHOLD_PROFILE_STREAM,
    _count_input_sequences,
    _gc_paused,
    _grow_stream_pool,
    _GrowingPool,
    _pool_width,
)
from .workers import (
    _align_and_number_serial,
    _hmm_pool_batch,
    _NumberOpts,
    _nw_pool_batch,
    _pool_init_for,
    _preclass_profiles,
    _row_batch,
    _rows_from_results,
)

logger = logging.getLogger(__name__)

valid_backends = frozenset(["nw", "hmmer", "igblastp", "igblastn"])

_T = TypeVar("_T")


# Backend-specific score-threshold defaults. HMMER bit-scores and NW log2-odds
# are 15-24 bits apart on the same hit, more on longer queries (see
# docs/score_threshold_calibration.md); rather than papering that over with a
# score-time correction, each backend gets its own default so
# `--score-threshold` is comparable in stringency. hmmer's is a flat 80; nw's
# depends on the query's length, so it stays None here and
# `profile_nw.default_score_threshold` resolves it per sequence (98 for a V
# domain).
_DEFAULT_SCORE_THRESHOLD_HMMER = 80.0


def _resolve_score_threshold(threshold: float | None, backend: str) -> float | None:
    """Return the backend's default when ``threshold`` is ``None``: 80 on
    hmmer, and None on nw, which resolves its length-aware default per
    sequence. igblast backends ignore the threshold; callers on those paths
    should not invoke this."""
    if threshold is not None:
        return float(threshold)
    if backend == "hmmer":
        return _DEFAULT_SCORE_THRESHOLD_HMMER
    return None


def _grouper(n: int, iterable: Iterable[_T]) -> Iterator[list[_T]]:
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def _validate_backend(backend: str) -> None:
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )


def _validate_batch_size(batch_size: int) -> None:
    # A batch of 0 used to end the batch loop at once and yield nothing.
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, not {batch_size!r}")


def _validate_top_counts(
    top_v_alleles: int, top_j_alleles: int, top_v_genes: int, top_j_genes: int
) -> None:
    # A negative count would quietly list nothing.
    for name, count in (
        ("top_v_alleles", top_v_alleles),
        ("top_j_alleles", top_j_alleles),
        ("top_v_genes", top_v_genes),
        ("top_j_genes", top_j_genes),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be 0 (off) or a positive integer, not {count!r}")


def _validate_call(
    backend: str,
    scheme: str,
    restrict: Iterable[str] | None,
    cdr_definition: str | None,
    species: Iterable[str] | None,
    batch_size: int,
) -> list[str] | None:
    """Check a call's options before any input is read, so a typo fails at
    once rather than after a large file has been scanned. Returns ``species``
    as the database spells it."""
    _validate_backend(backend)
    _validate_batch_size(batch_size)
    canonical = _canonical_species(species)
    if backend in ("hmmer", "nw"):
        checked = _validate_scheme(scheme)
        _resolve_restrict(restrict, checked)
        _validate_cdr_definition(cdr_definition, checked)
    else:
        _as_chain_set(restrict)
    return canonical


def _resolve_ncpu(ncpu: int | None) -> int:
    """None or 0 both mean "use all cores", matching the CLI's ncpu=0."""
    return ncpu or os.cpu_count() or 1


def _igblast_runner(backend: str) -> Callable[..., list[SequenceResult]]:
    """run_igblastp or run_igblastn. The igblast backends bypass numbering and
    germline assignment entirely, so they share no code path with hmmer/nw."""
    from ..annotation.igblast import run_igblastn, run_igblastp

    return run_igblastp if backend == "igblastp" else run_igblastn


def _own_domain(domain: DomainResult) -> DomainResult:
    """A copy of *domain* whose ``germlines`` can be changed without touching
    the original; the numbering and cached regions are never changed in
    place, so they stay shared."""
    own = copy.copy(domain)
    own.germlines = domain.germlines.copy()
    return own


def _for_input(
    result: SequenceResult, sequence: str, sequence_id: str, repeat: bool = False
) -> SequenceResult:
    """*result* as its own object for one input occurrence. Duplicates in the
    input were aligned once: the first occurrence takes the unique result
    itself, and each *repeat* gets a copy with copied domains, so changing one
    result never changes another. Built directly rather than with
    dataclasses.replace, which costs ~3x as much per sequence."""
    if not repeat:
        result.sequence = sequence
        result.sequence_id = sequence_id
        return result
    return SequenceResult(
        sequence=sequence,
        domains=[_own_domain(d) for d in result.domains],
        top_score=result.top_score,
        hit_table=result.hit_table,
        unnumbered_domains=result.unnumbered_domains,
        sequence_id=sequence_id,
        nucleotide=result.nucleotide,
    )


def _run_igblast(
    backend: str,
    ids: list[str],
    seqs: list[str],
    species: list[str] | None,
    restrict: frozenset[str] | set[str] | None,
    ncpu: int,
) -> list[SequenceResult]:
    """One igblast run over ``seqs``, each result labelled with its ID. IgBLAST
    gets positional query names, since input IDs need be neither unique nor
    free of whitespace."""
    named = [(str(i), s) for i, s in enumerate(seqs)]
    results = _igblast_runner(backend)(named, species=species, restrict=restrict, ncpu=ncpu)
    for res, sid in zip(results, ids):
        res.sequence_id = sid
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


def _prepare_run(
    backend: str,
    scheme: str,
    restrict: Iterable[str] | None,
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    species: list[str] | None,
    score_threshold: float | None,
    fill_fwr1: bool,
    cdr_definition: str | None,
    mutations: bool = False,
    top_v_alleles: int = 0,
    top_j_alleles: int = 0,
    top_v_genes: int = 0,
    top_j_genes: int = 0,
) -> tuple[_NumberOpts, float | None]:
    """Resolve a hmmer/nw run's options, load the germline data and issue the
    once-per-process filter warnings. Shared by :func:`number` and
    :func:`_stream_iter`; the igblast backends never reach it."""
    score_threshold = _resolve_score_threshold(score_threshold, backend)
    scheme = _validate_scheme(scheme)
    cdr_definition = _validate_cdr_definition(cdr_definition, scheme)
    chains = _restrict_for_definition(_resolve_restrict(restrict, scheme), restrict, cdr_definition)
    _ensure_loaded()
    # `species` filters the HMM/NW profile set as well as germline scoring.
    _maybe_warn_db_version()
    _maybe_warn_empty_filter(species, chains)
    _maybe_warn_no_c_genes(assign_c_gene, species)
    opts = _NumberOpts(
        scheme,
        chains,
        assign_germline,
        assign_d_gene,
        assign_c_gene,
        species,
        fill_fwr1,
        cdr_definition,
        mutations,
        top_v_alleles,
        top_j_alleles,
        top_v_genes,
        top_j_genes,
    )
    return opts, score_threshold


def number(
    sequences: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_v_alleles: int = 0,
    top_j_alleles: int = 0,
    top_v_genes: int = 0,
    top_j_genes: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> GracerResults:
    """
    Accepts amino-acid sequence strings, ``(id, sequence)`` pairs, or a
    ``str`` / ``pathlib.Path`` pointing to a FASTA (.fa/.fasta/.faa/.fna[.gz]),
    AIRR TSV (.tsv), CSV (.csv), or Parquet (.parquet) file. Returns
    GracerResults, one SequenceResult per input sequence in the same order.

    Each result's ``sequence_id`` is the first token of its FASTA description,
    the tabular ``id_column`` value (else the row index), the ID of its
    ``(id, sequence)`` pair, or the 0-based index of a plain sequence;
    ``result.to_pandas()`` writes it to the ``sequence_id`` column.

    backend selects the alignment engine:
      "hmmer"    – pyhmmer HMMER3 scan (default, supports multi-domain).
      "nw"       – profile Needleman-Wunsch (faster, no e-values).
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
    80 for ``hmmer``; on ``nw`` it grows with the query's length (98 at 110
    residues, ~95 at 60, ~105 at 500), matching hmmer's stringency at every
    length. Ignored by igblast backends. An explicit value is applied as given.

    ``fill_fwr1`` (implies ``assign_germline``) gives a domain that starts
    inside IMGT FWR1 (positions 2-26), as reads amplified with FR1 primers do,
    the missing residues from its V call, as ``fwr1_fill_aa``, to place before
    the domain's first residue. They are germline residues, not observed ones, so
    numbering, regions and identities leave them out. Where alleles tied for
    the call disagree, the most common residue among them is used and its
    index recorded in ``fwr1_fill_ambiguous``; positions no tied V reference
    reaches are left out and counted in ``fwr1_unfilled``. Ignored by igblast
    backends.

    ``mutations`` (implies ``assign_germline``) lists where each domain
    differs from its V and J calls, as ``v_mutations`` / ``j_mutations``:
    ``(position, germline residue, query residue)``, the position labelled in
    ``scheme``, against the first allele of a tied call. ``*_aa_mismatch``
    counts the same positions. The codons next to the recombination junction
    are left out of both, since trimming and N/P addition change them as
    somatic hypermutation does; so is an ``X``. Positions where another tied
    allele carries the query's residue are listed in
    ``v_mutations_ambiguous`` / ``j_mutations_ambiguous``. Ignored by igblast
    backends.

    ``top_v_alleles`` / ``top_j_alleles`` (counts; either implies
    ``assign_germline``) list that many of each domain's best V / J alleles
    as ``v_call_top`` / ``j_call_top``: ``(species, allele, identity)``, best
    first, the same unit and score as ``v_call`` / ``j_call``. Equal
    identities list in allele-name order, so the V list starts with
    ``v_call``'s first allele. The J list competes across every allowed
    species, while ``j_call`` follows the V call's species, so ``j_call``
    need not come first in it. 0 (the default) lists none. Ignored by
    igblast backends.

    ``top_v_genes`` / ``top_j_genes`` (counts; either implies
    ``assign_germline``) do the same per gene, as ``v_gene_top`` /
    ``j_gene_top``: ``(species, gene, identity)``, where a gene is the allele
    name before ``*`` and scores its best allele's identity, so its other
    alleles do not fill the list. Equal identities list in gene-name order.
    Both kinds of list can be requested together.

    ``cdr_definition`` picks the CDR/FWR boundaries independently of
    ``scheme``: ``"imgt"``, ``"kabat"``, ``"chothia"``, ``"chothia_legacy"``,
    ``"abm"``, ``"contact"`` or ``"north"``. None (the default) uses the scheme's own. Each
    domain is numbered a second time under the definition's native scheme
    (Martin for AbM, Chothia for Contact, IMGT for North) and its regions are read
    from that, so the region strings, ``junction_aa``, ``v_region`` and
    ``j_region`` follow the definition while the numbering, D calls and the
    position-based fields follow ``scheme``. Only IMGT defines TCR and VNAR
    CDRs: under any other definition TCR chains are skipped when ``restrict``
    is unset, an explicit TCR ``restrict`` raises SchemeError, and a VNAR hit
    is left out (counted in ``unnumbered_domains``), as under a non-IMGT
    scheme. Ignored by igblast backends.

    ``batch_size`` is the batch the serial ``nw`` path aligns at a time. The
    ``hmmer`` backend scans every unique sequence in one call (pyhmmer threads
    it), and a pool takes the whole input in one dispatch: number() keeps
    every result in memory, so smaller batches would bound nothing. Use
    :func:`stream` for bounded memory.
    """
    species = _validate_call(backend, scheme, restrict, cdr_definition, species, batch_size)
    _validate_top_counts(top_v_alleles, top_j_alleles, top_v_genes, top_j_genes)

    pairs = list(_iter_id_seq_pairs(sequences, sequence_column, id_column))
    sequence_ids = [i for i, _ in pairs]
    seqs = [s for _, s in pairs]
    del pairs

    ncpu = _resolve_ncpu(ncpu)

    if backend in ("igblastp", "igblastn"):
        return GracerResults(
            _run_igblast(
                backend,
                sequence_ids,
                seqs,
                species,
                _as_chain_set(restrict),
                ncpu,
            )
        )

    opts, score_threshold = _prepare_run(
        backend,
        scheme,
        restrict,
        assign_germline,
        assign_d_gene,
        assign_c_gene,
        species,
        score_threshold,
        fill_fwr1,
        cdr_definition,
        mutations,
        top_v_alleles,
        top_j_alleles,
        top_v_genes,
        top_j_genes,
    )
    scheme, restrict = opts.scheme, opts.restrict

    # Global dedup distinguishes number() from stream() (which dedups
    # per batch only). Identical sequences across the full input are scanned once.
    all_named, original_to_unique = _dedup_batch(seqs)

    n_unique = len(all_named)
    logger.debug("Aligning %d unique sequence(s) with the %s backend", n_unique, backend)
    _t_hmm = time.perf_counter()
    unique_results: list[SequenceResult] = []
    pre_profiles = _preclass_profiles(backend, species, restrict)

    # number() knows the whole input, so it can size the pool to it rather than
    # gating a jump to ncpu; a width of 1 means the serial path below. With a
    # pool, every unique sequence goes out in a single dispatch: number() keeps
    # all results in memory anyway, so batching would only add serial pool.map
    # overhead (stream() still batches, for bounded memory). Chunks are
    # over-subscribed 4× the pool width; see _hmm_pool_batch.
    pool_width = _pool_width(n_unique, ncpu, backend)
    if pool_width <= 1:
        _maybe_notify_unalignable(sequence_ids, seqs)
        # pyhmmer threads its own scan, so hmmer takes the whole input in one
        # call; the nw kernel is single-threaded and runs batch by batch.
        serial_batch = max(1, n_unique) if backend == "hmmer" else batch_size
        for batch_seqs in _grouper(serial_batch, all_named):
            unique_results.extend(
                _align_and_number_serial(
                    batch_seqs,
                    backend,
                    pre_profiles,
                    ncpu,
                    score_threshold,
                    opts,
                )
            )
    else:
        initializer, initargs = _pool_init_for(backend, species, restrict)
        with _POOL_CTX.Pool(pool_width, initializer=initializer, initargs=initargs) as pool:
            # Checked while the workers import, rather than before spawning them.
            _maybe_notify_unalignable(sequence_ids, seqs)
            if backend == "nw":
                with _gc_paused():
                    unique_results = _nw_pool_batch(
                        all_named,
                        pool,
                        pool_width * 4,
                        score_threshold,
                        opts,
                    )()
            else:
                # Only nw leaves its default unresolved (None); hmmer's is 80.
                assert score_threshold is not None
                # Pre-classify and queue one slice per worker in turn, rather
                # than classifying every sequence before queueing any: the
                # workers start on the first slice while the parent classifies
                # the rest. Four chunks per slice keeps the over-subscription.
                slice_len = max(1, math.ceil(len(all_named) / pool_width))
                collectors = [
                    _hmm_pool_batch(
                        all_named[i : i + slice_len],
                        pool,
                        ncpu,
                        4,
                        pre_profiles,
                        score_threshold,
                        opts,
                    )
                    for i in range(0, len(all_named), slice_len)
                ]
                with _gc_paused():
                    unique_results = [r for collect in collectors for r in collect()]

    logger.debug("Alignment and numbering took %.3fs", time.perf_counter() - _t_hmm)

    _maybe_notify_unnumbered(unique_results, scheme)

    # Pooled results were all unpickled in this process; expanding them to
    # input order allocates as much again, so it gets the same GC guard.
    with _gc_paused() if pool_width > 1 else contextlib.nullcontext():
        seen = bytearray(len(unique_results))
        out = []
        for s, sid, unique_idx in zip(seqs, sequence_ids, original_to_unique):
            out.append(_for_input(unique_results[unique_idx], s, sid, bool(seen[unique_idx])))
            seen[unique_idx] = 1
        return GracerResults(out)


def stream(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_v_alleles: int = 0,
    top_j_alleles: int = 0,
    top_v_genes: int = 0,
    top_j_genes: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> Iterator[SequenceResult]:
    """
    Generator variant of :func:`number`. Yields one SequenceResult per input
    sequence in order, processing in batches of ``batch_size``.

    ``input`` may be:
      - an iterable of amino-acid sequence strings (list, generator,
        pandas Series, etc.),
      - an iterable of ``(id, sequence)`` pairs, or
      - a ``str`` / ``pathlib.Path`` pointing to a FASTA (.fa/.fasta/.faa/.fna,
        optionally .gz), AIRR TSV (.tsv), CSV (.csv), or Parquet (.parquet)
        file. Tabular inputs must contain a ``sequence_column`` column
        (default ``sequence_aa``). Files are read record by record (FASTA)
        or in chunks (tabular).

    Each result's ``sequence_id`` is set as :func:`number` sets it: the first
    token of the FASTA description, the tabular ``id_column`` value (else the
    row index), the pair's ID, or the 0-based index of a plain sequence.

    Peak memory is O(``batch_size``).

    Trade-off vs :func:`number`: deduplication is per-batch only. Identical
    sequences that land in different batches are each scanned independently.

    See :func:`number` for full parameter semantics.
    """
    # Fail here, at the call, rather than on the first next(): the generator
    # below runs nothing until it is consumed, and counting a file reads it.
    species = _validate_call(backend, scheme, restrict, cdr_definition, species, batch_size)
    _validate_top_counts(top_v_alleles, top_j_alleles, top_v_genes, top_j_genes)
    if isinstance(input, (str, Path)) and not Path(input).is_file():
        raise _missing_input(input)
    return _stream_iter(
        _iter_id_seq_pairs(input, sequence_column, id_column),
        ncpu=ncpu,
        scheme=scheme,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        fill_fwr1=fill_fwr1,
        cdr_definition=cdr_definition,
        mutations=mutations,
        top_v_alleles=top_v_alleles,
        top_j_alleles=top_j_alleles,
        top_v_genes=top_v_genes,
        top_j_genes=top_j_genes,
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
    pairs: Iterable[tuple[str, str]],
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_v_alleles: int = 0,
    top_j_alleles: int = 0,
    top_v_genes: int = 0,
    top_j_genes: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    _emit_rows: bool | None = None,
    _pool_holder: dict[str, Any] | None = None,
    _total_hint: int | None = None,
) -> Iterator[Any]:
    """Internal streaming implementation over ``(id, sequence)`` pairs.
    Callers should use :func:`stream`.

    Two private modes serve :func:`annotate`: with ``_emit_rows`` set (to
    ``annotate_regions``) the generator yields one
    :class:`_RowBatch` per batch — AIRR rows built inside the pool workers —
    instead of SequenceResults. With
    ``_pool_holder`` given, any Pool this generator spawns is stored under
    ``"pool"`` and left running for the caller, which sizes its formatting
    pool from it and then terminates it (see
    ``output.parallel_writer._formatting_pool``).
    """
    ncpu = _resolve_ncpu(ncpu)
    _validate_batch_size(batch_size)
    species = _canonical_species(species)

    # The igblast backends never see the rows mode — annotate() routes only
    # hmmer/nw there.
    if backend in ("igblastp", "igblastn"):
        chains = _as_chain_set(restrict)
        for ig_batch in _grouper(batch_size, pairs):
            yield from _run_igblast(
                backend,
                [i for i, _ in ig_batch],
                [s for _, s in ig_batch],
                species,
                chains,
                ncpu,
            )
        return

    opts, score_threshold = _prepare_run(
        backend,
        scheme,
        restrict,
        assign_germline,
        assign_d_gene,
        assign_c_gene,
        species,
        score_threshold,
        fill_fwr1,
        cdr_definition,
        mutations,
        top_v_alleles,
        top_j_alleles,
        top_v_genes,
        top_j_genes,
    )
    scheme, restrict = opts.scheme, opts.restrict

    # Each warning is issued once per call, not once per batch.
    unnumbered_warned = False

    def _finish(
        unique_out: Any,
        batch: list[str],
        batch_to_unique: list[int],
        ids: list[str],
    ) -> Iterator[Any]:
        """Expand one batch's unique results back to input order."""
        nonlocal unnumbered_warned
        if _emit_rows is None:
            if not unnumbered_warned:
                unnumbered_warned = _maybe_notify_unnumbered(unique_out, scheme)
            seen = bytearray(len(unique_out))
            for s, sid, unique_idx in zip(batch, ids, batch_to_unique):
                yield _for_input(unique_out[unique_idx], s, sid, bool(seen[unique_idx]))
                seen[unique_idx] = 1
        else:
            rb = _row_batch(unique_out, ids, batch_to_unique)
            if not unnumbered_warned:
                unnumbered_warned = _notify_unnumbered(rb.unnumbered, scheme)
            yield rb

    pre_profiles = _preclass_profiles(backend, species, restrict)

    def _pool_dispatch(
        unique_seqs: list[tuple[str, str]],
        pool: _GrowingPool,
    ) -> Callable[[], Any]:
        if backend == "hmmer":
            assert score_threshold is not None  # resolved to 80; only nw's is None
            # One chunk per ncpu here, where number() over-subscribes; see
            # _hmm_pool_batch for why the policy differs.
            return _hmm_pool_batch(
                unique_seqs,
                pool,
                ncpu,
                ncpu,
                pre_profiles,
                score_threshold,
                opts,
                _emit_rows,
            )
        return _nw_pool_batch(
            unique_seqs,
            pool,
            ncpu * 4,
            score_threshold,
            opts,
            _emit_rows,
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
    pending: tuple[Callable[[], Any], list[str], list[int], list[str]] | None = None
    unalignable_warned = False
    try:
        for items in _grouper(batch_size, pairs):
            ids = [i for i, _ in items]
            batch = [s for _, s in items]
            if not unalignable_warned:
                unalignable_warned = _maybe_notify_unalignable(ids, batch)
            unique_seqs, batch_to_unique = _dedup_batch(batch)
            seen_unique += len(unique_seqs)
            if pool is None and ncpu > 1 and (spawn_now or seen_unique >= gate):
                # Spawned lazily once the cumulative unique count crosses the
                # backend's gate (or up front for a counted input), sized from
                # _total_hint when known and grown with the stream when not;
                # see _POOL_THRESHOLD_*.
                pool = _GrowingPool(
                    _POOL_CTX,
                    _pool_width(_total_hint or seen_unique, ncpu, backend),
                    *_pool_init_for(backend, species, restrict),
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
                unique_seqs,
                backend,
                pre_profiles,
                serial_ncpu,
                score_threshold,
                opts,
            )
            unique_out = results if _emit_rows is None else _rows_from_results(results, _emit_rows)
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
