"""The numbering entry points, :func:`number` and :func:`stream`, and the
batch loop behind them: input dispatch, deduplication, pool spawning and
backend dispatch. :mod:`gracer.runner.tables` layers the AIRR-table entry points on
top.
"""

import contextlib
import copy
import logging
import math
import numbers
import time
from itertools import batched
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, cast

from .._parallel import available_cpus
from ..annotation.germline import GermlineHit, _ensure_loaded
from ..io import _iter_id_seq_pairs, _missing_input
from ..models import DomainResult, GermlinesDict, GracerResults, SequenceResult
from ..nucleotide import FrameChooser, FrameMeta
from ..numbering._numba import refuse_numba_config
from ..output.parallel_writer import _row_batch, _rows_from_results
from .domains import (
    _DEFAULT_ALLOW,
    _as_chain_set,
    _canonical_species,
    _resolve_restrict,
    _restrict_for_definition,
    _validate_cdr_definition,
    _validate_scheme,
)
from .notices import (
    _count_too_long,
    _maybe_notify_nucleotide,
    _maybe_notify_unalignable,
    _maybe_notify_unnumbered,
    _maybe_notify_untranslatable,
    _maybe_warn_db_version,
    _maybe_warn_empty_filter,
    _maybe_warn_no_c_genes,
    _maybe_warn_shared_db,
    _notify_too_long,
    _notify_unnumbered,
)
from .pool import (
    _POOL_CTX,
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
)

logger = logging.getLogger(__name__)

valid_backends = frozenset(["nw", "hmmer", "igblastp", "igblastn"])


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
        # float() alone accepted True and failed on 'eighty' without naming
        # the option, after the whole input had been read.
        try:
            if isinstance(threshold, bool):
                raise TypeError
            return float(threshold)
        except (TypeError, ValueError):
            raise ValueError(
                f"score_threshold must be a number or None, not {threshold!r}"
            ) from None
    if backend == "hmmer":
        return _DEFAULT_SCORE_THRESHOLD_HMMER
    return None


def _sequence_column(column: str | None, backend: str, nucleotide: bool) -> str:
    """The table column sequences are read from: ``column``, or by default
    AIRR's ``sequence`` for nucleotide input (``nucleotide`` or igblastn)
    and ``sequence_aa`` otherwise."""
    if column is not None:
        return column
    return "sequence" if nucleotide or backend == "igblastn" else "sequence_aa"


def _validate_backend(backend: str) -> None:
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )


def _validate_batch_size(batch_size: int) -> None:
    # A batch of 0 used to end the batch loop at once and yield nothing.
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, not {batch_size!r}")


def _validate_top_germlines(top_germlines: int) -> None:
    # A negative count would quietly list nothing.
    if isinstance(top_germlines, bool) or not isinstance(top_germlines, int) or top_germlines < 0:
        raise ValueError(
            f"top_germlines must be 0 (off) or a positive integer, not {top_germlines!r}"
        )


def _resolve_ncpu(ncpu: int | None) -> int:
    """None or 0 both mean "use all cores" (the ones this process may use,
    a container's CPU quota included), matching the CLI's ncpu=0."""
    # A negative count used to reach the pool sizing and pyhmmer unchecked.
    # numpy integers are accepted, as they always worked.
    if ncpu is not None and (
        isinstance(ncpu, bool) or not isinstance(ncpu, numbers.Integral) or ncpu < 0
    ):
        raise ValueError(f"ncpu must be a non-negative integer or None, not {ncpu!r}")
    return int(ncpu or 0) or available_cpus()


class _Call(NamedTuple):
    """A call's options, resolved once by :func:`_validate_call`."""

    backend: str
    ncpu: int
    # As the database spells them.
    species: list[str] | None
    # The caller's chain types, None when unset: igblast filters on these.
    restrict: frozenset[str] | None
    # hmmer/nw only; igblast keeps what it was given and never reads them.
    scheme: str
    cdr_definition: str | None
    # The chain types hmmer/nw number: restrict, or the scheme's and the
    # definition's default when unset.
    chains: frozenset[str]
    # Resolved to the backend's default (None on nw and igblast).
    score_threshold: float | None
    # hmmer/nw translate each read and number its best frame (see
    # gracer.nucleotide); False on igblast, which reads nucleotides itself.
    nucleotide: bool = False


def _validate_call(
    input: object,
    backend: str,
    scheme: str,
    restrict: Iterable[str] | None,
    cdr_definition: str | None,
    species: Iterable[str] | None,
    batch_size: int,
    ncpu: int | None,
    score_threshold: float | None = None,
    nucleotide: bool = False,
) -> _Call:
    """Check and resolve a call's options and check its input path before any
    input is read, so a typo fails at once rather than after a large file has
    been scanned or the germline data has loaded. Each option is read here
    only: ``restrict`` may be a one-shot iterator."""
    _validate_backend(backend)
    if nucleotide and backend == "igblastp":
        raise ValueError(
            "nucleotide=True needs the hmmer, nw or igblastn backend; igblastp "
            "takes amino-acid input."
        )
    _validate_batch_size(batch_size)
    cpus = _resolve_ncpu(ncpu)
    explicit = _as_chain_set(restrict)
    chains = explicit or _DEFAULT_ALLOW
    threshold = None
    if backend in ("hmmer", "nw"):
        threshold = _resolve_score_threshold(score_threshold, backend)
        scheme = _validate_scheme(scheme)
        cdr_definition = _validate_cdr_definition(cdr_definition, scheme)
        chains = _restrict_for_definition(
            _resolve_restrict(explicit, scheme), explicit, cdr_definition
        )
    if isinstance(input, (str, Path)) and not Path(input).is_file():
        raise _missing_input(input)
    if isinstance(input, Mapping):
        # Iterating a dict gives its keys, which would be numbered as
        # sequences without a word.
        raise TypeError(
            "input is a mapping; pass its sequences, e.g. list(d.values()). Each "
            "result's sequence_id is its 0-based position in that list."
        )
    # Last: it loads the germline data, or fails when there is no database,
    # which would hide any mistake above.
    canonical = _canonical_species(species)
    return _Call(
        backend,
        cpus,
        canonical,
        explicit,
        scheme,
        cdr_definition,
        chains,
        threshold,
        nucleotide and backend in ("hmmer", "nw"),
    )


def _igblast_runner(backend: str) -> Callable[..., list[SequenceResult]]:
    """run_igblastp or run_igblastn. The igblast backends bypass numbering and
    germline assignment entirely, so they share no code path with hmmer/nw."""
    from ..annotation.igblast import run_igblastn, run_igblastp

    return run_igblastp if backend == "igblastp" else run_igblastn


def _own_value(value: Any) -> Any:
    """*value* from a ``germlines`` dict, copied if a caller could change it in
    place (mutation and top-call lists, a hit's tie list, igblast regions)."""
    if isinstance(value, (list, dict)):
        return value.copy()
    if isinstance(value, GermlineHit):
        return GermlineHit(value.species, value.gene, value.identity, value.tied.copy())
    return value


def _own_domain(domain: DomainResult) -> DomainResult:
    """A copy of *domain* whose ``germlines`` can be changed without touching
    the original, down to the lists inside them; the numbering and cached
    regions are never changed in place, so they stay shared."""
    own = copy.copy(domain)
    own.germlines = cast(GermlinesDict, {k: _own_value(v) for k, v in domain.germlines.items()})
    return own


def _last_occurrences(to_unique: list[int], n_unique: int) -> bytearray:
    """Per input, 1 where it is the last occurrence of its unique sequence."""
    last = bytearray(len(to_unique))
    seen = bytearray(n_unique)
    for i in range(len(to_unique) - 1, -1, -1):
        u = to_unique[i]
        if not seen[u]:
            seen[u] = last[i] = 1
    return last


def _for_input(
    result: SequenceResult, sequence: str, sequence_id: int, last: bool = True
) -> SequenceResult:
    """*result* as its own object for one input occurrence. Duplicates in the
    input were aligned once: the *last* occurrence takes the unique result
    itself and every earlier one a copy with copied domains, so changing one
    result never changes another. Last, not first, because stream() yields as
    it goes: every copy is taken before the caller can change the original.
    Built directly rather than with dataclasses.replace, which costs ~3x as
    much per sequence."""
    if last:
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
        frame=result.frame,
    )


def _run_igblast(
    backend: str,
    ids: list[int],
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


def _input_notices(ids: list[int], seqs: list[str], nucleotide: bool) -> None:
    """The input-alphabet notices :func:`number` issues: for reads under
    ``nucleotide``, for amino-acid sequences otherwise."""
    if nucleotide:
        _maybe_notify_untranslatable(ids, seqs)
    else:
        _maybe_notify_unalignable(ids, seqs)
        _maybe_notify_nucleotide(ids, seqs)


def _frame_chooser(call: _Call, opts: _NumberOpts) -> FrameChooser | None:
    """The run's frame chooser under ``nucleotide``, None otherwise. Its
    J-tail trim is off when C genes are called, since they read the tail."""
    if not call.nucleotide:
        return None
    from ..nucleotide import frame_chooser

    return frame_chooser(opts.species, opts.restrict, trim=not opts.assign_c_gene)


def _translated(
    choose: FrameChooser | None, named: list[tuple[str, str]], ncpu: int
) -> tuple[list[tuple[str, str]], FrameMeta | None]:
    """``named`` as the backend aligns it: each read's best-frame translation
    and the frames chosen, under ``nucleotide``; unchanged otherwise."""
    if choose is None:
        return named, None
    return choose(named, ncpu)


def _prepare_run(
    call: _Call,
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    fill_fwr1: bool,
    mutations: bool = False,
    top_germlines: int = 0,
) -> _NumberOpts:
    """Load the germline data for a hmmer/nw run, issue the
    filter notices and gather its numbering options. Shared by
    :func:`number` and :func:`_stream_iter`; the igblast backends never reach
    it."""
    # Before any input is read: the default backend imports numba only once
    # a run outgrows the numpy pre-classifier, which would fail it midway.
    refuse_numba_config()
    _ensure_loaded()
    # `species` filters the HMM/NW profile set as well as germline scoring.
    _maybe_warn_db_version()
    _maybe_warn_shared_db()
    _maybe_warn_empty_filter(call.species, call.chains)
    _maybe_warn_no_c_genes(assign_c_gene, call.species)
    return _NumberOpts(
        call.scheme,
        call.chains,
        assign_germline,
        assign_d_gene,
        assign_c_gene,
        call.species,
        fill_fwr1,
        call.cdr_definition,
        mutations,
        top_germlines,
    )


def number(
    sequences: "Iterable[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_germlines: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str | None = None,
    nucleotide: bool = False,
) -> GracerResults:
    """
    Accepts amino-acid sequence strings, or a ``str`` / ``pathlib.Path`` pointing
    to a FASTA (.fa/.fasta/.faa/.fna[.gz]), AIRR TSV (.tsv), CSV (.csv), or
    Parquet (.parquet) file. Returns GracerResults, one SequenceResult per input
    sequence in the same order.

    Each result's ``sequence_id`` is its record's 0-based position in the input,
    whatever the input shape: unique, so output joins back to
    input row *i* on ``sequence_id == i``. ``result.to_pandas()`` writes it to
    the ``sequence_id`` column.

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

    ``top_germlines`` (a count; implies ``assign_germline``) lists that many
    of each domain's best V genes and best J genes as ``v_call_top`` /
    ``j_call_top``: ``(species, allele, identity)``, best first, scored as
    ``v_call`` / ``j_call``. A gene (the allele name before ``*``) appears
    once, named by its best allele, so its other alleles do not fill the
    list; where its alleles tie, the first by name stands for it, while
    ``v_call`` lists them all. Each list starts with its call's first
    allele, and J ranks within the V call's species, as ``j_call`` does. 0
    (the default) lists none. Ignored by igblast backends.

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

    ``nucleotide=True`` reads the input as nucleotide sequences on ``hmmer`` and
    ``nw``: each is translated in its six frames, cut 20 residues past its
    last J motif (W/F-G/A-x-G, then FWR4's L/V/I/F; not under ``assign_c_gene``, which reads the
    constant region), and numbered in the frame that scores best against the
    profiles. Each result's ``sequence`` is the read, ``frame`` the frame
    (3-5 on the reverse complement) and ``translation`` the sequence its
    domains' ``start``/``end`` index. The length cap counts nucleotides. A
    read with a character outside the IUPAC nucleotide codes is left
    unannotated. ``igblastn`` reads nucleotides anyway; ``igblastp`` raises.
    See docs/nucleotide-input.md.

    ``batch_size`` is the batch the serial ``nw`` path aligns at a time. The
    ``hmmer`` backend scans every unique sequence in one call (pyhmmer threads
    it), and a pool takes the whole input in one dispatch: number() keeps
    every result in memory, so smaller batches would bound nothing. Use
    :func:`stream` for bounded memory.
    """
    _validate_top_germlines(top_germlines)
    call = _validate_call(
        sequences,
        backend,
        scheme,
        restrict,
        cdr_definition,
        species,
        batch_size,
        ncpu,
        score_threshold,
        nucleotide,
    )
    ncpu, species = call.ncpu, call.species

    column = _sequence_column(sequence_column, backend, nucleotide)
    pairs = list(_iter_id_seq_pairs(sequences, column))
    sequence_ids = [i for i, _ in pairs]
    seqs = [s for _, s in pairs]
    del pairs
    # Every backend leaves these unaligned (numbering.is_alignable).
    too_long = _count_too_long(seqs, backend, call.nucleotide)

    if backend in ("igblastp", "igblastn"):
        ig_results = _run_igblast(backend, sequence_ids, seqs, species, call.restrict, ncpu)
        _notify_too_long(too_long, backend)
        return GracerResults(ig_results)

    opts = _prepare_run(
        call, assign_germline, assign_d_gene, assign_c_gene, fill_fwr1, mutations, top_germlines
    )
    score_threshold = call.score_threshold
    scheme, restrict = opts.scheme, opts.restrict

    # Global dedup distinguishes number() from stream() (which dedups
    # per batch only). Identical sequences across the full input are scanned once.
    all_named, original_to_unique = _dedup_batch(seqs)

    n_unique = len(all_named)
    logger.debug("Aligning %d unique sequence(s) with the %s backend", n_unique, backend)
    _t_hmm = time.perf_counter()
    unique_results: list[SequenceResult] = []
    pre_profiles = _preclass_profiles(backend, species, restrict)
    choose = _frame_chooser(call, opts)

    # number() knows the whole input, so it can size the pool to it rather than
    # gating a jump to ncpu; a width of 1 means the serial path below. With a
    # pool, every unique sequence goes out in a single dispatch: number() keeps
    # all results in memory anyway, so batching would only add serial pool.map
    # overhead (stream() still batches, for bounded memory). Chunks are
    # over-subscribed 4× the pool width; see _hmm_pool_batch.
    pool_width = _pool_width(n_unique, ncpu, backend)
    if pool_width <= 1:
        _input_notices(sequence_ids, seqs, call.nucleotide)
        # pyhmmer threads its own scan, so hmmer takes the whole input in one
        # call; the nw kernel is single-threaded and runs batch by batch.
        serial_batch = max(1, n_unique) if backend == "hmmer" else batch_size
        for batch_seqs in map(list, batched(all_named, serial_batch)):
            aligned, nt_meta = _translated(choose, batch_seqs, ncpu)
            unique_results.extend(
                _align_and_number_serial(
                    aligned,
                    backend,
                    pre_profiles,
                    ncpu,
                    score_threshold,
                    opts,
                    nt_meta,
                )
            )
    else:
        initializer, initargs = _pool_init_for(backend, species, restrict)
        with _POOL_CTX.Pool(pool_width, initializer=initializer, initargs=initargs) as pool:
            # Checked while the workers import, rather than before spawning them.
            _input_notices(sequence_ids, seqs, call.nucleotide)
            if backend == "nw" and choose is None:
                with _gc_paused():
                    unique_results = _nw_pool_batch(
                        all_named,
                        pool,
                        pool_width * 4,
                        score_threshold,
                        opts,
                    )()
            elif backend == "nw":
                # Nucleotide reads: choose frames and queue one slice per
                # worker in turn, as hmmer pre-classifies below, so the
                # workers start on the first slice while the parent
                # translates the rest. Choosing every frame first left the
                # pool idle for ~1 s per 20k reads.
                slice_len = max(1, math.ceil(len(all_named) / pool_width))
                nw_collectors = []
                for i in range(0, len(all_named), slice_len):
                    aligned, nt_meta = _translated(choose, all_named[i : i + slice_len], ncpu)
                    nw_collectors.append(
                        _nw_pool_batch(aligned, pool, 4, score_threshold, opts, None, nt_meta)
                    )
                with _gc_paused():
                    unique_results = [r for collect in nw_collectors for r in collect()]
            else:
                # Only nw leaves its default unresolved (None); hmmer's is 80.
                assert score_threshold is not None
                # Pre-classify and queue one slice per worker in turn, rather
                # than classifying every sequence before queueing any: the
                # workers start on the first slice while the parent classifies
                # the rest. Four chunks per slice keeps the over-subscription.
                # A nucleotide slice has its frames chosen the same way.
                slice_len = max(1, math.ceil(len(all_named) / pool_width))
                collectors = []
                for i in range(0, len(all_named), slice_len):
                    aligned, nt_meta = _translated(choose, all_named[i : i + slice_len], ncpu)
                    collectors.append(
                        _hmm_pool_batch(
                            aligned,
                            pool,
                            ncpu,
                            4,
                            pre_profiles,
                            score_threshold,
                            opts,
                            None,
                            nt_meta,
                        )
                    )
                with _gc_paused():
                    unique_results = [r for collect in collectors for r in collect()]

    logger.debug("Alignment and numbering took %.3fs", time.perf_counter() - _t_hmm)

    _maybe_notify_unnumbered(unique_results, scheme)
    _notify_too_long(too_long, backend, call.nucleotide)

    # Pooled results were all unpickled in this process; expanding them to
    # input order allocates as much again, so it gets the same GC guard.
    with _gc_paused() if pool_width > 1 else contextlib.nullcontext():
        last = _last_occurrences(original_to_unique, len(unique_results))
        out = [
            _for_input(unique_results[u], s, sid, bool(is_last))
            for s, sid, u, is_last in zip(seqs, sequence_ids, original_to_unique, last)
        ]
        return GracerResults(out)


def stream(
    input: "Iterable[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    restrict: Iterable[str] | None = None,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
    top_germlines: int = 0,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    batch_size: int = 2_000,
    backend: str = "hmmer",
    sequence_column: str | None = None,
    nucleotide: bool = False,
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
        (default ``sequence_aa``; ``sequence`` for nucleotide input). Files are read record by record (FASTA)
        or in chunks (tabular).

    Each result's ``sequence_id`` is set as :func:`number` sets it: the
    record's 0-based position in the input.

    Peak memory is O(``batch_size``).

    Trade-off vs :func:`number`: deduplication is per-batch only. Identical
    sequences that land in different batches are each scanned independently.

    See :func:`number` for full parameter semantics.
    """
    # Fail here, at the call, rather than on the first next(): the generator
    # below runs nothing until it is consumed, and counting a file reads it.
    _validate_top_germlines(top_germlines)
    call = _validate_call(
        input,
        backend,
        scheme,
        restrict,
        cdr_definition,
        species,
        batch_size,
        ncpu,
        score_threshold,
        nucleotide,
    )
    return _stream_iter(
        _iter_id_seq_pairs(input, _sequence_column(sequence_column, backend, nucleotide)),
        call,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        fill_fwr1=fill_fwr1,
        mutations=mutations,
        top_germlines=top_germlines,
        batch_size=batch_size,
        # A path can be counted before the walk starts, which lets the pool be
        # sized once rather than ramped. An iterable or generator cannot, and
        # falls back to the ramp.
        _total_hint=_count_input_sequences(input),
    )


def _stream_iter(
    pairs: Iterable[tuple[int, str]],
    call: _Call,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    mutations: bool = False,
    top_germlines: int = 0,
    batch_size: int = 2_000,
    _emit_rows: bool | None = None,
    _pool_holder: dict[str, Any] | None = None,
    _total_hint: int | None = None,
) -> Iterator[Any]:
    """Internal streaming implementation over ``(id, sequence)`` pairs, with
    the options :func:`_validate_call` resolved. Callers should use
    :func:`stream`.

    Two private modes serve :func:`annotate`: with ``_emit_rows`` set (to
    ``annotate_regions``) the generator yields one
    :class:`_RowBatch` per batch — AIRR rows built inside the pool workers —
    instead of SequenceResults. With
    ``_pool_holder`` given, any Pool this generator spawns is stored under
    ``"pool"`` and left running for the caller, which sizes its formatting
    pool from it and then terminates it (see
    ``output.parallel_writer._formatting_pool``).
    """
    backend, ncpu, species = call.backend, call.ncpu, call.species

    # The igblast backends never see the rows mode — annotate() routes only
    # hmmer/nw there.
    # Sequences over the length cap, reported once the input is exhausted.
    too_long = 0
    if backend in ("igblastp", "igblastn"):
        for ig_batch in batched(pairs, batch_size):
            ig_seqs = [s for _, s in ig_batch]
            too_long += _count_too_long(ig_seqs, backend)
            yield from _run_igblast(
                backend,
                [i for i, _ in ig_batch],
                ig_seqs,
                species,
                call.restrict,
                ncpu,
            )
        _notify_too_long(too_long, backend)
        return

    opts = _prepare_run(
        call, assign_germline, assign_d_gene, assign_c_gene, fill_fwr1, mutations, top_germlines
    )
    score_threshold = call.score_threshold
    scheme, restrict = opts.scheme, opts.restrict

    # Each warning is issued once per call, not once per batch.
    unnumbered_warned = False

    def _finish(
        unique_out: Any,
        batch: list[str],
        batch_to_unique: list[int],
        ids: list[int],
    ) -> Iterator[Any]:
        """Expand one batch's unique results back to input order."""
        nonlocal unnumbered_warned
        if _emit_rows is None:
            if not unnumbered_warned:
                unnumbered_warned = _maybe_notify_unnumbered(unique_out, scheme)
            last = _last_occurrences(batch_to_unique, len(unique_out))
            for s, sid, u, is_last in zip(batch, ids, batch_to_unique, last):
                yield _for_input(unique_out[u], s, sid, bool(is_last))
        else:
            if not unnumbered_warned:
                unnumbered_warned = _notify_unnumbered(unique_out.unnumbered, scheme)
            yield _row_batch(unique_out, ids, batch_to_unique)

    pre_profiles = _preclass_profiles(backend, species, restrict)
    choose = _frame_chooser(call, opts)

    def _pool_dispatch(
        unique_seqs: list[tuple[str, str]],
        pool: _GrowingPool,
        nt_meta: FrameMeta | None,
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
                nt_meta,
            )
        return _nw_pool_batch(
            unique_seqs,
            pool,
            ncpu * 4,
            score_threshold,
            opts,
            _emit_rows,
            nt_meta,
        )

    # The pool is sized from max(_total_hint, unique sequences seen so far).
    # A counted input that justifies a pool gets it before the first batch;
    # the count includes duplicates, as the width always has. An uncounted
    # input, or one the count undercounts (CR-only line endings), spawns once
    # the running count justifies two workers and grows from there.
    hint = _total_hint or 0
    pool: _GrowingPool | None = None
    seen_unique = 0
    # One pooled batch stays queued while the previous one is collected and
    # yielded, so reading, pre-classifying and dedup of the next batch, and
    # whatever the consumer does with this one (the writer's spill), overlap
    # the workers' compute instead of idling them. Batches still come out in
    # input order.
    pending: tuple[Callable[[], Any], list[str], list[int], list[int]] | None = None
    unalignable_warned = nucleotide_warned = False
    try:
        for items in batched(pairs, batch_size):
            ids = [i for i, _ in items]
            batch = [s for _, s in items]
            too_long += _count_too_long(batch, backend, call.nucleotide)
            if call.nucleotide:
                if not unalignable_warned:
                    unalignable_warned = _maybe_notify_untranslatable(ids, batch)
            else:
                if not unalignable_warned:
                    unalignable_warned = _maybe_notify_unalignable(ids, batch)
                if not nucleotide_warned:
                    nucleotide_warned = _maybe_notify_nucleotide(ids, batch)
            unique_seqs, batch_to_unique = _dedup_batch(batch)
            # Each read's frame is chosen here, in the parent, so the next
            # batch's overlaps the workers' compute as pre-classifying does.
            unique_seqs, nt_meta = _translated(choose, unique_seqs, ncpu)
            seen_unique += len(unique_seqs)
            width = _pool_width(max(hint, seen_unique), ncpu, backend)
            if pool is None and width > 1:
                pool = _GrowingPool(_POOL_CTX, width, *_pool_init_for(backend, species, restrict))
                if _pool_holder is not None:
                    # Hand the pool to the caller instead of terminating it on exit.
                    _pool_holder["pool"] = pool
            elif pool is not None and seen_unique > hint:
                _grow_stream_pool(pool, seen_unique, ncpu, backend)
            if pool is not None:
                queued = (_pool_dispatch(unique_seqs, pool, nt_meta), batch, batch_to_unique, ids)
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
                ncpu,
                score_threshold,
                opts,
                nt_meta,
            )
            unique_out = results if _emit_rows is None else _rows_from_results(results, _emit_rows)
            yield from _finish(unique_out, batch, batch_to_unique, ids)
        if pending is not None:
            collect, p_batch, p_to_unique, p_ids = pending
            yield from _finish(collect(), p_batch, p_to_unique, p_ids)
        _notify_too_long(too_long, backend, call.nucleotide)
    finally:
        # Generators can be abandoned mid-iteration; terminate() matches what
        # `with Pool(...)` would have done on exit. When the pool was handed
        # to a holder, its owner terminates it instead.
        if pool is not None and _pool_holder is None:
            pool.terminate()
            pool.join()
