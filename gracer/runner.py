import gzip
import logging
import math
import os
import time
from collections import defaultdict
from itertools import chain as _chain
from itertools import islice
import multiprocessing
from multiprocessing import Pool
from typing import IO, Any, Callable, Generator, Iterable, Iterator, TypeVar

_POOL_CTX = multiprocessing.get_context("spawn")

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from .exceptions import SchemeError, SequenceError
from .annotation.germline import IMGT_N_STATES  # noqa: F401 — re-exported for callers
from .annotation.germline import all_germlines  # noqa: F401 — re-exported; cli imports via runner
from .annotation.germline import _batch_germline_assignment, _ensure_loaded
from .annotation.germline import all_species as all_species  # noqa: F401 — re-exported; cli imports via runner
from .numbering.hmm import HMM_path, check_for_j, run_hmmer  # noqa: F401 — re-exported
from .numbering.profile_nw import run_profile_nw, get_filtered_profiles, _process_sequence, predict_chain_types
from .models import DomainResult, GracerResults, SequenceResult  # noqa: F401 — re-exported
from .annotation.output import airr_tsv_output as airr_tsv_output  # noqa: F401 — re-exported for __init__ and cli
from .annotation.output import extract_regions as extract_regions  # noqa: F401 — re-exported for callers
from .annotation.output import results_to_dataframe as results_to_dataframe
from .numbering.schemes import (
    number_aho,
    number_chothia_heavy,
    number_chothia_light,
    number_imgt,
    number_kabat_heavy,
    number_kabat_light,
    number_martin_heavy,
    number_martin_light,
    number_wolfguy_heavy,
    number_wolfguy_light,
)

amino_acids = sorted(list("QWERTYIPASDFGHKLCVNM"))
# IUPAC degenerate codes accepted by HMMER3/pyhmmer: X=any, B=Asp/Asn, Z=Glu/Gln, J=Leu/Ile
set_amino_acids = set(amino_acids) | {"X", "B", "Z", "J", "*"}
anarci_path = os.path.split(__file__)[0]

_StateVector = list[tuple[tuple[int, str], int | None]]
_Numbering = list[tuple[tuple[int, str], str]]
_NumberFn = Callable[
    [_StateVector, str, str | None],
    tuple[_Numbering, int | None, int | None],
]

valid_schemes = frozenset(["imgt", "chothia", "kabat", "martin", "aho", "wolfguy"])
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
    ("kabat", "H"): lambda sv, seq, ct: number_kabat_heavy(sv, seq),
    ("kabat", "K"): lambda sv, seq, ct: number_kabat_light(sv, seq),
    ("kabat", "L"): lambda sv, seq, ct: number_kabat_light(sv, seq),
    ("martin", "H"): lambda sv, seq, ct: number_martin_heavy(sv, seq),
    ("martin", "K"): lambda sv, seq, ct: number_martin_light(sv, seq),
    ("martin", "L"): lambda sv, seq, ct: number_martin_light(sv, seq),
    ("aho", None): lambda sv, seq, ct: number_aho(sv, seq, ct),
    ("wolfguy", "H"): lambda sv, seq, ct: number_wolfguy_heavy(sv, seq),
    ("wolfguy", "K"): lambda sv, seq, ct: number_wolfguy_light(sv, seq),
    ("wolfguy", "L"): lambda sv, seq, ct: number_wolfguy_light(sv, seq),
}


class HMMscanError(Exception):
    def __init__(self, message: str) -> None:
        super(HMMscanError, self).__init__(message)


## Utility functions ##


def read_fasta(filename: str) -> Generator[tuple[str, str], None, None]:
    """
    Read a fasta file (plain or gzipped) and yield (description, sequence) tuples.
    Streams records one at a time to avoid loading millions of sequences into memory.
    """
    opener = (
        gzip.open(filename, "rt") if filename.endswith(".gz") else open(filename, "r")
    )
    with opener as fh:
        for r in SeqIO.parse(fh, "fasta"):  # type: ignore[no-untyped-call]
            yield (r.description, str(r.seq))


def write_fasta(sequences: list[tuple[str, str]], f: IO[str]) -> None:
    """
    Write a list of (name, sequence) tuples to an open file handle.
    """
    records = [SeqRecord(Seq(seq), id=name, description="") for name, seq in sequences]
    SeqIO.write(records, f, "fasta")


def validate_sequence(sequence: str) -> bool:
    """
    Check whether a sequence is a protein sequence or if someone has submitted something nasty.
    """
    if len(sequence) >= 10000:
        raise SequenceError("Sequence too long (must be < 10000 residues).")
    unknown = set(sequence.upper()) - set_amino_acids
    if unknown:
        raise SequenceError(
            f"Unknown amino acid letter found in sequence: {', '.join(sorted(unknown))}"
        )
    return True


_T = TypeVar("_T")


# Pool startup + IPC pickling overhead only pays off on very large batches.
# HMMER backend threshold lowered: the pool is now created once outside the batch
# loop (amortising spawn cost), so the per-batch threshold can be much smaller.
_POOL_THRESHOLD_HMMER   = 1_000
_POOL_THRESHOLD_PROFILE = 7_500

_H_RESTRICT  = frozenset({"H"})
_KL_RESTRICT = frozenset({"K", "L"})


def _grouper(n: int, iterable: Any) -> Iterator[list]:
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def _number_worker(
    args: tuple,
) -> list:
    sequences, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species = args
    return number_sequences_from_alignment(
        sequences, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species
    )


def _nw_align_and_number_worker(args: tuple) -> list:
    """Combined profile-NW alignment + numbering worker for Pool.map.

    Accepts raw sequences and pre-filtered profiles; returns SequenceResult
    objects.  Combining both phases in one worker eliminates the ~455 MB
    state-vector IPC that would result from splitting alignment and numbering
    across separate Pool calls.
    """
    (
        chunk_seqs, sp_profiles, bit_score_threshold, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    ) = args
    alignments = [
        _process_sequence(seq, sp_profiles, bit_score_threshold)
        for _, seq in chunk_seqs
    ]
    check_for_j(chunk_seqs, alignments)
    return number_sequences_from_alignment(
        chunk_seqs, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species
    )


def _hmmer_scan_batch(
    batch_seqs: list[tuple[str, str]],
    pre_profiles: list,
    ncpu: int,
    database: str,
    bit_score_threshold: float,
    hmmer_species: list[str] | None,
    user_restrict: frozenset[str] | set[str],
) -> list:
    """HMMER scan with score-only NW pre-classification to restrict profiles.

    Groups sequences by predicted chain-type class ('H', 'KL', or None) and
    runs a separate hmmscan per group with a narrowed profile set, then
    reassembles results in input order.  Sequences whose classification is
    uncertain (non-antibody, low score, or both H and KL above threshold)
    fall back to user_restrict unchanged — identical behaviour to no pre-
    classification.  HMMER multi-domain detection is fully preserved: a
    pre-classified H sequence can still have multiple H-domain hits.
    """
    user_frozen = frozenset(user_restrict)

    # Only pre-classify when the user restrict spans *both* H and KL classes.
    # If it is already narrowed to one class (e.g. restrict={'H'}), the
    # classification step would add NW overhead without reducing the HMMER
    # search space, so we skip it and go straight to a single hmmscan call.
    h_allowed  = bool(user_frozen & _H_RESTRICT)
    kl_allowed = bool(user_frozen & _KL_RESTRICT)
    if not (h_allowed and kl_allowed):
        return run_hmmer(
            batch_seqs,
            hmm_database=database,
            ncpu=ncpu,
            bit_score_threshold=bit_score_threshold,
            hmmer_species=hmmer_species,
            restrict=user_restrict,
        )

    raw_seqs = [seq for _, seq in batch_seqs]
    predictions = predict_chain_types(raw_seqs, pre_profiles, bit_score_threshold, ncpu)

    def _eff_restrict(pred: str | None) -> frozenset[str]:
        if pred == "H":
            narrowed = user_frozen & _H_RESTRICT
            return narrowed if narrowed else user_frozen
        if pred == "KL":
            narrowed = user_frozen & _KL_RESTRICT
            return narrowed if narrowed else user_frozen
        return user_frozen

    groups: dict[frozenset[str], list[tuple[int, tuple[str, str]]]] = defaultdict(list)
    for idx, (pred, named_seq) in enumerate(zip(predictions, batch_seqs)):
        groups[_eff_restrict(pred)].append((idx, named_seq))

    alignments: list = [None] * len(batch_seqs)
    for eff_restrict, members in groups.items():
        group_seqs = [ns for _, ns in members]
        group_alns = run_hmmer(
            group_seqs,
            hmm_database=database,
            ncpu=ncpu,
            bit_score_threshold=bit_score_threshold,
            hmmer_species=hmmer_species,
            restrict=eff_restrict,
        )
        for (orig_idx, _), aln in zip(members, group_alns):
            alignments[orig_idx] = aln
    return alignments


def _fix_heavy_fwr3_cdr3_boundary(
    state_vector: _StateVector,
    sequence: str,
) -> _StateVector:
    """
    Heavy-chain IMGT position 104 is the conserved Cys that marks FWR3/CDR3 end.
    For very long CDR3s the HMM/NW alignment may place the conserved C at an
    earlier IMGT position (e.g. 91) and then absorb the downstream CDR3 residues
    into the tail of FWR3, severely shortening the reported CDR3.

    Detection: IMGT 104 is not Cys, but a Cys match exists in IMGT [85, 103].
    Correction:
      1. Collect "extra FWR3" residues (matches after the true C up to IMGT 104).
      2. Add explicit deletions for those vacated FWR3 positions (c_j+1 … 104).
      3. Promote the first extra residue to a CDR3 match at IMGT 105 (triggers the
         FWR3→CDR3 region transition in _number_regions).
      4. Relabel remaining extras + the original IMGT-105 match as CDR3 insertions
         at IMGT 106 (outside every smooth_insertions buffer zone).
    """
    # Find the entry at IMGT 104
    pos104_aa: str | None = None
    for (j, st), si in state_vector:
        if j == 104 and st == 'm' and si is not None:
            pos104_aa = sequence[si]
            break

    if pos104_aa == 'C':
        return state_vector  # Correctly anchored — nothing to fix

    # Find the LAST Cys match in IMGT [85, 103]
    c_idx: int | None = None
    c_j: int = 0
    for idx, ((j, st), si) in enumerate(state_vector):
        if 85 <= j <= 103 and st == 'm' and si is not None and sequence[si] == 'C':
            c_idx = idx
            c_j = j

    if c_idx is None:
        return state_vector  # No candidate C found

    # Collect extra FWR3 match entries (between C and IMGT 104, inclusive)
    extra_sis: list[int] = []
    for (j, st), si in state_vector[c_idx + 1:]:
        if j > 104:
            break
        if st == 'm' and si is not None:
            extra_sis.append(si)

    if len(extra_sis) < 3:
        return state_vector  # Too few extra residues; likely a genuine short tail

    # Find first CDR3 match entry (IMGT >= 105)
    cdr3_start_idx: int | None = None
    cdr3_start_si: int | None = None
    for idx, ((j, st), si) in enumerate(state_vector):
        if j >= 105 and st == 'm' and si is not None:
            cdr3_start_idx = idx
            cdr3_start_si = si
            break

    if cdr3_start_idx is None:
        return state_vector  # No CDR3 found

    # Build the corrected state vector
    new_sv: _StateVector = list(state_vector[:c_idx + 1])

    # Fill vacated FWR3 positions with explicit deletions
    for j in range(c_j + 1, 105):
        new_sv.append(((j, 'd'), None))

    # First extra residue → CDR3 match at 105 (triggers region→CDR3 in _number_regions)
    new_sv.append(((105, 'm'), extra_sis[0]))

    # Remaining extras + original IMGT-105 match → CDR3 insertions at 106
    # (IMGT 106 is outside all smooth_insertions buffer zones, so they survive intact)
    for si in extra_sis[1:]:
        new_sv.append(((106, 'i'), si))
    new_sv.append(((106, 'i'), cdr3_start_si))

    # Keep the rest of the original state vector (CDR3 from IMGT 106 onward, FWR4)
    new_sv.extend(state_vector[cdr3_start_idx + 1:])
    return new_sv


def number_sequence_from_alignment(
    state_vector: _StateVector,
    sequence: str,
    scheme: str = "imgt",
    chain_type: str | None = None,
) -> tuple[_Numbering, int | None, int | None]:
    """
    Given you have an alignment. Give back the numbering

    @param state_vector: List of states from the hmm. Effectively these are imgt columns but CDR3 has not been redone.
    @param sequence: The original sequence string or list.
    @param scheme: The numbering scheme to apply
    @param chain_type: The type of chain to apply numbering for. Some schemes do not require this (IMGT). Others (e.g. Chothia/Wolfguy) do.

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


_DEFAULT_ALLOW = frozenset(["H", "K", "L", "A", "B", "G", "D"])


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
    pending_germline: list[tuple[int, int, _StateVector, str, str, str, str, str | None]] = []

    for (name, seq), (hit_table, state_vectors, details_list, top_score) in zip(
        sequences, alignments
    ):
        domains = []
        for state_vector, details in zip(state_vectors, details_list):
            details["scheme"] = scheme

            if state_vector and details["chain_type"] in restrict:
                try:
                    ct = details["chain_type"]
                    if ct == 'H':
                        state_vector = _fix_heavy_fwr3_cdr3_boundary(state_vector, seq)
                    numbering, start, end = number_sequence_from_alignment(
                        state_vector,
                        seq,
                        scheme=scheme,
                        chain_type=ct,
                    )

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
                            hmm_top_score=top_score,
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
        domain_data = [(sv, seq, ct, cdr3, c_tail, sp) for _, _, sv, seq, ct, cdr3, c_tail, sp in pending_germline]
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(domain_data, species, assign_d_gene, assign_c_gene)
        logging.debug("[timing] Germline assignment (%d domains): %.3fs", len(pending_germline), time.perf_counter() - _t_germ)
        for (res_idx, dom_idx, _, _, _, _, _, _), germlines in zip(
            pending_germline, germline_results
        ):
            results[res_idx].domains[dom_idx].germlines = germlines

    return results


def run_gracer(
    sequences: list[str],
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 10_000,
    backend: str = "hmmer",
    igblastp: bool = False,
    igblastn: bool = False,
    annotate_regions: bool = False,
) -> GracerResults:
    """
    Accepts a list of amino-acid sequence strings. Returns GracerResults,
    one SequenceResult per input sequence in the same order.

    backend selects the alignment engine:
      "hmmer"      – pyhmmer hmmscan (default, most accurate, supports multi-domain).
      "profile_nw" – profile Needleman-Wunsch (~3x faster with numba, single domain only).

    igblastp=True routes through igblastp instead of the HMM pipeline (AA input).
    igblastn=True routes through igblastn instead of the HMM pipeline (NT input).
    scheme/backend are ignored in igblast modes.

    batch_size controls how many unique sequences are passed to the scanner at once.
    """
    if species is None:
        species = ["Homo sapiens", "Mus musculus"]

    if ncpu is None:
        ncpu = os.cpu_count() or 1

    if igblastp:
        from .annotation.igblast import run_igblastp
        for s in sequences:
            validate_sequence(s)
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(run_igblastp(named, species=species, restrict=restrict, ncpu=ncpu), annotate_regions)

    if igblastn:
        from .annotation.igblast import run_igblastn
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu), annotate_regions)

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )

    _ensure_loaded()

    # ── Validate all sequences before any work ────────────────────────────────
    for s in sequences:
        validate_sequence(s)

    # ── Deduplicate by sequence content ──────────────────────────────────────
    seen: dict[str, int] = {}
    unique_sequences: list[tuple[str, str]] = []
    original_to_unique = []
    for s in sequences:
        if s not in seen:
            seen[s] = len(unique_sequences)
            unique_sequences.append((str(len(unique_sequences)), s))
        original_to_unique.append(seen[s])

    # ── Batch HMM scan + numbering ────────────────────────────────────────────
    n_unique = len(unique_sequences)
    logging.info(
        "[1/2] Scanning %d unique sequence(s) with HMM (batch_size=%d)...",
        n_unique,
        batch_size,
    )
    _t_hmm = time.perf_counter()

    unique_results: list[SequenceResult] = []
    _hmmer_species = species if assign_germline else None
    if backend == "profile_nw" and ncpu > 1:
        # Create the Pool once for all batches: macOS spawn mode pays ~1-2 s
        # per Pool creation, so re-creating it per batch_size chunk is expensive.
        sp_profiles = get_filtered_profiles(database, _hmmer_species, restrict)
        with _POOL_CTX.Pool(ncpu) as pool:
            for batch_seqs in _grouper(batch_size, unique_sequences):
                chunksize = max(1, math.ceil(len(batch_seqs) / ncpu))
                worker_args = [
                    (
                        batch_seqs[i : i + chunksize],
                        sp_profiles,
                        bit_score_threshold,
                        scheme,
                        restrict,
                        assign_germline,
                        assign_d_gene,
                        assign_c_gene,
                        species,
                    )
                    for i in range(0, len(batch_seqs), chunksize)
                ]
                unique_results.extend(
                    _chain.from_iterable(pool.map(_nw_align_and_number_worker, worker_args))
                )
    elif backend == "hmmer" and ncpu > 1:
        # Pool created once for all batches to amortise macOS spawn cost (~1-2 s).
        # Score-only NW pre-classification narrows the HMMER profile search space
        # per batch, then the persistent pool handles parallel numbering + germline.
        pre_profiles = get_filtered_profiles(database, _hmmer_species, restrict=None)
        with _POOL_CTX.Pool(ncpu) as pool:
            for batch_seqs in _grouper(batch_size, unique_sequences):
                alignments = _hmmer_scan_batch(
                    batch_seqs, pre_profiles, ncpu, database,
                    bit_score_threshold, _hmmer_species, restrict,
                )
                check_for_j(batch_seqs, alignments)
                if len(batch_seqs) >= _POOL_THRESHOLD_HMMER:
                    chunksize = max(1, math.ceil(len(batch_seqs) / ncpu))
                    num_worker_args = [
                        (sc, ac, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species)
                        for sc, ac in zip(
                            _grouper(chunksize, batch_seqs), _grouper(chunksize, alignments)
                        )
                    ]
                    unique_results.extend(
                        _chain.from_iterable(pool.map(_number_worker, num_worker_args))
                    )
                else:
                    unique_results.extend(
                        number_sequences_from_alignment(
                            batch_seqs, alignments, scheme, restrict,
                            assign_germline, assign_d_gene, assign_c_gene, species,
                        )
                    )
    else:
        # Serial path: ncpu == 1 (profile_nw or hmmer).
        pre_profiles = (
            get_filtered_profiles(database, _hmmer_species, restrict=None)
            if backend == "hmmer" else None
        )
        for batch_seqs in _grouper(batch_size, unique_sequences):
            if backend == "hmmer":
                alignments = _hmmer_scan_batch(
                    batch_seqs, pre_profiles, 1, database,
                    bit_score_threshold, _hmmer_species, restrict,
                )
            else:
                alignments = run_profile_nw(
                    batch_seqs,
                    ncpu=1,
                    hmm_database=database,
                    bit_score_threshold=bit_score_threshold,
                    hmmer_species=_hmmer_species,
                    restrict=restrict,
                )
            check_for_j(batch_seqs, alignments)
            unique_results.extend(
                number_sequences_from_alignment(
                    batch_seqs, alignments, scheme, restrict,
                    assign_germline, assign_d_gene, assign_c_gene, species,
                )
            )

    logging.debug("[timing] Total HMM+numbering: %.3fs", time.perf_counter() - _t_hmm)

    # ── Re-expand to original input order ────────────────────────────────────
    return GracerResults([
        SequenceResult(
            sequence=s,
            domains=unique_results[unique_idx].domains,
            top_score=unique_results[unique_idx].top_score,
            hit_table=unique_results[unique_idx].hit_table,
        )
        for s, unique_idx in zip(sequences, original_to_unique)
    ], annotate_regions)


def stream_gracer(
    sequences: Iterable[str],
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 10_000,
    backend: str = "hmmer",
    igblastp: bool = False,
    igblastn: bool = False,
) -> Iterator[SequenceResult]:
    """
    Generator variant of run_gracer. Yields one SequenceResult per input
    sequence in order, processing in batches of batch_size.

    Unlike run_gracer, peak memory is O(batch_size) regardless of total
    input size — results are yielded and discarded as each batch completes.
    Accepts any iterable (list, generator, file lines) so sequences can be
    streamed from disk without loading everything upfront.

    Trade-off vs run_gracer: deduplication is per-batch only. Identical
    sequences that land in different batches are each scanned independently.
    """
    if species is None:
        species = ["Homo sapiens", "Mus musculus"]

    if ncpu is None:
        ncpu = os.cpu_count() or 1

    if igblastp:
        from .annotation.igblast import run_igblastp
        for batch in _grouper(batch_size, sequences):
            for s in batch:
                validate_sequence(s)
            named = [(str(i), s) for i, s in enumerate(batch)]
            yield from run_igblastp(named, species=species, restrict=restrict, ncpu=ncpu)
        return

    if igblastn:
        from .annotation.igblast import run_igblastn
        for batch in _grouper(batch_size, sequences):
            named = [(str(i), s) for i, s in enumerate(batch)]
            yield from run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu)
        return

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )

    _ensure_loaded()

    _sg_hmmer_species = species if assign_germline else None
    _sg_pre_profiles = (
        get_filtered_profiles(database, _sg_hmmer_species, restrict=None)
        if backend == "hmmer" else None
    )

    def _process_batches(nw_pool, num_pool) -> Iterator[SequenceResult]:
        for batch in _grouper(batch_size, sequences):
            # ── Validate ─────────────────────────────────────────────────────
            for s in batch:
                validate_sequence(s)

            # ── Deduplicate within batch ──────────────────────────────────────
            seen: dict[str, int] = {}
            unique_seqs: list[tuple[str, str]] = []
            batch_to_unique: list[int] = []
            for s in batch:
                if s not in seen:
                    seen[s] = len(unique_seqs)
                    unique_seqs.append((str(len(unique_seqs)), s))
                batch_to_unique.append(seen[s])

            # ── Scan + numbering ──────────────────────────────────────────────
            _t_hmm = time.perf_counter()
            if nw_pool is not None:
                # Profile-NW: combined alignment + numbering + germline in workers.
                chunksize = max(1, math.ceil(len(unique_seqs) / ncpu))
                worker_args = [
                    (
                        unique_seqs[i : i + chunksize],
                        sp_profiles,
                        bit_score_threshold,
                        scheme,
                        restrict,
                        assign_germline,
                        assign_d_gene,
                        assign_c_gene,
                        species,
                    )
                    for i in range(0, len(unique_seqs), chunksize)
                ]
                unique_results: list[SequenceResult] = list(
                    _chain.from_iterable(nw_pool.map(_nw_align_and_number_worker, worker_args))
                )
                logging.debug("[timing] Profile NW align+number (%d seqs): %.3fs", len(unique_seqs), time.perf_counter() - _t_hmm)
            else:
                # HMMER (with optional numbering pool) or serial profile-NW.
                if _sg_pre_profiles is not None:
                    alignments = _hmmer_scan_batch(
                        unique_seqs, _sg_pre_profiles, ncpu, database,
                        bit_score_threshold, _sg_hmmer_species, restrict,
                    )
                else:
                    alignments = run_profile_nw(
                        unique_seqs,
                        ncpu=ncpu,
                        hmm_database=database,
                        bit_score_threshold=bit_score_threshold,
                        hmmer_species=_sg_hmmer_species,
                        restrict=restrict,
                    )
                check_for_j(unique_seqs, alignments)
                logging.debug("[timing] HMM scan (%d seqs): %.3fs", len(unique_seqs), time.perf_counter() - _t_hmm)

                _t_num = time.perf_counter()
                if num_pool is not None and len(unique_seqs) >= _POOL_THRESHOLD_HMMER:
                    chunksize = max(1, math.ceil(len(unique_seqs) / ncpu))
                    num_worker_args = [
                        (sc, ac, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species)
                        for sc, ac in zip(
                            _grouper(chunksize, unique_seqs), _grouper(chunksize, alignments)
                        )
                    ]
                    unique_results = list(
                        _chain.from_iterable(num_pool.map(_number_worker, num_worker_args))
                    )
                else:
                    unique_results = number_sequences_from_alignment(
                        unique_seqs, alignments, scheme, restrict,
                        assign_germline, assign_d_gene, assign_c_gene, species,
                    )
                logging.debug("[timing] Numbering (%d seqs): %.3fs", len(unique_seqs), time.perf_counter() - _t_num)

            # ── Yield in batch input order ────────────────────────────────────
            for s, unique_idx in zip(batch, batch_to_unique):
                r = unique_results[unique_idx]
                yield SequenceResult(
                    sequence=s,
                    domains=r.domains,
                    top_score=r.top_score,
                    hit_table=r.hit_table,
                )

    if backend == "profile_nw" and ncpu > 1:
        # Create the NW pool once for all batches to amortise macOS spawn cost.
        sp_profiles = get_filtered_profiles(database, _sg_hmmer_species, restrict)
        with _POOL_CTX.Pool(ncpu) as pool:
            yield from _process_batches(nw_pool=pool, num_pool=None)
    elif backend == "hmmer" and ncpu > 1:
        # Create a numbering pool once for all HMMER batches.
        with _POOL_CTX.Pool(ncpu) as pool:
            yield from _process_batches(nw_pool=None, num_pool=pool)
    else:
        yield from _process_batches(nw_pool=None, num_pool=None)
