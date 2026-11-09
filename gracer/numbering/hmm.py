"""
HMM interaction layer: running pyhmmer and parsing hit results into IMGT state
vectors.

Long-CDR3 handling: the germline HMMs concatenate 108 V-region columns + 20
J-region columns, and the CDR3 junction is modelled as insertions emitted from
state I108 (the V-J boundary). We rewrite the I→I transition at position 108
from the hmmbuild-estimated ~0.46 to 0.93, which lets the HMM natively span
CDR3s up to ~40 AA without post-hoc rescue heuristics. See
_tune_junction_transitions.

Attribution: the N- and C-terminal extension rules in ``_hmm_alignment_to_states``
and the greedy non-overlapping-domain selection in ``_parse_hmmer_query`` derived
from ANARCI. See LICENSE.ANARCI.
"""

from __future__ import annotations

import functools
import os
from collections import Counter
from typing import Any, NamedTuple

import numpy as np
import pyhmmer

from ..annotation.germline import (
    IMGT_J_COMPLETE_STATE,
    IMGT_N_STATES,
    _ensure_loaded,
    all_germlines,
)
from ..exceptions import AlignmentError, DatabaseError
from ..germline_db import key_to_label
from ..loci import IG_CHAINS
from ..paths import HMM_DIR, INSTALL_MARKER
from . import DELETE, INSERT, MATCH, AlignmentResult, StateVector, is_alignable


def _as_str(val: bytes | str) -> str:
    return val.decode() if isinstance(val, bytes) else val


def species_filter(species: list[str] | None) -> frozenset[str] | None:
    """The species labels an HMM must carry to be scanned; None means no
    filter. Matched exactly against the HMM's species, as the NW profiles
    are (profiles.get_filtered_profiles), so ``'Mus musculus'`` does not
    also select a ``Mus_musculus_castaneus`` HMM."""
    return frozenset(species) if species else None


def _split_hmm_name(name: str) -> tuple[str, str]:
    """``'Homo_sapiens_H'`` → ``('Homo sapiens', 'H')``. Every germline HMM is
    named ``<species key>_<chain type>``."""
    key, _, chain = name.rpartition("_")
    return key_to_label(key), chain


# Module-level HMM cache: (database, restrict, species) -> list of pyhmmer HMM objects.
# Populated lazily on first use so the file is only read once per (database, filter) combination.
_hmm_cache: dict[tuple[Any, ...], list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]]] = {}

# ── Junction transition tuning ───────────────────────────────────────────────
# The germline HMMs concatenate 108 V-region columns + 20 J-region columns (128
# states for VH/TCR, 127 for VK/VL); CDR3 is modelled as insertions emitted from
# state I108. hmmbuild estimates I→I there at ~0.46 (mean insertion ~1.9
# residues), far shorter than a real HCDR3 (median 15 AA, tail 40+), so long
# CDR3s cost more than the J score offsets and hmmscan drops J. Boosting I→I at
# position 108, and nowhere else, lets the HMM span them natively.
#
# The usable window depends on the training set. Swept against the two guard
# sequences in tests/test_long_cdr3_numbering.py (an OAS heavy that misanchors
# the Cys at IMGT 104; a 63-AA synthetic CDR3) and on 10k-read datasets with
# benchmarks/qualitative/junction_ii_sensitivity.py, over GENE-DB human IGH
# rebuilt from 25% / 50% / all *01 V genes and from every allele, OGRDB human,
# and a multi-species heavy set (2026-10):
#   * the synthetic CDR3 needs >= 0.90-0.92 depending on the training set
#     (0.92 for the all-allele and 25%-gene sets; 0.95 for the mouse HMM, a
#     cross-species case mouse CDR3 lengths don't call for), or J is dropped;
#   * the Cys misanchor appears from 0.95-0.99 where it appears at all; in four
#     of eleven sets it misanchors at every value, untuned included, so that
#     edge depends on which V genes are present rather than on I→I.
# 0.93 clears every human/alpaca lower edge and sits below every observed
# upper edge. 0.94 would too, but at 0.94 HMMER splits a CAP351 family with a
# ~20-residue FR3 insertion into two sub-threshold domains (116 bits as one
# domain at <= 0.93; 49 + 76 at 0.94), so the read goes unnumbered. On bulk data the value hardly matters: anywhere in 0.80-0.99
# changes final IMGT numbering for <= 0.32% of human heavy domains (0.58% for
# alpaca on camel reads), and nothing on kappa or lambda.
#
# IG chains only: TCR CDR3s are shorter (TRB median ~13, TRA ~12), and the same
# boost shifts their CDR3/FWR4 residues by one IMGT position.
_JUNCTION_STATE = 108  # V-J boundary in the concatenated 108+20 HMM
_JUNCTION_II = 0.93  # I→I probability at the V-J boundary (see sweep above)
_JUNCTION_IM = 1.0 - _JUNCTION_II
_IG_CHAINS = IG_CHAINS  # module-level so benchmarks can patch the boost off


def _tune_junction_transitions(hmm: pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]) -> None:
    """Rewrite the V-J boundary I→I / I→M transitions in-place.

    Skips HMMs whose length doesn't match the standard 108+J concatenation
    (custom HMMs from user builds may not follow that layout), and skips TCR
    HMMs whose CDR3 distribution is too narrow for the IG-calibrated boost.
    """
    if hmm.M < _JUNCTION_STATE + 1:
        return
    if _split_hmm_name(_as_str(hmm.name))[1] not in _IG_CHAINS:
        return
    t = hmm.transition_probabilities  # type: ignore[attr-defined]
    t[_JUNCTION_STATE][3] = _JUNCTION_IM  # I → M
    t[_JUNCTION_STATE][4] = _JUNCTION_II  # I → I


# '.' is the gap byte in both alignment rows: in hmm_sequence it marks an
# insertion (no model state), in posterior_probabilities a deletion (no residue).
_ORD_DOT = ord(".")


def _get_hmms(
    restrict: frozenset[str] | None = None,
    species: frozenset[str] | None = None,
) -> list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]]:
    cache_key = (restrict, species)
    if cache_key not in _hmm_cache:
        hmm_file_path = HMM_DIR / "germline.hmm"
        if INSTALL_MARKER.exists():
            from ..germline_db.builder.config import interrupted_install_message

            raise DatabaseError(interrupted_install_message(HMM_DIR.parent))
        if not hmm_file_path.exists():
            from ..germline_db.builder.config import missing_database_message

            raise DatabaseError(missing_database_message(HMM_DIR.parent))
        with pyhmmer.plan7.HMMFile(hmm_file_path) as hmm_file:
            hmms: list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]] = []
            for hmm in hmm_file:
                name = _as_str(hmm.name)
                hmm_species, chain = _split_hmm_name(name)
                if restrict and chain not in restrict:
                    continue
                if species and hmm_species not in species:
                    continue
                _tune_junction_transitions(hmm)
                hmms.append(hmm)
        _hmm_cache[cache_key] = hmms
    return _hmm_cache[cache_key]


def _forget_database() -> None:
    """Drop the HMMs read from the database and the lengths read from its
    germlines; see germline_db.builder.pipeline._forget_loaded_database."""
    _hmm_cache.clear()
    get_hmm_length.cache_clear()


@functools.cache
def get_hmm_length(species: str, ctype: str) -> int:
    """The last IMGT position a domain of this species and chain type reaches.

    127 where FR4 is 10 residues (kappa, lambda, TRB, and most TRG J genes),
    128 where it is 11. It is the most common J length rather than the
    longest: the C-terminal extension pads a partial FR4 up to it, and human
    TRGJP1/P2 reach 128 while TRGJ1, TRGJ2 and TRGJP stop at 127, so the
    longest would number the first constant-region residue of most TRG chains
    as 128. A J that does reach 128 still gets it from the alignment itself.
    """
    # Cached, so the database must be loaded first: a lookup before it would
    # pin the 128 fallback for the rest of the process.
    _ensure_loaded()
    try:
        alleles = all_germlines["J"][ctype][species]
    except KeyError:
        return IMGT_N_STATES
    lengths = Counter(len(seq.rstrip("-")) for seq in alleles.values())
    return max(lengths, key=lambda n: (lengths[n], n))


def _hmm_alignment_to_states(
    domain: Any,
    order: int,
    n: int,
    seq_length: int,
    hmm_length: int,
) -> StateVector:
    """
    Convert a pyhmmer alignment into an IMGT state vector.

    order      – 0-based index of this domain among all domains for this query
    n          – total number of domains found for this query
    seq_length – full length of the query sequence
    hmm_length – IMGT positions covered by this domain's HMM (from get_hmm_length)
    """
    return _columns_to_states([_alignment_columns(domain, order, n, seq_length, hmm_length)])[0]


# A domain's alignment columns, extensions applied: (reference bytes,
# posterior bytes, first HMM state, last HMM state, first residue), 0-based.
_Columns = tuple[bytes, bytes, int, int, int]


def _alignment_columns(
    domain: Any,
    order: int,
    n: int,
    seq_length: int,
    hmm_length: int,
) -> _Columns:
    """The alignment columns of :func:`_hmm_alignment_to_states`, before they
    are turned into states, so a batch of domains converts in one pass."""
    # Cache the Cython alignment object to avoid repeated property dispatch.
    aln = domain.alignment
    ref_bytes = aln.hmm_sequence.encode("ascii")
    state_bytes = aln.posterior_probabilities.encode("ascii")

    if len(ref_bytes) != len(state_bytes):
        raise AlignmentError(
            "Aligned reference and state strings had different lengths. Don't know how to handle"
        )

    # pyhmmer uses 1-based inclusive coordinates; convert to 0-based half-open.
    hmm_start = aln.hmm_from - 1
    hmm_end = aln.hmm_to
    seq_start = aln.target_from - 1
    seq_end = aln.target_to

    # N-terminal extension: pad unaligned HMM positions before hmm_start (first domain only).
    if order == 0 and hmm_start:
        n_pad = hmm_start
        if hmm_start > seq_start:
            n_pad = min(seq_start, hmm_start - seq_start)
        state_bytes = b"8" * n_pad + state_bytes
        ref_bytes = b"x" * n_pad + ref_bytes
        seq_start -= n_pad
        hmm_start -= n_pad

    # C-terminal extension to J-element end when a single-domain hit has partial FW4.
    if n == 1 and seq_end < seq_length and IMGT_J_COMPLETE_STATE < hmm_end < hmm_length:
        n_pad = min(hmm_length - hmm_end, seq_length - seq_end)
        state_bytes += b"8" * n_pad
        ref_bytes += b"x" * n_pad
        seq_end += n_pad
        hmm_end += n_pad

    return ref_bytes, state_bytes, hmm_start, hmm_end, seq_start


def _columns_to_states(columns: list[_Columns]) -> list[StateVector]:
    """One state vector per domain's alignment columns, all domains in one
    numpy pass: per domain, the calls cost more than the arithmetic."""
    if not columns:
        return []
    lengths = [len(c[0]) for c in columns]
    edges = np.cumsum([0] + lengths)
    starts = edges[:-1]
    hmm_start = np.array([c[2] for c in columns], dtype=np.int64)
    hmm_end = np.array([c[3] for c in columns], dtype=np.int64)
    seq_start = np.array([c[4] for c in columns], dtype=np.int64)

    # Each column is a deletion ('.' in the posterior string), an insertion
    # ('.' in the reference) or a match.
    is_del = np.frombuffer(b"".join(c[1] for c in columns), dtype=np.uint8) == _ORD_DOT
    is_ins = (np.frombuffer(b"".join(c[0] for c in columns), dtype=np.uint8) == _ORD_DOT) & ~is_del
    kind = np.full(len(is_del), MATCH, dtype=np.int32)
    kind[is_ins] = INSERT
    kind[is_del] = DELETE

    # Matches and deletions consume a model state, matches and insertions a
    # residue. A column's state and residue index are what was consumed before
    # it in its own domain, so an insertion shares the state of the column
    # after it.
    def count_before(mask: np.ndarray, base: np.ndarray) -> np.ndarray:
        running: np.ndarray = np.concatenate([[0], np.cumsum(mask, dtype=np.int64)])
        counts: np.ndarray = running[:-1] - np.repeat(running[starts] - base, lengths)
        return counts

    state = count_before(~is_ins, hmm_start + 1)
    si = count_before(~is_del, seq_start)
    si[is_del] = -1

    # IMGT states run 1..IMGT_N_STATES; drop columns past the last one.
    keep = state <= np.repeat(np.minimum(hmm_end, IMGT_N_STATES), lengths)
    kept = np.concatenate([[0], np.cumsum(keep)])[edges]
    data = np.empty((3, int(kept[-1])), dtype=np.int32)
    data[0] = state[keep]
    data[1] = kind[keep]
    data[2] = si[keep]
    return [
        StateVector.from_data(data[:, a:b]) for a, b in zip(kept[:-1].tolist(), kept[1:].tolist())
    ]


class _DomainRecord(NamedTuple):
    """One pyhmmer domain plus the name/species/chain/hmm_length resolved once from hit.name.

    i_evalue/target_from/target_to are cached at construction time so sort-key
    lambdas don't re-hit Cython property descriptors on every comparison.
    """

    hit: Any
    domain: Any
    name: str
    species: str
    chain: str
    hmm_length: int
    i_evalue: float
    target_from: int
    target_to: int


def _parse_hmmer_query(
    hit_pairs: list[tuple[str, Any]],
    seq_len: int,
    score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
) -> AlignmentResult:
    """
    Extract numbered domains from a list of (hmm_name, hit) pairs for one query sequence.

    hit_pairs comes from either:
      - hmmscan output (per-sequence TopHits, hit.name == HMM name)
      - hmmsearch output (pivoted per-sequence, hmm_name from tophits.query.name)

    Returns (hit_table, state_vectors, top_descriptions, top_score) where:
      hit_table        – list[dict] of all HMMER hits above threshold
      state_vectors    – list of state vectors, one per unique domain found
      top_descriptions – list[dict] of metadata for each domain (parallel to state_vectors)
      top_score        – best bitscore seen regardless of threshold
    """
    return _finish_queries([_select_domains(hit_pairs, seq_len, score_threshold, hmmer_species)])[0]


# One query's domain selection: (hit_table, accepted (record, description)
# pairs in N-to-C order, top_score, sequence length).
_Selection = tuple[
    list[dict[str, object]], list[tuple["_DomainRecord", dict[str, object]]], float, int
]


def _select_domains(
    hit_pairs: list[tuple[str, Any]],
    seq_len: int,
    score_threshold: float,
    hmmer_species: list[str] | None,
) -> _Selection:
    """The hits and domains :func:`_parse_hmmer_query` reports for one query,
    before the domains' alignments are turned into state vectors."""
    all_triples = [(name, hit, domain) for name, hit in hit_pairs for domain in hit.domains]
    top_score = max((d.score for _, _, d in all_triples), default=0.0)
    if not all_triples:
        return [], [], top_score, seq_len

    species = species_filter(hmmer_species)

    candidates: list[_DomainRecord] = []
    for name, hit, domain in all_triples:
        if domain.score < score_threshold:
            continue
        hmm_species, chain = _split_hmm_name(name)
        if species and hmm_species not in species:
            continue
        aln = domain.alignment
        candidates.append(
            _DomainRecord(
                hit,
                domain,
                name,
                hmm_species,
                chain,
                get_hmm_length(hmm_species, chain),
                domain.i_evalue,
                aln.target_from,
                aln.target_to,
            )
        )

    # Walk candidates in i_evalue order; keep every above-threshold hit in
    # hit_table but only the first occupant of each query interval as a domain.
    hit_table: list[dict[str, object]] = []
    accepted: list[tuple[_DomainRecord, dict[str, object]]] = []

    for rec in sorted(candidates, key=lambda r: r.i_evalue):
        d_start = rec.target_from - 1
        d_end = rec.target_to
        entry: dict[str, object] = {
            "id": rec.name,
            "description": _as_str(rec.hit.description) if rec.hit.description else "",
            "evalue": rec.i_evalue,
            "bitscore": rec.domain.score,
            "bias": rec.domain.bias,
            "query_start": d_start,
            "query_end": d_end,
        }
        hit_table.append(entry)
        if any(a.target_from - 1 < d_end and d_start < a.target_to for a, _ in accepted):
            continue
        accepted.append((rec, dict(entry)))

    # Reorder accepted domains by target position (N-to-C) for downstream consumers.
    accepted.sort(key=lambda pair: pair[0].target_from)
    return hit_table, accepted, top_score, seq_len


def _finish_queries(selections: list[_Selection]) -> list[AlignmentResult]:
    """Each query's AlignmentResult, every accepted domain's state vector
    converted in one batch."""
    columns = [
        _alignment_columns(rec.domain, i, len(accepted), seq_len, rec.hmm_length)
        for _, accepted, _, seq_len in selections
        for i, (rec, _) in enumerate(accepted)
    ]
    converted = iter(_columns_to_states(columns))
    results: list[AlignmentResult] = []
    for hit_table, accepted, top_score, _ in selections:
        state_vectors: list[StateVector] = []
        top_descriptions: list[dict[str, object]] = []
        for rec, desc in accepted:
            sv = next(converted)
            desc["species"] = rec.species
            desc["chain_type"] = rec.chain
            desc["query_start"] = int(sv.si[0]) if len(sv) and sv.si[0] >= 0 else None
            state_vectors.append(sv)
            top_descriptions.append(desc)
        results.append((hit_table, state_vectors, top_descriptions, top_score))
    return results


def run_hmmer(
    sequence_list: list[tuple[str, str]],
    ncpu: int | None = None,
    score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    scan_species: frozenset[str] | None = None,
    scan_chains: frozenset[str] | None = None,
) -> list[AlignmentResult]:
    """
    Run sequences against the HMM database using pyhmmer (no external binaries required).

    ``scan_species`` and ``scan_chains`` scan only those species' and chain
    types' HMMs out of the set ``hmmer_species`` and ``restrict`` select, for
    sequences the pre-classifier has placed (see ``profiles.scan_targets``).
    Z stays the size of the selected set, so a domain's e-value is what the
    full scan would give it.

    Returns a list of (hit_table, state_vectors, top_descriptions, top_score) tuples,
    one per input sequence.  pyhmmer objects are consumed directly — no adapter layer.

    Backend selection: when the filter-narrowed HMM set is small relative to available
    CPUs (typical single-species / single-chain workload), route through target-parallel
    hmmsearch. Otherwise fall back to hmmscan, which parallelises across query sequences
    and suits the many-HMM regime.
    """
    # pyhmmer refuses to digitize a sequence with a character outside its
    # alphabet, and one such sequence used to abort the whole run. They are
    # left out of the scan and come back with no hits.
    alignable = [i for i, (_, seq) in enumerate(sequence_list) if is_alignable(seq)]
    if len(alignable) < len(sequence_list):
        results: list[AlignmentResult] = [([], [], [], 0.0) for _ in sequence_list]
        scanned = (
            run_hmmer(
                [sequence_list[i] for i in alignable],
                ncpu,
                score_threshold,
                hmmer_species,
                restrict,
                scan_species,
                scan_chains,
            )
            if alignable
            else []
        )
        for i, res in zip(alignable, scanned):
            results[i] = res
        return results

    alphabet = pyhmmer.easel.Alphabet.amino()
    seq_block: pyhmmer.easel.DigitalSequenceBlock[pyhmmer.easel.Alphabet]
    # Named by position: hmmsearch reports hits by sequence name, and the
    # caller's names need not be unique.
    seq_block = pyhmmer.easel.DigitalSequenceBlock(
        alphabet,
        (
            pyhmmer.easel.TextSequence(name=str(i).encode(), sequence=seq).digitize(alphabet)
            for i, (_, seq) in enumerate(sequence_list)
        ),
    )

    species = species_filter(hmmer_species)
    hmms = _get_hmms(
        frozenset(restrict) if restrict is not None else None,
        species,
    )
    # Z/domZ is the number of profiles the caller selected (hmmscan's own
    # normalisation), pinned explicitly so neither target-parallel hmmsearch
    # nor a scan_species subset changes an e-value.
    z_hmms = float(len(hmms))
    # Narrow by chain first, then by species. Only the species step falls
    # back: a bucket with no HMM of a kept species scans that bucket's whole
    # set, not every chain the user selected.
    if scan_chains is not None:
        hmms = [h for h in hmms if _split_hmm_name(_as_str(h.name))[1] in scan_chains]
    if scan_species is not None:
        hmms = [h for h in hmms if _split_hmm_name(_as_str(h.name))[0] in scan_species] or hmms

    effective_cpus = ncpu if ncpu else (os.cpu_count() or 1)
    if hmms and len(hmms) < effective_cpus:
        per_seq_pairs: list[list[tuple[str, Any]]] = [[] for _ in sequence_list]
        for hmm, tophits in zip(
            hmms,
            pyhmmer.hmmer.hmmsearch(
                hmms,
                seq_block,
                cpus=effective_cpus,
                E=1e5,
                domE=1e5,
                Z=z_hmms,
                domZ=z_hmms,
            ),
        ):
            hmm_name = _as_str(hmm.name)
            for hit in tophits:
                per_seq_pairs[int(hit.name)].append((hmm_name, hit))
    else:
        per_seq_pairs = [
            [(_as_str(hit.name), hit) for hit in tophits]
            for tophits in pyhmmer.hmmer.hmmscan(
                seq_block,
                hmms,
                cpus=ncpu or 0,
                E=1e5,
                domE=1e5,
                Z=z_hmms,
                domZ=z_hmms,
            )
        ]

    return _finish_queries(
        [
            _select_domains(pairs, len(seq), score_threshold, hmmer_species)
            for pairs, (_, seq) in zip(per_seq_pairs, sequence_list)
        ]
    )
