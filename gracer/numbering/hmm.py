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
from ..paths import HMM_DIR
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
    hmm_database: str = "germline",
    restrict: frozenset[str] | None = None,
    species: frozenset[str] | None = None,
) -> list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]]:
    cache_key = (hmm_database, restrict, species)
    if cache_key not in _hmm_cache:
        hmm_file_path = HMM_DIR / f"{hmm_database}.hmm"
        if not hmm_file_path.exists():
            raise DatabaseError(
                f"HMM database not found at {hmm_file_path!r}. "
                "Build it first, e.g. 'gracer db build --preset antibody' "
                "(see 'gracer db build --help' for the other presets)."
            )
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

    # Each column is a deletion ('.' in the posterior string), an insertion
    # ('.' in the reference) or a match.
    is_del = np.frombuffer(state_bytes, dtype=np.uint8) == _ORD_DOT
    is_ins = (np.frombuffer(ref_bytes, dtype=np.uint8) == _ORD_DOT) & ~is_del
    kind = np.full(len(is_del), MATCH, dtype=np.int32)
    kind[is_ins] = INSERT
    kind[is_del] = DELETE

    # Matches and deletions consume a model state, matches and insertions a
    # residue. A column's state and residue index are what was consumed before
    # it, so an insertion shares the state of the column after it.
    state = hmm_start + 1 + _count_before(~is_ins)
    si = seq_start + _count_before(~is_del)
    si[is_del] = -1

    # IMGT states run 1..IMGT_N_STATES; drop columns past the last one.
    keep = state <= min(hmm_end, IMGT_N_STATES)
    return StateVector(state[keep], kind[keep], si[keep])


def _count_before(mask: np.ndarray) -> np.ndarray:
    """Number of True entries strictly before each position of `mask`."""
    counts: np.ndarray = np.cumsum(mask, dtype=np.int32) - mask
    return counts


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
    all_triples = [(name, hit, domain) for name, hit in hit_pairs for domain in hit.domains]
    top_score = max((d.score for _, _, d in all_triples), default=0.0)
    if not all_triples:
        return [], [], [], top_score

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

    state_vectors: list[StateVector] = []
    top_descriptions: list[dict[str, object]] = []
    for i, (rec, desc) in enumerate(accepted):
        sv = _hmm_alignment_to_states(rec.domain, i, len(accepted), seq_len, rec.hmm_length)
        desc["species"] = rec.species
        desc["chain_type"] = rec.chain
        desc["query_start"] = int(sv.si[0]) if len(sv) and sv.si[0] >= 0 else None
        state_vectors.append(sv)
        top_descriptions.append(desc)

    return hit_table, state_vectors, top_descriptions, top_score


def run_hmmer(
    sequence_list: list[tuple[str, str]],
    hmm_database: str = "germline",
    ncpu: int | None = None,
    score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    scan_species: frozenset[str] | None = None,
) -> list[AlignmentResult]:
    """
    Run sequences against the HMM database using pyhmmer (no external binaries required).

    ``scan_species`` scans only those species' HMMs out of the set
    ``hmmer_species`` and ``restrict`` select, for sequences the
    pre-classifier has placed (see ``profiles._decide_species``). Z stays the
    size of the selected set, so a domain's e-value is what the full scan
    would give it.

    Returns a list of (hit_table, state_vectors, top_descriptions, top_score) tuples,
    one per input sequence.  pyhmmer objects are consumed directly — no adapter layer.

    Backend selection: when the filter-narrowed HMM set is small relative to available
    CPUs (typical single-species / single-chain workload), route through target-parallel
    hmmsearch. Otherwise fall back to hmmscan, which parallelises across query sequences
    and suits the many-HMM regime.
    """
    if hmm_database not in ("germline",):
        raise ValueError(f"Unknown HMM database {hmm_database!r}")

    # pyhmmer refuses to digitize a sequence with a character outside its
    # alphabet, and one such sequence used to abort the whole run. They are
    # left out of the scan and come back with no hits.
    alignable = [i for i, (_, seq) in enumerate(sequence_list) if is_alignable(seq)]
    if len(alignable) < len(sequence_list):
        results: list[AlignmentResult] = [([], [], [], 0.0) for _ in sequence_list]
        scanned = (
            run_hmmer(
                [sequence_list[i] for i in alignable],
                hmm_database,
                ncpu,
                score_threshold,
                hmmer_species,
                restrict,
                scan_species,
            )
            if alignable
            else []
        )
        for i, res in zip(alignable, scanned):
            results[i] = res
        return results

    alphabet = pyhmmer.easel.Alphabet.amino()
    seq_block: pyhmmer.easel.DigitalSequenceBlock[pyhmmer.easel.Alphabet]
    seq_block = pyhmmer.easel.DigitalSequenceBlock(
        alphabet,
        (
            pyhmmer.easel.TextSequence(name=name.encode(), sequence=seq).digitize(alphabet)
            for name, seq in sequence_list
        ),
    )

    species = species_filter(hmmer_species)
    hmms = _get_hmms(
        hmm_database,
        frozenset(restrict) if restrict is not None else None,
        species,
    )
    # Z/domZ is the number of profiles the caller selected (hmmscan's own
    # normalisation), pinned explicitly so neither target-parallel hmmsearch
    # nor a scan_species subset changes an e-value.
    z_hmms = float(len(hmms))
    if scan_species is not None:
        # An empty subset would lose the domain; scan the whole set instead.
        hmms = [h for h in hmms if _split_hmm_name(_as_str(h.name))[0] in scan_species] or hmms

    effective_cpus = ncpu if ncpu else (os.cpu_count() or 1)
    if hmms and len(hmms) < effective_cpus:
        name_to_idx = {name: i for i, (name, _) in enumerate(sequence_list)}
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
                per_seq_pairs[name_to_idx[hit.name]].append((hmm_name, hit))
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

    return [
        _parse_hmmer_query(pairs, len(seq), score_threshold, hmmer_species)
        for pairs, (_, seq) in zip(per_seq_pairs, sequence_list)
    ]
