# Derived from ANARCI (see ANARCI_LICENSE).
"""
HMM interaction layer: running pyhmmer and parsing hit results into IMGT state
vectors.

Long-CDR3 handling: the germline HMMs concatenate 108 V-region columns + 20
J-region columns, and the CDR3 junction is modelled as insertions emitted from
state I108 (the V-J boundary). We rewrite the I→I transition at position 108
from the hmmbuild-estimated ~0.46 to 0.95, which lets the HMM natively span
CDR3s up to ~40 AA without post-hoc rescue heuristics. See
_tune_junction_transitions.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import pyhmmer

from ..annotation.germline import (
    IMGT_J_COMPLETE_STATE,
    IMGT_N_STATES,
    all_germlines,
)
from ..build_database import key_to_label, label_to_key
from ..exceptions import AlignmentError, DatabaseError
from . import StateVector


def _as_str(val: bytes | str) -> str:
    return val.decode() if isinstance(val, bytes) else val


_anarci_path = os.path.split(__file__)[0]
HMM_path = os.path.join(_anarci_path, "..", "build_database", "database", "hmms")

# Module-level HMM cache: (database, restrict, species_prefix) -> list of pyhmmer HMM objects.
# Populated lazily on first use so the file is only read once per (database, filter) combination.
_hmm_cache: dict[tuple[Any, ...], list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]]] = {}

# ── Junction transition tuning ───────────────────────────────────────────────
# The germline HMMs concatenate 108 V-region columns + 20 J-region columns (128
# states for VH/TCR, 127 for VK/VL). Position 108 is the V-J boundary and the
# residues between V-end and J-start (i.e. CDR3) are modelled as insertions
# emitted from state I108. The default I→I transition estimated by hmmbuild
# from the training MSA is ~0.46, giving a geometric distribution with mean
# insertion length ~1.9 residues — far shorter than a real CDR3 (median 15 AA,
# tail up to 40+). Long CDR3s therefore accumulate more insertion penalty than
# the J alignment score can offset, so hmmscan prefers a V-only local alignment
# and drops J. Historically this was patched post-hoc by a rescue heuristic.
#
# Boosting I→I at position 108 lets the HMM span long CDR3s natively. A sweep
# on Alextatug (31-AA HCDR3) + adalimumab (12-AA HCDR3) showed I→I=0.95 is the
# sweet spot: Alextatug goes from a split 2-domain alignment to a full-length
# single-domain hit (bitscore 174.9 vs 174.4 baseline) while adalimumab loses
# only ~0.1 bits on its already-full alignment. Only the position-108 row is
# modified; interior V and J columns keep their trained transitions.
#
# The boost is calibrated for IG HCDR3 lengths (median ~15 AA, tail up to 40+)
# and only applies to IG chains. TCR CDR3 length distributions are narrower
# (TRB median ~13 AA, TRA median ~12 AA), so the same boost over-inserts at
# the V-J boundary and shifts CDR3/FWR4 residues by one IMGT position. TCR
# HMMs therefore keep their default hmmbuild transitions.
_JUNCTION_STATE = 108  # V-J boundary in the concatenated 108+20 HMM
_JUNCTION_II   = 0.95  # I→I probability at the V-J boundary
_JUNCTION_IM   = 1.0 - _JUNCTION_II
_IG_CHAINS = frozenset({"H", "K", "L"})


def _tune_junction_transitions(hmm: pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]) -> None:
    """Rewrite the V-J boundary I→I / I→M transitions in-place.

    Skips HMMs whose length doesn't match the standard 108+J concatenation
    (custom HMMs from user builds may not follow that layout), and skips TCR
    HMMs whose CDR3 distribution is too narrow for the IG-calibrated boost.
    """
    if hmm.M < _JUNCTION_STATE + 1:
        return
    chain = _as_str(hmm.name).split("_")[-1]
    if chain not in _IG_CHAINS:
        return
    t = hmm.transition_probabilities  # type: ignore[attr-defined]
    t[_JUNCTION_STATE][3] = _JUNCTION_IM  # I → M
    t[_JUNCTION_STATE][4] = _JUNCTION_II  # I → I

# IMGT reference match states 1–128 (used to slice aligned HMM positions).
all_reference_states: list[int] = list(range(1, IMGT_N_STATES + 1))

# Translation table: maps every byte to ord('x'), except '.' (46) → ord(' ') (32).
# Used to convert a pyhmmer hmm_sequence string to a reference byte string in one C call.
_HMM_REF_TRANS = bytes.maketrans(
    bytes(range(256)),
    bytes([32 if i == 46 else 120 for i in range(256)]),
)
_ORD_X   = 120  # ord('x') — match/insert byte in the translated reference
_ORD_DOT = 46   # ord('.') — deletion byte in the posterior-probabilities string


def _get_hmms(
    hmm_database: str = "germline",
    restrict: frozenset[str] | None = None,
    species_prefix: tuple[str, ...] | None = None,
) -> list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]]:
    cache_key = (hmm_database, restrict, species_prefix)
    if cache_key not in _hmm_cache:
        hmm_file_path = os.path.join(HMM_path, f"{hmm_database}.hmm")
        if not os.path.exists(hmm_file_path):
            raise DatabaseError(
                f"HMM database not found at {hmm_file_path!r}. "
                "Run 'gracer db build' to build the database first."
            )
        with pyhmmer.plan7.HMMFile(hmm_file_path) as hmm_file:
            hmms: list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]] = []
            for hmm in hmm_file:
                name = _as_str(hmm.name)
                if restrict and name.split("_")[-1] not in restrict:
                    continue
                if species_prefix and not name.startswith(species_prefix):
                    continue
                _tune_junction_transitions(hmm)
                hmms.append(hmm)
        _hmm_cache[cache_key] = hmms
    return _hmm_cache[cache_key]


_hmm_length_cache: dict[tuple[str, str], int] = {}


def get_hmm_length(species: str, ctype: str) -> int:
    """
    Return the number of non-insertion positions in the HMM for a given species/chain type.
    This is typically 127 or 128 under IMGT.
    """
    key = (species, ctype)
    cached = _hmm_length_cache.get(key)
    if cached is not None:
        return cached
    try:
        length = len(next(iter(all_germlines["J"][ctype][species].values())).rstrip("-"))
    except KeyError:
        length = IMGT_N_STATES
    _hmm_length_cache[key] = length
    return length


def _hmm_alignment_to_states(
    domain: Any, order: int, n: int, seq_length: int, hmm_length: int,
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
    # Single C-level lookup: '.' → ' ' (deletion), everything else → 'x' (match/insert).
    ref_bytes = aln.hmm_sequence.encode("ascii").translate(_HMM_REF_TRANS)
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
        ref_bytes   = b"x" * n_pad + ref_bytes
        seq_start -= n_pad
        hmm_start -= n_pad

    # C-terminal extension to J-element end when a single-domain hit has partial FW4.
    if n == 1 and seq_end < seq_length and IMGT_J_COMPLETE_STATE < hmm_end < hmm_length:
        n_pad = min(hmm_length - hmm_end, seq_length - seq_end)
        state_bytes += b"8" * n_pad
        ref_bytes   += b"x" * n_pad
        seq_end += n_pad
        hmm_end += n_pad

    hmm_states = all_reference_states[hmm_start:hmm_end]
    n_states = len(hmm_states)
    state_vector: StateVector = []
    h, s = 0, 0

    for ref_b, state_b in zip(ref_bytes, state_bytes):
        if state_b == _ORD_DOT:
            state_type, sequence_index = "d", None
        elif ref_b == _ORD_X:
            state_type, sequence_index = "m", seq_start + s
        else:
            state_type, sequence_index = "i", seq_start + s

        if h >= n_states:
            # Trailing insertions after the last IMGT position consume the residue
            # but are dropped from the state vector.
            if state_type == "i":
                s += 1
            continue

        state_vector.append(((hmm_states[h], state_type), sequence_index))
        if state_type == "m":
            h += 1
            s += 1
        elif state_type == "i":
            s += 1
        else:  # "d"
            h += 1

    return state_vector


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
    bit_score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
) -> tuple[list[dict[str, object]], list[StateVector], list[dict[str, object]], float]:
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

    species_prefix = (
        tuple(label_to_key(s) for s in hmmer_species) if hmmer_species else None
    )

    candidates: list[_DomainRecord] = []
    for name, hit, domain in all_triples:
        if domain.score < bit_score_threshold:
            continue
        if species_prefix and not name.startswith(species_prefix):
            continue
        parts = name.split("_")
        species, chain = key_to_label("_".join(parts[:-1])), parts[-1]
        aln = domain.alignment
        candidates.append(
            _DomainRecord(
                hit, domain, name, species, chain,
                get_hmm_length(species, chain),
                domain.i_evalue, aln.target_from, aln.target_to,
            )
        )

    # Walk candidates in i_evalue order; keep every above-threshold hit in
    # hit_table but only the first occupant of each query interval as a domain.
    hit_table: list[dict[str, object]] = []
    accepted: list[_DomainRecord] = []
    top_descriptions: list[dict[str, object]] = []
    accepted_intervals: list[tuple[int, int]] = []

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
        if any(s < d_end and d_start < e for s, e in accepted_intervals):
            continue
        accepted_intervals.append((d_start, d_end))
        accepted.append(rec)
        top_descriptions.append(dict(entry))

    # Reorder accepted domains by target position (N-to-C) for downstream consumers.
    paired = sorted(
        zip(accepted, top_descriptions),
        key=lambda x: x[0].target_from,
    )
    accepted = [r for r, _ in paired]
    top_descriptions = [d for _, d in paired]

    ndomains = len(accepted)
    state_vectors: list[StateVector] = []
    for i, rec in enumerate(accepted):
        sv = _hmm_alignment_to_states(rec.domain, i, ndomains, seq_len, rec.hmm_length)
        state_vectors.append(sv)
        top_descriptions[i]["species"] = rec.species
        top_descriptions[i]["chain_type"] = rec.chain
        top_descriptions[i]["query_start"] = sv[0][-1]

    return hit_table, state_vectors, top_descriptions, top_score


def _residue_balanced_bounds(
    sequence_list: list[tuple[str, str]], n_chunks: int,
) -> list[tuple[int, int]]:
    """Split sequence_list into n_chunks residue-balanced [start, end) index ranges.

    Same balancing rule as pyhmmer's _ReverseSEARCHDispatcher._make_chunks: aim
    for equal total residues per chunk, not equal sequence counts.
    """
    n = len(sequence_list)
    if n_chunks <= 1 or n <= 1:
        return [(0, n)] if n else []
    total = sum(len(s) for _, s in sequence_list)
    target = (total + n_chunks - 1) // n_chunks
    boundaries = [0]
    cur = 0
    for i, (_, s) in enumerate(sequence_list):
        cur += len(s)
        if cur >= target and len(boundaries) < n_chunks:
            boundaries.append(i + 1)
            cur = 0
    while len(boundaries) <= n_chunks:
        boundaries.append(n)
    return [(a, b) for a, b in zip(boundaries, boundaries[1:]) if a < b]


def _hmmsearch_pivot_parallel(
    alphabet: pyhmmer.easel.Alphabet,
    hmms: list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]],
    digital_seqs: list[pyhmmer.easel.DigitalSequence[pyhmmer.easel.Alphabet]],
    sequence_list: list[tuple[str, str]],
    cpus: int,
    **pipeline_opts: Any,
) -> list[list[tuple[str, Any]]]:
    """Target-parallel hmmsearch that bypasses pyhmmer 0.12's dispatcher.

    Pyhmmer's own ``hmmsearch(parallel="targets")`` segfaults on TopHits.merge
    when partials come from parallel workers, so we roll our own: split the
    input into residue-balanced chunks (independent DigitalSequenceBlocks —
    sliced views also crash under threads), run one Pipeline.search_hmm per
    (hmm, chunk) in a thread pool, and pivot straight into per-sequence lists
    so we never touch TopHits.merge.
    """
    n_workers = max(1, min(cpus, len(sequence_list)))
    bounds = _residue_balanced_bounds(sequence_list, n_workers)
    chunk_blocks: list[pyhmmer.easel.DigitalSequenceBlock[pyhmmer.easel.Alphabet]] = []
    for start, end in bounds:
        b = pyhmmer.easel.DigitalSequenceBlock(alphabet)
        for ds in digital_seqs[start:end]:
            b.append(ds)
        chunk_blocks.append(b)

    def _search(hmm: pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet], chunk: pyhmmer.easel.DigitalSequenceBlock[pyhmmer.easel.Alphabet]) -> Any:
        pipeline = pyhmmer.plan7.Pipeline(
            alphabet,
            background=pyhmmer.plan7.Background(alphabet),
            **pipeline_opts,
        )
        return pipeline.search_hmm(hmm, chunk)

    name_to_idx = {name: i for i, (name, _) in enumerate(sequence_list)}
    per_seq: list[list[tuple[str, Any]]] = [[] for _ in sequence_list]
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for hmm in hmms:
            hmm_name = _as_str(hmm.name)
            partials = list(pool.map(lambda ch, _h=hmm: _search(_h, ch), chunk_blocks))
            for partial in partials:
                for hit in partial:
                    per_seq[name_to_idx[hit.name]].append((hmm_name, hit))
    return per_seq


def run_hmmer(
    sequence_list: list[tuple[str, str]],
    hmm_database: str = "germline",
    ncpu: int | None = None,
    bit_score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[tuple[list[dict[str, object]], list[StateVector], list[dict[str, object]], float]]:
    """
    Run sequences against the HMM database using pyhmmer (no external binaries required).

    Returns a list of (hit_table, state_vectors, top_descriptions, top_score) tuples,
    one per input sequence.  pyhmmer objects are consumed directly — no adapter layer.

    Backend selection: when the filter-narrowed HMM set is small relative to available
    CPUs (typical single-species / single-chain workload), route through a hand-rolled
    target-parallel hmmsearch. Otherwise fall back to hmmscan, which parallelises across
    query sequences and suits the many-HMM regime.
    """
    if hmm_database not in ("germline",):
        raise ValueError(f"Unknown HMM database {hmm_database!r}")

    alphabet = pyhmmer.easel.Alphabet.amino()
    digital_seqs: list[pyhmmer.easel.DigitalSequence[pyhmmer.easel.Alphabet]] = [
        pyhmmer.easel.TextSequence(name=name.encode(), sequence=seq).digitize(alphabet)
        for name, seq in sequence_list
    ]

    species_prefix = tuple(label_to_key(s) for s in hmmer_species) if hmmer_species else None
    hmms = _get_hmms(
        hmm_database,
        frozenset(restrict) if restrict is not None else None,
        species_prefix,
    )

    # Match pyhmmer's own auto-detection heuristic (_hmmsearch.py:413-419):
    # few queries + block targets → parallelise on targets. Pyhmmer's built-in
    # target-parallel dispatcher segfaults on 0.12.x, so we roll our own above.
    # Pin Z/domZ to len(hmms) so we preserve the pre-existing hmmscan e-value
    # normalisation (Z = number of profiles) even under target-parallel search.
    effective_cpus = ncpu if ncpu else (os.cpu_count() or 1)
    if hmms and len(hmms) < effective_cpus:
        z_hmms = float(len(hmms))
        per_seq_pairs = _hmmsearch_pivot_parallel(
            alphabet, hmms, digital_seqs, sequence_list, effective_cpus,
            E=1e5, domE=1e5, Z=z_hmms, domZ=z_hmms,
        )
    else:
        seq_block: pyhmmer.easel.DigitalSequenceBlock[pyhmmer.easel.Alphabet] = (
            pyhmmer.easel.DigitalSequenceBlock(alphabet)
        )
        for ds in digital_seqs:
            seq_block.append(ds)
        per_seq_pairs = [
            [(_as_str(hit.name), hit) for hit in tophits]
            for tophits in pyhmmer.hmmer.hmmscan(
                seq_block,
                hmms,
                cpus=ncpu or 0,
                E=1e5,
                domE=1e5,
            )
        ]

    return [
        _parse_hmmer_query(
            per_seq_pairs[i],
            len(sequence_list[i][1]),
            bit_score_threshold,
            hmmer_species,
        )
        for i in range(len(sequence_list))
    ]


