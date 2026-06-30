# Derived from ANARCI (see ANARCI_LICENSE).
"""
HMM interaction layer: running pyhmmer, parsing hit results into IMGT state vectors,
and the long-CDR3 rescue heuristics (check_for_j for missing J/FW4 region and
_fix_heavy_fwr3_cdr3_boundary for Cys mis-anchoring at the FWR3/CDR3 boundary).
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import pyhmmer

from ..annotation.germline import (
    IMGT_CDR3_INSERTION_STATE,
    IMGT_CDR3_START_STATE,
    IMGT_FW4_START_STATE,
    IMGT_J_COMPLETE_STATE,
    IMGT_J_RESCAN_STATE,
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
_hmm_cache: dict[tuple, list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]]] = {}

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
                "Run 'gracer --build' to build the database first."
            )
        with pyhmmer.plan7.HMMFile(hmm_file_path) as hmm_file:
            hmms: list[pyhmmer.plan7.HMM[pyhmmer.easel.Alphabet]] = []
            for hmm in hmm_file:
                name = _as_str(hmm.name)
                if restrict and name.split("_")[-1] not in restrict:
                    continue
                if species_prefix and not name.startswith(species_prefix):
                    continue
                hmms.append(hmm)
        _hmm_cache[cache_key] = hmms
    return _hmm_cache[cache_key]


def get_hmm_length(species: str, ctype: str) -> int:
    """
    Return the number of non-insertion positions in the HMM for a given species/chain type.
    This is typically 127 or 128 under IMGT.
    """
    try:
        return len(next(iter(all_germlines["J"][ctype][species].values())).rstrip("-"))
    except KeyError:
        return IMGT_N_STATES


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
    """One pyhmmer domain plus the name/species/chain/hmm_length resolved once from hit.name."""
    hit: Any
    domain: Any
    name: str
    species: str
    chain: str
    hmm_length: int


def _parse_hmmer_query(
    tophits: Any,
    seq_len: int,
    bit_score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
) -> tuple[list[dict[str, object]], list[StateVector], list[dict[str, object]], float]:
    """
    Extract numbered domains from a pyhmmer TopHits object for one query sequence.

    Returns (hit_table, state_vectors, top_descriptions, top_score) where:
      hit_table        – list[dict] of all HMMER hits above threshold
      state_vectors    – list of state vectors, one per unique domain found
      top_descriptions – list[dict] of metadata for each domain (parallel to state_vectors)
      top_score        – best bitscore seen regardless of threshold
    """
    all_pairs = [(hit, domain) for hit in tophits for domain in hit.domains]
    top_score = max((d.score for _, d in all_pairs), default=0.0)
    if not all_pairs:
        return [], [], [], top_score

    species_prefix = (
        tuple(label_to_key(s) for s in hmmer_species) if hmmer_species else None
    )

    # Decode names and parse species/chain once per (hit, domain) pair.
    candidates: list[_DomainRecord] = []
    for hit, domain in all_pairs:
        if domain.score < bit_score_threshold:
            continue
        name = _as_str(hit.name)
        if species_prefix and not name.startswith(species_prefix):
            continue
        parts = name.split("_")
        species, chain = key_to_label("_".join(parts[:-1])), parts[-1]
        candidates.append(
            _DomainRecord(hit, domain, name, species, chain, get_hmm_length(species, chain))
        )

    # Walk candidates in i_evalue order; keep every above-threshold hit in
    # hit_table but only the first occupant of each query interval as a domain.
    hit_table: list[dict[str, object]] = []
    accepted: list[_DomainRecord] = []
    top_descriptions: list[dict[str, object]] = []
    accepted_intervals: list[tuple[int, int]] = []

    for rec in sorted(candidates, key=lambda r: r.domain.i_evalue):
        d_start = rec.domain.alignment.target_from - 1
        d_end = rec.domain.alignment.target_to
        entry: dict[str, object] = {
            "id": rec.name,
            "description": _as_str(rec.hit.description) if rec.hit.description else "",
            "evalue": rec.domain.i_evalue,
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
        key=lambda x: x[0].domain.alignment.target_from,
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

    all_tophits = list(
        pyhmmer.hmmer.hmmscan(
            digital_seqs,
            hmms,
            cpus=ncpu or 0,
            E=1e5,
            domE=1e5,
        )
    )

    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(
                _parse_hmmer_query,
                tophits,
                len(sequence_list[i][1]),
                bit_score_threshold,
                hmmer_species,
            )
            for i, tophits in enumerate(all_tophits)
        ]
    return [f.result() for f in futures]


def _build_cdr_region(cys_si: int, fw4_start_si: int) -> list:
    """Build CDR3 state entries covering residues cys_si+1 up to (not including) fw4_start_si."""
    region = []
    pos = IMGT_CDR3_START_STATE + 1
    for si in range(cys_si + 1, fw4_start_si):
        if pos >= IMGT_CDR3_INSERTION_STATE:
            region.append(((IMGT_CDR3_INSERTION_STATE, "i"), si))
        else:
            region.append(((pos, "m"), si))
            pos += 1
    return region


def _find_last_wg(seq: str, start: int) -> int | None:
    """Return absolute index of W in the last WG at or after start, or None."""
    sub = seq[start:]
    for k in range(len(sub) - 1, 0, -1):
        if sub[k - 1] == "W" and sub[k] == "G":
            return start + k - 1
    return None


class _RescueCandidate(NamedTuple):
    """A sequence whose V-region was numbered but J/FW4 is missing and worth re-scanning."""
    seq_idx: int
    name: str
    seq: str
    cys_si: int
    cys_ai: int
    ali: StateVector


def _rescue_candidate(
    seq_idx: int, name: str, seq: str, alignment: Any
) -> _RescueCandidate | None:
    """Return a J-rescue candidate, or None if this alignment is not eligible.

    Skipped when:
      • alignment has more than one domain
      • J region already covered (last_state >= IMGT_J_COMPLETE_STATE)
      • CDR3 is fully placed and only FW4 is missing (last_state == IMGT_FW4_START_STATE) —
        WG-motif rescue would be unsafe since a WG inside CDR3 would be a false positive
      • fewer than 4 residues remain past last_si (FW4 needs at least WGXX)
      • no conserved Cys (IMGT_CDR3_START_STATE) in the alignment
    """
    if len(alignment[1]) != 1:
        return None
    ali = alignment[1][0]
    last_state = ali[-1][0][0]
    last_si = next((si for _, si in reversed(ali) if si is not None), None)
    if (last_state >= IMGT_J_COMPLETE_STATE
            or last_state == IMGT_FW4_START_STATE
            or last_si is None
            or last_si + 4 >= len(seq)):
        return None
    cys_si = dict(ali).get((IMGT_CDR3_START_STATE, "m"))
    if cys_si is None:
        return None
    cys_ai = ali.index(((IMGT_CDR3_START_STATE, "m"), cys_si))
    return _RescueCandidate(seq_idx, name, seq, cys_si, cys_ai, ali)


def check_for_j(sequences: list[tuple[str, str]], alignments: list[Any]) -> None:
    """
    As the length of CDR3 gets long (over 30ish) an alignment that does not include the J region becomes more favourable.
    This leads to really long CDR3s not being numberable.

    To overcome this problem, when no J region is detected we try without the v region.
    All candidates are collected and rescanned in a single batched HMMER call.
    If the HMM re-scan fails (e.g. non-standard FW4 sequences), a WG-motif fallback
    anchors FW4 at the last WG in the post-Cys sequence.
    """
    candidates: list[_RescueCandidate] = []
    for i, ((name, seq), alignment) in enumerate(zip(sequences, alignments)):
        cand = _rescue_candidate(i, name, seq, alignment)
        if cand is not None:
            candidates.append(cand)

    if not candidates:
        return

    batch_seqs = [(c.name, c.seq[c.cys_si + 1:]) for c in candidates]
    batch_results = run_hmmer(batch_seqs, bit_score_threshold=10)

    for c, (_, re_states, _, _) in zip(candidates, batch_results):
        v_region = c.ali[: c.cys_ai + 1]

        if (re_states
                and re_states[0][-1][0][0] >= IMGT_J_RESCAN_STATE
                and re_states[0][0][0][0] <= IMGT_FW4_START_STATE):
            # HMM re-scan succeeded — original path.
            j_region = [
                (state, index + c.cys_si + 1)
                for state, index in re_states[0]
                if state[0] >= IMGT_FW4_START_STATE and index is not None
            ]
            cdr_region = _build_cdr_region(c.cys_si, j_region[0][1])
        else:
            # WG-motif fallback: HMM re-scan failed (e.g. non-standard FW4).
            # Anchor FW4 at the last WG dinucleotide found after the conserved Cys.
            w_si = _find_last_wg(c.seq, c.cys_si + 1)
            if w_si is None:
                continue
            j_first_si = w_si - 1  # last CDR3 residue (immediately before W)
            cdr_region = _build_cdr_region(c.cys_si, j_first_si)
            # j_region: state 117 = last CDR3 residue, 118 = W, 119 = G, …
            fw4_state = IMGT_FW4_START_STATE
            j_region = []
            for si in range(j_first_si, len(c.seq)):
                if fw4_state > IMGT_N_STATES:
                    break
                j_region.append(((fw4_state, "m"), si))
                fw4_state += 1
            if not j_region:
                continue

        alignments[c.seq_idx][1][0] = v_region + cdr_region + j_region
        alignments[c.seq_idx][2][0]["query_end"] = j_region[-1][1] + 1


def _fix_heavy_fwr3_cdr3_boundary(
    state_vector: StateVector,
    sequence: str,
) -> StateVector:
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
    new_sv: StateVector = list(state_vector[:c_idx + 1])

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
