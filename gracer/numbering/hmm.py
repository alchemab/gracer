# Derived from ANARCI (see ANARCI_LICENSE).
"""
HMM interaction layer: running pyhmmer, parsing hit results into IMGT state vectors,
and the check_for_j long-CDR3 rescue heuristic.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pyhmmer

from ..build_database import key_to_label, label_to_key
from ..exceptions import AlignmentError, DatabaseError
from ..annotation.germline import (
    IMGT_CDR3_INSERTION_STATE,
    IMGT_CDR3_START_STATE,
    IMGT_FW4_START_STATE,
    IMGT_J_COMPLETE_STATE,
    IMGT_J_DETECTED_STATE,
    IMGT_J_RESCAN_STATE,
    IMGT_N_STATES,
    all_germlines,
)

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
        return len(list(all_germlines["J"][ctype][species].values())[0].rstrip("-"))
    except KeyError:
        return IMGT_N_STATES


def _hmm_alignment_to_states(
    hit: Any, domain: Any, order: int, n: int, seq_length: int, hit_name: str | None = None
) -> list[tuple[tuple[int, str], int | None]]:
    """
    Convert a pyhmmer alignment (hit, domain) pair into an IMGT state vector.

    order      – 0-based index of this domain among all domains for this query
    n          – total number of domains found for this query
    seq_length – full length of the query sequence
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

    # pyhmmer uses 1-based inclusive coordinates; convert to 0-based half-open
    _hmm_start = aln.hmm_from - 1
    _hmm_end = aln.hmm_to
    _seq_start = aln.target_from - 1
    _seq_end = aln.target_to

    _name_parts = (hit_name if hit_name is not None else _as_str(hit.name)).split("_")
    species, ctype = key_to_label("_".join(_name_parts[:-1])), _name_parts[-1]
    _hmm_length = get_hmm_length(species, ctype)

    # Handle N-terminal modifications for the first domain only
    if order == 0 and _hmm_start:
        n_extend = _hmm_start
        if _hmm_start > _seq_start:
            n_extend = min(_seq_start, _hmm_start - _seq_start)
        state_bytes = b"8" * n_extend + state_bytes
        ref_bytes   = b"x" * n_extend + ref_bytes
        _seq_start = _seq_start - n_extend
        _hmm_start = _hmm_start - n_extend

    # Extend to J-element end when only one domain and partial framework 4
    if n == 1 and _seq_end < seq_length and (IMGT_J_COMPLETE_STATE < _hmm_end < _hmm_length):
        n_extend = min(_hmm_length - _hmm_end, seq_length - _seq_end)
        state_bytes = state_bytes + b"8" * n_extend
        ref_bytes   = ref_bytes   + b"x" * n_extend
        _seq_end = _seq_end + n_extend
        _hmm_end = _hmm_end + n_extend

    hmm_states = all_reference_states[_hmm_start:_hmm_end]
    h, s = 0, 0

    state_vector = []
    for i in range(len(state_bytes)):
        if ref_bytes[i] == _ORD_X:
            state_type = "m"
        else:
            state_type = "i"

        if state_bytes[i] == _ORD_DOT:
            state_type = "d"
            sequence_index = None
        else:
            sequence_index = _seq_start + s

        if h >= len(hmm_states):
            # Trailing insertions after the last HMM state are outside IMGT range.
            # Consume the sequence index for insertions but skip appending.
            if state_type == "i":
                s += 1
            continue
        state_vector.append(((hmm_states[h], state_type), sequence_index))

        if state_type == "m":
            h += 1
            s += 1
        elif state_type == "i":
            s += 1
        else:
            h += 1

    return state_vector


def _parse_hmmer_query(
    tophits: Any,
    seq_len: int,
    bit_score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
) -> tuple[list[dict[str, object]], list[list[tuple[tuple[int, str], int | None]]], list[dict[str, object]], float]:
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

    hit_table = []
    top_descriptions, domains, state_vectors = [], [], []

    if all_pairs:
        # Decode names once per hit to avoid repeated .decode() calls
        decoded = [(hit, domain, _as_str(hit.name)) for hit, domain in all_pairs]

        if hmmer_species:
            species_prefix = tuple(label_to_key(s) for s in hmmer_species)
            hsp_list = [
                t
                for t in decoded
                if t[1].score >= bit_score_threshold and t[2].startswith(species_prefix)
            ]
        else:
            hsp_list = decoded

        accepted_intervals: list[tuple[int, int]] = []

        for hit, domain, hit_name in sorted(hsp_list, key=lambda p: p[1].i_evalue):
            if domain.score >= bit_score_threshold:
                d_start = domain.alignment.target_from - 1
                d_end = domain.alignment.target_to
                new = not any(s < d_end and d_start < e for s, e in accepted_intervals)
                entry = {
                    "id": hit_name,
                    "description": _as_str(hit.description) if hit.description else "",
                    "evalue": domain.i_evalue,
                    "bitscore": domain.score,
                    "bias": domain.bias,
                    "query_start": d_start,
                    "query_end": d_end,
                }
                hit_table.append(entry)
                if new:
                    accepted_intervals.append((d_start, d_end))
                    domains.append((hit, domain, hit_name))
                    top_descriptions.append(dict(entry))

        ordering = sorted(
            range(len(domains)),
            key=lambda x: domains[x][1].alignment.target_from,
        )
        domains = [domains[_] for _ in ordering]
        top_descriptions = [top_descriptions[_] for _ in ordering]

    ndomains = len(domains)
    for i in range(ndomains):
        hit, domain, hit_name = domains[i]
        _parts = hit_name.split("_")
        species, chain = key_to_label("_".join(_parts[:-1])), _parts[-1]
        state_vectors.append(
            _hmm_alignment_to_states(hit, domain, i, ndomains, seq_len, hit_name)
        )
        top_descriptions[i]["species"] = species
        top_descriptions[i]["chain_type"] = chain
        top_descriptions[i]["query_start"] = state_vectors[-1][0][-1]

    return hit_table, state_vectors, top_descriptions, top_score


def run_hmmer(
    sequence_list: list[tuple[str, str]],
    hmm_database: str = "germline",
    ncpu: int | None = None,
    bit_score_threshold: float = 80,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[tuple[list[dict[str, object]], list[list[tuple[tuple[int, str], int | None]]], list[dict[str, object]], float]]:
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
    """Return absolute index of W in the last WG dinucleotide at or after start, or None."""
    sub = seq[start:]
    for k in range(len(sub) - 1, 0, -1):
        if sub[k - 1] == "W" and sub[k] == "G":
            return start + k - 1
    return None


def check_for_j(sequences: list[tuple[str, str]], alignments: list[Any]) -> None:
    """
    As the length of CDR3 gets long (over 30ish) an alignment that does not include the J region becomes more favourable.
    This leads to really long CDR3s not being numberable.

    To overcome this problem, when no J region is detected we try without the v region.
    All candidates are collected and rescanned in a single batched HMMER call.
    If the HMM re-scan fails (e.g. non-standard FW4 sequences), a WG-motif fallback
    anchors FW4 at the last WG dinucleotide in the post-Cys sequence.
    """
    candidates = []
    for i, ((name, seq), alignment) in enumerate(zip(sequences, alignments)):
        if len(alignment[1]) != 1:
            continue
        ali = alignment[1][0]
        last_state = ali[-1][0][0]
        last_si = next((si for _, si in reversed(ali) if si is not None), None)
        # Threshold of 4: minimum FW4 length (WGXX). Lowered from 15 to also catch
        # off-by-one cases where only ~10 FW4 residues remain unaligned.
        # last_state == IMGT_FW4_START_STATE (exactly 117) means CDR3 is fully placed by
        # the V-HMM; only FW4 is missing. WG-motif rescue is unsafe here because a WG
        # inside CDR3 would be a false positive (no FW4-anchoring WG present).
        # last_state > IMGT_FW4_START_STATE (118+) means V-HMM entered FW4 states, but
        # may have placed CDR3 residues there due to a lookalike motif; let rescue try.
        if (last_state >= IMGT_J_COMPLETE_STATE
                or last_state == IMGT_FW4_START_STATE
                or last_si is None
                or last_si + 4 >= len(seq)):
            continue
        cys_si = dict(ali).get((IMGT_CDR3_START_STATE, "m"))
        if cys_si is None:
            continue
        cys_ai = ali.index(((IMGT_CDR3_START_STATE, "m"), cys_si))
        candidates.append((i, name, seq, cys_si, cys_ai, ali))

    if not candidates:
        return

    batch_seqs = [(name, seq[cys_si + 1:]) for _, name, seq, cys_si, _, _ in candidates]
    batch_results = run_hmmer(batch_seqs, bit_score_threshold=10)

    for (i, name, seq, cys_si, cys_ai, ali), (_, re_states, _, _) in zip(candidates, batch_results):
        v_region = ali[: cys_ai + 1]

        if (re_states
                and re_states[0][-1][0][0] >= IMGT_J_RESCAN_STATE
                and re_states[0][0][0][0] <= IMGT_FW4_START_STATE):
            # HMM re-scan succeeded — original path.
            j_region = [
                (state, index + cys_si + 1)
                for state, index in re_states[0]
                if state[0] >= IMGT_FW4_START_STATE and index is not None
            ]
            cdr_region = _build_cdr_region(cys_si, j_region[0][1])
        else:
            # WG-motif fallback: HMM re-scan failed (e.g. non-standard FW4).
            # Anchor FW4 at the last WG dinucleotide found after the conserved Cys.
            w_si = _find_last_wg(seq, cys_si + 1)
            if w_si is None:
                continue
            j_first_si = w_si - 1  # last CDR3 residue (immediately before W)
            cdr_region = _build_cdr_region(cys_si, j_first_si)
            # j_region: state 117 = last CDR3 residue, 118 = W, 119 = G, …
            fw4_state = IMGT_FW4_START_STATE
            j_region = []
            for si in range(j_first_si, len(seq)):
                if fw4_state > IMGT_N_STATES:
                    break
                j_region.append(((fw4_state, "m"), si))
                fw4_state += 1
            if not j_region:
                continue

        alignments[i][1][0] = v_region + cdr_region + j_region
        alignments[i][2][0]["query_end"] = j_region[-1][1] + 1
