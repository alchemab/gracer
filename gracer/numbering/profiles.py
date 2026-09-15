"""Germline profiles shared by both alignment backends.

Everything here is pure numpy: the PSSM/gap-cost extraction from the pyhmmer
HMMs, the chain-class bucket definitions, and the pre-classifier's decision
rule. The numba kernels that consume these live in ``profile_nw``.

The split exists so importing ``gracer.runner`` does not pull numba. A numba
import costs ~44 MB resident — 44% of a fully-loaded worker — and the hmmer
pool workers never call a numba path: pre-classification runs in the parent,
and the workers only scan with pyhmmer and number the result. At ncpu=10 that
is ~395 MB saved on every hmmer run. ``profile_nw`` re-exports these names, so
existing imports of them keep working.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, NamedTuple

import numpy as np
import pyhmmer.plan7

from ..build_database import key_to_label
from .hmm import _get_hmms

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX: dict[str, int] = {c: i for i, c in enumerate(_AA_ORDER)}
_MAX_GAP = 60.0

# Vectorised amino-acid encoder: ord(char) → PSSM column index, -1 for unknowns.
_AA_TABLE = np.full(128, -1, dtype=np.int32)
for _c, _i in _AA_IDX.items():
    _AA_TABLE[ord(_c)] = _i

class Profile(NamedTuple):
    # del_open/del_ext/im_cost/dm_cost are pre-shifted left by one with a
    # _MAX_GAP boundary so the JIT kernel can index them as arr[j-1] for
    # transitions out of position j-1.  ins_open/ins_ext are not shifted.
    #
    # pssm is stored transposed, shape (20, M): the kernel's inner loop runs
    # over profile columns j for a fixed residue, so pssm[aa, j-1] reads
    # contiguous memory.
    name: str
    M: int
    pssm: np.ndarray
    ins_open: np.ndarray
    ins_ext: np.ndarray
    del_open: np.ndarray
    del_ext: np.ndarray
    im_cost: np.ndarray
    dm_cost: np.ndarray
    species: str
    chain_type: str


_profile_cache: dict[str, list[Profile]] = {}

# ── NW single-domain truncation heuristic ────────────────────────────────────
# The NW backend picks the single best-scoring profile per sequence and
# returns only that domain. When the winning alignment leaves a long
# unaligned flank (leading OR trailing), the sequence is likely multi-domain
# (scFv, bispecific) and the caller would probably rather use --backend
# hmmer. The runner scans results after aggregation and emits at most one
# warning per Python process (see runner._maybe_notify_nw_truncation).
#
# Empirical: a single V domain is ~110-130 residues. A leading or trailing
# >100-residue unaligned flank is a strong signal that another domain sits
# beyond the aligned region.
NW_TRUNCATION_FLANK_RESIDUES = 100

def _shift_for_jit(arr: np.ndarray) -> np.ndarray:
    # del_open[k] encodes P(M(k+1)→D(k+2)) but the JIT uses del_open[j-1] for
    # dp_D[i,j], which should be P(M(j-1)→D(j)) = del_open[j-2].  Shift by one
    # so that shifted[j-1] == original[j-2]; boundary j=1 gets _MAX_GAP.
    out = np.empty(arr.shape[0], dtype=arr.dtype)
    out[0] = _MAX_GAP
    out[1:] = arr[:-1]
    return out


def _build_profiles(hmm_database: str) -> list[Profile]:
    hmms = _get_hmms(hmm_database)
    bg: np.ndarray | None = None
    profiles: list[Profile] = []
    eps = 1e-9
    for hmm in hmms:
        if bg is None:
            bg = np.array(pyhmmer.plan7.Background(hmm.alphabet).residue_frequencies, dtype=np.float64)
        name = hmm.name.decode() if isinstance(hmm.name, bytes) else str(hmm.name)
        parts = name.split("_")
        chain_type = parts[-1]
        species = key_to_label("_".join(parts[:-1]))
        M = hmm.M
        mat = np.array(hmm.match_emissions, dtype=np.float64)[1:]  # type: ignore[attr-defined]
        trans = np.array(hmm.transition_probabilities, dtype=np.float64)[1:]  # type: ignore[attr-defined]
        pssm = np.log2(np.maximum(mat, eps) / bg).astype(np.float32)  # (M, 20) log2-odds
        def _gap(col: int, _t: np.ndarray = trans) -> np.ndarray:
            return np.minimum(-np.log2(np.maximum(_t[:, col], eps)), _MAX_GAP).astype(np.float32)  # type: ignore[no-any-return]
        profiles.append(Profile(
            name=name,
            M=M,
            pssm=np.ascontiguousarray(pssm.T),  # (20, M), see Profile
            ins_open=np.ascontiguousarray(_gap(1)),
            ins_ext=np.ascontiguousarray(_gap(4)),
            del_open=_shift_for_jit(_gap(2)),
            del_ext=_shift_for_jit(_gap(6)),
            im_cost=_shift_for_jit(_gap(3)),   # I→M
            dm_cost=_shift_for_jit(_gap(5)),   # D→M
            species=species,
            chain_type=chain_type,
        ))
    return profiles


def _get_profiles(hmm_database: str) -> list[Profile]:
    if hmm_database not in _profile_cache:
        _profile_cache[hmm_database] = _build_profiles(hmm_database)
    return _profile_cache[hmm_database]


def get_filtered_profiles(
    hmm_database: str,
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[Profile]:
    """Return profiles filtered by species and chain type, for passing to Pool workers.

    Empty filters (species/chain) yield an empty list rather than silently
    falling back to the unfiltered set — a user who asks for a species not
    in the DB should see zero hits, not human hits they weren't expecting.
    """
    profiles = _get_profiles(hmm_database)
    if hmmer_species:
        sp_set = set(hmmer_species)
        profiles = [p for p in profiles if p.species in sp_set]
    if restrict:
        profiles = [p for p in profiles if p.chain_type in restrict]
    return profiles


# Pre-classifier bucket layout. Chains grouped inside one bucket are structurally
# similar enough that NW score alone can't reliably split them (K vs L, or the
# TCR chains); the actual within-bucket call is left to the full hmmscan on the
# narrowed profile set. Order of buckets doesn't matter — narrowing intersects.
#
# Note H covers conventional mammalian IGH, camelid VHH, and shark VNAR: all
# carry chain_type == "H" and are distinguished by species at emit time, not by
# a distinct bucket here (see runner._VNAR_SPECIES_LABELS for one such split).

CHAIN_BUCKETS: dict[str, frozenset[str]] = {
    "H":  frozenset({"H"}),
    "KL": frozenset({"K", "L"}),
    "TR": frozenset({"A", "B", "G", "D"}),
}
_CHAIN_TO_BUCKET: dict[str, str] = {
    c: bucket for bucket, chains in CHAIN_BUCKETS.items() for c in chains
}

# ── Chain-class pre-classifier ───────────────────────────────────────────────
# Both backends narrow the HMM / profile set per sequence to one bucket before
# the expensive alignment (off-target HMMs are not cheap: an IG heavy chain
# passes the MSV/Viterbi filters of the K/L HMMs and runs the full pipeline,
# ~250 µs each). The classifier is an ungapped local score — the best-scoring
# gap-free diagonal segment, the idea behind HMMER's SSV filter — over the
# same log-odds PSSM the NW kernel uses. It costs ~9 µs per profile against
# ~70 µs for the full NW DP it replaced, needs no traceback, and its cost is
# flat in DB size where the old one grew linearly.
#
# Calibration against the previous full-NW classifier on 122k sequences (OAS
# heavy 50k / kappa 20k / lambda 20k, OAS paired 20k, PLAbDab-nano VHH 2k, OTS
# TCR 10k; 4-HMM GENE-DB build): the two never disagree on a bucket at any
# floor/margin in [20, 50] × [10, 25]. The best-vs-runner-up bucket margin is
# ≥ 11 bits for 99.9 % of true heavy chains (≥ 4.9 for all of them) and the
# floor sits just above the weakest on-target score seen on antibody data
# (27.9). A sequence failing either test gets None and the full set, exactly
# as before, so a miss costs speed only.
#
# Multi-domain safety: an ungapped score cannot tell "a second real domain is
# present" (scFv, bispecific) from ordinary off-target similarity — a light
# chain scores 35–60 against the heavy PSSM. The old classifier caught those
# because gapped NW is far more discriminative. Two V domains cannot fit in
# fewer than ~230 residues, so sequences longer than _PRECLASS_MAX_LEN are
# not narrowed at all; a single domain with a long constant-region tail pays
# the full scan, which is the pre-existing behaviour.
_PRECLASS_MIN_SCORE  = 30.0
_PRECLASS_MIN_MARGIN = 10.0
_PRECLASS_MAX_LEN    = 170

def _decide_bucket(
    scores: np.ndarray, seq_len: int, bucket_cols: list[tuple[str, np.ndarray]],
) -> str | None:
    """Apply the floor / margin / length rules to one row of per-profile
    ungapped scores. ``bucket_cols`` maps each bucket to its profile columns."""
    if seq_len > _PRECLASS_MAX_LEN or not bucket_cols:
        return None
    ranked = sorted(
        ((float(scores[cols].max()), b) for b, cols in bucket_cols),
        reverse=True,
    )
    top, top_bucket = ranked[0]
    if top < _PRECLASS_MIN_SCORE:
        return None
    if len(ranked) > 1 and top - ranked[1][0] < _PRECLASS_MIN_MARGIN:
        return None
    return top_bucket


def _bucket_columns(profiles: list[Profile]) -> list[tuple[str, np.ndarray]]:
    cols: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(profiles):
        bucket = _CHAIN_TO_BUCKET.get(p.chain_type)
        if bucket is not None:
            cols[bucket].append(i)
    return [(b, np.array(ix, dtype=np.intp)) for b, ix in cols.items()]


def _stack_pssms(profiles: list[Profile]) -> tuple[np.ndarray, np.ndarray]:
    """(P, 20, M_max) zero-padded PSSM stack plus per-profile M, for the
    batched scorer."""
    lengths = np.array([p.M for p in profiles], dtype=np.int64)
    stack = np.zeros((len(profiles), len(_AA_ORDER), int(lengths.max())), dtype=np.float32)
    for i, p in enumerate(profiles):
        stack[i, :, :p.M] = p.pssm
    return stack, lengths

def _encode(seq: str) -> np.ndarray:
    """ord lookup table: ASCII residue → PSSM column index, -1 for unknowns."""
    return _AA_TABLE[np.frombuffer(seq.upper().encode("ascii"), dtype=np.uint8)]


def bucket_profiles(profiles: list[Profile]) -> dict[str, list[Profile]] | None:
    """Group ``profiles`` by chain-class bucket for per-sequence narrowing.

    Returns None when the set spans fewer than two buckets — nothing to
    narrow, so callers skip the classifier entirely.
    """
    groups: dict[str, list[Profile]] = defaultdict(list)
    for p in profiles:
        bucket = _CHAIN_TO_BUCKET.get(p.chain_type)
        if bucket is not None:
            groups[bucket].append(p)
    return dict(groups) if len(groups) >= 2 else None
