"""Germline profiles shared by both alignment backends.

Everything here is pure numpy: the PSSM/gap-cost extraction from the pyhmmer
HMMs, the chain-class bucket definitions, the pre-classifier's decision rule,
and its scorer for small batches (:func:`scan_targets`). The numba kernels
that consume these live in ``profile_nw``.

The split exists so importing ``gracer.runner.core`` does not pull numba. A numba
import costs ~44 MB resident — 44% of a fully-loaded worker — and the hmmer
pool workers never call a numba path: pre-classification runs in the parent,
and the workers only scan with pyhmmer and number the result. At ncpu=10 that
is ~395 MB saved on every hmmer run. Import these names from here, not from
``profile_nw``.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import pyhmmer.plan7

from ..loci import CHONDRICHTHYES_LABELS, IG_CHAINS, TCR_CHAINS
from . import is_alignable
from .hmm import _get_hmms, _split_hmm_name

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_IDX: dict[str, int] = {c: i for i, c in enumerate(_AA_ORDER)}
_MAX_GAP = 60.0

# Vectorised amino-acid encoder: ord(char) → PSSM column index, -1 for unknowns.
_AA_TABLE = np.full(128, -1, dtype=np.int32)
for _c, _i in _AA_IDX.items():
    _AA_TABLE[ord(_c)] = _i


class GapCosts(NamedTuple):
    # Per-column gap costs, each shape (M,), passed to the NW kernel as one
    # argument (numba accepts a NamedTuple of arrays).
    #
    # del_open/del_ext/im_cost/dm_cost are pre-shifted left by one with a
    # _MAX_GAP boundary so the JIT kernel can index them as arr[j-1] for
    # transitions out of position j-1.  ins_open/ins_ext are not shifted.
    ins_open: np.ndarray
    ins_ext: np.ndarray
    del_open: np.ndarray
    del_ext: np.ndarray
    im_cost: np.ndarray
    dm_cost: np.ndarray


class Profile(NamedTuple):
    # pssm is stored transposed, shape (20, M): the kernel's inner loop runs
    # over profile columns j for a fixed residue, so pssm[aa, j-1] reads
    # contiguous memory.
    name: str
    M: int
    pssm: np.ndarray
    gaps: GapCosts
    species: str
    chain_type: str


_profile_cache: list[list[Profile]] = []

# Column order of pyhmmer's HMM.transition_probabilities (HMMER's Plan7 layout).
_T_MM, _T_MI, _T_MD, _T_IM, _T_II, _T_DM, _T_DD = range(7)
_EPS = 1e-9  # probability floor before taking logs


def _gap_cost(trans: np.ndarray, col: int) -> np.ndarray:
    """-log2 of one transition column, capped at _MAX_GAP."""
    cost: np.ndarray = np.minimum(-np.log2(np.maximum(trans[:, col], _EPS)), _MAX_GAP)
    return cost.astype(np.float32)


def _shift_for_jit(arr: np.ndarray) -> np.ndarray:
    # del_open[k] encodes P(M(k+1)→D(k+2)) but the JIT uses del_open[j-1] for
    # dp_D[i,j], which should be P(M(j-1)→D(j)) = del_open[j-2].  Shift by one
    # so that shifted[j-1] == original[j-2]; boundary j=1 gets _MAX_GAP.
    out = np.empty(arr.shape[0], dtype=arr.dtype)
    out[0] = _MAX_GAP
    out[1:] = arr[:-1]
    return out


def _build_profiles() -> list[Profile]:
    hmms = _get_hmms()
    if not hmms:
        return []
    bg = np.array(pyhmmer.plan7.Background(hmms[0].alphabet).residue_frequencies, dtype=np.float64)
    profiles: list[Profile] = []
    for hmm in hmms:
        name = hmm.name
        species, chain_type = _split_hmm_name(name)
        mat = np.array(hmm.match_emissions, dtype=np.float64)[1:]  # type: ignore[attr-defined]
        trans = np.array(hmm.transition_probabilities, dtype=np.float64)[1:]  # type: ignore[attr-defined]
        pssm = np.log2(np.maximum(mat, _EPS) / bg).astype(np.float32)  # (M, 20) log2-odds
        profiles.append(
            Profile(
                name=name,
                M=hmm.M,
                pssm=np.ascontiguousarray(pssm.T),  # (20, M), see Profile
                gaps=GapCosts(
                    ins_open=_gap_cost(trans, _T_MI),
                    ins_ext=_gap_cost(trans, _T_II),
                    del_open=_shift_for_jit(_gap_cost(trans, _T_MD)),
                    del_ext=_shift_for_jit(_gap_cost(trans, _T_DD)),
                    im_cost=_shift_for_jit(_gap_cost(trans, _T_IM)),
                    dm_cost=_shift_for_jit(_gap_cost(trans, _T_DM)),
                ),
                species=species,
                chain_type=chain_type,
            )
        )
    return profiles


def _forget_database() -> None:
    """Drop the profiles derived from the database's HMMs; see
    germline_db.builder.pipeline._forget_loaded_database."""
    _profile_cache.clear()


def _get_profiles() -> list[Profile]:
    if not _profile_cache:
        _profile_cache.append(_build_profiles())
    return _profile_cache[0]


def get_filtered_profiles(
    hmmer_species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
) -> list[Profile]:
    """Return profiles filtered by species and chain type, for passing to Pool workers.

    Empty filters (species/chain) yield an empty list rather than silently
    falling back to the unfiltered set — a user who asks for a species not
    in the DB should see zero hits, not human hits they weren't expecting.
    """
    profiles = _get_profiles()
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
# a distinct bucket here (see loci.CHONDRICHTHYES_LABELS for one such split).

CHAIN_BUCKETS: dict[str, frozenset[str]] = {
    "H": frozenset({"H"}),
    "KL": IG_CHAINS - {"H"},
    "TR": TCR_CHAINS,
}
_CHAIN_TO_BUCKET: dict[str, str] = {
    c: bucket for bucket, chains in CHAIN_BUCKETS.items() for c in chains
}

# ── Chain-class pre-classifier ───────────────────────────────────────────────
# Both backends narrow the HMM / profile set per sequence to one bucket before
# the expensive alignment (an IG heavy chain passes the K/L HMMs' MSV/Viterbi
# filters and runs their full pipeline, ~250 µs each). The classifier is an
# ungapped local score (the idea behind HMMER's SSV filter) over the same
# log-odds PSSM the NW kernel uses: ~9 µs per profile, no traceback.
#
# Calibrated on 122k sequences (OAS heavy/kappa/lambda/paired, PLAbDab-nano VHH,
# OTS TCR; 4-HMM GENE-DB build), it matches a full gapped-NW classifier on every
# bucket across floor/margin in [20, 50] × [10, 25]. The margin is ≥ 11 bits for
# 99.9 % of heavy chains (≥ 4.9 for all); the floor sits just above the weakest
# on-target antibody score (27.9). A sequence failing either test gets None and
# the full set, so a miss costs speed only.
#
# An ungapped score cannot tell a second real domain (scFv, bispecific) from
# off-target similarity: a light chain scores 35–60 against the heavy PSSM. Two V
# domains need ~230+ residues, so sequences longer than _PRECLASS_MAX_LEN are not
# narrowed.
_PRECLASS_MIN_SCORE = 30.0
_PRECLASS_MIN_MARGIN = 10.0
_PRECLASS_MAX_LEN = 170

# Species narrowing: within the winning bucket, the HMMER scan and the NW DP
# keep only the species whose best profile scores within this many bits of the
# bucket's top.
# Chosen on 19,671 single-domain sequences (OAS human/camel heavy and light,
# Thera-SAbDab, PLAbDab VHH and VNAR), where the full scan's winning species sat
# at most 11.3 bits below the top; it keeps 2-6 of the 19 profiles of an
# antibody + VHH + VNAR build. Narrowed and full output then differed on 2 of
# ~92,000 sequences, held-out repertoires included
# (benchmarks/qualitative/species_preclassifier.py): reads with a large
# internal deletion (a missing CDR2, a duplicated FR3) that a shark VNAR HMM
# aligned best over a longer span, 21.6 and 28.5 bits down in the ungapped
# score, which cannot bridge a deletion. Their V/J species did not change.
_PRECLASS_SPECIES_MARGIN = 20.0
# Cartilaginous-fish taxa (loci.CHONDRICHTHYES_LABELS, VNAR and conventional)
# get a tighter margin. On mammalian reads their HMMs were
# most of what the 20-bit margin still kept (2.5-3 of ~6 heavy HMMs per human
# heavy chain) yet never won, bar the two deletion reads above; where a shark
# did win, on VNAR reads, it sat at most 5.7 bits below the top. 15 bits cut
# an unrestricted serial run on 6,000 HIV heavy chains from 11.8 to 8.8 s.
_PRECLASS_VNAR_MARGIN = 15.0


def _decide_bucket(
    scores: np.ndarray,
    seq_len: int,
    bucket_cols: list[tuple[str, np.ndarray]],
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


def _decide_buckets(
    scores: np.ndarray,
    seq_lens: np.ndarray,
    bucket_cols: list[tuple[str, np.ndarray]],
) -> list[str | None]:
    """:func:`_decide_bucket` for every row of a (sequences, profiles) score
    matrix at once, without a Python sort per sequence. An exact tie between
    buckets fails the margin rule in both, so which one ranks first never
    matters. Scores are compared in float64, as the per-row version does."""
    n = len(seq_lens)
    if not bucket_cols or n == 0:
        return [None] * n
    names = [b for b, _ in bucket_cols]
    best = np.stack(
        [scores[:, cols].max(axis=1) for _, cols in bucket_cols],
        axis=1,
    ).astype(np.float64)
    top_idx = best.argmax(axis=1)
    top = best[np.arange(n), top_idx]
    if best.shape[1] > 1:
        masked = best.copy()
        masked[np.arange(n), top_idx] = -np.inf
        runner_up = masked.max(axis=1)
    else:
        runner_up = np.full(n, -np.inf)
    ok = (
        (seq_lens <= _PRECLASS_MAX_LEN)
        & (top >= _PRECLASS_MIN_SCORE)
        & (top - runner_up >= _PRECLASS_MIN_MARGIN)
    )
    return [names[i] if keep else None for i, keep in zip(top_idx.tolist(), ok.tolist())]


def _decide_species(
    scores: np.ndarray,
    buckets: list[str | None],
    profiles: list[Profile],
    bucket_cols: list[tuple[str, np.ndarray]],
) -> list[frozenset[str] | None]:
    """Per sequence, the species to scan within its predicted bucket: those
    whose best profile there scores within :data:`_PRECLASS_SPECIES_MARGIN`
    (:data:`_PRECLASS_VNAR_MARGIN` for the cartilaginous-fish taxa) of the bucket's
    top. None where the bucket is None."""
    out: list[frozenset[str] | None] = [None] * len(buckets)
    cols_of = dict(bucket_cols)
    for bucket in {b for b in buckets if b is not None}:
        cols = cols_of[bucket]
        # Per bucket: a mask means different species in another bucket.
        seen: dict[bytes, frozenset[str]] = {}
        rows = np.array([i for i, b in enumerate(buckets) if b == bucket], dtype=np.intp)
        sub = scores[np.ix_(rows, cols)]
        names = [profiles[c].species for c in cols]
        margin = np.array(
            [
                _PRECLASS_VNAR_MARGIN if n in CHONDRICHTHYES_LABELS else _PRECLASS_SPECIES_MARGIN
                for n in names
            ]
        )
        keep = sub >= sub.max(axis=1, keepdims=True) - margin
        for i, mask in zip(rows.tolist(), keep):
            key = mask.tobytes()
            species = seen.get(key)
            if species is None:
                species = seen[key] = frozenset(n for n, k in zip(names, mask) if k)
            out[i] = species
    return out


def _scan_targets_from_scores(
    scores: np.ndarray,
    seq_lens: np.ndarray,
    profiles: list[Profile],
    bucket_cols: list[tuple[str, np.ndarray]],
) -> list[tuple[str, frozenset[str]] | None]:
    """The bucket and species decisions on a (sequences, profiles) matrix of
    ungapped scores, as :func:`scan_targets` returns them."""
    buckets = _decide_buckets(scores, seq_lens, bucket_cols)
    species = _decide_species(scores, buckets, profiles, bucket_cols)
    return [None if b is None or sp is None else (b, sp) for b, sp in zip(buckets, species)]


# Residues × profiles a process scores in numpy before scan_targets moves to
# the numba kernel for good. The kernel's first call in a process costs ~0.3 s
# to import numba and load it from its disk cache (~1.5 s with no cache), most
# of a one-sequence run's start-up; numpy takes ~0.27 µs per residue × profile,
# ~14x the kernel. This budget is about that load (~400 heavy chains against an
# antibody + VHH + VNAR build's 19 profiles), so a process that only ever sees
# a few sequences never loads numba, and one that sees many loses at most the
# budget's ~0.27 s to numpy.
_NUMPY_PRECLASS_BUDGET_CELLS = 1_000_000
_numpy_cells_spent = 0
_BREAK = np.float32(-1e30)


def _ungapped_scores_numpy(
    encs: list[np.ndarray], pssms: np.ndarray, lengths: np.ndarray
) -> np.ndarray:
    """``profile_nw._ungapped_scores_batch`` in numpy, bit for bit: the same
    float32 add and max per cell, one residue of every sequence per step.

    An unknown residue (and the padding past a shorter sequence) reads a row
    of ``_BREAK``, which the floor at 0 turns into the kernel's reset. Columns
    past a profile's length are zero in ``pssms`` and dropped at the end.
    """
    n = len(encs)
    n_prof, _, m = pssms.shape
    length = max((len(e) for e in encs), default=0)
    seq = np.full((n, length), len(_AA_ORDER), dtype=np.intp)
    for i, e in enumerate(encs):
        seq[i, : len(e)] = np.where(e < 0, len(_AA_ORDER), e)
    table = np.concatenate([pssms, np.full((n_prof, 1, m), _BREAK, np.float32)], axis=1)
    prev = np.zeros((n_prof, n, m + 1), dtype=np.float32)
    cur = np.zeros_like(prev)
    best = np.zeros((n_prof, n, m), dtype=np.float32)
    for i in range(length):
        row = cur[:, :, 1:]
        np.add(prev[:, :, :m], table[:, seq[:, i], :], out=row)
        np.maximum(row, np.float32(0.0), out=row)
        np.maximum(best, row, out=best)
        prev, cur = cur, prev
    best *= np.arange(m)[None, None, :] < lengths[:, None, None]
    out: np.ndarray = best.max(axis=2).T
    return out


def _numba_scorer_loaded() -> bool:
    """Whether this process has already paid for the numba scorer."""
    profile_nw = sys.modules.get(f"{__package__}.profile_nw")
    return profile_nw is not None and bool(profile_nw._ungapped_scores_batch.signatures)


def scan_targets(
    seqs: list[str],
    profiles: list[Profile],
    ncpu: int = 1,
) -> list[tuple[str, frozenset[str]] | None]:
    """:func:`profile_nw.predict_scan_targets`, scored in numpy while the
    process is within :data:`_NUMPY_PRECLASS_BUDGET_CELLS` and the numba kernel
    is not loaded yet, so a small hmmer run never imports numba."""
    global _numpy_cells_spent
    if not profiles:
        return [None] * len(seqs)
    # Sequences over _PRECLASS_MAX_LEN are not scored (see _preclass_encode),
    # so they cost nothing and pad nothing.
    cells = sum(n for n in map(len, seqs) if n <= _PRECLASS_MAX_LEN) * len(profiles)
    if _numpy_cells_spent + cells > _NUMPY_PRECLASS_BUDGET_CELLS or _numba_scorer_loaded():
        from .profile_nw import predict_scan_targets

        return predict_scan_targets(seqs, profiles, ncpu)
    _numpy_cells_spent += cells
    encs = [_preclass_encode(s) for s in seqs]
    pssms, lengths = _stack_pssms(profiles)
    scores = _ungapped_scores_numpy(encs, pssms, lengths)
    seq_lens = np.array([len(e) for e in encs], dtype=np.int64)
    return _scan_targets_from_scores(scores, seq_lens, profiles, _bucket_columns(profiles))


def best_ungapped_scores(
    seqs: list[str], pssms: np.ndarray, lengths: np.ndarray, ncpu: int = 1
) -> np.ndarray:
    """Each sequence's best ungapped score over the stacked profiles
    (:func:`_stack_pssms`), in numpy under the budget :func:`scan_targets`
    keeps, else with the numba kernel. Nucleotide input picks its frame
    with it. The budget counts padded cells, since the numpy scorer pads
    every sequence to the longest: a batch of many short reads must not
    allocate (profiles x sequences x profile length) per residue."""
    global _numpy_cells_spent
    encs = [_encode(s) for s in seqs]
    longest = max((len(e) for e in encs), default=0)
    cells = len(encs) * longest * len(lengths)
    if _numpy_cells_spent + cells > _NUMPY_PRECLASS_BUDGET_CELLS or _numba_scorer_loaded():
        from .profile_nw import ungapped_scores

        scores = ungapped_scores(encs, pssms, lengths, ncpu)
    else:
        _numpy_cells_spent += cells
        scores = _ungapped_scores_numpy(encs, pssms, lengths)
    out: np.ndarray = scores.max(axis=1) if len(encs) else np.zeros(0, dtype=np.float32)
    return out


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
        stack[i, :, : p.M] = p.pssm
    return stack, lengths


def _preclass_encode(seq: str) -> np.ndarray:
    """``seq`` encoded for the pre-classifier, or empty when it is not
    alignable or longer than ``_PRECLASS_MAX_LEN``. Either way it gets no
    bucket (an empty sequence scores 0, under ``_PRECLASS_MIN_SCORE``), as
    its length alone would decide, so a long sequence costs nothing to score
    and never pads a batch to its length."""
    if len(seq) > _PRECLASS_MAX_LEN or not is_alignable(seq):
        seq = ""
    return _encode(seq)


def _encode(seq: str) -> np.ndarray:
    """ord lookup table: ASCII residue → PSSM column index, -1 for unknowns
    (lower case included: io upper-cases every input on the way in)."""
    return _AA_TABLE[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


class ProfileBuckets(NamedTuple):
    """Per-sequence narrowing state for one profile list, built once per run.

    ``cols`` indexes into the list ``bucket_profiles`` was given, so the
    classifier must score that same list in the same order.
    """

    groups: dict[str, list[Profile]]
    cols: list[tuple[str, np.ndarray]]


def bucket_profiles(profiles: list[Profile]) -> ProfileBuckets | None:
    """Group ``profiles`` by chain-class bucket for per-sequence narrowing.

    Returns None when there is nothing to narrow, a single bucket of a single
    species, so callers skip the classifier entirely.
    """
    cols = _bucket_columns(profiles)
    if len(cols) < 2 and len({p.species for p in profiles}) < 2:
        return None
    return ProfileBuckets({b: [profiles[i] for i in ix] for b, ix in cols}, cols)
