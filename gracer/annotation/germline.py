"""
Germline database loading and vectorised V/J gene identity scoring.

database.json and numpy matrices are loaded lazily on first use via _ensure_loaded(),
so importing this module has no RAM cost until germline data is actually needed.

Attribution: ``IMGT_*`` state constants and the identity-scoring approach in
``_assign_v_genes`` / ``_assign_j_genes`` derived from ANARCI. See
LICENSE.ANARCI.
"""

import json as _json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..paths import GERMLINE_JSON

if TYPE_CHECKING:
    from ..models import GermlinesDict


@dataclass
class GermlineHit:
    """A single germline gene assignment result."""

    species: str
    gene: str
    identity: float
    tied: list[tuple[str, str]]

    @property
    def call(self) -> str:
        """AIRR-format gene call: comma-joined tied alleles, or the top-hit gene name."""
        return ",".join(a for _, a in self.tied) if self.tied else self.gene


@dataclass(frozen=True)
class _DHit:
    """Intermediate D-gene scoring hit (window + frame, before GermlineHit wrap)."""

    allele: str
    identity: float
    window: str
    frame: int | None
    tied: list[tuple[str, str]]


class _DomainSpec(NamedTuple):
    """Input row for _batch_germline_assignment. sp_hint pre-filters the V matrix."""

    state_vector: list[tuple[tuple[int, str], int | None]]
    sequence: str
    chain_type: str
    cdr3_aa: str
    c_tail_aa: str
    sp_hint: str | None = None

# ── IMGT state-space constants ────────────────────────────────────────────────

# IMGT defines 128 match states; germline sequences are padded/trimmed to this length.
IMGT_N_STATES = 128
# IMGT state >=123 signals the J-region end is fully covered.
IMGT_J_COMPLETE_STATE = 123

# ── Germline data ─────────────────────────────────────────────────────────────

# Mutable containers kept as stable objects so importing modules holding references see
# the populated data after _ensure_loaded() is called.
all_germlines: dict[str, dict[str, dict[str, dict[str, str]]]] = {}
all_species: list[str] = []

# Layout: _germline_np[(gene_type, chain_type)] = {'names': [(sp, gene), ...],
#                                                   'matrix': ndarray (n_genes, 128),
#                                                   'n_nongap': ndarray (n_genes,)}
_germline_np: dict[tuple[str, str], Any] = {}

# D/C genes use variable-length raw AA sequences, scored by sliding window
# rather than against the 128-state IMGT matrices used for V/J. Grouped by
# allele length so each group scores in one numpy call.
# Layout: _dc_germlines_np[("D", chain_type, species)] = list of dicts (one per unique d_len):
#   {"d_len": int, "base_alleles": [str, ...], "frames": [int|None, ...],
#    "d_matrix": (n, d_len) uint8, "x_masks": (n, d_len) bool,
#    "scored_lens": (n,) float32, "stop_penalties": (n,) float32}
# and _dc_germlines_np[("C", chain_type, species)] = list of
#   {"c_len": int, "alleles": [str, ...], "c_matrix": (n, c_len) uint8}
_dc_germlines_np: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

# Cache of boolean species masks: (germline_key, frozenset_of_species) -> ndarray.
# Avoids rebuilding the mask (one list-comprehension per sequence) at scale.
_species_mask_cache: dict[Any, Any] = {}

_loaded = False

# Where each gene's share of CDR3 sits in the 128-state layout: IMGT 105-108
# for V (indices 104-107) and 109-117 for J (indices 108-116; FWR4 starts at 118).
_CDR3_SLICE = {"V": slice(104, 108), "J": slice(108, 117)}


def _ensure_loaded() -> None:
    """Load database.json and build numpy matrices on first call; no-op thereafter."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        with open(GERMLINE_JSON) as fh:
            data: dict[str, Any] = _json.load(fh)
    except FileNotFoundError:
        return
    all_germlines.update(data)
    all_species.extend(all_germlines["V"]["H"].keys())
    for gene_type in ("V", "J"):
        for chain_type, by_species in all_germlines.get(gene_type, {}).items():
            entry = _vj_matrix(gene_type, by_species)
            if entry is not None:
                _germline_np[(gene_type, chain_type)] = entry
    for gene_type, build in (("D", _d_length_groups), ("C", _c_length_groups)):
        for chain_type, by_species in all_germlines.get(gene_type, {}).items():
            for species, alleles in by_species.items():
                _dc_germlines_np[(gene_type, chain_type, species)] = build(alleles)


def has_c_references(species: list[str] | None = None) -> bool:
    """Whether the database carries C-gene references for any of *species*
    (any species when None). IMGT/GENE-DB builds hold V/J/D only; C genes come
    from OGRDB or a custom FASTA with C-REGION records."""
    _ensure_loaded()
    return any(
        gene_type == "C" and (species is None or sp in species)
        for gene_type, _chain, sp in _dc_germlines_np
    )


def _vj_matrix(gene_type: str, by_species: dict[str, dict[str, str]]) -> dict[str, Any] | None:
    """The (n_genes, 128) matrix and per-gene counts for one V or J chain type."""
    names: list[tuple[str, str]] = []
    rows: list[Any] = []
    for species, alleles in by_species.items():
        for gene, seq in alleles.items():
            names.append((species, gene))
            rows.append(np.frombuffer(seq.encode("ascii"), dtype=np.uint8))
    if not rows:
        return None
    mat: Any = np.vstack(rows)
    return {
        "names": names,
        "matrix": mat,
        "n_nongap": (mat != ord("-")).sum(axis=1).astype(np.float32),
        "cdr3_len": (mat[:, _CDR3_SLICE[gene_type]] != ord("-")).sum(axis=1).astype(np.int32),
    }


def _d_length_groups(alleles: dict[str, str]) -> list[dict[str, Any]]:
    """D alleles of one chain type and species, grouped by length.

    Each allele is one reading frame of a D gene (``_f1`` … ``_rf3`` suffix,
    see translate._d_six_frame); stop codons are stored as X, masked out of
    the match count and penalised 0.95 per stop.
    """
    by_len: dict[int, list[tuple[str, Any, Any, int, float, int | None]]] = defaultdict(list)
    for allele, d_seq in alleles.items():
        m = _D_ALLELE_FRAME_RE.search(allele)
        frame: int | None = None
        if m:
            tag = m.group(1)
            frame = int(tag[-1]) if tag.startswith("f") else -int(tag[-1])
        d_arr = np.frombuffer(d_seq.encode("ascii"), dtype=np.uint8)
        n_stops = d_seq.count("X")
        by_len[len(d_arr)].append((
            _D_ALLELE_FRAME_RE.sub("", allele), d_arr, d_arr != ord("X"),
            len(d_seq) - n_stops, 0.95 ** n_stops, frame,
        ))
    return [
        {
            "d_len": d_len,
            "base_alleles": [g[0] for g in grp],
            "frames":       [g[5] for g in grp],
            "d_matrix":     np.vstack([g[1] for g in grp]),
            "x_masks":      np.vstack([g[2] for g in grp]),
            "scored_lens":  np.array([g[3] for g in grp], dtype=np.float32),
            "stop_penalties": np.array([g[4] for g in grp], dtype=np.float32),
        }
        for d_len, grp in sorted(by_len.items())
    ]


def _c_length_groups(alleles: dict[str, str]) -> list[dict[str, Any]]:
    """C alleles of one chain type and species, grouped by length."""
    by_len: dict[int, list[tuple[str, Any]]] = defaultdict(list)
    for allele, c_seq in alleles.items():
        c_arr = np.frombuffer(c_seq.encode("ascii"), dtype=np.uint8)
        by_len[len(c_arr)].append((allele, c_arr))
    return [
        {
            "c_len": c_len,
            "alleles": [g[0] for g in grp],
            "c_matrix": np.vstack([g[1] for g in grp]),
        }
        for c_len, grp in sorted(by_len.items())
    ]


# ── Per-domain state encoding ─────────────────────────────────────────────────

def _build_state_bytes(state_vector: list[tuple[tuple[int, str], int | None]], sequence: str) -> bytes:
    """Return a 128-byte uppercase representation of the IMGT match states."""
    state_arr = bytearray(b"-" * IMGT_N_STATES)
    for (i, t), si in state_vector:
        if t == "m" and si is not None and 1 <= i <= IMGT_N_STATES:
            state_arr[i - 1] = ord(sequence[si]) & 0xDF  # uppercase ASCII
    return bytes(state_arr)


# ── D / C gene scoring ────────────────────────────────────────────────────────

_D_CHAINS = frozenset(("H", "B", "D"))
_D_ALLELE_FRAME_RE = re.compile(r"_(r?f[123])$")

# Minimum thresholds for reporting a second D segment (D-D fusion).
_D2_MIN_IDENTITY: float = 0.7
_D2_MIN_COVERAGE: int = 4  # minimum D allele length considered for D2


def _tied_alleles(
    group_scores: list[tuple[dict[str, Any], int, Any]], identity: float, species: str,
) -> list[tuple[str, str]]:
    """(species, allele) for every allele whose best window scores *identity*,
    sorted by allele name."""
    names: dict[str, None] = {}
    for group, _d_len, scores in group_scores:
        for ai in np.where(scores.max(axis=1) == identity)[0]:
            names.setdefault(group["base_alleles"][int(ai)])
    return sorted([(species, a) for a in names], key=lambda x: x[1])


def _score_d_genes(
    cdr3_aa: str,
    chain_type: str,
    species: str,
) -> tuple[_DHit | None, _DHit | None]:
    """Single-pass CDR3 scan for D1 (global best) followed by D2 (best in flanks).

    Shared setup (cdr3.upper(), allele lookup) runs once for both passes.
    Returns (d1, d2). d2 is None when no second D segment meets _D2_MIN_IDENTITY/_D2_MIN_COVERAGE.
    """
    if chain_type not in _D_CHAINS or not cdr3_aa:
        return None, None

    length_groups = _dc_germlines_np.get(("D", chain_type, species))
    if not length_groups:
        return None, None

    cdr3_upper = cdr3_aa.upper()
    cdr3_len = len(cdr3_upper)
    cdr3_arr = np.frombuffer(cdr3_upper.encode("ascii"), dtype=np.uint8)

    # ── Score every length group via 3D tensor comparison ────────────────────
    # windows: (n_windows, d_len)  d_matrix: (n_alleles, d_len)
    # → scores: (n_alleles, n_windows) in one numpy call per length group
    group_scores: list[tuple[dict[str, Any], int, Any]] = []
    for group in length_groups:
        d_len = group["d_len"]
        if d_len > cdr3_len:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(cdr3_arr, d_len)
        matches = ((windows[None] == group["d_matrix"][:, None]) & group["x_masks"][:, None]).sum(axis=2)
        scores = matches / group["scored_lens"][:, None] * group["stop_penalties"][:, None]
        group_scores.append((group, d_len, scores))

    if not group_scores:
        return None, None

    # ── Find global D1 best ───────────────────────────────────────────────────
    d1_allele: str | None = None
    d1_identity = 0.0
    d1_window = ""
    d1_frame: int | None = None
    d1_start = 0
    d1_end = 0

    for group, d_len, scores in group_scores:
        ai, wi = np.unravel_index(int(scores.argmax()), scores.shape)
        identity = float(scores[ai, wi])
        if identity > d1_identity:
            d1_identity = identity
            d1_allele   = group["base_alleles"][int(ai)]
            d1_start    = int(wi)
            d1_end      = d1_start + d_len
            d1_window   = cdr3_upper[d1_start:d1_end]
            d1_frame    = group["frames"][int(ai)]

    if d1_allele is None:
        return None, None

    d1 = _DHit(
        d1_allele, d1_identity, d1_window, d1_frame,
        _tied_alleles(group_scores, d1_identity, species),
    )

    # ── Pass 2: flank scan (D2, D-D fusion) ───────────────────────────────────
    if d1_start < _D2_MIN_COVERAGE and cdr3_len - d1_end < _D2_MIN_COVERAGE:
        return d1, None

    d2_allele: str | None = None
    d2_identity = 0.0
    d2_window = ""
    d2_frame: int | None = None
    d2_group_scores: list[tuple[dict[str, Any], int, Any]] = []

    for group, d_len, scores in group_scores:
        if d_len < _D2_MIN_COVERAGE:
            continue
        scores_flank = scores.copy()
        left_end    = max(0, d1_start - d_len + 1)
        right_start = min(scores.shape[1], d1_end)
        if left_end < right_start:
            scores_flank[:, left_end:right_start] = -1.0
        d2_group_scores.append((group, d_len, scores_flank))
        ai, wi = np.unravel_index(int(scores_flank.argmax()), scores_flank.shape)
        identity = float(scores_flank[ai, wi])
        if identity > d2_identity:
            d2_identity = identity
            d2_allele   = group["base_alleles"][int(ai)]
            d2_start    = int(wi)
            d2_window   = cdr3_upper[d2_start:d2_start + d_len]
            d2_frame    = group["frames"][int(ai)]

    if d2_identity < _D2_MIN_IDENTITY or d2_allele is None:
        return d1, None

    d2 = _DHit(
        d2_allele, d2_identity, d2_window, d2_frame,
        _tied_alleles(d2_group_scores, d2_identity, species),
    )
    return d1, d2


def _score_c_gene(
    c_tail_aa: str,
    chain_type: str,
    species: str,
) -> tuple[str | None, float, str, list[tuple[str, str]]]:
    """Identity scoring of the post-J sequence tail against C gene references.

    Returns (allele_name, identity, matched_seq, all_tied) where matched_seq is the
    overlap prefix used for scoring and all_tied is the list of (species, allele) tuples
    sharing the best identity. Returns (None, 0.0, "", []) when unavailable.
    """
    if len(c_tail_aa) < 20:
        return None, 0.0, "", []

    length_groups = _dc_germlines_np.get(("C", chain_type, species))
    if not length_groups:
        return None, 0.0, "", []

    tail_upper = c_tail_aa.upper()
    tail_len = len(tail_upper)
    tail_arr = np.frombuffer(tail_upper.encode("ascii"), dtype=np.uint8)

    best_allele: str | None = None
    best_identity = 0.0
    best_window = ""
    tied: dict[str, None] = {}

    for group in length_groups:
        n = min(tail_len, group["c_len"])
        if n < 20:
            continue
        c_matrix = group["c_matrix"][:, :n]      # (n_alleles, n)
        identities = (c_matrix == tail_arr[:n]).sum(axis=1) / n  # (n_alleles,)
        best_idx = int(identities.argmax())
        identity = float(identities[best_idx])
        if identity > best_identity:
            best_identity = identity
            best_allele = group["alleles"][best_idx]
            best_window = tail_upper[:n]
            tied = {}
        if identity == best_identity and best_identity > 0.0:
            for ai in np.where(identities == identity)[0]:
                tied.setdefault(group["alleles"][int(ai)])

    all_tied = sorted([(species, a) for a in tied], key=lambda x: x[1])
    return best_allele, best_identity, best_window, all_tied


# ── Batched V/J scoring helpers ───────────────────────────────────────────────

def _compute_mismatch(query: Any, germline: Any) -> Any:
    """AA mismatch count: positions where both query and germline are non-gap but differ.

    Works on 1D (single domain, returns scalar) or 2D (batched, returns ndarray over axis 0).
    Callers handle dtype conversion (int() / .astype(np.int32)) as needed.
    """
    g_nongap = germline != ord("-")
    overlap = ((query != ord("-")) & g_nongap).sum(axis=-1)
    matches = ((query == germline) & g_nongap).sum(axis=-1)
    return overlap - matches


def _best_germlines(
    query_arr: Any,
    matrix: Any,
    n_nongap: Any,
    names: list[tuple[str, str]],
    exclude: Any = None,
) -> list[tuple[GermlineHit, int, int]]:
    """Best-identity germline per query row: ``(hit, aa_mismatch, row)``.

    Identity is matches over the germline's non-gap positions. Columns in the
    boolean ``exclude`` mask are scored -1 so they never win. ``tied`` lists
    every germline sharing the best identity, when that identity is above 0.
    """
    matches = ((matrix[None] == query_arr[:, None]) & (matrix[None] != ord("-"))).sum(axis=2)
    ident = np.where(n_nongap > 0, matches / n_nongap, 0.0)
    if exclude is not None:
        ident[:, exclude] = -1.0
    best_indices = ident.argmax(axis=1)
    raw_best = ident[np.arange(len(query_arr)), best_indices]
    best_identities = np.maximum(0.0, raw_best)
    tied_mask = (ident == raw_best[:, None]) & (raw_best[:, None] > 0.0)
    mismatch = _compute_mismatch(query_arr, matrix[best_indices]).astype(np.int32)

    out: list[tuple[GermlineHit, int, int]] = []
    for k in range(len(query_arr)):
        best = int(best_indices[k])
        species, gene = names[best]
        hit = GermlineHit(
            species=species,
            gene=gene,
            identity=float(best_identities[k]),
            tied=sorted([names[i] for i in np.where(tied_mask[k])[0]], key=lambda x: x[1]),
        )
        out.append((hit, int(mismatch[k]), best))
    return out


def _assign_v_genes(
    query_arr: Any,
    chunk_idx: list[int],
    results: "list[GermlinesDict]",
    v_matrix: Any,
    v_n_nongap: Any,
    v_names: list[tuple[str, str]],
    v_cdr3_len: Any,
) -> dict[str, list[tuple[int, int]]]:
    """
    Score query_arr against a pre-filtered V germline matrix.
    Writes v_gene / v_aa_mismatch into results[global_idx] and returns
    j_groups_by_species: species -> [(chunk_local_idx, global_idx)] for J scoring.
    Caller is responsible for pre-filtering v_matrix/v_n_nongap/v_names to the
    relevant species — no masking is applied here.
    """
    j_groups_by_species: dict[str, list[tuple[int, int]]] = defaultdict(list)
    best = _best_germlines(query_arr, v_matrix, v_n_nongap, v_names)
    for chunk_local_idx, (global_idx, (hit, mismatch, row)) in enumerate(zip(chunk_idx, best)):
        results[global_idx]["v_gene"] = hit
        results[global_idx]["v_aa_mismatch"] = mismatch
        results[global_idx]["v_cdr3_residues"] = int(v_cdr3_len[row])
        j_groups_by_species[hit.species].append((chunk_local_idx, global_idx))
    return j_groups_by_species


def _assign_j_genes(
    query_arr: Any,
    chain_type: str,
    j_groups_by_species: dict[str, list[tuple[int, int]]],
    results: "list[GermlinesDict]",
) -> None:
    """
    Score each species group in j_groups_by_species against J germlines for chain_type,
    restricted to the V gene's species.
    Writes j_gene / j_aa_mismatch into results[global_idx].
    """
    j_data = _germline_np.get(("J", chain_type))
    if j_data is None:
        return
    j_names = j_data["names"]

    for v_species, species_domain_pairs in j_groups_by_species.items():
        j_cache_key = (("J", chain_type), frozenset([v_species]))
        if j_cache_key not in _species_mask_cache:
            _species_mask_cache[j_cache_key] = np.array(
                [sp == v_species for sp, _ in j_names], dtype=bool
            )
        q = query_arr[[li for li, _ in species_domain_pairs]]
        best = _best_germlines(
            q, j_data["matrix"], j_data["n_nongap"], j_names,
            exclude=~_species_mask_cache[j_cache_key],
        )
        for (_, global_idx), (hit, mismatch, row) in zip(species_domain_pairs, best):
            results[global_idx]["j_gene"] = hit
            results[global_idx]["j_aa_mismatch"] = mismatch
            results[global_idx]["j_cdr3_residues"] = int(j_data["cdr3_len"][row])


def _batch_germline_assignment(
    domain_data: list[_DomainSpec],
    allowed_species: list[str] | None = None,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    _chunk: int = 1024,
) -> "list[GermlinesDict]":
    """
    Vectorised germline assignment for a list of _DomainSpec inputs.

    V scoring competes across all allowed_species regardless of sp_hint, so the
    best-identity V-gene determines the species label independently of what the HMM
    alignment picked.  J/D/C scoring then follows the winning V species as before.

    Processes all domains in batched numpy operations grouped by chain_type,
    avoiding per-domain Python call overhead and repeated np.frombuffer allocations.
    Chunks of _chunk domains at a time keep peak memory bounded (~50 MB per chunk).
    D/C gene scoring runs per-domain after V/J assignment.
    """
    _ensure_loaded()
    if allowed_species is None:
        allowed_species = all_species

    n = len(domain_data)
    results: "list[GermlinesDict]" = [
        {"v_gene": None, "j_gene": None} for _ in range(n)
    ]

    by_chain: dict[str, list[int]] = defaultdict(list)
    for idx, entry in enumerate(domain_data):
        if ("V", entry.chain_type) in _germline_np:
            by_chain[entry.chain_type].append(idx)

    for chain_type, indices in by_chain.items():
        v_data = _germline_np[("V", chain_type)]

        sp_set = frozenset(allowed_species)
        cache_key = (("V", chain_type), sp_set)
        if cache_key not in _species_mask_cache:
            _species_mask_cache[cache_key] = np.array(
                [sp in sp_set for sp, _ in v_data["names"]], dtype=bool
            )
        sp_indices = np.where(_species_mask_cache[cache_key])[0]

        v_matrix = v_data["matrix"][sp_indices]
        v_n_nongap = v_data["n_nongap"][sp_indices]
        v_names = [v_data["names"][i] for i in sp_indices]
        v_cdr3_len = v_data["cdr3_len"][sp_indices]

        for chunk_start in range(0, len(indices), _chunk):
            chunk_idx = indices[chunk_start : chunk_start + _chunk]
            state_bytes_list = [
                _build_state_bytes(domain_data[i].state_vector, domain_data[i].sequence)
                for i in chunk_idx
            ]
            query_arr = np.frombuffer(
                b"".join(state_bytes_list), dtype=np.uint8
            ).reshape(len(chunk_idx), IMGT_N_STATES)

            j_groups_by_species = _assign_v_genes(
                query_arr, chunk_idx, results,
                v_matrix, v_n_nongap, v_names, v_cdr3_len,
            )
            _assign_j_genes(query_arr, chain_type, j_groups_by_species, results)

    # D/C gene scoring — per-domain, after V assignment has resolved species
    for idx, entry in enumerate(domain_data):
        chain_type = entry.chain_type
        cdr3_aa = entry.cdr3_aa
        c_tail_aa = entry.c_tail_aa
        v_hit: GermlineHit | None = results[idx]["v_gene"]
        if v_hit is None:
            continue
        v_species = v_hit.species
        if assign_d_gene and chain_type in _D_CHAINS and cdr3_aa:
            d1, d2 = _score_d_genes(cdr3_aa, chain_type, v_species)
            if d1 is not None:
                results[idx]["d_gene"] = GermlineHit(v_species, d1.allele, d1.identity, d1.tied)
                results[idx]["d_region_seq"] = d1.window
                results[idx]["d_aa_mismatch"] = round((1 - d1.identity) * len(d1.window))
                results[idx]["d_frame"] = d1.frame
                if d2 is not None:
                    results[idx]["d2_gene"] = GermlineHit(v_species, d2.allele, d2.identity, d2.tied)
                    results[idx]["d2_region_seq"] = d2.window
                    results[idx]["d2_aa_mismatch"] = round((1 - d2.identity) * len(d2.window))
                    results[idx]["d2_frame"] = d2.frame
        if assign_c_gene and c_tail_aa:
            c_allele, c_id, c_seq, c_tied = _score_c_gene(c_tail_aa, chain_type, v_species)
            if c_allele is not None:
                results[idx]["c_gene"] = GermlineHit(v_species, c_allele, c_id, c_tied)
                results[idx]["c_region_seq"] = c_seq
                results[idx]["c_aa_mismatch"] = round((1 - c_id) * len(c_seq))

    return results
