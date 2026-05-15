# Derived from ANARCI (see ANARCI_LICENSE).
"""
Germline database loading and vectorised V/J gene identity scoring.

database.json and numpy matrices are loaded lazily on first use via _ensure_loaded(),
so importing this module has no RAM cost until germline data is actually needed.
"""

import json as _json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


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


def _to_hit(entry: list) -> "GermlineHit | None":
    """Convert internal mutable [name_tuple, identity, tied] list to GermlineHit, or None."""
    if not entry or entry[0] is None:
        return None
    sp, gene = entry[0]
    return GermlineHit(sp, gene, entry[1] or 0.0, entry[2] or [])

import numpy as np

# ── IMGT state-space constants ────────────────────────────────────────────────

# IMGT defines 128 match states; germline sequences are padded/trimmed to this length.
IMGT_N_STATES = 128
# Conserved Cys at IMGT position 104 marks the end of V-region / start of CDR3.
IMGT_CDR3_START_STATE = 104
# IMGT position 116 is the last CDR3 insertion anchor state.
IMGT_CDR3_INSERTION_STATE = 116
# IMGT states >=117 belong to framework 4 / J-region.
IMGT_FW4_START_STATE = 117
# IMGT states >=120 indicate a J-region hit is present (used in check_for_j).
IMGT_J_DETECTED_STATE = 120
# IMGT state >=123 signals the J-region end is fully covered.
IMGT_J_COMPLETE_STATE = 123
# Last CDR3 renumbering state (exclusive upper bound in check_for_j).
IMGT_J_RESCAN_STATE = 126

# ── Germline data ─────────────────────────────────────────────────────────────

_germlines_path = os.path.join(os.path.split(__file__)[0], "..", "build_database", "database", "database.json")

# Mutable containers kept as stable objects so importing modules holding references see
# the populated data after _ensure_loaded() is called.
all_germlines: dict[str, dict[str, dict[str, dict[str, str]]]] = {}
all_species: list[str] = []

# Layout: _germline_np[(gene_type, chain_type)] = {'names': [(sp, gene), ...],
#                                                   'matrix': ndarray (n_genes, 128),
#                                                   'n_nongap': ndarray (n_genes,)}
_germline_np: dict[tuple[str, str], Any] = {}

# D/C genes use variable-length raw AA sequences — stored separately from the
# 128-state IMGT matrices used for V/J.
# Layout: _dc_germlines[(gene_type, chain_type, species)] = [(allele, seq), ...]
_dc_germlines: dict[tuple[str, str, str], list[tuple[str, str]]] = {}

# Pre-computed numpy arrays for D allele sliding-window scoring, grouped by allele length.
# Layout: _dc_germlines_np[("D", chain_type, species)] = list of dicts (one per unique d_len):
#   {"d_len": int, "base_alleles": [str, ...], "frames": [int|None, ...],
#    "d_matrix": (n, d_len) uint8, "x_masks": (n, d_len) bool,
#    "scored_lens": (n,) float32, "stop_penalties": (n,) float32}
_dc_germlines_np: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

# Cache of boolean species masks: (germline_key, frozenset_of_species) -> ndarray.
# Avoids rebuilding the mask (one list-comprehension per sequence) at scale.
_species_mask_cache: dict[Any, Any] = {}

_loaded = False


def _ensure_loaded() -> None:
    """Load database.json and build numpy matrices on first call; no-op thereafter."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        with open(_germlines_path) as _f:
            _data: dict[str, Any] = _json.load(_f)
    except FileNotFoundError:
        return
    all_germlines.update(_data)
    all_species.extend(all_germlines["V"]["H"].keys())
    _AA_GENE_TYPES = frozenset({"V", "J", "D", "C"})
    for _gt in all_germlines:
        if _gt not in _AA_GENE_TYPES:
            continue
        for _ct in all_germlines[_gt]:
            if _gt in ("D", "C"):
                # D/C genes use variable-length raw AA sequences — store separately.
                for _sp in all_germlines[_gt][_ct]:
                    _dc_germlines[(_gt, _ct, _sp)] = [
                        (_gn, _seq)
                        for _gn, _seq in all_germlines[_gt][_ct][_sp].items()
                    ]
                continue
            _names: list[tuple[str, str]] = []
            _rows: list[Any] = []
            for _sp in all_germlines[_gt][_ct]:
                for _gn, _seq in all_germlines[_gt][_ct][_sp].items():
                    _names.append((_sp, _gn))
                    _rows.append(np.frombuffer(_seq.encode("ascii"), dtype=np.uint8))
            if _rows:
                _mat: Any = np.vstack(_rows)  # (n_genes, 128)
                _entry: dict[str, Any] = {
                    "names": _names,
                    "matrix": _mat,
                    "n_nongap": (_mat != ord("-")).sum(axis=1).astype(np.float32),
                }
                if _gt == "V":
                    # Non-gap count in IMGT positions 105-108 (indices 104-107): V-gene CDR3 tail
                    _entry["cdr3_len"] = (_mat[:, 104:108] != ord("-")).sum(axis=1).astype(np.int32)
                elif _gt == "J":
                    # Non-gap count in IMGT positions 109-117 (indices 108-116): J-gene CDR3 head (before FWR4 at IMGT 118)
                    _entry["cdr3_len"] = (_mat[:, 108:117] != ord("-")).sum(axis=1).astype(np.int32)
                _germline_np[(_gt, _ct)] = _entry

    # Pre-compute length-grouped numpy arrays for D and C allele scoring.
    for (_gt, _ct, _sp), _alleles in _dc_germlines.items():
        if _gt not in ("D", "C"):
            continue
        if _gt == "C":
            _by_len: dict[int, list] = defaultdict(list)
            for _allele, _c_seq in _alleles:
                _c_arr = np.frombuffer(_c_seq.encode("ascii"), dtype=np.uint8)
                _by_len[len(_c_arr)].append((_allele, _c_arr))
            _dc_germlines_np[(_gt, _ct, _sp)] = [
                {
                    "c_len": _cl,
                    "alleles": [_t[0] for _t in _grp],
                    "c_matrix": np.vstack([_t[1] for _t in _grp]),
                }
                for _cl, _grp in sorted(_by_len.items())
            ]
            continue
        _by_len: dict[int, list] = defaultdict(list)
        for _allele, _d_seq in _alleles:
            _m = _D_ALLELE_FRAME_RE.search(_allele)
            if _m:
                _tag = _m.group(1)
                _frame: int | None = int(_tag[-1]) if _tag.startswith("f") else -int(_tag[-1])
            else:
                _frame = None
            _base = _D_ALLELE_FRAME_RE.sub("", _allele)
            _d_arr = np.frombuffer(_d_seq.encode("ascii"), dtype=np.uint8)
            _x_mask = _d_arr != ord("X")
            _n_stops = _d_seq.count("X")
            _scored_len = len(_d_seq) - _n_stops
            _stop_pen = 0.95 ** _n_stops
            _by_len[len(_d_arr)].append((_base, _d_arr, _x_mask, _scored_len, _stop_pen, _frame))
        _dc_germlines_np[(_gt, _ct, _sp)] = [
            {
                "d_len": _dl,
                "base_alleles": [_t[0] for _t in _grp],
                "frames":       [_t[5] for _t in _grp],
                "d_matrix":     np.vstack([_t[1] for _t in _grp]),
                "x_masks":      np.vstack([_t[2] for _t in _grp]),
                "scored_lens":  np.array([_t[3] for _t in _grp], dtype=np.float32),
                "stop_penalties": np.array([_t[4] for _t in _grp], dtype=np.float32),
            }
            for _dl, _grp in sorted(_by_len.items())
        ]


# ── Per-domain state encoding ─────────────────────────────────────────────────

def _build_state_bytes(state_vector: list[tuple[tuple[int, str], int | None]], sequence: str) -> bytes:
    """Return a 128-byte uppercase representation of the IMGT match states."""
    state_arr = bytearray(b"-" * IMGT_N_STATES)
    for (i, t), si in state_vector:
        if t == "m" and si is not None and 1 <= i <= IMGT_N_STATES:
            state_arr[i - 1] = ord(sequence[si]) & 0xDF  # uppercase ASCII
    return bytes(state_arr)


# ── Single-domain scoring ─────────────────────────────────────────────────────

def _score_germlines(
    state_bytes: bytes, gene_type: str, chain_type: str, allowed_species: list[str] | None = None
) -> tuple[tuple[str, str] | None, float, int, list[tuple[str, str]]]:
    """
    Vectorised germline identity scoring via numpy.
    Returns (best_name_tuple, best_identity, best_idx, all_tied_names) or (None, 0.0, -1, []).
    all_tied_names contains all alleles sharing the best identity score.
    """
    key = (gene_type, chain_type)
    if key not in _germline_np:
        return None, 0.0, -1, []

    data = _germline_np[key]
    matrix = data["matrix"]  # (n_genes, 128) uint8
    n_nongap = data["n_nongap"]  # (n_genes,)     float32
    names = data["names"]

    query = np.frombuffer(state_bytes, dtype=np.uint8)  # (128,)
    matches = ((matrix == query) & (matrix != ord("-"))).sum(axis=1)
    identities = np.where(n_nongap > 0, matches / n_nongap, 0.0)

    if allowed_species is not None:
        sp_set = frozenset(allowed_species)
        cache_key = (key, sp_set)
        if cache_key not in _species_mask_cache:
            _species_mask_cache[cache_key] = np.array(
                [sp in sp_set for sp, _ in names], dtype=bool
            )
        identities[~_species_mask_cache[cache_key]] = -1.0

    best_idx = int(np.argmax(identities))
    best_raw = float(identities[best_idx])
    best_id = float(max(0.0, best_raw))

    if best_raw <= 0.0:
        return names[best_idx], best_id, best_idx, []

    tied_indices = np.where(identities == best_raw)[0]
    all_tied = sorted([names[i] for i in tied_indices], key=lambda x: x[1])
    return names[best_idx], best_id, best_idx, all_tied


# ── D / C gene scoring ────────────────────────────────────────────────────────

_D_CHAINS = frozenset(("H", "B", "D"))
_D_ALLELE_FRAME_RE = re.compile(r"_(r?f[123])$")

# Minimum thresholds for reporting a second D segment (D-D fusion).
_D2_MIN_IDENTITY: float = 0.7
_D2_MIN_COVERAGE: int = 4  # minimum D allele length considered for D2


def _score_d_genes(
    cdr3_aa: str,
    chain_type: str,
    species: str,
) -> tuple[
    str | None, float, str, int | None, list[tuple[str, str]], int, int,
    str | None, float, str, int | None, list[tuple[str, str]],
]:
    """Single-pass CDR3 scan for D1 (global best) followed by D2 (best in flanks).

    Shared setup (cdr3.upper(), allele lookup) runs once for both passes.

    Returns a 12-tuple:
        (d1_allele, d1_identity, d1_window, d1_frame, d1_tied, d1_start, d1_end,
         d2_allele, d2_identity, d2_window, d2_frame, d2_tied)
    d2_allele is None when no second D segment meets _D2_MIN_IDENTITY/_D2_MIN_COVERAGE.
    """
    _empty = (None, 0.0, "", None, [], 0, 0, None, 0.0, "", None, [])
    if chain_type not in _D_CHAINS or not cdr3_aa:
        return _empty  # type: ignore[return-value]

    length_groups = _dc_germlines_np.get(("D", chain_type, species))
    if not length_groups:
        return _empty  # type: ignore[return-value]

    cdr3_upper = cdr3_aa.upper()
    cdr3_len = len(cdr3_upper)
    cdr3_arr = np.frombuffer(cdr3_upper.encode("ascii"), dtype=np.uint8)

    # ── Score every length group via 3D tensor comparison ────────────────────
    # windows: (n_windows, d_len)  d_matrix: (n_alleles, d_len)
    # → scores: (n_alleles, n_windows) in one numpy call per length group
    group_scores: list[tuple[dict, int, Any]] = []
    for group in length_groups:
        d_len = group["d_len"]
        if d_len > cdr3_len:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(cdr3_arr, d_len)
        matches = ((windows[None] == group["d_matrix"][:, None]) & group["x_masks"][:, None]).sum(axis=2)
        scores = matches / group["scored_lens"][:, None] * group["stop_penalties"][:, None]
        group_scores.append((group, d_len, scores))

    if not group_scores:
        return _empty  # type: ignore[return-value]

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
        return (None, 0.0, "", None, [], 0, 0, None, 0.0, "", None, [])

    # ── Collect all D1 tied alleles (any allele whose best window == d1_identity) ──
    d1_tied_names: list[str] = []
    d1_seen: set[str] = set()
    for group, d_len, scores in group_scores:
        for ai in np.where(scores.max(axis=1) == d1_identity)[0]:
            name = group["base_alleles"][int(ai)]
            if name not in d1_seen:
                d1_tied_names.append(name)
                d1_seen.add(name)
    d1_tied = sorted([(species, a) for a in d1_tied_names], key=lambda x: x[1])

    # ── Pass 2: flank scan (D2, D-D fusion) ───────────────────────────────────
    if d1_start < _D2_MIN_COVERAGE and cdr3_len - d1_end < _D2_MIN_COVERAGE:
        return (d1_allele, d1_identity, d1_window, d1_frame, d1_tied, d1_start, d1_end,
                None, 0.0, "", None, [])

    d2_allele: str | None = None
    d2_identity = 0.0
    d2_window = ""
    d2_frame: int | None = None
    d2_group_scores: list[tuple[dict, int, Any]] = []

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

    if d2_identity < _D2_MIN_IDENTITY:
        return (d1_allele, d1_identity, d1_window, d1_frame, d1_tied, d1_start, d1_end,
                None, 0.0, "", None, [])

    # ── Collect all D2 tied alleles ───────────────────────────────────────────
    d2_tied_names: list[str] = []
    d2_seen: set[str] = set()
    for group, d_len, scores_flank in d2_group_scores:
        for ai in np.where(scores_flank.max(axis=1) == d2_identity)[0]:
            name = group["base_alleles"][int(ai)]
            if name not in d2_seen:
                d2_tied_names.append(name)
                d2_seen.add(name)
    d2_tied = sorted([(species, a) for a in d2_tied_names], key=lambda x: x[1])
    return (d1_allele, d1_identity, d1_window, d1_frame, d1_tied, d1_start, d1_end,
            d2_allele, d2_identity, d2_window, d2_frame, d2_tied)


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
    tied_seen: set[str] = set()
    tied_alleles: list[str] = []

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
            tied_seen = {best_allele}
            tied_alleles = [best_allele]
            for ai in np.where(identities == identity)[0]:
                name = group["alleles"][int(ai)]
                if name not in tied_seen:
                    tied_alleles.append(name)
                    tied_seen.add(name)
        elif identity == best_identity and best_identity > 0.0:
            for ai in np.where(identities == identity)[0]:
                name = group["alleles"][int(ai)]
                if name not in tied_seen:
                    tied_alleles.append(name)
                    tied_seen.add(name)

    all_tied = sorted([(species, a) for a in tied_alleles], key=lambda x: x[1])
    return best_allele, best_identity, best_window, all_tied


# ── Batched V/J scoring helpers ───────────────────────────────────────────────

def _assign_v_genes(
    query_arr: Any,
    chunk_idx: list[int],
    results: list[dict[str, Any]],
    v_matrix: Any,
    v_n_nongap: Any,
    v_names: list[tuple[str, str]],
    v_cdr3_len: Any | None,
) -> dict[str, list[tuple[int, int]]]:
    """
    Score query_arr against a pre-filtered V germline matrix.
    Writes v_gene / v_aa_mismatch into results[global_idx] and returns
    j_groups_by_species: species -> [(chunk_local_idx, global_idx)] for J scoring.
    Caller is responsible for pre-filtering v_matrix/v_n_nongap/v_names to the
    relevant species — no masking is applied here.
    """
    v_matches = (
        (v_matrix[None] == query_arr[:, None]) & (v_matrix[None] != ord("-"))
    ).sum(axis=2)
    v_ident = np.where(v_n_nongap > 0, v_matches / v_n_nongap, 0.0)
    v_best_indices = v_ident.argmax(axis=1)
    v_raw_best = v_ident[np.arange(len(chunk_idx)), v_best_indices]
    v_best_identities = np.maximum(0.0, v_raw_best)
    v_tied_mask = (v_ident == v_raw_best[:, None]) & (v_raw_best[:, None] > 0.0)

    v_best_germlines = v_matrix[v_best_indices]  # (n_queries, 128)
    _g_nongap = v_best_germlines != ord("-")
    v_overlap = ((query_arr != ord("-")) & _g_nongap).sum(axis=1)
    v_matches_best = ((query_arr == v_best_germlines) & _g_nongap).sum(axis=1)
    v_mismatch = (v_overlap - v_matches_best).astype(np.int32)

    j_groups_by_species: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for chunk_local_idx, global_idx in enumerate(chunk_idx):
        v_best_idx = int(v_best_indices[chunk_local_idx])
        v_identity = float(v_best_identities[chunk_local_idx])
        v_gene_name = v_names[v_best_idx]
        results[global_idx]["v_gene"][0] = v_gene_name
        results[global_idx]["v_gene"][1] = v_identity
        tied_indices = np.where(v_tied_mask[chunk_local_idx])[0]
        results[global_idx]["v_gene"][2] = sorted([v_names[i] for i in tied_indices], key=lambda x: x[1])
        results[global_idx]["v_aa_mismatch"] = int(v_mismatch[chunk_local_idx])
        if v_cdr3_len is not None:
            results[global_idx]["v_cdr3_residues"] = int(v_cdr3_len[v_best_idx])
        j_groups_by_species[v_gene_name[0]].append((chunk_local_idx, global_idx))

    return j_groups_by_species


def _assign_j_genes(
    query_arr: Any,
    chain_type: str,
    j_groups_by_species: dict[str, list[tuple[int, int]]],
    results: list[dict[str, Any]],
) -> None:
    """
    Score each species group in j_groups_by_species against J germlines for chain_type.
    Writes j_gene / j_aa_mismatch into results[global_idx].
    """
    if ("J", chain_type) not in _germline_np:
        return

    j_data = _germline_np[("J", chain_type)]
    j_matrix = j_data["matrix"]
    j_n_nongap = j_data["n_nongap"]
    j_names = j_data["names"]

    for v_species, species_domain_pairs in j_groups_by_species.items():
        j_cache_key = (("J", chain_type), frozenset([v_species]))
        if j_cache_key not in _species_mask_cache:
            _species_mask_cache[j_cache_key] = np.array(
                [sp == v_species for sp, _ in j_names], dtype=bool
            )
        j_species_mask = _species_mask_cache[j_cache_key]

        local_indices = [li for li, _ in species_domain_pairs]
        q = query_arr[local_indices]
        j_matches = (
            (j_matrix[None] == q[:, None]) & (j_matrix[None] != ord("-"))
        ).sum(axis=2)
        j_ident = np.where(j_n_nongap > 0, j_matches / j_n_nongap, 0.0)
        j_ident[:, ~j_species_mask] = -1.0
        j_best_indices = j_ident.argmax(axis=1)
        j_raw_best = j_ident[np.arange(len(species_domain_pairs)), j_best_indices]
        j_best_identities = np.maximum(0.0, j_raw_best)
        j_tied_mask = (j_ident == j_raw_best[:, None]) & (j_raw_best[:, None] > 0.0)

        j_best_germlines = j_matrix[j_best_indices]  # (n_group, 128)
        _jg_nongap = j_best_germlines != ord("-")
        j_overlap = ((q != ord("-")) & _jg_nongap).sum(axis=1)
        j_matches_best = ((q == j_best_germlines) & _jg_nongap).sum(axis=1)
        j_mismatch = (j_overlap - j_matches_best).astype(np.int32)

        for k, (_, global_idx) in enumerate(species_domain_pairs):
            j_best_idx = int(j_best_indices[k])
            j_identity = float(j_best_identities[k])
            results[global_idx]["j_gene"][0] = j_names[j_best_idx]
            results[global_idx]["j_gene"][1] = j_identity
            tied_indices = np.where(j_tied_mask[k])[0]
            results[global_idx]["j_gene"][2] = sorted([j_names[i] for i in tied_indices], key=lambda x: x[1])
            results[global_idx]["j_aa_mismatch"] = int(j_mismatch[k])
            if "cdr3_len" in j_data:
                results[global_idx]["j_cdr3_residues"] = int(j_data["cdr3_len"][j_best_idx])


def _batch_germline_assignment(
    domain_data: list[tuple[list[tuple[tuple[int, str], int | None]], str, str, str, str, str | None]],
    allowed_species: list[str] | None = None,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    _chunk: int = 1024,
) -> list[dict[str, Any]]:
    """
    Vectorised germline assignment for a list of
    (state_vector, sequence, chain_type, cdr3_aa, c_tail_aa, sp_hint) tuples.

    sp_hint is the species resolved during HMM numbering; when provided the V matrix is
    pre-filtered to that species' rows only, roughly halving the numpy comparison work.
    Falls back to allowed_species filtering when sp_hint is None.

    Processes all domains in batched numpy operations grouped by (chain_type, sp_hint),
    avoiding per-domain Python call overhead and repeated np.frombuffer allocations.
    Chunks of _chunk domains at a time keep peak memory bounded (~50 MB per chunk).
    D/C gene scoring runs per-domain after V/J assignment.
    """
    _ensure_loaded()
    if allowed_species is None:
        allowed_species = all_species

    n = len(domain_data)
    results: list[dict[str, Any]] = [{"v_gene": [None, None, None], "j_gene": [None, None, None]} for _ in range(n)]

    by_chain_sp: dict[tuple[str, str | None], list[int]] = defaultdict(list)
    for idx, entry in enumerate(domain_data):
        chain_type = entry[2]
        sp_hint = entry[5] if len(entry) > 5 else None
        if ("V", chain_type) in _germline_np:
            by_chain_sp[(chain_type, sp_hint)].append(idx)

    for (chain_type, sp_hint), indices in by_chain_sp.items():
        v_data = _germline_np[("V", chain_type)]

        sp_set = frozenset([sp_hint]) if sp_hint is not None else frozenset(allowed_species)
        cache_key = (("V", chain_type), sp_set)
        if cache_key not in _species_mask_cache:
            _species_mask_cache[cache_key] = np.array(
                [sp in sp_set for sp, _ in v_data["names"]], dtype=bool
            )
        sp_indices = np.where(_species_mask_cache[cache_key])[0]

        # If the sp_hint produced no rows (species absent from germline DB), fall back
        if len(sp_indices) == 0:
            all_sp_set = frozenset(allowed_species)
            fallback_key = (("V", chain_type), all_sp_set)
            if fallback_key not in _species_mask_cache:
                _species_mask_cache[fallback_key] = np.array(
                    [sp in all_sp_set for sp, _ in v_data["names"]], dtype=bool
                )
            sp_indices = np.where(_species_mask_cache[fallback_key])[0]

        v_matrix = v_data["matrix"][sp_indices]
        v_n_nongap = v_data["n_nongap"][sp_indices]
        v_names = [v_data["names"][i] for i in sp_indices]
        v_cdr3_len = v_data["cdr3_len"][sp_indices] if "cdr3_len" in v_data else None

        for chunk_start in range(0, len(indices), _chunk):
            chunk_idx = indices[chunk_start : chunk_start + _chunk]
            state_bytes_list = [
                _build_state_bytes(domain_data[i][0], domain_data[i][1])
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
        chain_type = entry[2]
        cdr3_aa = entry[3]
        c_tail_aa = entry[4]
        v_entry = results[idx]["v_gene"]
        v_species: str | None = v_entry[0][0] if v_entry[0] is not None else None
        if v_species is None:
            continue
        if assign_d_gene and chain_type in _D_CHAINS and cdr3_aa:
            d_allele, d_id, d_seq, d_frame, d_tied, _, _, \
                d2_allele, d2_id, d2_seq, d2_frame, d2_tied = _score_d_genes(cdr3_aa, chain_type, v_species)
            if d_allele is not None:
                results[idx]["d_gene"] = [(v_species, d_allele), d_id, d_tied]
                results[idx]["d_region_seq"] = d_seq
                results[idx]["d_aa_mismatch"] = round((1 - d_id) * len(d_seq))
                results[idx]["d_frame"] = d_frame
                if d2_allele is not None:
                    results[idx]["d2_gene"] = [(v_species, d2_allele), d2_id, d2_tied]
                    results[idx]["d2_region_seq"] = d2_seq
                    results[idx]["d2_aa_mismatch"] = round((1 - d2_id) * len(d2_seq))
                    results[idx]["d2_frame"] = d2_frame
        if assign_c_gene and c_tail_aa:
            c_allele, c_id, c_seq, c_tied = _score_c_gene(c_tail_aa, chain_type, v_species)
            if c_allele is not None:
                results[idx]["c_gene"] = [(v_species, c_allele), c_id, c_tied]
                results[idx]["c_region_seq"] = c_seq
                results[idx]["c_aa_mismatch"] = round((1 - c_id) * len(c_seq))

    for r in results:
        r["v_gene"] = _to_hit(r.get("v_gene", [None]))
        r["j_gene"] = _to_hit(r.get("j_gene", [None]))
        for _key in ("d_gene", "d2_gene", "c_gene"):
            if _key in r:
                r[_key] = _to_hit(r[_key])

    return results


def run_germline_assignment(
    state_vector: list[tuple[tuple[int, str], int | None]],
    sequence: str,
    chain_type: str,
    allowed_species: list[str] | None = None,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    cdr3_aa: str = "",
    c_tail_aa: str = "",
) -> dict[str, Any]:
    """Find the closest V/J/D/C germline genes by vectorised identity scoring."""
    _ensure_loaded()
    v_gene_entry: list[Any] = [None, None, None]
    j_gene_entry: list[Any] = [None, None, None]
    genes: dict[str, Any] = {"v_gene": v_gene_entry, "j_gene": j_gene_entry}

    if ("V", chain_type) not in _germline_np:
        return genes

    if allowed_species is None:
        allowed_species = all_species

    state_bytes = _build_state_bytes(state_vector, sequence)
    state_arr = np.frombuffer(state_bytes, dtype=np.uint8)

    v_name, v_id, v_idx, v_tied = _score_germlines(state_bytes, "V", chain_type, allowed_species)
    if v_name is None:
        return genes

    v_gene_entry[0] = v_name
    v_gene_entry[1] = v_id
    v_gene_entry[2] = v_tied
    v_data = _germline_np[("V", chain_type)]
    v_row = v_data["matrix"][v_idx]
    _vg_nongap = v_row != ord("-")
    genes["v_aa_mismatch"] = int(
        ((state_arr != ord("-")) & _vg_nongap).sum()
        - ((state_arr == v_row) & _vg_nongap).sum()
    )
    if "cdr3_len" in v_data:
        genes["v_cdr3_residues"] = int(v_data["cdr3_len"][v_idx])

    v_species = v_name[0]
    if ("J", chain_type) in _germline_np:
        j_name, j_id, j_idx, j_tied = _score_germlines(state_bytes, "J", chain_type, [v_species])
        if j_name is not None and j_id >= 0:
            j_gene_entry[0] = j_name
            j_gene_entry[1] = j_id
            j_gene_entry[2] = j_tied
            j_data = _germline_np[("J", chain_type)]
            j_row = j_data["matrix"][j_idx]
            _jg_nongap = j_row != ord("-")
            genes["j_aa_mismatch"] = int(
                ((state_arr != ord("-")) & _jg_nongap).sum()
                - ((state_arr == j_row) & _jg_nongap).sum()
            )
            if "cdr3_len" in j_data:
                genes["j_cdr3_residues"] = int(j_data["cdr3_len"][j_idx])

    if assign_d_gene and chain_type in _D_CHAINS and cdr3_aa:
        d_allele, d_id, d_seq, d_frame, d_tied, _, _, \
            d2_allele, d2_id, d2_seq, d2_frame, d2_tied = _score_d_genes(cdr3_aa, chain_type, v_species)
        if d_allele is not None:
            genes["d_gene"] = [(v_species, d_allele), d_id, d_tied]
            genes["d_region_seq"] = d_seq
            genes["d_aa_mismatch"] = round((1 - d_id) * len(d_seq))
            genes["d_frame"] = d_frame
            if d2_allele is not None:
                genes["d2_gene"] = [(v_species, d2_allele), d2_id, d2_tied]
                genes["d2_region_seq"] = d2_seq
                genes["d2_aa_mismatch"] = round((1 - d2_id) * len(d2_seq))
                genes["d2_frame"] = d2_frame

    if assign_c_gene and c_tail_aa:
        c_allele, c_id, c_seq, c_tied = _score_c_gene(c_tail_aa, chain_type, v_species)
        if c_allele is not None:
            genes["c_gene"] = [(v_species, c_allele), c_id, c_tied]
            genes["c_region_seq"] = c_seq
            genes["c_aa_mismatch"] = round((1 - c_id) * len(c_seq))

    genes["v_gene"] = _to_hit(genes.get("v_gene", [None]))
    genes["j_gene"] = _to_hit(genes.get("j_gene", [None]))
    for _key in ("d_gene", "d2_gene", "c_gene"):
        if _key in genes:
            genes[_key] = _to_hit(genes[_key])

    return genes
