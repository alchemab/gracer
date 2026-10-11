"""AIRR rows: one dict per domain, built from a SequenceResult, plus the
column bookkeeping (numbering layouts, meta columns that carry a value) both
writers use to decide column order and pruning."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable

import numpy as np

if TYPE_CHECKING:
    from ..models import SequenceResult

from ..loci import CHAIN_TYPE_TO_LOCUS
from ..numbering.compact import _CompactNumbering
from ..annotation.germline import GermlineHit
from .regions import REGION_LABELS

# Meta fields output in non-strict mode (preserves all GRACER extensions).
_META_FIELDS = [
    "sequence_id",
    "sequence_aa",
    "annotated",
    "domain_idx",
    "productive",
    "stop_codon",
    "contains_x",
    "complete_vdj",
    "truncation_nterm",
    "truncation_cterm",
    "vhh_score",
    "locus",
    "hmm_species",
    "top_score",
    "evalue",
    "bitscore",
    "sequence_start",
    "sequence_end",
    "v_call",
    "v_call_species",
    "v_identity",
    "v_aa_identity",
    "v_aa_mismatch",
    "v_germline_start",
    "v_germline_end",
    "v_numbering_start",
    "v_numbering_end",
    "fwr1_fill_aa",
    "fwr1_fill_ambiguous",
    "fwr1_unfilled",
    "d_call",
    "d_call_species",
    "d_identity",
    "d_aa_identity",
    "d_aa_mismatch",
    "d_frame",
    "d2_call",
    "d2_call_species",
    "d2_identity",
    "d2_aa_identity",
    "d2_aa_mismatch",
    "d2_frame",
    "j_call",
    "j_call_species",
    "j_identity",
    "j_aa_identity",
    "j_aa_mismatch",
    "j_germline_start",
    "j_germline_end",
    "j_numbering_start",
    "j_numbering_end",
    "c_call",
    "c_call_species",
    "c_identity",
    "c_aa_identity",
    "c_aa_mismatch",
]

# junction_aa / junction_aa_length are region-derived and only emitted when
# annotate_regions=True — they are added alongside the fwrN_aa / cdrN_aa columns.
_REGION_META_FIELDS = ["junction_aa", "junction_aa_length"] + [f"{label}_aa" for label in REGION_LABELS]

_TSV_BOOL_FIELDS = frozenset({"annotated", "productive", "stop_codon", "contains_x", "complete_vdj"})

# Position-column keys ("1", "111A", ...) memoised by (pos << 8 | ins_byte) so
# the compact fast paths below build no strings per row; ~200 distinct keys
# in practice. _BYTE_CHR maps a byte to its one-character str.
_POS_KEY_CACHE: dict[int, str] = {}
_BYTE_CHR = [chr(i) for i in range(256)]


# aa byte → 'x' for every residue, '-' kept: the gap pattern of a domain,
# part of the layout key (see _layout_key) both writers cache on.
_GAP_MASK = bytes(45 if i == 45 else 120 for i in range(256))


def _compact_items(numbering: Any) -> "Iterable[tuple[int, int, int]] | None":
    """(pos, ins_byte, aa_byte) triples straight from a single-byte-mode
    compact numbering, or None when the caller must fall back to the
    list-of-tuples protocol (list numbering, or two-char insertion codes)."""
    if isinstance(numbering, _CompactNumbering) and len(numbering.ins) == len(numbering.pos):
        return zip(numbering.pos.tolist(), numbering.ins, numbering.aa)
    return None


# Rows built for annotate() carry a domain's numbering under this key as its
# compact (positions, insertion codes, residues) bytes instead of one dict key
# per position. It cannot collide with a column name. See _build_result_rows.
_NUMBERING_KEY = "\x00numbering"


def _position_keys(pos_b: bytes, ins_b: bytes) -> list[str]:
    """Column names, in numbering order, for a single-byte compact layout."""
    cache = _POS_KEY_CACHE
    codes = ((np.frombuffer(pos_b, dtype=np.uint8).astype(np.int32) << 8)
             | np.frombuffer(ins_b, dtype=np.uint8)).tolist()
    return [cache.get(ck) or _pos_key(ck) for ck in codes]


def _expand_positions(rows: list[dict[str, Any]]) -> None:
    """Turn compact numbering entries back into one key per position, in
    place, appended after the metadata keys exactly as the writer used to
    build them."""
    for r in rows:
        comp = r.pop(_NUMBERING_KEY, None)
        if comp is not None:
            pos_b, ins_b, aa_b = comp
            r.update(zip(_position_keys(pos_b, ins_b), aa_b.decode("latin-1")))


def _pos_key(ck: int) -> str:
    """Column name for a (position << 8 | insertion byte) code, cached."""
    pos, ins_b = ck >> 8, ck & 0xFF
    key = str(pos) if ins_b == 32 else f"{pos}{_BYTE_CHR[ins_b]}"
    _POS_KEY_CACHE[ck] = key
    return key


def _domain_meta_row(
    result: "SequenceResult",
    seq_id: Any,
    domain: Any,
    domain_idx: int,
    top_score: float | None,
    annotate_regions: bool,
) -> dict[str, Any]:
    """Build the AIRR metadata columns for one domain — every column except
    the numbered positions.

    Shared by the writer (`_build_result_rows`, which folds the position keys
    into the same dict) and `to_dataframe` (which keeps positions in a second
    frame). These were two verbatim copies of the same 44-field literal;
    `tests/test_run_gracer.py` carries a column-parity test precisely because
    they could drift apart.
    """
    gl = domain.germlines or {}
    v: GermlineHit | None = gl.get("v_gene")
    dg: GermlineHit | None = gl.get("d_gene")
    d2g: GermlineHit | None = gl.get("d2_gene")
    jg: GermlineHit | None = gl.get("j_gene")
    cg: GermlineHit | None = gl.get("c_gene")
    # Only igblastn identities are nucleotide, as AIRR's v_identity etc. mean;
    # every other backend's are amino-acid and go out as v_aa_identity etc.
    nt = bool(gl.get("_igblast_nucleotide"))
    row: dict[str, Any] = {
        "sequence_id": seq_id,
        "sequence_aa": result.sequence,
        "annotated": True,
        "domain_idx": domain_idx,
        "productive": domain.productive,
        "stop_codon": domain.stop_codon,
        "contains_x": domain.contains_x,
        "complete_vdj": domain.complete_vdj,
        "truncation_nterm": domain.truncation_nterm,
        "truncation_cterm": domain.truncation_cterm,
        "vhh_score": domain.vhh_score,
        "locus": CHAIN_TYPE_TO_LOCUS.get(domain.chain_type, domain.chain_type),
        "hmm_species": domain.species,
        "top_score": top_score,
        "evalue": domain.evalue,
        "bitscore": domain.bitscore,
        "sequence_start": (domain.start + 1) if domain.start is not None else None,
        "sequence_end": (domain.end + 1) if domain.end is not None else None,
        "v_call": v.call if v else None,
        "v_call_species": v.species if v else None,
        "v_identity": v.identity if v and nt else None,
        "v_aa_identity": v.identity if v and not nt else None,
        "v_aa_mismatch": gl.get("v_aa_mismatch"),
        "v_germline_start": domain.v_germline_start,
        "v_germline_end": domain.v_germline_end,
        "v_numbering_start": domain.v_numbering_start,
        "v_numbering_end": domain.v_numbering_end,
        "fwr1_fill_aa": gl.get("fwr1_fill_aa"),
        "fwr1_fill_ambiguous": gl.get("fwr1_fill_ambiguous"),
        "fwr1_unfilled": gl.get("fwr1_unfilled"),
        "d_call": dg.call if dg else None,
        "d_call_species": dg.species if dg else None,
        "d_identity": dg.identity if dg and nt else None,
        "d_aa_identity": dg.identity if dg and not nt else None,
        "d_aa_mismatch": gl.get("d_aa_mismatch"),
        "d_frame": gl.get("d_frame"),
        "d2_call": d2g.call if d2g else None,
        "d2_call_species": d2g.species if d2g else None,
        "d2_identity": d2g.identity if d2g and nt else None,
        "d2_aa_identity": d2g.identity if d2g and not nt else None,
        "d2_aa_mismatch": gl.get("d2_aa_mismatch"),
        "d2_frame": gl.get("d2_frame"),
        "j_call": jg.call if jg else None,
        "j_call_species": jg.species if jg else None,
        "j_identity": jg.identity if jg and nt else None,
        "j_aa_identity": jg.identity if jg and not nt else None,
        "j_aa_mismatch": gl.get("j_aa_mismatch"),
        "j_germline_start": domain.j_germline_start,
        "j_germline_end": domain.j_germline_end,
        "j_numbering_start": domain.j_numbering_start,
        "j_numbering_end": domain.j_numbering_end,
        "c_call": cg.call if cg else None,
        "c_call_species": cg.species if cg else None,
        "c_identity": cg.identity if cg and nt else None,
        "c_aa_identity": cg.identity if cg and not nt else None,
        "c_aa_mismatch": gl.get("c_aa_mismatch"),
    }
    if annotate_regions:
        # -r gates both the region columns and junction_aa (which is a
        # region-derived value: last-fwr3 + cdr3 + first-fwr4).
        regions = domain._regions()
        for label in REGION_LABELS:
            row[f"{label}_aa"] = regions.get(label) or None
        junc = domain.junction_aa
        row["junction_aa"] = junc
        row["junction_aa_length"] = len(junc) if junc is not None else None
    return row


def _unannotated_row(result: "SequenceResult", seq_id: Any) -> dict[str, Any]:
    """The single row a sequence without domains gets; top_score still shows
    the best score found, useful for diagnosing near misses."""
    return {
        "sequence_id": seq_id,
        "sequence_aa": result.sequence,
        "annotated": False,
        "top_score": result.top_score or None,
    }


def _build_result_rows(
    result: SequenceResult,
    seq_id: str,
    annotate_regions: bool,
    compact_positions: bool = False,
) -> list[tuple[dict[str, Any], Any]]:
    """
    Convert one SequenceResult into (row_dict, numbering) pairs — one per
    domain, or a single "not annotated" row (numbering None) when
    result.domains is empty.

    row_dict values are native Python types (or None). Position keys are
    strings like "1" or "111A". The domain's numbering object is handed back
    so the writer can derive column order / pruning from it (see
    _positions_in_order).

    With ``compact_positions`` a single-byte compact numbering is stored as
    its bytes under :data:`_NUMBERING_KEY` instead of as position keys. The
    annotate() writer does this: positions are ~130 of a row's ~180 keys,
    and carrying them as keys cost a dict insert, a pickle round trip and a
    lookup per position. Its formatter reads the bytes directly, and the
    Parquet path expands them first (:func:`_expand_positions`).
    """
    if not result.domains:
        return [(_unannotated_row(result, seq_id), None)]
    top_score = result.top_score or None

    rows: list[tuple[dict[str, Any], Any]] = []
    for j, domain in enumerate(result.domains):
        row = _domain_meta_row(result, seq_id, domain, j, top_score, annotate_regions)
        numbering = domain.numbering
        if isinstance(numbering, _CompactNumbering) and len(numbering.ins) == len(numbering.pos):
            if compact_positions:
                row[_NUMBERING_KEY] = (numbering.pos.tobytes(), numbering.ins, numbering.aa)
            else:
                row.update(zip(_position_keys(numbering.pos.tobytes(), numbering.ins),
                               numbering.aa.decode("latin-1")))
        else:
            for (pos, ins), aa in domain.numbering:
                key = str(pos) if ins == " " else f"{pos}{ins}"
                row[key] = aa
        rows.append((row, domain.numbering))
    return rows


def _positions_in_order(numbering: Any) -> list[tuple[int, str, bool]]:
    """(pos, ins, is_real) per numbered position, in order; is_real is False
    for scheme-emitted gaps (aa == '-')."""
    items = _compact_items(numbering)
    if items is not None:
        chars = _BYTE_CHR
        return [(pos, chars[ins_b], aa_b != 45) for pos, ins_b, aa_b in items]
    return [(pos, ins, aa != "-") for (pos, ins), aa in numbering]


def _layout_key(numbering: Any) -> tuple[bytes, bytes, bytes]:
    """Hashable (positions, insertion codes, gap pattern) signature of a
    numbering. Two domains with the same signature contribute identical
    column-order and column-pruning information, so the walk over their
    positions only has to run for the first of them.

    Content-based for both the compact and the list form (the latter occurs
    only with two-char insertion codes), so the key is safe to compare across
    processes.
    """
    if isinstance(numbering, _CompactNumbering):
        return numbering.pos.tobytes(), numbering.ins, numbering.aa.translate(_GAP_MASK)
    pos = bytes(p & 0xFF for (p, _), _ in numbering)
    ins = "".join(c for (_, c), _ in numbering).encode()
    gap = bytes(45 if a == "-" else 120 for _, a in numbering)
    return pos, ins, gap


def _record_layout(
    positions: Iterable[tuple[int, str, bool]],
    pos_ranks: dict[tuple[int, str], int],
    all_pos: set[tuple[int, str]],
) -> None:
    """Fold one numbering layout into the writer's column bookkeeping.

    ``pos_ranks`` keeps, per (position, insertion code), the highest rank it
    has been seen at among the codes sharing its position, which is what
    orders the insertion columns. ``all_pos`` collects the positions that
    carried a residue in some domain; gap-only positions get no column.
    """
    prev = -1
    r = 0
    for pos, ins, is_real in positions:
        if pos != prev:
            prev = pos
            r = 0
        else:
            r += 1
        key = (pos, ins)
        if r > pos_ranks.get(key, -1):
            pos_ranks[key] = r
        if is_real:
            all_pos.add(key)


def _final_columns(
    pos_ranks: dict[tuple[int, str], int],
    all_pos: set[tuple[int, str]],
    used_meta_cols: set[str],
    annotate_regions: bool,
) -> tuple[list[str], frozenset[str]]:
    """Output column order (meta columns that carried a value, then numbered
    positions by (position, insertion rank)) and the set of position columns.

    Ranks tie when domains disagree on the order of codes within a position;
    the code itself (``AA`` after ``Z``) breaks the tie, since ``all_pos`` is a
    set and its iteration order varies with ``PYTHONHASHSEED``."""
    sorted_positions = sorted(
        all_pos, key=lambda p: (p[0], pos_ranks[p], len(p[1].strip()), p[1]),
    )
    pos_col_names = [f"{p[0]}{p[1]}".strip() for p in sorted_positions]
    keep_cols = [c for c in _meta_candidates(annotate_regions) if c in used_meta_cols]
    return keep_cols + pos_col_names, frozenset(pos_col_names)


def _meta_candidates(annotate_regions: bool) -> list[str]:
    return list(_META_FIELDS) + (_REGION_META_FIELDS if annotate_regions else [])


def _scan_meta(rows: list[dict[str, Any]], candidates: list[str]) -> set[str]:
    """Candidate meta columns that carry a non-null value in ``rows``.

    The set only grows, so the loop shrinks to nothing once every column has
    been seen populated.
    """
    present: set[str] = set()
    todo = set(candidates)
    for row in rows:
        if not todo:
            break
        for k in list(todo):
            v = row.get(k)
            if v is not None and not (isinstance(v, float) and v != v):
                present.add(k)
                todo.discard(k)
    return present
