"""The AIRR metadata of one domain as a dict, and the column bookkeeping
(numbering layouts, meta columns that carry a value) the writer uses to decide
column order and pruning. columns.py turns the dicts into column batches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from ..models import SequenceResult

from ..annotation.germline import GermlineHit
from ..loci import CHAIN_TYPE_TO_LOCUS
from .regions import REGION_LABELS

# Meta fields output in non-strict mode (preserves all GRACER extensions).
_META_FIELDS = [
    "sequence_id",
    "sequence",
    "sequence_aa",
    "rev_comp",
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
    "v_call_top",
    "v_call_top_species",
    "v_call_top_identities",
    "v_gene_top",
    "v_gene_top_species",
    "v_gene_top_identities",
    "v_mutations_aa",
    "v_mutations_ambiguous",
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
    "j_call_top",
    "j_call_top_species",
    "j_call_top_identities",
    "j_gene_top",
    "j_gene_top_species",
    "j_gene_top_identities",
    "j_mutations_aa",
    "j_mutations_ambiguous",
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
_REGION_META_FIELDS = ["junction_aa", "junction_aa_length"] + [
    f"{label}_aa" for label in REGION_LABELS
]

_TSV_BOOL_FIELDS = frozenset(
    {"rev_comp", "annotated", "productive", "stop_codon", "contains_x", "complete_vdj"}
)

# aa byte → 'x' for every residue, '-' kept: the gap pattern of a domain,
# part of the layout key (see columns.layouts) the writer caches on.
_GAP_MASK = bytes(45 if i == 45 else 120 for i in range(256))


def _mutation_string(mutations: list[tuple[str, str, str]] | None) -> str | None:
    """``S35T,G58D``: germline residue, position, query residue."""
    if mutations is None:
        return None
    return ",".join(f"{g}{p}{q}" for p, g, q in mutations)


def _join(labels: list[str] | None) -> str | None:
    return None if labels is None else ",".join(labels)


def _top_columns(column: str, top: list[tuple[str, str, float]] | None) -> dict[str, str | None]:
    """``column`` (``v_call_top``, ``v_gene_top``, …) and its species and
    identities, as parallel comma-joined lists; identities to 3 places (one V
    residue is ~0.01)."""
    if top is None:
        return dict.fromkeys((column, f"{column}_species", f"{column}_identities"))
    return {
        column: ",".join(name for _, name, _ in top),
        f"{column}_species": ",".join(sp for sp, _, _ in top),
        f"{column}_identities": ",".join(f"{s:.3f}" for _, _, s in top),
    }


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

    Every output path reaches it through columns.from_results, so the file
    writers and to_dataframe cannot drift apart.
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
        # igblastn: IgBLAST's oriented read, which sequence_start/end index,
        # and its translation; every other backend's input is amino-acid.
        "sequence": gl.get("_igblast_sequence") if nt else None,
        "sequence_aa": gl.get("_igblast_sequence_aa") if nt else result.sequence,
        "rev_comp": gl.get("_igblast_rev_comp") if nt else None,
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
        "v_call_species": v.call_species if v else None,
        "v_identity": v.identity if v and nt else None,
        "v_aa_identity": v.identity if v and not nt else None,
        "v_aa_mismatch": gl.get("v_aa_mismatch"),
        **_top_columns("v_call_top", gl.get("v_top_alleles")),
        **_top_columns("v_gene_top", gl.get("v_top_genes")),
        "v_mutations_aa": _mutation_string(gl.get("v_mutations")),
        "v_mutations_ambiguous": _join(gl.get("v_mutations_ambiguous")),
        "v_germline_start": domain.v_germline_start,
        "v_germline_end": domain.v_germline_end,
        "v_numbering_start": domain.v_numbering_start,
        "v_numbering_end": domain.v_numbering_end,
        "fwr1_fill_aa": gl.get("fwr1_fill_aa"),
        "fwr1_fill_ambiguous": gl.get("fwr1_fill_ambiguous"),
        "fwr1_unfilled": gl.get("fwr1_unfilled"),
        "d_call": dg.call if dg else None,
        "d_call_species": dg.call_species if dg else None,
        "d_identity": dg.identity if dg and nt else None,
        "d_aa_identity": dg.identity if dg and not nt else None,
        "d_aa_mismatch": gl.get("d_aa_mismatch"),
        "d_frame": gl.get("d_frame"),
        "d2_call": d2g.call if d2g else None,
        "d2_call_species": d2g.call_species if d2g else None,
        "d2_identity": d2g.identity if d2g and nt else None,
        "d2_aa_identity": d2g.identity if d2g and not nt else None,
        "d2_aa_mismatch": gl.get("d2_aa_mismatch"),
        "d2_frame": gl.get("d2_frame"),
        "j_call": jg.call if jg else None,
        "j_call_species": jg.call_species if jg else None,
        "j_identity": jg.identity if jg and nt else None,
        "j_aa_identity": jg.identity if jg and not nt else None,
        "j_aa_mismatch": gl.get("j_aa_mismatch"),
        **_top_columns("j_call_top", gl.get("j_top_alleles")),
        **_top_columns("j_gene_top", gl.get("j_top_genes")),
        "j_mutations_aa": _mutation_string(gl.get("j_mutations")),
        "j_mutations_ambiguous": _join(gl.get("j_mutations_ambiguous")),
        "j_germline_start": domain.j_germline_start,
        "j_germline_end": domain.j_germline_end,
        "j_numbering_start": domain.j_numbering_start,
        "j_numbering_end": domain.j_numbering_end,
        "c_call": cg.call if cg else None,
        "c_call_species": cg.call_species if cg else None,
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
        "sequence": result.sequence if result.nucleotide else None,
        "sequence_aa": None if result.nucleotide else result.sequence,
        "annotated": False,
        "top_score": result.top_score or None,
    }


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
        all_pos,
        key=lambda p: (p[0], pos_ranks[p], len(p[1].strip()), p[1]),
    )
    pos_col_names = [f"{p[0]}{p[1]}".strip() for p in sorted_positions]
    keep_cols = [c for c in _meta_candidates(annotate_regions) if c in used_meta_cols]
    return keep_cols + pos_col_names, frozenset(pos_col_names)


def _meta_candidates(annotate_regions: bool) -> list[str]:
    return list(_META_FIELDS) + (_REGION_META_FIELDS if annotate_regions else [])
