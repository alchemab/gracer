"""The AIRR metadata of one domain as a dict, and the column bookkeeping
(numbering layouts, meta columns that carry a value) the writer uses to decide
column order and pruning. columns.py turns the dicts into column batches."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from ..models import SequenceResult

from ..annotation.germline import GermlineHit
from ..loci import CHAIN_TYPE_TO_LOCUS
from ..nucleotide import nt_span, reverse_complement
from ..numbering import MAX_NUCLEOTIDES, MAX_RESIDUES, is_alignable
from ..numbering.compact import GAP_BYTE
from .regions import REGION_LABELS

# Meta fields, GRACER's extensions included.
_META_FIELDS = [
    "sequence_id",
    "sequence",
    "sequence_aa",
    "rev_comp",
    "sequence_alignment",
    "germline_alignment",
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
    "sequence_aa_start",
    "sequence_aa_end",
    "v_call",
    "v_call_species",
    "v_identity",
    "v_aa_identity",
    "v_aa_mismatch",
    "v_cigar",
    "v_call_top",
    "v_call_top_species",
    "v_call_top_identities",
    "v_mutations_aa",
    "v_mutations_ambiguous",
    "v_sequence_start",
    "v_sequence_end",
    "v_germline_start",
    "v_germline_end",
    "v_numbering_start",
    "v_numbering_end",
    "fwr1_fill_aa",
    "fwr1_fill_ambiguous",
    "fwr1_unfilled",
    "np1",
    "np1_length",
    "d_call",
    "d_call_species",
    "d_identity",
    "d_aa_identity",
    "d_aa_mismatch",
    "d_cigar",
    "d_frame",
    "d_sequence_start",
    "d_sequence_end",
    "d_germline_start",
    "d_germline_end",
    "d2_call",
    "d2_call_species",
    "d2_identity",
    "d2_aa_identity",
    "d2_aa_mismatch",
    "d2_frame",
    "np2",
    "np2_length",
    "j_call",
    "j_call_species",
    "j_identity",
    "j_aa_identity",
    "j_aa_mismatch",
    "j_cigar",
    "j_call_top",
    "j_call_top_species",
    "j_call_top_identities",
    "j_mutations_aa",
    "j_mutations_ambiguous",
    "j_sequence_start",
    "j_sequence_end",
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

# The junction columns are region-derived and only emitted when
# annotate_regions=True — they are added alongside the fwrN_aa / cdrN_aa columns.
# The nucleotide junction needs a read: igblastn, or --nucleotide on hmmer/nw.
_REGION_META_FIELDS = ["junction", "junction_length", "junction_aa", "junction_aa_length"] + [
    f"{label}_aa" for label in REGION_LABELS
]

#: The AIRR Rearrangement schema's required fields (airr-standards 2.0),
#: written by ``annotate(airr_strict=True)`` even when no row fills them.
AIRR_REQUIRED = (
    "sequence_id",
    "sequence",
    "rev_comp",
    "productive",
    "v_call",
    "d_call",
    "j_call",
    "sequence_alignment",
    "germline_alignment",
    "junction",
    "junction_aa",
    "v_cigar",
    "d_cigar",
    "j_cigar",
)

_TSV_BOOL_FIELDS = frozenset(
    {"rev_comp", "annotated", "productive", "stop_codon", "contains_x", "complete_vdj"}
)

# aa byte → 'x' for every residue, '-' kept: the gap pattern of a domain,
# part of the layout key (see columns.layouts) the writer caches on.
_GAP_MASK = bytes(GAP_BYTE if i == GAP_BYTE else 120 for i in range(256))


def _mutation_string(mutations: list[tuple[str, str, str]] | None) -> str | None:
    """``S35T,G58D``: germline residue, position, query residue."""
    if mutations is None:
        return None
    return ",".join(f"{g}{p}{q}" for p, g, q in mutations)


def _join(labels: list[str] | None) -> str | None:
    return None if labels is None else ",".join(labels)


def _top_columns(column: str, top: list[tuple[str, str, float]] | None) -> dict[str, str | None]:
    """``column`` (``v_call_top`` or ``j_call_top``) and its species and
    identities, as parallel comma-joined lists; identities to 3 places (one V
    residue is ~0.01). All three null when there is no list."""
    if not top:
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
    aa_start, aa_end = domain.start, domain.end
    if nt and aa_start is not None:
        # igblastn's start/end index the read (v_sequence_start/j_sequence_end
        # below); its sequence_aa is translated from the V start in the V
        # frame, so the domain is that translation's first whole codons.
        aa_start, aa_end = 0, None
        if domain.end is not None:
            codons = (domain.end - domain.start + 1) // 3
            aa_end = min(codons, len(gl.get("_igblast_sequence_aa") or "")) - 1
    # igblastn: IgBLAST's oriented read and its translation, and the domain's
    # span in the read. hmmer/nw on a nucleotide read: the read oriented to
    # its frame, that frame's translation (which start/end index), and the
    # span from the frame's offset. Amino-acid input: the sequence alone.
    frame = result.frame
    sequence: str | None = None
    sequence_aa: str | None = result.sequence
    rev_comp: bool | None = None
    v_sequence_start = j_sequence_end = None
    if nt:
        sequence = gl.get("_igblast_sequence")
        sequence_aa = gl.get("_igblast_sequence_aa")
        rev_comp = gl.get("_igblast_rev_comp")
        if domain.start is not None:
            v_sequence_start = domain.start + 1
        if domain.end is not None:
            j_sequence_end = domain.end + 1
    elif frame is not None:
        rev_comp = frame >= 3
        sequence = reverse_complement(result.sequence) if rev_comp else result.sequence
        sequence_aa = result.translation
        if domain.start is not None and domain.end is not None:
            first, last = nt_span(frame, domain.start, domain.end)
            v_sequence_start, j_sequence_end = first + 1, last + 1
    row: dict[str, Any] = {
        "sequence_id": seq_id,
        "sequence": sequence,
        "sequence_aa": sequence_aa,
        "rev_comp": rev_comp,
        "sequence_alignment": gl.get("_igblast_sequence_alignment"),
        "germline_alignment": gl.get("_igblast_germline_alignment"),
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
        "sequence_aa_start": (aa_start + 1) if aa_start is not None else None,
        "sequence_aa_end": (aa_end + 1) if aa_end is not None else None,
        "v_sequence_start": v_sequence_start,
        "j_sequence_end": j_sequence_end,
        "v_call": v.call if v else None,
        "v_call_species": v.call_species if v else None,
        "v_identity": v.identity if v and nt else None,
        "v_aa_identity": v.identity if v and not nt else None,
        "v_aa_mismatch": gl.get("v_aa_mismatch"),
        "v_cigar": gl.get("_igblast_v_cigar"),
        **_top_columns("v_call_top", gl.get("v_call_top")),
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
        "d_cigar": gl.get("_igblast_d_cigar"),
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
        "j_cigar": gl.get("_igblast_j_cigar"),
        **_top_columns("j_call_top", gl.get("j_call_top")),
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
        # igblastn: IgBLAST's other coordinates and N/P regions, as it wrote them.
        **(gl.get("_igblast_airr") or {}),
    }
    nt_airr = gl.get("_nt_airr")
    if nt_airr:
        # hmmer/nw on a nucleotide read: the read laid against the called
        # alleles' nucleotides (annotation.nt_alignment). Its identities are
        # nucleotide; the amino-acid ones stay beside them, but a D found on
        # nucleotides has no amino-acid identity.
        row.update(nt_airr)
        if "d_call" in nt_airr:
            row["d_aa_identity"] = None
    if annotate_regions:
        # -r gates both the region columns and junction_aa (which is a
        # region-derived value: last-fwr3 + cdr3 + first-fwr4).
        regions = domain._regions()
        for label in REGION_LABELS:
            row[f"{label}_aa"] = regions.get(label) or None
        junc = domain.junction_aa
        row["junction_aa"] = junc
        row["junction_aa_length"] = len(junc) if junc is not None else None
        junc_nt: str | None = None
        if nt:
            junc_nt = gl.get("_igblast_junction")
        elif frame is not None and sequence is not None and domain.start is not None:
            # The junction's residues are the translation's start + i..start + j
            # (a domain's residues are sequence[start:end + 1]), each a whole
            # codon of the oriented read.
            span = domain._junction_span()
            if span is not None:
                first, last = nt_span(frame, domain.start + span[0], domain.start + span[1])
                junc_nt = sequence[first : last + 1]
        row["junction"] = junc_nt
        row["junction_length"] = len(junc_nt) if junc_nt is not None else None
    return row


def _unannotated_row(result: "SequenceResult", seq_id: Any) -> dict[str, Any]:
    """The single row a sequence without domains gets; top_score still shows
    the best score found, useful for diagnosing near misses.

    The input is echoed only when a backend could have aligned it
    (numbering.is_alignable). Anything else, such as a spreadsheet formula,
    a lone surrogate (which no encoder writes) or a record past the length
    cap, is left empty: its sequence_id still joins the row to the input."""
    nt = result.nucleotide
    limit = MAX_NUCLEOTIDES if nt else MAX_RESIDUES
    echoed = result.sequence if is_alignable(result.sequence, limit) else None
    return {
        "sequence_id": seq_id,
        "sequence": echoed if nt else None,
        "sequence_aa": None if nt else echoed,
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
) -> tuple[list[str], list[str]]:
    """The output's meta columns (those that carried a value, in schema
    order) and its position columns (by position, then insertion rank).

    With no input rows there are no used columns; the output then has the
    ones an unannotated row carries, so a file still gets a header (a
    Parquet file a schema) and a DataFrame the same columns.

    Ranks tie when domains disagree on the order of codes within a position;
    the code itself (``AA`` after ``Z``) breaks the tie, since ``all_pos`` is a
    set and its iteration order varies with ``PYTHONHASHSEED``."""
    sorted_positions = sorted(
        all_pos,
        key=lambda p: (p[0], pos_ranks[p], len(p[1].strip()), p[1]),
    )
    pos_cols = [f"{p[0]}{p[1]}".strip() for p in sorted_positions]
    used = used_meta_cols or {"sequence_id", "sequence_aa", "annotated"}
    meta_cols = [c for c in _meta_candidates(True) if c in used]
    return meta_cols, pos_cols


def _meta_candidates(annotate_regions: bool) -> list[str]:
    return list(_META_FIELDS) + (_REGION_META_FIELDS if annotate_regions else [])
