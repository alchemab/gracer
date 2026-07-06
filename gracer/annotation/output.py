"""
Output formatters: AIRR TSV writer and pandas DataFrame converter.
"""
from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from ..models import SequenceResult

from .germline import GermlineHit  # noqa: F401 — re-exported for type-checking consumers

# CDR/FWR position boundaries (inclusive) per scheme and chain class.
# Insertion positions (e.g. (31, 'A')) belong to whichever region their
# base integer falls in.
_REGION_DEFS: dict[str, dict[str, tuple[int, int]]] = {
    "imgt": {
        "fwr1": (1, 26), "cdr1": (27, 38), "fwr2": (39, 55),
        "cdr2": (56, 65), "fwr3": (66, 104), "cdr3": (105, 117), "fwr4": (118, 128),
    },
    "chothia_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51),
        "cdr2": (52, 56), "fwr3": (57, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "chothia_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49),
        "cdr2": (50, 56), "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 109),
    },
    "kabat_H": {
        "fwr1": (1, 30), "cdr1": (31, 35), "fwr2": (36, 49),
        "cdr2": (50, 65), "fwr3": (66, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "kabat_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49),
        "cdr2": (50, 56), "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 107),
    },
    "martin_H": {
        "fwr1": (1, 25), "cdr1": (26, 32), "fwr2": (33, 51),
        "cdr2": (52, 56), "fwr3": (57, 94), "cdr3": (95, 102), "fwr4": (103, 113),
    },
    "martin_L": {
        "fwr1": (1, 23), "cdr1": (24, 34), "fwr2": (35, 49),
        "cdr2": (50, 56), "fwr3": (57, 88), "cdr3": (89, 97), "fwr4": (98, 109),
    },
    "aho": {
        "fwr1": (1, 25), "cdr1": (26, 42), "fwr2": (43, 57),
        "cdr2": (58, 77), "fwr3": (78, 106), "cdr3": (107, 138), "fwr4": (139, 149),
    },
    "wolfguy_H": {
        "fwr1": (101, 150), "cdr1": (151, 200), "fwr2": (201, 250),
        "cdr2": (251, 300), "fwr3": (301, 330), "cdr3": (331, 400), "fwr4": (401, 450),
    },
    "wolfguy_L": {
        "fwr1": (501, 550), "cdr1": (551, 600), "fwr2": (601, 650),
        "cdr2": (651, 700), "fwr3": (701, 750), "cdr3": (751, 800), "fwr4": (801, 850),
    },
}

REGION_LABELS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")

# Pre-built pos→label lookup per scheme key — avoids an O(7) scan per position at call time.
_POS_TO_REGION: dict[str, dict[int, str]] = {}
for _key, _rdef in _REGION_DEFS.items():
    _lookup: dict[int, str] = {}
    for _label, (_start, _end) in _rdef.items():
        for _p in range(_start, _end + 1):
            _lookup[_p] = _label
    _POS_TO_REGION[_key] = _lookup


def extract_regions(numbering, scheme: str, chain_type: str) -> dict[str, str]:
    """
    Extract FWR/CDR sequences from a numbered domain.

    Returns dict with keys fwr1, cdr1, fwr2, cdr2, fwr3, cdr3, fwr4.
    Gap characters ('-') are excluded. Returns empty dict if no region
    definitions are available for the given scheme/chain_type combination.

    Accepts either the historical list-of-tuples numbering or a
    `_CompactNumbering` view; the compact fast-path skips reification.
    """
    if scheme in ("imgt", "aho"):
        key = scheme
    else:
        chain_class = "H" if chain_type == "H" else "L"
        key = f"{scheme}_{chain_class}"

    pos_to_region = _POS_TO_REGION.get(key)
    if pos_to_region is None:
        return {}

    buckets: dict[str, list[str]] = {label: [] for label in REGION_LABELS}
    from ..numbering.compact import _CompactNumbering
    if isinstance(numbering, _CompactNumbering):
        pos_arr = numbering.pos
        aa_bytes = numbering.aa
        for i in range(len(pos_arr)):
            aa_code = aa_bytes[i]
            if aa_code == 45:  # ord('-')
                continue
            label = pos_to_region.get(int(pos_arr[i]))
            if label is not None:
                buckets[label].append(chr(aa_code))
    else:
        for (pos, _ins), aa in numbering:
            if aa == "-":
                continue
            label = pos_to_region.get(pos)
            if label is not None:
                buckets[label].append(aa)

    return {label: "".join(aas) for label, aas in buckets.items()}


_CHAIN_TYPE_TO_LOCUS = {
    "H": "IGH",
    "K": "IGK",
    "L": "IGL",
    "A": "TRA",
    "B": "TRB",
    "G": "TRG",
    "D": "TRD",
}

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
    "locus",
    "hmm_species",
    "hmm_top_score",
    "evalue",
    "bitscore",
    "sequence_start",
    "sequence_end",
    "v_call",
    "v_call_species",
    "v_identity",
    "v_aa_mismatch",
    "v_germline_start",
    "v_germline_end",
    "d_call",
    "d_call_species",
    "d_identity",
    "d_aa_mismatch",
    "d_frame",
    "d2_call",
    "d2_call_species",
    "d2_identity",
    "d2_aa_mismatch",
    "d2_frame",
    "j_call",
    "j_call_species",
    "j_identity",
    "j_aa_mismatch",
    "j_germline_start",
    "j_germline_end",
    "c_call",
    "c_call_species",
    "c_identity",
    "c_aa_mismatch",
    "junction_aa",
    "junction_aa_length",
]

# AIRR-standard field names that are retained when --strict-airr is set.
# Position columns (numbered residues) are always retained regardless of this set.
_AIRR_STRICT_FIELDS: frozenset[str] = frozenset({
    "sequence_id",
    "sequence_aa",
    "productive",
    "stop_codon",
    "locus",
    "v_call",
    "v_identity",
    "v_germline_start",
    "v_germline_end",
    "d_call",
    "d_identity",
    "d_frame",
    "j_call",
    "j_identity",
    "j_germline_start",
    "j_germline_end",
    "c_call",
    "c_identity",
    "junction_aa",
    # region fields (included when annotate_regions=True)
    "fwr1_aa", "cdr1_aa", "fwr2_aa", "cdr2_aa", "fwr3_aa", "cdr3_aa", "fwr4_aa",
})

# All possible named meta/region fields — used to identify position columns by exclusion.
_ALL_NAMED_FIELDS: frozenset[str] = frozenset(_META_FIELDS) | frozenset(
    f"{label}_aa" for label in REGION_LABELS
)


def airr_tsv_output(
    results: Iterable[SequenceResult],
    outfile: str,
    sequence_ids: list[str] | None = None,
    annotate_regions: bool = False,
    strict_airr: bool = False,
) -> list[SequenceResult]:
    """
    Write all sequences to a single AIRR-format TSV file.

    results          – list[SequenceResult] from run_anarci()
    outfile          – destination file path string
    sequence_ids     – optional list[str] of IDs parallel to results; defaults to row indices
    annotate_regions – when True, append fwr1_aa/cdr1_aa/fwr2_aa/cdr2_aa/fwr3_aa/cdr3_aa/fwr4_aa columns
    strict_airr      – when True, suppress GRACER-specific extension columns and emit only
                       AIRR-standard fields (plus numbered position columns)

    Every input sequence gets at least one row.  Sequences that did not reach
    the HMM bitscore threshold appear with empty domain columns; their
    hmm_top_score column shows the best bitscore found (useful for diagnosing
    near-miss sequences).
    """
    results = list(results)
    if sequence_ids is None:
        sequence_ids = [str(i) for i in range(len(results))]

    # Collect global position set and insertion ranks in one pass
    pos_ranks: dict[tuple[int, str], int] = {}
    all_pos: set[tuple[int, str]] = set()
    for result in results:
        for domain in result.domains:
            prev = -1
            r = 0
            for p, _ in domain.numbering:
                if p[0] != prev:
                    prev = p[0]
                    r = 0
                else:
                    r += 1
                if r > pos_ranks.get(p, -1):
                    pos_ranks[p] = r
                all_pos.add(p)

    positions = sorted(all_pos, key=lambda p: (p[0], pos_ranks[p]))
    region_fields = [f"{label}_aa" for label in REGION_LABELS] if annotate_regions else []
    pos_col_names = [f"{p[0]}{p[1]}".strip() for p in positions]
    fields = _META_FIELDS + region_fields + pos_col_names

    if strict_airr:
        keep = [i for i, f in enumerate(fields) if f in _AIRR_STRICT_FIELDS or f not in _ALL_NAMED_FIELDS]
    else:
        keep = list(range(len(fields)))

    empty_positions = ["-"] * len(positions)
    empty_regions = [""] * len(region_fields)

    _out_ctx = contextlib.nullcontext(sys.stdout) if outfile == "-" else open(outfile, "w", buffering=1 << 20)
    with _out_ctx as out:
        out.write("\t".join(fields[i] for i in keep) + "\n")
        for seq_id, result in zip(sequence_ids, results):
            top_score_str = "%.2f" % result.top_score if result.top_score else ""
            if not result.domains:
                row = [
                    seq_id,          # sequence_id
                    result.sequence, # sequence_aa
                    "F",             # annotated
                    "",              # domain_idx
                    "",              # productive
                    "",              # stop_codon
                    "",              # contains_x
                    "",              # complete_vdj
                    "",              # locus
                    "",              # hmm_species
                    top_score_str,   # hmm_top_score
                    "",              # evalue
                    "",              # bitscore
                    "",              # sequence_start
                    "",              # sequence_end
                    # v_call, v_call_species, v_identity, v_aa_mismatch, v_germline_start, v_germline_end
                    "", "", "", "", "", "",
                    # d_call, d_call_species, d_identity, d_aa_mismatch, d_frame
                    "", "", "", "", "",
                    # d2_call, d2_call_species, d2_identity, d2_aa_mismatch, d2_frame
                    "", "", "", "", "",
                    # j_call, j_call_species, j_identity, j_aa_mismatch, j_germline_start, j_germline_end
                    "", "", "", "", "", "",
                    # c_call, c_call_species, c_identity, c_aa_mismatch
                    "", "", "", "",
                    # junction_aa, junction_aa_length
                    "", "",
                ] + empty_regions + empty_positions
                out.write("\t".join(row[i] for i in keep) + "\n")
                continue
            for j, domain in enumerate(result.domains):
                gl = domain.germlines if domain.germlines else {}
                v: GermlineHit | None = gl.get("v_gene")
                dg: GermlineHit | None = gl.get("d_gene")
                d2g: GermlineHit | None = gl.get("d2_gene")
                jg: GermlineHit | None = gl.get("j_gene")
                cg: GermlineHit | None = gl.get("c_gene")
                numbering_dict = dict(domain.numbering)
                if annotate_regions:
                    regions = domain._regions()
                    region_vals = [regions.get(label, "") for label in REGION_LABELS]
                else:
                    region_vals = []
                junc = domain.junction_aa
                cvdj = domain.complete_vdj
                row = [
                    seq_id,
                    result.sequence,
                    "T",
                    str(j),
                    "T" if domain.productive else "F",
                    "T" if domain.stop_codon else "F",
                    "T" if domain.contains_x else "F",
                    "T" if cvdj else ("F" if cvdj is False else ""),
                    _CHAIN_TYPE_TO_LOCUS.get(domain.chain_type, domain.chain_type),
                    domain.species,
                    top_score_str,
                    str(domain.evalue),
                    str(domain.bitscore),
                    str(domain.start + 1) if domain.start is not None else "",
                    str(domain.end + 1) if domain.end is not None else "",
                    v.call if v else "",
                    v.species if v else "",
                    str(v.identity) if v else "",
                    str(gl.get("v_aa_mismatch", "")),
                    str(domain.v_germline_start) if domain.v_germline_start is not None else "",
                    str(domain.v_germline_end) if domain.v_germline_end is not None else "",
                    dg.call if dg else "",
                    dg.species if dg else "",
                    str(dg.identity) if dg else "",
                    str(gl.get("d_aa_mismatch", "")),
                    str(gl.get("d_frame", "")),
                    d2g.call if d2g else "",
                    d2g.species if d2g else "",
                    str(d2g.identity) if d2g else "",
                    str(gl.get("d2_aa_mismatch", "")),
                    str(gl.get("d2_frame", "")),
                    jg.call if jg else "",
                    jg.species if jg else "",
                    str(jg.identity) if jg else "",
                    str(gl.get("j_aa_mismatch", "")),
                    str(domain.j_germline_start) if domain.j_germline_start is not None else "",
                    str(domain.j_germline_end) if domain.j_germline_end is not None else "",
                    cg.call if cg else "",
                    cg.species if cg else "",
                    str(cg.identity) if cg else "",
                    str(gl.get("c_aa_mismatch", "")),
                    junc if junc is not None else "",
                    str(len(junc)) if junc is not None else "",
                ] + region_vals + [numbering_dict.get(p, "-") for p in positions]
                out.write("\t".join(row[i] for i in keep) + "\n")
    return results


def _numbering_to_dict(numbering: list[tuple[tuple[int, str], str]]) -> dict[str, str]:
    """Convert [((pos, ins), aa), ...] to {"1": "E", "2A": "Q", ...}."""
    out = {}
    for (pos, ins), aa in numbering:
        key = str(pos) if ins == " " else f"{pos}{ins}"
        out[key] = aa
    return out


def results_to_dataframe(
    results: list[SequenceResult],
    seq_ids: list[str | int] | None = None,
    annotate_regions: bool = False,
) -> object:
    """
    Flatten a list of SequenceResult objects into a pandas DataFrame.

    One row per domain.  Sequences with no hits produce no rows.
    Numbered positions are expanded into individual columns (e.g. ``"1"``,
    ``"2"``, ``"111A"``); positions absent in a given domain are ``NaN``.

    Parameters
    ----------
    results :
        Output of :func:`run_anarci`.
    seq_ids :
        Optional list of identifiers (strings or ints) aligned with *results*.
        Defaults to 0-based integer indices.
    annotate_regions :
        When True, include fwr1_aa/cdr1_aa/fwr2_aa/cdr2_aa/fwr3_aa/cdr3_aa/fwr4_aa columns.

    Returns
    -------
    pandas.DataFrame with the same column set as :func:`airr_tsv_output`
    (values kept as native types — None instead of empty string), plus
    numbered position columns and optional region columns:

        sequence_id, sequence_aa, annotated, domain_idx,
        productive, stop_codon, contains_x, complete_vdj,
        locus, hmm_species, hmm_top_score, evalue, bitscore,
        sequence_start, sequence_end,
        v_call, v_call_species, v_identity, v_aa_mismatch, v_germline_start, v_germline_end,
        d_call, d_call_species, d_identity, d_aa_mismatch, d_frame,
        d2_call, d2_call_species, d2_identity, d2_aa_mismatch, d2_frame,
        j_call, j_call_species, j_identity, j_aa_mismatch, j_germline_start, j_germline_end,
        c_call, c_call_species, c_identity, c_aa_mismatch,
        junction_aa, junction_aa_length,
        [fwr1_aa, cdr1_aa, fwr2_aa, cdr2_aa, fwr3_aa, cdr3_aa, fwr4_aa,]  (if annotate_regions)
        <position columns …>

    Sequences that did not reach the bitscore threshold produce one row with
    ``annotated=False`` and NaN for all domain-specific columns.  Their
    ``hmm_top_score`` shows the best score found (useful for diagnosing
    near-miss sequences).
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required: pip install pandas")

    if seq_ids is not None and len(seq_ids) != len(results):
        raise ValueError("seq_ids length must match results length")

    meta_rows = []
    numbering_rows = []
    for i, res in enumerate(results):
        sid = seq_ids[i] if seq_ids is not None else i
        if not res.domains:
            meta_rows.append({
                "sequence_id": sid,
                "sequence_aa": res.sequence,
                "annotated": False,
                "hmm_top_score": res.top_score if res.top_score else None,
            })
            numbering_rows.append({})
            continue
        for d_idx, dom in enumerate(res.domains):
            g = dom.germlines
            v: GermlineHit | None = g.get("v_gene")
            d: GermlineHit | None = g.get("d_gene")
            d2: GermlineHit | None = g.get("d2_gene")
            j: GermlineHit | None = g.get("j_gene")
            c: GermlineHit | None = g.get("c_gene")
            junc = dom.junction_aa
            row = {
                "sequence_id": sid,
                "sequence_aa": res.sequence,
                "annotated": True,
                "domain_idx": d_idx,
                "productive": dom.productive,
                "stop_codon": dom.stop_codon,
                "contains_x": dom.contains_x,
                "complete_vdj": dom.complete_vdj,
                "locus": _CHAIN_TYPE_TO_LOCUS.get(dom.chain_type, dom.chain_type),
                "hmm_species": dom.species,
                "hmm_top_score": res.top_score if res.top_score else None,
                "evalue": dom.evalue,
                "bitscore": dom.bitscore,
                "sequence_start": (dom.start + 1) if dom.start is not None else None,
                "sequence_end": (dom.end + 1) if dom.end is not None else None,
                "v_call": v.call if v else None,
                "v_call_species": v.species if v else None,
                "v_identity": v.identity if v else None,
                "v_aa_mismatch": g.get("v_aa_mismatch"),
                "v_germline_start": dom.v_germline_start,
                "v_germline_end": dom.v_germline_end,
                "d_call": d.call if d else None,
                "d_call_species": d.species if d else None,
                "d_identity": d.identity if d else None,
                "d_aa_mismatch": g.get("d_aa_mismatch"),
                "d_frame": g.get("d_frame"),
                "d2_call": d2.call if d2 else None,
                "d2_call_species": d2.species if d2 else None,
                "d2_identity": d2.identity if d2 else None,
                "d2_aa_mismatch": g.get("d2_aa_mismatch"),
                "d2_frame": g.get("d2_frame"),
                "j_call": j.call if j else None,
                "j_call_species": j.species if j else None,
                "j_identity": j.identity if j else None,
                "j_aa_mismatch": g.get("j_aa_mismatch"),
                "j_germline_start": dom.j_germline_start,
                "j_germline_end": dom.j_germline_end,
                "c_call": c.call if c else None,
                "c_call_species": c.species if c else None,
                "c_identity": c.identity if c else None,
                "c_aa_mismatch": g.get("c_aa_mismatch"),
                "junction_aa": junc,
                "junction_aa_length": len(junc) if junc is not None else None,
            }
            if annotate_regions:
                regions = extract_regions(dom.numbering, dom.scheme, dom.chain_type)
                row.update({f"{k}_aa": rv for k, rv in regions.items()})
            meta_rows.append(row)
            numbering_rows.append(_numbering_to_dict(dom.numbering))

    meta_df = pd.DataFrame(meta_rows)
    numbering_df = pd.DataFrame(numbering_rows)
    return pd.concat([meta_df, numbering_df], axis=1)
