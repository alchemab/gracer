"""
Output formatters: AIRR TSV writer and pandas DataFrame converter.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from ..models import SequenceResult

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


def extract_regions(numbering: list[tuple[tuple[int, str], str]], scheme: str, chain_type: str) -> dict[str, str]:
    """
    Extract FWR/CDR sequences from a numbered domain.

    Returns dict with keys fwr1, cdr1, fwr2, cdr2, fwr3, cdr3, fwr4.
    Gap characters ('-') are excluded. Returns empty dict if no region
    definitions are available for the given scheme/chain_type combination.
    """
    if scheme in ("imgt", "aho"):
        key = scheme
    else:
        chain_class = "H" if chain_type == "H" else "L"
        key = f"{scheme}_{chain_class}"

    region_def = _REGION_DEFS.get(key)
    if region_def is None:
        return {}

    buckets: dict[str, list[str]] = {label: [] for label in REGION_LABELS}
    for (pos, _ins), aa in numbering:
        if aa == "-":
            continue
        for label in REGION_LABELS:
            start, end = region_def[label]
            if start <= pos <= end:
                buckets[label].append(aa)
                break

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


def airr_tsv_output(
    results: Iterable[SequenceResult],
    outfile: str,
    sequence_ids: list[str] | None = None,
    annotate_regions: bool = False,
) -> list[SequenceResult]:
    """
    Write all sequences to a single AIRR-format TSV file.

    results          – list[SequenceResult] from run_anarci()
    outfile          – destination file path string
    sequence_ids     – optional list[str] of IDs parallel to results; defaults to row indices
    annotate_regions – when True, append fwr1_aa/cdr1_aa/fwr2_aa/cdr2_aa/fwr3_aa/cdr3_aa/fwr4_aa columns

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
    meta_fields = [
        "sequence_id",
        "sequence_aa",
        "annotated",
        "productive",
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
    region_fields = [f"{label}_aa" for label in REGION_LABELS] if annotate_regions else []
    fields = meta_fields + region_fields + [f"{p[0]}{p[1]}".strip() for p in positions]
    empty_positions = ["-"] * len(positions)
    empty_regions = [""] * len(region_fields)

    import contextlib
    import sys
    _out_ctx = contextlib.nullcontext(sys.stdout) if outfile == "-" else open(outfile, "w", buffering=1 << 20)
    with _out_ctx as out:
        out.write("\t".join(fields) + "\n")
        for seq_id, result in zip(sequence_ids, results):
            top_score_str = "%.2f" % result.top_score if result.top_score else ""
            if not result.domains:
                row = [
                    seq_id,
                    result.sequence,
                    "F",
                    "",
                    "",
                    "",
                    "",
                    top_score_str,
                    "",
                    "",
                    "",
                    "",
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
                out.write("\t".join(row) + "\n")
                continue
            for j, domain in enumerate(result.domains):
                gl = domain.germlines if domain.germlines else {}
                v = gl.get("v_gene")
                dg = gl.get("d_gene")
                d2g = gl.get("d2_gene")
                jg = gl.get("j_gene")
                cg = gl.get("c_gene")
                numbering_dict = dict(domain.numbering)
                if annotate_regions:
                    regions = extract_regions(domain.numbering, domain.scheme, domain.chain_type)
                    region_vals = [regions.get(label, "") for label in REGION_LABELS]
                else:
                    region_vals = []
                junc = domain.junction_aa
                cvdj = domain.complete_vdj
                row = [
                    seq_id,
                    result.sequence,
                    "T",
                    "T" if domain.productive else "F",
                    "T" if domain.contains_x else "F",
                    "T" if cvdj else ("F" if cvdj is False else ""),
                    _CHAIN_TYPE_TO_LOCUS.get(domain.chain_type, domain.chain_type),
                    domain.species,
                    top_score_str,
                    str(domain.evalue),
                    str(domain.bitscore),
                    str(domain.start) if domain.start is not None else "",
                    str(domain.end) if domain.end is not None else "",
                    ",".join(n[1] for n in v[2]) if v and v[2] else (v[0][1] if v else ""),
                    v[0][0] if v else "",
                    "%.2f" % v[1] if v else "",
                    str(gl.get("v_aa_mismatch", "")),
                    str(domain.v_germline_start) if domain.v_germline_start is not None else "",
                    str(domain.v_germline_end) if domain.v_germline_end is not None else "",
                    ",".join(n[1] for n in dg[2]) if dg and dg[2] else (dg[0][1] if dg else ""),
                    dg[0][0] if dg else "",
                    "%.2f" % dg[1] if dg else "",
                    str(gl.get("d_aa_mismatch", "")),
                    str(gl.get("d_frame", "")),
                    ",".join(n[1] for n in d2g[2]) if d2g and d2g[2] else (d2g[0][1] if d2g else ""),
                    d2g[0][0] if d2g else "",
                    "%.2f" % d2g[1] if d2g else "",
                    str(gl.get("d2_aa_mismatch", "")),
                    str(gl.get("d2_frame", "")),
                    ",".join(n[1] for n in jg[2]) if jg and jg[2] else (jg[0][1] if jg else ""),
                    jg[0][0] if jg else "",
                    "%.2f" % jg[1] if jg else "",
                    str(gl.get("j_aa_mismatch", "")),
                    str(domain.j_germline_start) if domain.j_germline_start is not None else "",
                    str(domain.j_germline_end) if domain.j_germline_end is not None else "",
                    ",".join(n[1] for n in cg[2]) if cg and cg[2] else (cg[0][1] if cg else ""),
                    cg[0][0] if cg else "",
                    "%.2f" % cg[1] if cg else "",
                    str(gl.get("c_aa_mismatch", "")),
                    junc if junc is not None else "",
                    str(len(junc)) if junc is not None else "",
                ] + region_vals + [numbering_dict.get(p, "-") for p in positions]
                out.write("\t".join(row) + "\n")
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
        When True, include fwr1/cdr1/fwr2/cdr2/fwr3/cdr3/fwr4 columns.

    Returns
    -------
    pandas.DataFrame with columns:
        seq_id, sequence_aa, annotated, domain_idx, chain_type, species, scheme,
        start, end, evalue, bitscore, hmm_top_score,
        v_gene_species, v_gene_name, v_identity, v_aa_mismatch,
        j_gene_species, j_gene_name, j_identity, j_aa_mismatch,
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
                "seq_id": sid,
                "sequence_aa": res.sequence,
                "annotated": False,
                "hmm_top_score": res.top_score if res.top_score else None,
            })
            numbering_rows.append({})
            continue
        for d_idx, dom in enumerate(res.domains):
            g = dom.germlines
            v = g.get("v_gene", [None, None])
            j = g.get("j_gene", [None, None])
            v_species = v[0][0] if v[0] else None
            v_name = v[0][1] if v[0] else None
            v_ident = v[1] if v[0] else None
            j_species = j[0][0] if j[0] else None
            j_name = j[0][1] if j[0] else None
            j_ident = j[1] if j[0] else None
            row = {
                "seq_id": sid,
                "sequence_aa": res.sequence,
                "annotated": True,
                "productive": dom.productive,
                "contains_x": dom.contains_x,
                "complete_vdj": dom.complete_vdj,
                "domain_idx": d_idx,
                "chain_type": dom.chain_type,
                "species": dom.species,
                "scheme": dom.scheme,
                "start": dom.start,
                "end": dom.end,
                "evalue": dom.evalue,
                "bitscore": dom.bitscore,
                "hmm_top_score": res.top_score if res.top_score else None,
                "v_gene_species": v_species,
                "v_gene_name": v_name,
                "v_identity": v_ident,
                "v_aa_mismatch": g.get("v_aa_mismatch"),
                "v_germline_start": dom.v_germline_start,
                "v_germline_end": dom.v_germline_end,
                "j_gene_species": j_species,
                "j_gene_name": j_name,
                "j_identity": j_ident,
                "j_aa_mismatch": g.get("j_aa_mismatch"),
                "j_germline_start": dom.j_germline_start,
                "j_germline_end": dom.j_germline_end,
            }
            if annotate_regions:
                regions = extract_regions(dom.numbering, dom.scheme, dom.chain_type)
                row.update({f"{k}_aa": v for k, v in regions.items()})
            meta_rows.append(row)
            numbering_rows.append(_numbering_to_dict(dom.numbering))

    meta_df = pd.DataFrame(meta_rows)
    numbering_df = pd.DataFrame(numbering_rows)
    return pd.concat([meta_df, numbering_df], axis=1)
