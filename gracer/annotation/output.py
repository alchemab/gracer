"""
Output formatters: AIRR TSV writer and pandas DataFrame converter.
"""
from __future__ import annotations

import contextlib
import shutil
import sys
import tempfile
from pathlib import Path
from textwrap import wrap
from typing import TYPE_CHECKING, Any, Iterable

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


_HIT_FIELDS = ("id", "description", "evalue", "bitscore", "bias", "query_start", "query_end")
_TSV_BOOL_FIELDS = frozenset({"annotated", "productive", "stop_codon", "contains_x", "complete_vdj"})


def _build_result_rows(
    result: SequenceResult,
    seq_id: str,
    annotate_regions: bool,
) -> list[tuple[dict[str, Any], list[tuple[int, str]]]]:
    """
    Convert one SequenceResult into (row_dict, positions_in_order) pairs — one per domain,
    or a single "not annotated" row when result.domains is empty.

    row_dict values are native Python types (or None). Position keys are strings
    like "1" or "111A".
    """
    top_score = result.top_score if result.top_score else None
    if not result.domains:
        return [({
            "sequence_id": seq_id,
            "sequence_aa": result.sequence,
            "annotated": False,
            "hmm_top_score": top_score,
        }, [])]

    rows: list[tuple[dict[str, Any], list[tuple[int, str]]]] = []
    for j, domain in enumerate(result.domains):
        gl = domain.germlines or {}
        v: GermlineHit | None = gl.get("v_gene")
        dg: GermlineHit | None = gl.get("d_gene")
        d2g: GermlineHit | None = gl.get("d2_gene")
        jg: GermlineHit | None = gl.get("j_gene")
        cg: GermlineHit | None = gl.get("c_gene")
        junc = domain.junction_aa
        row: dict[str, Any] = {
            "sequence_id": seq_id,
            "sequence_aa": result.sequence,
            "annotated": True,
            "domain_idx": j,
            "productive": domain.productive,
            "stop_codon": domain.stop_codon,
            "contains_x": domain.contains_x,
            "complete_vdj": domain.complete_vdj,
            "locus": _CHAIN_TYPE_TO_LOCUS.get(domain.chain_type, domain.chain_type),
            "hmm_species": domain.species,
            "hmm_top_score": top_score,
            "evalue": domain.evalue,
            "bitscore": domain.bitscore,
            "sequence_start": (domain.start + 1) if domain.start is not None else None,
            "sequence_end": (domain.end + 1) if domain.end is not None else None,
            "v_call": v.call if v else None,
            "v_call_species": v.species if v else None,
            "v_identity": v.identity if v else None,
            "v_aa_mismatch": gl.get("v_aa_mismatch"),
            "v_germline_start": domain.v_germline_start,
            "v_germline_end": domain.v_germline_end,
            "d_call": dg.call if dg else None,
            "d_call_species": dg.species if dg else None,
            "d_identity": dg.identity if dg else None,
            "d_aa_mismatch": gl.get("d_aa_mismatch"),
            "d_frame": gl.get("d_frame"),
            "d2_call": d2g.call if d2g else None,
            "d2_call_species": d2g.species if d2g else None,
            "d2_identity": d2g.identity if d2g else None,
            "d2_aa_mismatch": gl.get("d2_aa_mismatch"),
            "d2_frame": gl.get("d2_frame"),
            "j_call": jg.call if jg else None,
            "j_call_species": jg.species if jg else None,
            "j_identity": jg.identity if jg else None,
            "j_aa_mismatch": gl.get("j_aa_mismatch"),
            "j_germline_start": domain.j_germline_start,
            "j_germline_end": domain.j_germline_end,
            "c_call": cg.call if cg else None,
            "c_call_species": cg.species if cg else None,
            "c_identity": cg.identity if cg else None,
            "c_aa_mismatch": gl.get("c_aa_mismatch"),
            "junction_aa": junc,
            "junction_aa_length": len(junc) if junc is not None else None,
        }
        if annotate_regions:
            regions = domain._regions()
            for label in REGION_LABELS:
                row[f"{label}_aa"] = regions.get(label, "")

        positions_in_order: list[tuple[int, str]] = []
        for (pos, ins), aa in domain.numbering:
            key = str(pos) if ins == " " else f"{pos}{ins}"
            row[key] = aa
            positions_in_order.append((pos, ins))
        rows.append((row, positions_in_order))
    return rows


def _write_hit_entry(hit_file: Any, index: int, result: SequenceResult) -> None:
    print("NAME    ", index, file=hit_file)
    print(
        "SEQUENCE "
        + "\n".join(
            "\nSEQUENCE ".join(wrap(block, width=71))
            for block in result.sequence.splitlines()
        ),
        file=hit_file,
    )
    if result.hit_table:
        pad = max(
            max(len(str(entry[k])) for entry in result.hit_table for k in _HIT_FIELDS),
            max(len(k) for k in _HIT_FIELDS),
        )
        print(" ".join(k.rjust(pad) for k in _HIT_FIELDS), file=hit_file)
        for entry in result.hit_table:
            print(" ".join(str(entry[k]).rjust(pad) for k in _HIT_FIELDS), file=hit_file)
    print("//", file=hit_file)


def _stream_write(
    results: Iterable[SequenceResult],
    outfile: str,
    fmt: str,
    sequence_ids: list[str] | None,
    annotate_regions: bool,
    strict_airr: bool,
    hit_path: str | None,
    chunk_size: int,
) -> None:
    """
    Stream results into parquet chunk files in a stdlib tempdir, then merge to
    the final output — either concatenated parquet, or per-chunk pandas →
    to_csv('\\t') for TSV. Peak memory is bounded by chunk_size (in rows).
    Types are inferred from the data by pyarrow, never hardcoded.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmpdir = Path(tempfile.mkdtemp(prefix="gracer_out_"))
    chunk_paths: list[Path] = []
    pos_ranks: dict[tuple[int, str], int] = {}
    all_pos: set[tuple[int, str]] = set()
    chunk_buf: list[dict[str, Any]] = []
    seq_id_provided = sequence_ids is not None

    def _flush_chunk() -> None:
        if not chunk_buf:
            return
        p = tmpdir / f"chunk_{len(chunk_paths):06d}.parquet"
        pq.write_table(pa.Table.from_pylist(chunk_buf), p)
        chunk_paths.append(p)
        chunk_buf.clear()

    hit_ctx: Any = open(hit_path, "w") if hit_path else contextlib.nullcontext(None)

    try:
        with hit_ctx as hit_file:
            if hit_file is not None:
                print("# Hit file for gracer", file=hit_file)

            for i, result in enumerate(results):
                seq_id = sequence_ids[i] if seq_id_provided else str(i)
                if hit_file is not None:
                    _write_hit_entry(hit_file, i, result)

                for row, positions in _build_result_rows(result, seq_id, annotate_regions):
                    chunk_buf.append(row)
                    prev = -1
                    r = 0
                    for pos, ins in positions:
                        if pos != prev:
                            prev = pos
                            r = 0
                        else:
                            r += 1
                        key = (pos, ins)
                        if r > pos_ranks.get(key, -1):
                            pos_ranks[key] = r
                        all_pos.add(key)

                if len(chunk_buf) >= chunk_size:
                    _flush_chunk()
            _flush_chunk()

        sorted_positions = sorted(all_pos, key=lambda p: (p[0], pos_ranks[p]))
        pos_col_names = [f"{p[0]}{p[1]}".strip() for p in sorted_positions]
        named_fields = list(_META_FIELDS)
        if annotate_regions:
            named_fields += [f"{label}_aa" for label in REGION_LABELS]
        all_fields = named_fields + pos_col_names

        if strict_airr:
            keep_cols = [
                c for c in all_fields if c in _AIRR_STRICT_FIELDS or c not in _ALL_NAMED_FIELDS
            ]
        else:
            keep_cols = all_fields

        pos_col_set = frozenset(pos_col_names)

        if fmt == "tsv":
            _merge_chunks_to_tsv(chunk_paths, keep_cols, pos_col_set, outfile)
        elif fmt == "parquet":
            _merge_chunks_to_parquet(chunk_paths, keep_cols, outfile)
        else:
            raise ValueError(f"Unknown output format: {fmt!r}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _build_final_schema(chunk_paths: list[Path], keep_cols: list[str]) -> Any:
    """
    Unify per-chunk parquet schemas into one schema whose columns are ordered
    by keep_cols. Position columns (and anything never observed in a chunk)
    default to pa.string() — position values are always AA characters.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    chunk_schemas = [pq.read_schema(p) for p in chunk_paths]
    unified = pa.unify_schemas(chunk_schemas) if chunk_schemas else pa.schema([])
    fields = []
    for col in keep_cols:
        if col in unified.names:
            fields.append(pa.field(col, unified.field(col).type, nullable=True))
        else:
            fields.append(pa.field(col, pa.string(), nullable=True))
    return pa.schema(fields)


def _merge_chunks_to_tsv(
    chunk_paths: list[Path],
    keep_cols: list[str],
    pos_col_set: frozenset[str],
    outfile: str,
) -> None:
    """
    Read each parquet temp chunk as a pandas DataFrame, apply per-column
    formatting to match legacy TSV semantics (bool → T/F, missing position → '-',
    missing meta → '', hmm_top_score → %.2f), then append via to_csv(sep='\\t').
    """
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    _out_ctx: Any = (
        contextlib.nullcontext(sys.stdout)
        if outfile == "-"
        else open(outfile, "w", buffering=1 << 20)
    )
    with _out_ctx as out:
        out.write("\t".join(keep_cols) + "\n")
        for path in chunk_paths:
            df = pq.read_table(path).to_pandas().reindex(columns=keep_cols)
            for col in keep_cols:
                s = df[col]
                if col in pos_col_set:
                    df[col] = s.where(s.notna(), "-")
                elif col in _TSV_BOOL_FIELDS:
                    df[col] = s.astype(object).map({True: "T", False: "F"}).fillna("")
                elif col == "hmm_top_score":
                    # Vectorized %.2f via numpy's C-level printf; empty for nulls.
                    arr = s.to_numpy(dtype="float64", na_value=np.nan)
                    mask = ~np.isnan(arr)
                    formatted = np.full(len(arr), "", dtype=object)
                    if mask.any():
                        formatted[mask] = np.char.mod("%.2f", arr[mask])
                    df[col] = formatted
                else:
                    df[col] = s.where(s.notna(), "").astype(str)
            df.to_csv(out, sep="\t", header=False, index=False, lineterminator="\n")


def _merge_chunks_to_parquet(
    chunk_paths: list[Path],
    keep_cols: list[str],
    outfile: str,
) -> None:
    """
    Unify per-chunk parquet schemas, then stream each chunk through a single
    ParquetWriter with the unified schema. Missing columns become nulls.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    final_schema = _build_final_schema(chunk_paths, keep_cols)

    if not chunk_paths:
        pq.write_table(pa.Table.from_pylist([], schema=final_schema), outfile)
        return

    with pq.ParquetWriter(outfile, final_schema) as writer:
        for path in chunk_paths:
            table = pq.read_table(path)
            arrays = []
            for field in final_schema:
                if field.name in table.column_names:
                    col = table.column(field.name)
                    if col.type != field.type:
                        col = col.cast(field.type, safe=False)
                    arrays.append(col)
                else:
                    arrays.append(pa.nulls(table.num_rows, type=field.type))
            writer.write_table(pa.Table.from_arrays(arrays, schema=final_schema))


def airr_tsv_output(
    results: Iterable[SequenceResult],
    outfile: str,
    sequence_ids: list[str] | None = None,
    annotate_regions: bool = False,
    strict_airr: bool = False,
    hit_path: str | None = None,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream results into an AIRR-format TSV file. Peak memory is bounded by
    ``chunk_size`` rows (default 10k) — the full result set is never held in RAM.

    Parameters
    ----------
    results          : iterable of SequenceResult from run_gracer / stream_gracer
    outfile          : destination path, or "-" for stdout
    sequence_ids     : optional list of IDs parallel to results; defaults to row indices
    annotate_regions : when True, append fwr1_aa … fwr4_aa columns
    strict_airr      : when True, drop GRACER-specific extension columns
    hit_path         : optional path for the HMMER hit-table dump (written inline)
    chunk_size       : rows buffered per intermediate spill (memory/IO tradeoff)

    Every input sequence yields at least one row. Sequences that did not reach
    the HMM bitscore threshold appear with empty domain columns; their
    hmm_top_score column shows the best bitscore found.
    """
    _stream_write(
        results,
        outfile,
        fmt="tsv",
        sequence_ids=sequence_ids,
        annotate_regions=annotate_regions,
        strict_airr=strict_airr,
        hit_path=hit_path,
        chunk_size=chunk_size,
    )


def airr_parquet_output(
    results: Iterable[SequenceResult],
    outfile: str,
    sequence_ids: list[str] | None = None,
    annotate_regions: bool = False,
    strict_airr: bool = False,
    hit_path: str | None = None,
    chunk_size: int = 50_000,
) -> None:
    """
    Stream results into a Parquet file with the same column set as
    :func:`airr_tsv_output`. Position columns are sorted deterministically by
    (integer_position, insertion_rank). Absent/gap positions and empty meta
    fields are stored as native nulls rather than sentinel strings.

    Peak memory is bounded by ``chunk_size`` rows. Requires pyarrow.
    """
    if outfile == "-":
        raise ValueError(
            "Parquet output does not support stdout ('-'); use --outfile with a file path."
        )
    _stream_write(
        results,
        outfile,
        fmt="parquet",
        sequence_ids=sequence_ids,
        annotate_regions=annotate_regions,
        strict_airr=strict_airr,
        hit_path=hit_path,
        chunk_size=chunk_size,
    )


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
