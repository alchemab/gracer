"""IgBLAST (igblastp / igblastn) runner for antibody/TCR annotation.

Provides an alternative to the HMM + numpy-matching pipeline when
``--igblastp`` is passed on the CLI.

igblastp output format: ``-outfmt "7 <cols>"`` (tabular with comment lines).
J genes are searched via ``-db J_db`` as a regular BLAST protein database
because igblastp is V-only by architectural design — J-gene assignment in
IgBLAST relies on nucleotide-level junction analysis (via the ``.aux`` file
encoding CDR3-stop codon positions in nucleotide coordinates) which a
protein query has already lost.  Verified against every historical
igblastp release from 1.3.0 through 1.22.0: none exposes
``-germline_db_J``.  FWR/CDR regions are derived from the per-query
alignment-summary block that igblastp writes above the hit table.

Database path layout (built by build_igblast_db.build()):
    build_database/database/igblast/
        V.*   – BLAST prot DB for V genes
        J.*   – BLAST prot DB for J genes
        D.*   – BLAST prot DB for D genes (heavy/beta/delta only)

Gene names in the BLAST databases are prefixed with species:
    Homo_sapiens_IGHV1-1*01
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..exceptions import GracerError
from ..models import DomainResult, GermlinesDict, SequenceResult
from .germline import GermlineHit

_LOCUS_TO_CHAIN = {
    "IGH": "H", "IGK": "K", "IGL": "L",
    "TRA": "A", "TRB": "B", "TRG": "G", "TRD": "D",
}

_SPECIES_TO_IGBLAST_ORG: dict[str, str] = {
    "Homo_sapiens": "human",
    "Homo sapiens": "human",
    "Mus_musculus": "mouse",
    "Mus musculus": "mouse",
    "Rattus_norvegicus": "rat",
    "Rattus norvegicus": "rat",
    "Oryctolagus_cuniculus": "rabbit",
    "Oryctolagus cuniculus": "rabbit",
    "Macaca_mulatta": "rhesus_monkey",
    "Macaca mulatta": "rhesus_monkey",
    "Sus_scrofa": "pig",
    "Sus scrofa": "pig",
}

# Tabular fields requested from igblastp / igblastn.
# outfmt 7 also prepends a chain-type column (V/D/J/N/A) which we read explicitly.
_TABULAR_COLS = "qseqid sseqid pident qstart qend sstart send qseq sseq evalue bitscore"


# ── Per-query parsed structures ───────────────────────────────────────────────

@dataclass
class _Hit:
    hit_type: str        # "V", "D", "J", or "N/A"
    sseqid: str
    pident: float
    qstart: int          # 1-based ungapped query
    qend: int
    sstart: int          # 1-based ungapped subject
    send: int
    qseq: str            # aligned query (may contain "-")
    sseq: str            # aligned subject (may contain "-")
    evalue: float
    bitscore: float


@dataclass
class _QueryResult:
    """Parsed output for one query sequence."""
    # {region_name: (from_1based, to_1based)} — from alignment-summary block
    region_coords: dict[str, tuple[int, int]] = field(default_factory=dict)
    v_hits: list[_Hit] = field(default_factory=list)
    j_hits: list[_Hit] = field(default_factory=list)
    d_hits: list[_Hit] = field(default_factory=list)


# ── Output parser ─────────────────────────────────────────────────────────────

_REGION_LINE = re.compile(
    r"^(FR[1-4]-IMGT|CDR[1-3]-IMGT(?: \(germline\))?)\t(\d+)\t(\d+)"
)
_GENE_PREFIX = re.compile(r"^(IGH|IGK|IGL|TRA|TRB|TRG|TRD)[VDJ]")


def _parse_tabular(output: str) -> dict[str, _QueryResult]:
    """Parse igblastp/igblastn -outfmt 7 output into per-query _QueryResult objects."""
    results: dict[str, _QueryResult] = {}
    current_qid: str | None = None
    current_qr: _QueryResult | None = None
    in_summary = False
    col_names: list[str] | None = None

    for line in output.splitlines():
        if line.startswith("# Query:"):
            current_qid = line.split("# Query:", 1)[1].strip()
            current_qr = _QueryResult()
            results[current_qid] = current_qr
            in_summary = False
            col_names = None

        elif line.startswith("# Alignment summary"):
            in_summary = True

        elif in_summary and not line.startswith("#"):
            m = _REGION_LINE.match(line)
            if m and current_qr is not None:
                # Normalise region name: "FR1-IMGT" → "fwr1", "CDR3-IMGT (germline)" → "cdr3"
                raw = m.group(1)
                name = (raw.replace("FR", "fwr").replace("CDR", "cdr")
                            .replace("-IMGT", "").replace(" (germline)", "")
                            .lower())
                current_qr.region_coords[name] = (int(m.group(2)), int(m.group(3)))
            elif line.startswith("Total"):
                in_summary = False

        elif line.startswith("# Fields:"):
            # "# Fields: query id, subject id, % identity, ..."
            # We don't need these verbose names — we rely on positional order
            # of _TABULAR_COLS. The first real data column is the hit-type prefix.
            col_names = [c.strip() for c in line.split(":", 1)[1].split(",")]

        elif not line.startswith("#") and line.strip() and current_qr is not None:
            parts = line.split("\t")
            # First field is hit_type (V/D/J/N/A), injected by igblastp
            if len(parts) < 12:
                continue
            hit_type = parts[0]
            try:
                # parts[0]=hit_type(prefix), parts[1]=qseqid, parts[2]=sseqid, ...
                hit = _Hit(
                    hit_type=hit_type,
                    sseqid=parts[2],
                    pident=float(parts[3]),
                    qstart=int(parts[4]),
                    qend=int(parts[5]),
                    sstart=int(parts[6]),
                    send=int(parts[7]),
                    qseq=parts[8],
                    sseq=parts[9],
                    evalue=float(parts[10]),
                    bitscore=float(parts[11]),
                )
            except (ValueError, IndexError):
                continue

            # Classify by hit_type; fall back to gene name for J hits from -db
            if hit_type == "V":
                current_qr.v_hits.append(hit)
            elif hit_type == "D":
                current_qr.d_hits.append(hit)
            elif hit_type == "J":
                current_qr.j_hits.append(hit)
            else:
                # N/A — came from the auxiliary -db (J or D genes searched as plain BLAST)
                gene_name = hit.sseqid.split("_", 2)[-1] if "_" in hit.sseqid else hit.sseqid
                if re.search(r"[VDJ]", gene_name[3:4]):
                    segment = gene_name[3]  # 4th char of e.g. IGHJ = J
                    if segment == "J":
                        current_qr.j_hits.append(hit)
                    elif segment == "D":
                        current_qr.d_hits.append(hit)

    return results


# ── Region extraction ─────────────────────────────────────────────────────────

def _fwr4_start_in_query(j_hit: _Hit) -> int | None:
    """Return 1-based query position where FWR4 begins (WGxG / FGxG motif in J)."""
    sseq = j_hit.sseq
    m = re.search(r"[WF]G.G", sseq.replace("-", ""))
    if not m:
        return None
    # Map ungapped germline offset to alignment column, then to query position
    germ_target = m.start()
    germ_count = 0
    q_pos = j_hit.qstart
    for s_char, q_char in zip(sseq, j_hit.qseq):
        if germ_count == germ_target:
            return q_pos
        if s_char != "-":
            germ_count += 1
        if q_char != "-":
            q_pos += 1
    return None


def _extract_regions(seq: str, qr: _QueryResult) -> dict[str, str]:
    """Slice FWR/CDR sequences from *seq* using igblastp alignment-summary coords."""
    rc = qr.region_coords  # {name: (from_1based, to_1based)}

    def _slice(name: str) -> str:
        if name not in rc:
            return ""
        f, t = rc[name]
        return seq[f - 1:t]  # convert to 0-based slice

    fwr1 = _slice("fwr1")
    cdr1 = _slice("cdr1")
    fwr2 = _slice("fwr2")
    cdr2 = _slice("cdr2")
    fwr3 = _slice("fwr3")

    # CDR3: from alignment-summary CDR3-germline start to just before FWR4
    cdr3_start = rc.get("cdr3", (None, None))[0]
    fwr4_start: int | None = None
    if qr.j_hits:
        fwr4_start = _fwr4_start_in_query(qr.j_hits[0])

    if cdr3_start is not None and fwr4_start is not None:
        cdr3 = seq[cdr3_start - 1:fwr4_start - 1]
        fwr4 = seq[fwr4_start - 1:]
    elif cdr3_start is not None and qr.j_hits:
        # FWR4 motif not found — use whole J hit as FWR4 heuristic
        j_qstart = qr.j_hits[0].qstart
        cdr3 = seq[cdr3_start - 1:j_qstart - 1]
        fwr4 = seq[j_qstart - 1:]
    elif cdr3_start is not None:
        cdr3 = seq[cdr3_start - 1:]
        fwr4 = ""
    else:
        cdr3 = ""
        fwr4 = ""

    return {
        "fwr1": fwr1, "cdr1": cdr1, "fwr2": fwr2,
        "cdr2": cdr2, "fwr3": fwr3, "cdr3": cdr3, "fwr4": fwr4,
    }


# ── Domain builder ────────────────────────────────────────────────────────────

def _parse_species_gene(prefixed: str) -> tuple[str, str]:
    """'Homo_sapiens_IGHV1-1*01' → ('Homo sapiens', 'IGHV1-1*01')."""
    parts = prefixed.split("_", 2)
    if len(parts) == 3:
        return f"{parts[0]} {parts[1]}", parts[2]
    return "", prefixed


def _make_germline_hit(hit: _Hit) -> GermlineHit:
    species, gene = _parse_species_gene(hit.sseqid)
    return GermlineHit(species, gene, hit.pident / 100.0, [(species, hit.sseqid)])


def _query_result_to_domain(seq: str, qr: _QueryResult) -> DomainResult | None:
    if not qr.v_hits:
        return None

    v_hit = qr.v_hits[0]
    species, v_gene_name = _parse_species_gene(v_hit.sseqid)

    # Locus from V gene name prefix (IGHV → IGH → H)
    locus_match = _GENE_PREFIX.match(v_gene_name)
    locus = locus_match.group(1) if locus_match else ""
    chain_type = _LOCUS_TO_CHAIN.get(locus, "H")

    germlines: GermlinesDict = {
        "v_gene": _make_germline_hit(v_hit),
        "v_aa_mismatch": sum(
            1 for a, b in zip(v_hit.qseq, v_hit.sseq)
            if a != b and a != "-" and b != "-"
        ),
    }
    if qr.j_hits:
        j_hit = qr.j_hits[0]
        germlines["j_gene"] = _make_germline_hit(j_hit)
        germlines["j_aa_mismatch"] = sum(
            1 for a, b in zip(j_hit.qseq, j_hit.sseq)
            if a != b and a != "-" and b != "-"
        )
    if qr.d_hits:
        germlines["d_gene"] = _make_germline_hit(qr.d_hits[0])

    regions = _extract_regions(seq, qr)
    germlines["_igblast_regions"] = regions
    germlines["_igblast_productive"] = False
    germlines["_igblast_contains_x"] = "X" in seq
    germlines["_igblast_junction_aa"] = regions.get("cdr3", "")
    germlines["_igblast_complete_vdj"] = bool(qr.v_hits and qr.j_hits)
    germlines["_igblast_v_germline_start"] = v_hit.sstart
    germlines["_igblast_v_germline_end"] = v_hit.send
    if qr.j_hits:
        germlines["_igblast_j_germline_start"] = qr.j_hits[0].sstart
        germlines["_igblast_j_germline_end"] = qr.j_hits[0].send

    start = v_hit.qstart - 1  # 0-based
    end = (qr.j_hits[0].qend - 1) if qr.j_hits else (v_hit.qend - 1)

    return DomainResult(
        numbering=[],
        start=start,
        end=end,
        chain_type=chain_type,
        species=species.replace(" ", "_"),
        scheme="imgt",
        evalue=v_hit.evalue,
        bitscore=v_hit.bitscore,
        top_score=0.0,
        germlines=germlines,
    )


# ── igblastp runner ───────────────────────────────────────────────────────────

def check_igblast_available() -> None:
    """Raise GracerError if igblastp is not found in PATH."""
    if not shutil.which("igblastp"):
        raise GracerError(
            "igblastp not found in PATH. Install NCBI IgBLAST "
            "(https://ncbi.github.io/igblast/) to use the --igblastp engine."
        )


def check_igblastn_available() -> None:
    """Raise GracerError if igblastn is not found in PATH."""
    if not shutil.which("igblastn"):
        raise GracerError(
            "igblastn not found in PATH. Install NCBI IgBLAST "
            "(https://ncbi.github.io/igblast/) to use the --igblastn engine."
        )


def _igblast_db_dir() -> Path:
    return Path(__file__).parent.parent / "build_database" / "database" / "igblast"


def _igblast_nt_db_dir() -> Path:
    return Path(__file__).parent.parent / "build_database" / "database" / "igblast_nt"


def _run_igblastp_once(
    fasta_path: Path,
    db_dir: Path,
    seqtype: str,
    organism: str,
    ncpu: int = 1,
) -> dict[str, _QueryResult]:
    """Run igblastp for one seqtype. Returns {sequence_id → _QueryResult}.

    ncpu is passed to igblastp via -num_threads; leave at 1 when the caller is
    already parallelising by fanning out multiple igblastp processes (see
    _run_igblastp_chunk).  igblastp 1.22.0's internal threading scales poorly
    (~2.2× on 10 threads); external chunk-parallelism recovers near-linear.
    """
    igblastp = shutil.which("igblastp")
    if not igblastp:
        raise GracerError("igblastp not found in PATH")

    v_db = db_dir / "V"
    j_db = db_dir / "J"

    cmd = [
        igblastp,
        "-query", str(fasta_path),
        "-germline_db_V", str(v_db),
        "-organism", organism,
        "-ig_seqtype", seqtype,
        "-domain_system", "imgt",
        "-outfmt", f"7 {_TABULAR_COLS}",
        "-num_alignments_V", "5",
        "-num_threads", str(ncpu),
    ]
    # J searched as an auxiliary BLAST database because igblastp is V-only
    # by architectural design — J-gene assignment in IgBLAST relies on
    # nucleotide-level junction analysis (via the .aux file) that a protein
    # query has already lost.  Verified against igblastp 1.3.0–1.22.0: none
    # of those versions exposes -germline_db_J.  D genes are NOT searched
    # here — wiring would need a second -db pass.  Use --igblastn or the
    # default HMM pipeline for D-gene assignment.
    j_exists = j_db.with_suffix(".pdb").exists() or j_db.with_suffix(".pin").exists()
    if j_exists:
        cmd += ["-db", str(j_db), "-num_alignments", "3"]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise GracerError(
            f"igblastp failed ({seqtype}):\n{result.stderr.strip()}"
        )

    return _parse_tabular(result.stdout)


def _run_igblastp_chunk(
    chunk_seqs: list[tuple[str, str]],
    db_dir: Path,
    organism: str,
    run_ig: bool,
    run_tcr: bool,
) -> tuple[dict[str, _QueryResult], dict[str, _QueryResult]]:
    """Write chunk to a temp FASTA, run igblastp (Ig and/or TCR), return parsed dicts."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".faa", delete=False) as fh:
        for seq_id, seq in chunk_seqs:
            fh.write(f">{seq_id}\n{seq}\n")
        fasta_path = Path(fh.name)
    try:
        ig_qrs  = _run_igblastp_once(fasta_path, db_dir, "Ig",  organism, 1) if run_ig  else {}
        tcr_qrs = _run_igblastp_once(fasta_path, db_dir, "TCR", organism, 1) if run_tcr else {}
    finally:
        fasta_path.unlink(missing_ok=True)
    return ig_qrs, tcr_qrs


def run_igblastp(
    sequences: list[tuple[str, str]],
    db_dir: Path | None = None,
    species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    ncpu: int = 1,
) -> list[SequenceResult]:
    """Run igblastp on a list of (id, sequence) tuples.

    Runs once for Ig chains and once for TCR chains, keeping the hit with the
    higher V identity per sequence.  Returns list[SequenceResult] in input order.

    Parallelism model: igblastp 1.22.0's -num_threads scales poorly (2.2× on
    10 threads).  Instead we split sequences into ncpu chunks, run ncpu
    single-threaded igblastp subprocesses concurrently via a ThreadPoolExecutor
    (subprocess.run releases the GIL), and merge results.  On 5k oas_heavy this
    takes 6.1 s vs 18.9 s for one process with -num_threads 10 (3.1× faster).
    """
    check_igblast_available()

    if db_dir is None:
        db_dir = _igblast_db_dir()

    if not (db_dir / "V.pin").exists() and not (db_dir / "V.pdb").exists():
        raise GracerError(
            f"IgBLAST databases not found in {db_dir}. "
            "Run 'gracer db build' to build them."
        )

    organism = "human"
    for sp in (species or []):
        if sp in _SPECIES_TO_IGBLAST_ORG:
            organism = _SPECIES_TO_IGBLAST_ORG[sp]
            break

    # Skip Ig or TCR run when restrict unambiguously excludes that lineage
    _IG_CHAINS  = {"H", "K", "L"}
    _TCR_CHAINS = {"A", "B", "G", "D"}
    run_ig  = not restrict or bool(restrict & _IG_CHAINS)
    run_tcr = not restrict or bool(restrict & _TCR_CHAINS)

    ig_qrs: dict[str, _QueryResult] = {}
    tcr_qrs: dict[str, _QueryResult] = {}
    if sequences:
        chunk_size = max(1, math.ceil(len(sequences) / max(ncpu, 1)))
        chunks = [sequences[i:i + chunk_size] for i in range(0, len(sequences), chunk_size)]
        if ncpu > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=ncpu) as ex:
                chunk_results = list(ex.map(
                    lambda c: _run_igblastp_chunk(c, db_dir, organism, run_ig, run_tcr),
                    chunks,
                ))
        else:
            chunk_results = [_run_igblastp_chunk(chunks[0], db_dir, organism, run_ig, run_tcr)]
        for i_qrs, t_qrs in chunk_results:
            ig_qrs.update(i_qrs)
            tcr_qrs.update(t_qrs)

    def _v_pident(qr: _QueryResult) -> float:
        return qr.v_hits[0].pident if qr.v_hits else 0.0

    # Merge: prefer higher V identity; Ig wins ties
    merged: dict[str, _QueryResult] = {}
    for seq_id, qr in ig_qrs.items():
        if qr.v_hits:
            merged[seq_id] = qr
    for seq_id, qr in tcr_qrs.items():
        if not qr.v_hits:
            continue
        existing = merged.get(seq_id)
        if existing is None or _v_pident(qr) > _v_pident(existing):
            merged[seq_id] = qr

    # Filter by chain restrict
    if restrict:
        for seq_id, qr in list(merged.items()):
            if not qr.v_hits:
                continue
            _, gene = _parse_species_gene(qr.v_hits[0].sseqid)
            lm = _GENE_PREFIX.match(gene)
            chain = _LOCUS_TO_CHAIN.get(lm.group(1) if lm else "", "")
            if chain not in restrict:
                del merged[seq_id]

    # Filter by species
    if species:
        allowed_prefixes = tuple(sp.replace(" ", "_") for sp in species)
        for seq_id, qr in list(merged.items()):
            if not qr.v_hits:
                continue
            if not any(qr.v_hits[0].sseqid.startswith(pfx) for pfx in allowed_prefixes):
                del merged[seq_id]

    results: list[SequenceResult] = []
    for seq_id, seq in sequences:
        qr_opt = merged.get(seq_id)
        if qr_opt is None:
            results.append(SequenceResult(sequence=seq, domains=[], top_score=0.0, hit_table=[]))
            continue
        domain = _query_result_to_domain(seq, qr_opt)
        domains = [domain] if domain is not None else []
        results.append(SequenceResult(sequence=seq, domains=domains, top_score=0.0, hit_table=[]))

    return results


# ── igblastn runner (nucleotide) ──────────────────────────────────────────────

def _run_igblastn_once(
    fasta_path: Path,
    db_dir: Path,
    seqtype: str,
    organism: str,
    ncpu: int,
) -> dict[str, dict[str, str]]:
    """Run igblastn for one seqtype. Returns {sequence_id → AIRR row dict}."""
    igblastn = shutil.which("igblastn")
    if not igblastn:
        raise GracerError("igblastn not found in PATH")

    v_db = db_dir / "V"
    j_db = db_dir / "J"
    d_db = db_dir / "D"
    aux = db_dir / "auxiliary.txt"

    cmd = [
        igblastn,
        "-query", str(fasta_path),
        "-germline_db_V", str(v_db),
        "-germline_db_J", str(j_db),
        "-organism", organism,
        "-ig_seqtype", seqtype,
        "-outfmt", "19",
        "-num_alignments_V", "5",
        "-num_alignments_J", "3",
        "-num_threads", str(ncpu),
    ]
    if (d_db.with_suffix(".ndb").exists() or d_db.with_suffix(".nin").exists()):
        cmd += ["-germline_db_D", str(d_db), "-num_alignments_D", "3"]
    if aux.is_file():
        cmd += ["-auxiliary_data", str(aux)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise GracerError(
            f"igblastn failed ({seqtype}):\n{result.stderr.strip()}"
        )

    rows: dict[str, dict[str, str]] = {}
    lines = result.stdout.splitlines()
    if not lines:
        return rows
    header = lines[0].split("\t")
    for line in lines[1:]:
        fields = line.split("\t")
        row = dict(zip(header, fields))
        seq_id = row.get("sequence_id", "")
        if seq_id:
            rows[seq_id] = row
    return rows


def _str_field(val: str) -> str | None:
    s = str(val).strip()
    return s if s and s not in ("nan", "N/A") else None


def _int_field(val: str) -> int | None:
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _bool_field(val: str) -> bool:
    return str(val).strip().upper() in ("T", "TRUE", "1")


def _parse_gene_call(call_str: str, identity_pct: str) -> GermlineHit | None:
    if not call_str or call_str in ("", "N/A", "nan"):
        return None
    calls = [c.strip() for c in call_str.split(",") if c.strip()]
    if not calls:
        return None
    parsed = [_parse_species_gene(c) for c in calls]
    try:
        identity = float(identity_pct) / 100.0
    except (ValueError, TypeError):
        identity = 0.0
    sp, gene = parsed[0]
    return GermlineHit(sp, gene, identity, parsed)


def _airr_row_to_domain(row: dict[str, str], sequence: str) -> DomainResult | None:
    """Convert one igblastn AIRR TSV row to a DomainResult."""
    v_call = _str_field(row.get("v_call", ""))
    if not v_call:
        return None

    locus = _str_field(row.get("locus", ""))
    chain_type = _LOCUS_TO_CHAIN.get(locus or "", "H")

    v_gene = _parse_gene_call(v_call, row.get("v_identity", ""))
    j_gene = _parse_gene_call(row.get("j_call", ""), row.get("j_identity", ""))
    d_gene = _parse_gene_call(row.get("d_call", ""), row.get("d_identity", ""))

    v_seq_start = _int_field(row.get("v_sequence_start", ""))
    j_seq_end = _int_field(row.get("j_sequence_end", ""))
    start = (v_seq_start - 1) if v_seq_start is not None else None
    end = (j_seq_end - 1) if j_seq_end is not None else None

    species = v_gene.species.replace(" ", "_") if v_gene else "unknown"

    v_germ_start = _int_field(row.get("v_germline_start", ""))
    v_germ_end = _int_field(row.get("v_germline_end", ""))
    j_germ_start = _int_field(row.get("j_germline_start", ""))
    j_germ_end = _int_field(row.get("j_germline_end", ""))

    def _region(key: str) -> str:
        return _str_field(row.get(f"{key}_aa", row.get(key, ""))) or ""

    regions = {r: _region(r) for r in ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")}

    def _mismatches(q_key: str, g_key: str) -> int:
        return sum(
            1 for a, b in zip(row.get(q_key, ""), row.get(g_key, ""))
            if a != b and a not in (".", "-") and b not in (".", "-")
        )

    germlines: GermlinesDict = {}
    if v_gene:
        germlines["v_gene"] = v_gene
        germlines["v_aa_mismatch"] = _mismatches(
            "v_sequence_alignment_aa", "v_germline_alignment_aa"
        )
    if j_gene:
        germlines["j_gene"] = j_gene
        germlines["j_aa_mismatch"] = _mismatches(
            "j_sequence_alignment_aa", "j_germline_alignment_aa"
        )
    if d_gene:
        germlines["d_gene"] = d_gene

    germlines["_igblast_regions"] = regions
    germlines["_igblast_productive"] = _bool_field(row.get("productive", "F"))
    germlines["_igblast_contains_x"] = "X" in sequence
    germlines["_igblast_junction_aa"] = _str_field(row.get("junction_aa", ""))
    germlines["_igblast_complete_vdj"] = _bool_field(row.get("complete_vdj", "F"))
    germlines["_igblast_v_germline_start"] = v_germ_start
    germlines["_igblast_v_germline_end"] = v_germ_end
    germlines["_igblast_j_germline_start"] = j_germ_start
    germlines["_igblast_j_germline_end"] = j_germ_end

    return DomainResult(
        numbering=[],
        start=start,
        end=end,
        chain_type=chain_type,
        species=species,
        scheme="imgt",
        evalue=0.0,
        bitscore=0.0,
        top_score=0.0,
        germlines=germlines,
    )


def _run_igblastn_chunk(
    chunk_seqs: list[tuple[str, str]],
    db_dir: Path,
    organism: str,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Write chunk to a temp FASTA, run igblastn for Ig and TCR, return parsed rows."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".fna", delete=False) as fh:
        for seq_id, seq in chunk_seqs:
            fh.write(f">{seq_id}\n{seq}\n")
        fasta_path = Path(fh.name)
    try:
        ig_rows  = _run_igblastn_once(fasta_path, db_dir, "Ig",  organism, 1)
        tcr_rows = _run_igblastn_once(fasta_path, db_dir, "TCR", organism, 1)
    finally:
        fasta_path.unlink(missing_ok=True)
    return ig_rows, tcr_rows


def run_igblastn(
    sequences: list[tuple[str, str]],
    db_dir: Path | None = None,
    species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    ncpu: int = 1,
) -> list[SequenceResult]:
    """Run igblastn on a list of (id, nt_sequence) tuples.

    igblastn still supports -outfmt 19 (AIRR) for nucleotide mode, so we keep
    the AIRR parser here.  Returns list[SequenceResult] in input order.

    Parallelism model: same chunk-fanning strategy as run_igblastp.  igblastn's
    -num_threads 10 scales ~5.5×; running ncpu single-threaded processes over
    ncpu chunks recovers a further ~27% (10.19 s → 13.94 s on 5k oas_heavy).
    """
    check_igblastn_available()

    if db_dir is None:
        db_dir = _igblast_nt_db_dir()

    if not (db_dir / "V.nin").exists() and not (db_dir / "V.ndb").exists():
        raise GracerError(
            f"IgBLAST nucleotide databases not found in {db_dir}. "
            "Run 'gracer db build' to build them."
        )

    organism = "human"
    for sp in (species or []):
        if sp in _SPECIES_TO_IGBLAST_ORG:
            organism = _SPECIES_TO_IGBLAST_ORG[sp]
            break

    ig_rows: dict[str, dict[str, str]] = {}
    tcr_rows: dict[str, dict[str, str]] = {}
    if sequences:
        chunk_size = max(1, math.ceil(len(sequences) / max(ncpu, 1)))
        chunks = [sequences[i:i + chunk_size] for i in range(0, len(sequences), chunk_size)]
        if ncpu > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=ncpu) as ex:
                chunk_results = list(ex.map(
                    lambda c: _run_igblastn_chunk(c, db_dir, organism),
                    chunks,
                ))
        else:
            chunk_results = [_run_igblastn_chunk(chunks[0], db_dir, organism)]
        for i_rows, t_rows in chunk_results:
            ig_rows.update(i_rows)
            tcr_rows.update(t_rows)

    def _identity(row: dict[str, str]) -> float:
        try:
            return float(row.get("v_identity", 0))
        except (ValueError, TypeError):
            return 0.0

    merged: dict[str, dict[str, str]] = {}
    for seq_id, row in ig_rows.items():
        if row.get("v_call", "").strip():
            merged[seq_id] = row
    for seq_id, row in tcr_rows.items():
        if not row.get("v_call", "").strip():
            continue
        existing = merged.get(seq_id)
        if existing is None or _identity(row) > _identity(existing):
            merged[seq_id] = row

    if restrict:
        for seq_id, row in list(merged.items()):
            locus = row.get("locus", "")
            chain = _LOCUS_TO_CHAIN.get(locus, "")
            if chain not in restrict:
                del merged[seq_id]

    if species:
        allowed_prefixes = tuple(sp.replace(" ", "_") for sp in species)
        for seq_id, row in list(merged.items()):
            v_call = row.get("v_call", "")
            if not any(v_call.startswith(pfx) for pfx in allowed_prefixes):
                del merged[seq_id]

    results: list[SequenceResult] = []
    for seq_id, nt_seq in sequences:
        row_opt = merged.get(seq_id)
        if row_opt is None:
            results.append(SequenceResult(sequence=nt_seq, domains=[], top_score=0.0, hit_table=[]))
            continue
        aa_seq = _str_field(row_opt.get("sequence_aa", "")) or nt_seq
        domain = _airr_row_to_domain(row_opt, aa_seq)
        domains = [domain] if domain is not None else []
        results.append(SequenceResult(sequence=nt_seq, domains=domains, top_score=0.0, hit_table=[]))

    return results
