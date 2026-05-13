"""IgBLAST (igblastp) runner for amino-acid antibody/TCR annotation.

Provides an alternative to the HMM + numpy-matching pipeline when
``--igblast`` is passed on the CLI.  igblastp handles V/D/J assignment and
FWR/CDR annotation in a single pass; the results are returned as the same
``list[SequenceResult]`` produced by the default pipeline so downstream
output functions are unaffected.

Database path layout (built by build_igblast_db.build()):
    build_database/database/igblast/
        V.*             – BLAST prot DB for V genes
        J.*             – BLAST prot DB for J genes
        D.*             – BLAST prot DB for D genes (heavy/beta/delta only)
        auxiliary.txt   – CDR position file for -auxiliary_data

Gene names in the BLAST databases are prefixed with species:
    Homo_sapiens_IGHV1-1*01
so species can be recovered from igblastp's v_call output.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from ..exceptions import AirrNarciError
from ..models import DomainResult, SequenceResult
from .germline import GermlineHit

_LOCUS_TO_CHAIN = {
    "IGH": "H", "IGK": "K", "IGL": "L",
    "TRA": "A", "TRB": "B", "TRG": "G", "TRD": "D",
}
_CHAIN_TO_SEQTYPE = {
    "H": "Ig", "K": "Ig", "L": "Ig",
    "A": "TCR", "B": "TCR", "G": "TCR", "D": "TCR",
}

# igblastp requires a valid -organism value even when all databases are custom.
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


def _igblast_help_text(binary: str) -> str:
    exe = shutil.which(binary)
    if not exe:
        return ""
    result = subprocess.run([exe, "-help"], capture_output=True, text=True)
    return result.stdout + result.stderr


_IGBLASTP_CAPS: set[str] | None = None
_IGBLASTN_CAPS: set[str] | None = None


def _igblastp_caps() -> set[str]:
    global _IGBLASTP_CAPS
    if _IGBLASTP_CAPS is None:
        text = _igblast_help_text("igblastp")
        _IGBLASTP_CAPS = {
            flag for flag in ("germline_db_J", "germline_db_D", "auxiliary_data",
                               "num_alignments_J", "num_alignments_D")
            if flag in text
        }
    return _IGBLASTP_CAPS


def _igblastn_caps() -> set[str]:
    global _IGBLASTN_CAPS
    if _IGBLASTN_CAPS is None:
        text = _igblast_help_text("igblastn")
        _IGBLASTN_CAPS = {
            flag for flag in ("germline_db_J", "germline_db_D", "auxiliary_data",
                               "num_alignments_J", "num_alignments_D")
            if flag in text
        }
    return _IGBLASTN_CAPS


def _get_igblastp_jd_support() -> bool:
    return "germline_db_J" in _igblastp_caps()


def _get_igblastn_jd_support() -> bool:
    return "germline_db_J" in _igblastn_caps()


def check_igblast_available() -> None:
    """Raise AirrNarciError if igblastp is not found in PATH."""
    if not shutil.which("igblastp"):
        raise AirrNarciError(
            "igblastp not found in PATH. Install NCBI IgBLAST "
            "(https://ncbi.github.io/igblast/) to use the --igblastp engine."
        )


def check_igblastn_available() -> None:
    """Raise AirrNarciError if igblastn is not found in PATH."""
    if not shutil.which("igblastn"):
        raise AirrNarciError(
            "igblastn not found in PATH. Install NCBI IgBLAST "
            "(https://ncbi.github.io/igblast/) to use the --igblastn engine."
        )


def _igblast_db_dir() -> Path:
    return Path(__file__).parent.parent / "build_database" / "database" / "igblast"


def _igblast_nt_db_dir() -> Path:
    return Path(__file__).parent.parent / "build_database" / "database" / "igblast_nt"


def _parse_species_gene(prefixed: str) -> tuple[str, str]:
    """Split 'Homo_sapiens_IGHV1-1*01' → ('Homo sapiens', 'IGHV1-1*01').

    Species is always two underscore-separated words (Genus_species).
    """
    parts = prefixed.split("_", 2)
    if len(parts) == 3:
        return f"{parts[0]} {parts[1]}", parts[2]
    return "", prefixed


def _parse_gene_call(
    call_str: str, identity_pct: str
) -> GermlineHit | None:
    """Convert igblastp AIRR gene call to a GermlineHit, or None if absent."""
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


def _bool_field(val: str) -> bool:
    return str(val).strip().upper() in ("T", "TRUE", "1")


def _int_field(val: str) -> int | None:
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _str_field(val: str) -> str | None:
    s = str(val).strip()
    return s if s and s not in ("nan", "N/A") else None


def _row_to_domain(row: dict[str, str], sequence: str) -> DomainResult | None:
    """Convert one igblastp AIRR TSV row to a DomainResult, or None on no V hit."""
    v_call = _str_field(row.get("v_call", ""))
    if not v_call:
        return None

    locus = _str_field(row.get("locus", ""))
    chain_type = _LOCUS_TO_CHAIN.get(locus or "", "H")

    v_gene = _parse_gene_call(v_call, row.get("v_identity", ""))
    j_gene = _parse_gene_call(row.get("j_call", ""), row.get("j_identity", ""))
    d_gene = _parse_gene_call(row.get("d_call", ""), row.get("d_identity", ""))

    # Sequence coordinates (igblastp uses 1-based; convert to 0-based inclusive)
    v_seq_start = _int_field(row.get("v_sequence_start", ""))
    j_seq_end = _int_field(row.get("j_sequence_end", ""))
    start = (v_seq_start - 1) if v_seq_start is not None else None
    end = (j_seq_end - 1) if j_seq_end is not None else None

    # Species from V call (first hit)
    species = v_gene[0][0].replace(" ", "_") if v_gene else "unknown"

    # Germline positions (igblastp is 1-based ungapped germline coords)
    v_germ_start = _int_field(row.get("v_germline_start", ""))
    v_germ_end = _int_field(row.get("v_germline_end", ""))
    j_germ_start = _int_field(row.get("j_germline_start", ""))
    j_germ_end = _int_field(row.get("j_germline_end", ""))

    # FWR/CDR regions (igblastp with outfmt 19 uses *_aa suffixed columns for AA)
    def _region(key: str) -> str:
        return _str_field(row.get(f"{key}_aa", row.get(key, ""))) or ""

    regions = {
        "fwr1": _region("fwr1"),
        "cdr1": _region("cdr1"),
        "fwr2": _region("fwr2"),
        "cdr2": _region("cdr2"),
        "fwr3": _region("fwr3"),
        "cdr3": _region("cdr3"),
        "fwr4": _region("fwr4"),
    }

    junction_aa = _str_field(row.get("junction_aa", ""))
    productive = _bool_field(row.get("productive", "F"))
    complete_vdj = _bool_field(row.get("complete_vdj", "F"))
    contains_x = "X" in sequence

    # Mismatch counts from alignment strings when available
    def _count_mismatches(q_aln: str, g_aln: str) -> int:
        return sum(
            1 for a, b in zip(q_aln, g_aln)
            if a != b and a not in (".", "-") and b not in (".", "-")
        )

    v_aa_mismatch = _count_mismatches(
        row.get("v_sequence_alignment_aa", row.get("v_sequence_alignment", "")),
        row.get("v_germline_alignment_aa", row.get("v_germline_alignment", "")),
    )
    j_aa_mismatch = _count_mismatches(
        row.get("j_sequence_alignment_aa", row.get("j_sequence_alignment", "")),
        row.get("j_germline_alignment_aa", row.get("j_germline_alignment", "")),
    )

    germlines: dict = {}
    if v_gene:
        germlines["v_gene"] = v_gene
        germlines["v_aa_mismatch"] = v_aa_mismatch
    if j_gene:
        germlines["j_gene"] = j_gene
        germlines["j_aa_mismatch"] = j_aa_mismatch
    if d_gene:
        germlines["d_gene"] = d_gene

    # IgBLAST-derived metadata stored under private keys for property overrides
    germlines["_igblast_regions"] = regions
    germlines["_igblast_productive"] = productive
    germlines["_igblast_contains_x"] = contains_x
    germlines["_igblast_junction_aa"] = junction_aa
    germlines["_igblast_complete_vdj"] = complete_vdj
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
        hmm_top_score=0.0,
        germlines=germlines,
    )


def _run_igblastp_once(
    fasta_path: Path,
    db_dir: Path,
    seqtype: str,
    organism: str,
    ncpu: int,
) -> dict[str, dict[str, str]]:
    """Run igblastp for one seqtype. Returns {sequence_id → AIRR row dict}."""
    igblastp = shutil.which("igblastp")
    if not igblastp:
        raise AirrNarciError("igblastp not found in PATH")

    v_db = db_dir / "V"
    j_db = db_dir / "J"
    d_db = db_dir / "D"
    aux = db_dir / "auxiliary.txt"

    caps = _igblastp_caps()
    cmd = [
        igblastp,
        "-query", str(fasta_path),
        "-germline_db_V", str(v_db),
        "-organism", organism,
        "-ig_seqtype", seqtype,
        "-outfmt", "19",
        "-num_alignments_V", "5",
        "-num_threads", str(ncpu),
    ]
    if "germline_db_J" in caps:
        cmd += ["-germline_db_J", str(j_db), "-num_alignments_J", "3"]
    if "germline_db_D" in caps and (d_db.with_suffix(".pdb").exists() or d_db.with_suffix(".pin").exists()):
        cmd += ["-germline_db_D", str(d_db), "-num_alignments_D", "3"]
    if "auxiliary_data" in caps and aux.is_file():
        cmd += ["-auxiliary_data", str(aux)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AirrNarciError(
            f"igblastp failed ({seqtype}):\n{result.stderr.strip()}"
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


def run_igblastp(
    sequences: list[tuple[str, str]],
    db_dir: Path | None = None,
    species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    ncpu: int = 1,
) -> list[SequenceResult]:
    """Run igblastp on a list of (id, sequence) tuples.

    Runs once for Ig chains (IGH/IGK/IGL) and once for TCR chains (TRA/TRB/TRG/TRD),
    then merges by keeping the hit with the higher V identity per sequence.

    Returns list[SequenceResult] in the same order as *sequences*.
    """
    check_igblast_available()

    if db_dir is None:
        db_dir = _igblast_db_dir()

    if not (db_dir / "V.pin").exists() and not (db_dir / "V.pdb").exists():
        raise AirrNarciError(
            f"IgBLAST databases not found in {db_dir}. "
            "Run 'airrnarci --build' to build them."
        )

    # Pick the igblastp organism name — use first recognised species or fall back to human
    organism = "human"
    for sp in (species or []):
        if sp in _SPECIES_TO_IGBLAST_ORG:
            organism = _SPECIES_TO_IGBLAST_ORG[sp]
            break

    with tempfile.NamedTemporaryFile(mode="w", suffix=".faa", delete=False) as fh:
        for seq_id, seq in sequences:
            fh.write(f">{seq_id}\n{seq}\n")
        fasta_path = Path(fh.name)

    try:
        ig_rows = _run_igblastp_once(fasta_path, db_dir, "Ig", organism, ncpu)
        tcr_rows = _run_igblastp_once(fasta_path, db_dir, "TCR", organism, ncpu)
    finally:
        fasta_path.unlink(missing_ok=True)

    def _identity(row: dict[str, str]) -> float:
        try:
            return float(row.get("v_identity", 0))
        except (ValueError, TypeError):
            return 0.0

    # Merge: prefer the hit with higher V identity; Ig wins ties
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

    # Filter by restrict (chain types), if specified
    if restrict:
        for seq_id, row in list(merged.items()):
            locus = row.get("locus", "")
            chain = _LOCUS_TO_CHAIN.get(locus, "")
            if chain not in restrict:
                del merged[seq_id]

    # Filter by requested species (keep hits whose V gene starts with an allowed species)
    if species:
        allowed_prefixes = tuple(sp.replace(" ", "_") for sp in species)
        for seq_id, row in list(merged.items()):
            v_call = row.get("v_call", "")
            if not any(v_call.startswith(pfx) for pfx in allowed_prefixes):
                del merged[seq_id]

    results: list[SequenceResult] = []
    for seq_id, seq in sequences:
        row = merged.get(seq_id)
        if row is None:
            results.append(SequenceResult(sequence=seq, domains=[], top_score=0.0, hit_table=[]))
            continue
        domain = _row_to_domain(row, seq)
        domains = [domain] if domain is not None else []
        results.append(SequenceResult(sequence=seq, domains=domains, top_score=0.0, hit_table=[]))

    return results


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
        raise AirrNarciError("igblastn not found in PATH")

    v_db = db_dir / "V"
    j_db = db_dir / "J"
    d_db = db_dir / "D"
    aux = db_dir / "auxiliary.txt"

    caps = _igblastn_caps()
    cmd = [
        igblastn,
        "-query", str(fasta_path),
        "-germline_db_V", str(v_db),
        "-organism", organism,
        "-ig_seqtype", seqtype,
        "-outfmt", "19",
        "-num_alignments_V", "5",
        "-num_threads", str(ncpu),
    ]
    if "germline_db_J" in caps:
        cmd += ["-germline_db_J", str(j_db), "-num_alignments_J", "3"]
    if "germline_db_D" in caps and (d_db.with_suffix(".ndb").exists() or d_db.with_suffix(".nin").exists()):
        cmd += ["-germline_db_D", str(d_db), "-num_alignments_D", "3"]
    if "auxiliary_data" in caps and aux.is_file():
        cmd += ["-auxiliary_data", str(aux)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AirrNarciError(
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


def run_igblastn(
    sequences: list[tuple[str, str]],
    db_dir: Path | None = None,
    species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    ncpu: int = 1,
) -> list[SequenceResult]:
    """Run igblastn on a list of (id, nt_sequence) tuples.

    Runs once for Ig chains and once for TCR chains, merging by best V identity.
    The input sequences are nucleotide; DomainResult.sequence stores the NT string.

    Returns list[SequenceResult] in the same order as *sequences*.
    """
    check_igblastn_available()

    if db_dir is None:
        db_dir = _igblast_nt_db_dir()

    if not (db_dir / "V.nin").exists() and not (db_dir / "V.ndb").exists():
        raise AirrNarciError(
            f"IgBLAST nucleotide databases not found in {db_dir}. "
            "Run 'airrnarci --build' to build them."
        )

    organism = "human"
    for sp in (species or []):
        if sp in _SPECIES_TO_IGBLAST_ORG:
            organism = _SPECIES_TO_IGBLAST_ORG[sp]
            break

    with tempfile.NamedTemporaryFile(mode="w", suffix=".fna", delete=False) as fh:
        for seq_id, seq in sequences:
            fh.write(f">{seq_id}\n{seq}\n")
        fasta_path = Path(fh.name)

    try:
        ig_rows = _run_igblastn_once(fasta_path, db_dir, "Ig", organism, ncpu)
        tcr_rows = _run_igblastn_once(fasta_path, db_dir, "TCR", organism, ncpu)
    finally:
        fasta_path.unlink(missing_ok=True)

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

    # For igblastn, use the translated AA sequence from the AIRR output when available
    results: list[SequenceResult] = []
    for seq_id, nt_seq in sequences:
        row = merged.get(seq_id)
        if row is None:
            results.append(SequenceResult(sequence=nt_seq, domains=[], top_score=0.0, hit_table=[]))
            continue
        # Use AA translation from igblastn output for domain parsing
        aa_seq = _str_field(row.get("sequence_aa", "")) or nt_seq
        domain = _row_to_domain(row, aa_seq)
        domains = [domain] if domain is not None else []
        results.append(SequenceResult(sequence=nt_seq, domains=domains, top_score=0.0, hit_table=[]))

    return results
