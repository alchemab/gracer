"""Build IgBLAST BLAST databases and auxiliary files from the germline database.json.

Called from cli._build_database() if makeblastdb is available. Produces:

    database/igblast/
        V         – makeblastdb prot BLAST database for all V genes (all species combined)
        J         – makeblastdb prot BLAST database for all J genes
        D         – makeblastdb prot BLAST database for all D genes (heavy/beta/delta)
        auxiliary.txt – CDR position file for igblastp -auxiliary_data

Database headers use the form {Genus_species}_{ALLELE} so species can be recovered
from the v_call field in igblastp AIRR output.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_DB_JSON_PATH = Path(__file__).parent / "database" / "database.json"
_IGBLAST_DB_DIR = Path(__file__).parent / "database" / "igblast"

# IMGT positions for CDR boundaries (1-based, inclusive)
_IMGT_CDR1_START = 27
_IMGT_CDR1_END = 38
_IMGT_CDR2_START = 56
_IMGT_CDR2_END = 65
_IMGT_CDR3_START = 105


def _cdr_positions_from_gapped(gapped_128: str) -> tuple[int, int, int, int, int] | None:
    """Compute CDR positions in 1-based ungapped coordinates from a 128-char stored V sequence.

    The first 108 characters are the IMGT-gapped V region; the remaining 20 are J-region
    gaps and are ignored here.

    Returns (cdr1_start, cdr1_end, cdr2_start, cdr2_end, cdr3_start) or None if the
    sequence lacks conserved CDR residues.
    """
    v_region = gapped_128[:108]

    # Map 1-based IMGT position → 1-based ungapped position
    imgt_to_ungap: dict[int, int] = {}
    ungap_pos = 0
    for i, c in enumerate(v_region, 1):
        if c != "-":
            ungap_pos += 1
            imgt_to_ungap[i] = ungap_pos

    if not imgt_to_ungap:
        return None

    def _first_in(start: int, end: int) -> int | None:
        for p in range(start, end + 1):
            if p in imgt_to_ungap:
                return imgt_to_ungap[p]
        return None

    def _last_in(start: int, end: int) -> int | None:
        for p in range(end, start - 1, -1):
            if p in imgt_to_ungap:
                return imgt_to_ungap[p]
        return None

    cdr1_start = _first_in(_IMGT_CDR1_START, _IMGT_CDR1_END)
    cdr1_end = _last_in(_IMGT_CDR1_START, _IMGT_CDR1_END)
    cdr2_start = _first_in(_IMGT_CDR2_START, _IMGT_CDR2_END)
    cdr2_end = _last_in(_IMGT_CDR2_START, _IMGT_CDR2_END)

    # CDR3 starts at IMGT 105; if that position is a gap, use end-of-V + 1
    cdr3_start = imgt_to_ungap.get(_IMGT_CDR3_START, ungap_pos + 1)

    if None in (cdr1_start, cdr1_end, cdr2_start, cdr2_end):
        return None

    return cdr1_start, cdr1_end, cdr2_start, cdr2_end, cdr3_start  # type: ignore[return-value]


def _species_key(species_label: str) -> str:
    """Convert 'Homo sapiens' → 'Homo_sapiens'."""
    return species_label.replace(" ", "_")


def build(
    db_json_path: Path | None = None,
    output_dir: Path | None = None,
) -> None:
    """Build IgBLAST BLAST databases and auxiliary file.

    Args:
        db_json_path: path to database.json (defaults to installed package database)
        output_dir:   destination for igblast/ databases (defaults to database/igblast/)

    Raises:
        FileNotFoundError: if database.json is missing
        RuntimeError:      if makeblastdb fails
    """
    if db_json_path is None:
        db_json_path = _DB_JSON_PATH
    if output_dir is None:
        output_dir = _IGBLAST_DB_DIR

    if not db_json_path.is_file():
        raise FileNotFoundError(f"database.json not found at {db_json_path}")

    makeblastdb = shutil.which("makeblastdb")
    if not makeblastdb:
        raise RuntimeError(
            "makeblastdb not found in PATH. Install NCBI BLAST+ to build IgBLAST databases."
        )

    with open(db_json_path) as fh:
        db: dict[str, Any] = json.load(fh)

    output_dir.mkdir(parents=True, exist_ok=True)

    v_entries: list[str] = []
    j_entries: list[str] = []
    d_entries: list[str] = []
    aux_lines: list[str] = []

    for gene_type, chain_data in db.items():
        if gene_type not in ("V", "J", "D"):
            continue
        for _chain_type, species_data in chain_data.items():
            for species_label, alleles in species_data.items():
                sp = _species_key(species_label)
                for allele, seq in alleles.items():
                    header = f"{sp}_{allele}"
                    if gene_type == "V":
                        ungapped = seq[:108].replace("-", "")
                        if not ungapped:
                            continue
                        v_entries.append(f">{header}\n{ungapped}")
                        positions = _cdr_positions_from_gapped(seq)
                        if positions:
                            c1s, c1e, c2s, c2e, c3s = positions
                            aux_lines.append(
                                f"{header}\t{c1s}\t{c1e}\t{c2s}\t{c2e}\t{c3s}"
                            )
                    elif gene_type == "J":
                        # Stored as 128-char with first 108 as gaps; J region is chars 108–127
                        ungapped = seq[108:].replace("-", "")
                        if ungapped:
                            j_entries.append(f">{header}\n{ungapped}")
                    elif gene_type == "D":
                        ungapped = seq.replace("-", "")
                        if ungapped:
                            d_entries.append(f">{header}\n{ungapped}")

    with tempfile.TemporaryDirectory() as _tmp:
        tmp = Path(_tmp)
        for entries, name in [(v_entries, "V"), (j_entries, "J"), (d_entries, "D")]:
            if not entries:
                continue
            fasta = tmp / f"{name}.fasta"
            fasta.write_text("\n".join(entries) + "\n")
            result = subprocess.run(
                [makeblastdb, "-parse_seqids", "-in", str(fasta), "-dbtype", "prot", "-out", str(tmp / name)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"makeblastdb failed for {name} genes:\n{result.stderr.strip()}"
                )
            for db_file in tmp.glob(f"{name}.*"):
                shutil.copy(db_file, output_dir / db_file.name)

    (output_dir / "auxiliary.txt").write_text("\n".join(aux_lines) + "\n")


def build_nt(
    db_json_path: Path | None = None,
    output_dir: Path | None = None,
) -> None:
    """Build IgBLAST nucleotide BLAST databases and auxiliary file for igblastn.

    Reads NT sequences from the V_nt / J_nt / D_nt sections of database.json
    (populated by format_alignments when fasta_nt/ is present at build time).
    CDR positions for the auxiliary file are derived from the AA sections (× 3).

    Args:
        db_json_path: path to database.json (defaults to installed package database).
        output_dir:   destination for igblast_nt/ databases.
    """
    if db_json_path is None:
        db_json_path = _DB_JSON_PATH
    if output_dir is None:
        output_dir = Path(__file__).parent / "database" / "igblast_nt"

    if not db_json_path.is_file():
        raise FileNotFoundError(f"database.json not found at {db_json_path}")

    makeblastdb = shutil.which("makeblastdb")
    if not makeblastdb:
        raise RuntimeError(
            "makeblastdb not found in PATH. Install NCBI BLAST+ to build IgBLAST databases."
        )

    with open(db_json_path) as fh:
        db: dict[str, Any] = json.load(fh)

    if "V_nt" not in db:
        raise RuntimeError(
            "No NT sequences found in database.json. "
            "Re-run 'gracer db build' to rebuild the database with NT support."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    v_entries: list[str] = []
    j_entries: list[str] = []
    d_entries: list[str] = []

    for nt_section, entries in (("V_nt", v_entries), ("J_nt", j_entries), ("D_nt", d_entries)):
        for _chain_type, species_data in db.get(nt_section, {}).items():
            for species_label, alleles in species_data.items():
                sp = _species_key(species_label)
                for allele, nt_seq in alleles.items():
                    if nt_seq:
                        entries.append(f">{sp}_{allele}\n{nt_seq}")

    # NT auxiliary: CDR positions in 1-based ungapped NT coords (AA positions × 3)
    aux_lines: list[str] = []
    for _chain_data in db.get("V", {}).values():
        for species_label, alleles in _chain_data.items():
            sp = _species_key(species_label)
            for allele, seq in alleles.items():
                positions = _cdr_positions_from_gapped(seq)
                if positions:
                    c1s, c1e, c2s, c2e, c3s = positions
                    aux_lines.append(
                        f"{sp}_{allele}\t{(c1s-1)*3+1}\t{c1e*3}"
                        f"\t{(c2s-1)*3+1}\t{c2e*3}\t{(c3s-1)*3+1}"
                    )

    with tempfile.TemporaryDirectory() as _tmp:
        tmp = Path(_tmp)
        for entries, name in [(v_entries, "V"), (j_entries, "J"), (d_entries, "D")]:
            if not entries:
                continue
            fasta = tmp / f"{name}.fasta"
            fasta.write_text("\n".join(entries) + "\n")
            result = subprocess.run(
                [makeblastdb, "-parse_seqids", "-in", str(fasta), "-dbtype", "nucl", "-out", str(tmp / name)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"makeblastdb (nucl) failed for {name} genes:\n{result.stderr.strip()}"
                )
            for db_file in tmp.glob(f"{name}.*"):
                shutil.copy(db_file, output_dir / db_file.name)

    (output_dir / "auxiliary.txt").write_text("\n".join(aux_lines) + "\n")
