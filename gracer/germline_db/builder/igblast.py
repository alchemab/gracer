"""Build IgBLAST BLAST databases and auxiliary files from the germline database.json.

Called from the build pipeline (pipeline._build_database) when makeblastdb is
on PATH. Produces:

    database/igblast/
        V         – makeblastdb prot BLAST database for all V genes (all species combined)
        J         – makeblastdb prot BLAST database for all J genes
        D         – makeblastdb prot BLAST database for all D genes (heavy/beta/delta)
        auxiliary.txt – V-region CDR positions (not passed to igblastp)

    database/igblast_nt/
        V, J, D   – the same as nucleotide BLAST databases
        auxiliary.txt – J-gene coding frames and CDR3 ends for igblastn -auxiliary_data

Database headers use the form {Genus_species}_{ALLELE} so species can be recovered
from the v_call field in igblastp AIRR output.
"""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .. import label_to_key
from ..translate import _translate_with_stops
from ...paths import GERMLINE_JSON, IGBLAST_DB_DIR, IGBLAST_NT_DB_DIR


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

    if cdr1_start is None or cdr1_end is None or cdr2_start is None or cdr2_end is None:
        return None
    return cdr1_start, cdr1_end, cdr2_start, cdr2_end, cdr3_start


# IgBLAST's chain-type column in the J auxiliary file, by GRACER chain type.
_J_AUX_CHAIN = {"H": "JH", "K": "JK", "L": "JL", "A": "JA", "B": "JB", "G": "JG", "D": "JD"}

# The J-region motif whose first residue (IMGT 118, usually W or F) ends CDR3,
# most specific first: the canonical W/F-G-x-G, then the variants some J genes
# carry instead (human TRBJ2-7*02 VGPG, TRGJP1 FAEG, TRAJ61 FGAN; mouse
# IGKJ3 FSDG). A J allele takes the first pattern that matches.
_J_MOTIFS = tuple(re.compile(p) for p in (r"[FW]G.G", r"[A-Z]G.G", r"[FW]..G", r"[FW]G"))

# Index of IMGT position 118 in a stored 128-character J sequence.
_IMGT_118 = 117


def _j_anchor(nt: str, gapped_aa: str) -> tuple[int, int] | None:
    """(frame, amino-acid index of IMGT 118) for one J allele, or None.

    With a stored J amino-acid sequence, the frame is the one whose
    translation contains it. The anchor is the stored IMGT 118 when that holds
    F or W, else the canonical motif in that frame, else the residue before
    the stored 118 when that is F or W, else the stored 118 anyway. The
    stored gapping puts 118 one residue off on some TR gamma genes (human
    TRGJ1 ``L`` ahead of the F of FGSG; TRGJP1 ``A`` after the F of FAEG),
    and elsewhere a non-F/W at 118 is the anchor itself (TRAJ35 ``C`` of
    CGSG, whose frame also reads IGFG, so the looser patterns are not tried
    here).

    An allele with no stored sequence (pseudogenes and ORFs that are in J_nt
    but not in J) takes the most specific motif any frame shows, searched
    pattern by pattern so a loose match in one frame never beats a canonical
    one in another.
    """
    aa = gapped_aa.replace("-", "")
    frames = [_translate_with_stops(nt, f) for f in range(3)]
    if not aa:
        for motif in _J_MOTIFS:
            for frame, peptide in enumerate(frames):
                hit = motif.search(peptide)
                if hit:
                    return frame, hit.start()
        return None
    coding = next((f for f in range(3) if aa in frames[f]), None)
    if coding is None:
        return None
    stored = None
    if len(gapped_aa) > _IMGT_118 and gapped_aa[_IMGT_118] != "-":
        stored = frames[coding].find(aa) + len(gapped_aa[:_IMGT_118].replace("-", ""))
        if gapped_aa[_IMGT_118] in "FW":
            return coding, stored
    hit = _J_MOTIFS[0].search(frames[coding])
    if hit:
        return coding, hit.start()
    if stored is None:
        return None
    if stored > 0 and frames[coding][stored - 1] in "FW":
        return coding, stored - 1
    return coding, stored


def _j_aux_line(header: str, chain: str, nt: str, gapped_aa: str) -> str | None:
    """One row of IgBLAST's J auxiliary file (the ``optional_file/*_gl.aux`` format).

    Columns: allele, 0-based start of the first complete codon, chain type,
    0-based index of the last CDR3 nucleotide, and the bases left over after
    the last complete codon. Without these rows IgBLAST cannot place the end
    of CDR3, so it reports no CDR3, FWR4 or junction. CDR3 ends on the base
    before the codon of IMGT 118 (see ``_j_anchor``).

    Returns None for a chain IgBLAST has no J type for, or an allele with no
    readable anchor.
    """
    chain_type = _J_AUX_CHAIN.get(chain)
    anchor = _j_anchor(nt, gapped_aa) if chain_type else None
    if anchor is None:
        return None
    frame, codon = anchor
    cdr3_end = frame + 3 * codon - 1
    return f"{header}\t{frame}\t{chain_type}\t{cdr3_end}\t{(len(nt) - frame) % 3}"


def _run_makeblastdb(
    makeblastdb: str,
    groups: list[tuple[list[str], str]],
    output_dir: Path,
    dbtype: str,
) -> None:
    """Write each non-empty group to a FASTA and makeblastdb it into *output_dir*."""
    label = "" if dbtype == "prot" else f" ({dbtype})"
    with tempfile.TemporaryDirectory() as _tmp:
        tmp = Path(_tmp)
        for entries, name in groups:
            if not entries:
                continue
            fasta = tmp / f"{name}.fasta"
            fasta.write_text("\n".join(entries) + "\n")
            result = subprocess.run(
                [makeblastdb, "-parse_seqids", "-in", str(fasta), "-dbtype", dbtype, "-out", str(tmp / name)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"makeblastdb{label} failed for {name} genes:\n{result.stderr.strip()}"
                )
            for db_file in tmp.glob(f"{name}.*"):
                shutil.copy(db_file, output_dir / db_file.name)


def _load_db(db_json_path: Path) -> tuple[str, dict[str, Any]]:
    """The makeblastdb path and the parsed database.json, failing early when
    either is missing."""
    if not db_json_path.is_file():
        raise FileNotFoundError(f"database.json not found at {db_json_path}")
    makeblastdb = shutil.which("makeblastdb")
    if not makeblastdb:
        raise RuntimeError(
            "makeblastdb not found in PATH. Install NCBI BLAST+ to build IgBLAST databases."
        )
    with open(db_json_path) as fh:
        db: dict[str, Any] = json.load(fh)
    return makeblastdb, db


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
    output_dir = output_dir or IGBLAST_DB_DIR
    makeblastdb, db = _load_db(db_json_path or GERMLINE_JSON)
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
                sp = label_to_key(species_label)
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

    _run_makeblastdb(makeblastdb, [(v_entries, "V"), (j_entries, "J"), (d_entries, "D")], output_dir, "prot")

    (output_dir / "auxiliary.txt").write_text("\n".join(aux_lines) + "\n")


def build_nt(
    db_json_path: Path | None = None,
    output_dir: Path | None = None,
) -> None:
    """Build IgBLAST nucleotide BLAST databases and auxiliary file for igblastn.

    Reads NT sequences from the V_nt / J_nt / D_nt sections of database.json
    (populated by alignments.formatting when fasta_nt/ is present at build time).
    The auxiliary file is IgBLAST's J-gene file (see ``_j_aux_line``), derived
    from J_nt and the IMGT-gapped J sequences in the J section.

    Args:
        db_json_path: path to database.json (defaults to installed package database).
        output_dir:   destination for igblast_nt/ databases.
    """
    output_dir = output_dir or IGBLAST_NT_DB_DIR
    makeblastdb, db = _load_db(db_json_path or GERMLINE_JSON)

    if "V_nt" not in db:
        raise RuntimeError(
            "No NT sequences found in database.json. "
            "Rebuild the database with 'gracer db build --force' to add NT support."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    v_entries: list[str] = []
    j_entries: list[str] = []
    d_entries: list[str] = []

    for nt_section, entries in (("V_nt", v_entries), ("J_nt", j_entries), ("D_nt", d_entries)):
        for _chain_type, species_data in db.get(nt_section, {}).items():
            for species_label, alleles in species_data.items():
                sp = label_to_key(species_label)
                for allele, nt_seq in alleles.items():
                    if nt_seq:
                        entries.append(f">{sp}_{allele}\n{nt_seq}")

    aux_lines: list[str] = []
    for chain, species_data in db.get("J_nt", {}).items():
        for species_label, alleles in species_data.items():
            gapped = db.get("J", {}).get(chain, {}).get(species_label, {})
            sp = label_to_key(species_label)
            for allele, nt_seq in alleles.items():
                line = _j_aux_line(f"{sp}_{allele}", chain, nt_seq, gapped.get(allele, ""))
                if line:
                    aux_lines.append(line)

    _run_makeblastdb(makeblastdb, [(v_entries, "V"), (j_entries, "J"), (d_entries, "D")], output_dir, "nucl")

    (output_dir / "auxiliary.txt").write_text("\n".join(aux_lines) + "\n")
