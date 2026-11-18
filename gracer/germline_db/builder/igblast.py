"""Build IgBLAST BLAST databases and the igblastn auxiliary file from the germline database.json.

Called from the build pipeline (pipeline._build_database) when makeblastdb is
on PATH. Produces:

    database/igblast/
        V         – makeblastdb prot BLAST database for all V genes (all species combined)
        J         – makeblastdb prot BLAST database for all J genes
                    (no D: igblastp calls no D genes)

    database/igblast_nt/
        V, J, D   – the same as nucleotide BLAST databases
        auxiliary.txt – J-gene coding frames and CDR3 ends for igblastn -auxiliary_data

Database headers use the form {Genus_species}_{ALLELE} so species can be recovered
from IgBLAST's gene calls. Each database's input FASTA (V.fasta, J.fasta, ...)
is installed beside it: annotation.igblast._species_seqidlists reads it to
restrict a search to the requested species.
"""

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ... import _ncbi
from .. import label_to_key
from .._imgt import J_118_MOTIFS
from ..translate import _translate_with_stops
from ._common import _examples, _warn

# IgBLAST's chain-type column in the J auxiliary file, by GRACER chain type.
_J_AUX_CHAIN = {"H": "JH", "K": "JK", "L": "JL", "A": "JA", "B": "JB", "G": "JG", "D": "JD"}

# The J-region motif whose first residue (IMGT 118, usually W or F) ends CDR3:
# J gapping's motifs in its order, then a bare W/F-G as a last resort (human
# TRAJ61 FGAN). Only alleles with no stored J sequence need it.
_J_MOTIFS = (*J_118_MOTIFS, re.compile(r"[FW]G"))

# makeblastdb -parse_seqids refuses a longer id, and with it the whole
# database (BLAST+ 2.16.0: "the maximum allowed local id length is 50").
_MAX_SEQID = 50

# Index of IMGT position 118 in a stored 128-character J sequence.
_IMGT_118 = 117


def _j_anchor(nt: str, gapped_aa: str) -> tuple[int, int] | None:
    """(frame, amino-acid index of IMGT 118) for one J allele, or None.

    With a stored J amino-acid sequence, the frame is the one whose
    translation contains it and IMGT 118 is where the stored gapping puts it
    (``alignments.formatting._j_anchor``). An allele with no stored sequence
    (in J_nt but not in J, as its translation carries a stop: pseudogenes
    when the build keeps them) takes the most specific motif any frame
    shows, searched pattern by pattern so a loose match in one frame never
    beats a canonical one in another.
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
    if coding is None or len(gapped_aa) <= _IMGT_118 or gapped_aa[_IMGT_118] == "-":
        return None
    return coding, frames[coding].find(aa) + len(gapped_aa[:_IMGT_118].replace("-", ""))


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


def _scratch_dir() -> str | None:
    """Where makeblastdb builds: the temp directory, unless its path has
    whitespace, then /tmp. BLAST+ 2.16.0's makeblastdb fails ("Database
    memory map file error") whenever its working directory or output path
    has a space, however the path is passed, so a TMPDIR with one cost the
    build its IgBLAST databases."""
    default = tempfile.gettempdir()
    if not any(c.isspace() for c in default):
        return None
    fallback = "/tmp"
    return fallback if os.path.isdir(fallback) and os.access(fallback, os.W_OK) else None


def _run_makeblastdb(
    makeblastdb: str,
    groups: list[tuple[list[str], str]],
    output_dir: Path,
    dbtype: str,
) -> None:
    """Write each non-empty group to a FASTA and makeblastdb it into *output_dir*.

    An entry whose header is already in its group is left out: a TRAVx/DVy
    allele is both a TRA and a TRD V gene (``_imgt.allele_loci``), with one
    sequence, and makeblastdb rejects a repeated id. So is one whose id is
    over ``_MAX_SEQID``, or that repeats an earlier one in other case, with a
    warning: either failed the whole build's IgBLAST databases. No remote
    source's ids come near the length (GENE-DB's longest is 39), nor repeat
    one in other case; a custom FASTA can."""
    label = "" if dbtype == "prot" else f" ({dbtype})"
    with tempfile.TemporaryDirectory(dir=_scratch_dir()) as _tmp:
        tmp = Path(_tmp)
        for entries, name in groups:
            first: dict[str, str] = {}
            for entry in entries:
                first.setdefault(entry.split("\n", 1)[0], entry)
            too_long = [h[1:] for h in first if len(h[1:].split()[0]) > _MAX_SEQID]
            if too_long:
                _warn(
                    f"left {len(too_long)} {name} allele(s) out of the IgBLAST{label} "
                    f"database: makeblastdb takes ids of at most {_MAX_SEQID} characters, "
                    f"and these (species and allele) are longer: {_examples(too_long)}"
                )
            # makeblastdb compares ids case-insensitively: two differing only in
            # case ("IGHV1-2*02", "IGHv1-2*02" in a custom FASTA) failed the
            # whole database. The first is kept.
            kept: dict[str, str] = {}
            case_twins: list[str] = []
            for header, entry in first.items():
                if header[1:] in too_long:
                    continue
                if header.casefold() in kept:
                    case_twins.append(header[1:])
                    continue
                kept[header.casefold()] = entry
            if case_twins:
                _warn(
                    f"left {len(case_twins)} {name} allele(s) out of the IgBLAST{label} "
                    "database: makeblastdb reads ids regardless of case, and each repeats "
                    f"one already in it in other case: {_examples(case_twins)}"
                )
            entries = list(kept.values())
            if not entries:
                continue
            fasta = tmp / f"{name}.fasta"
            fasta.write_text("\n".join(entries) + "\n")
            result = _ncbi.run(
                [makeblastdb, "-parse_seqids", "-in", fasta, "-dbtype", dbtype, "-out", tmp / name]
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"makeblastdb{label} failed for {name} genes:\n{result.stderr.strip()}"
                )
            # The glob takes {name}.fasta too, which _species_seqidlists reads.
            for db_file in tmp.glob(f"{name}.*"):
                shutil.copy(db_file, output_dir / db_file.name)


def _load_db(db_json_path: Path) -> tuple[str, dict[str, Any]]:
    """The makeblastdb path and the parsed database.json, failing early when
    either is missing."""
    if not db_json_path.is_file():
        raise FileNotFoundError(f"database.json not found at {db_json_path}")
    makeblastdb = _ncbi.find_tool("makeblastdb")
    if not makeblastdb:
        raise RuntimeError(
            "makeblastdb not found in PATH. Install NCBI BLAST+ to build IgBLAST databases."
        )
    with open(db_json_path) as fh:
        db: dict[str, Any] = json.load(fh)
    return makeblastdb, db


def _fasta_entries(db: dict[str, Any], section: str, window: slice = slice(None)) -> list[str]:
    """``>{species key}_{allele}`` FASTA records of one database.json section,
    each sequence cut to *window* with its gaps removed; empty ones left out."""
    return [
        f">{label_to_key(species)}_{allele}\n{seq}"
        for by_species in db.get(section, {}).values()
        for species, alleles in by_species.items()
        for allele, gapped in alleles.items()
        if (seq := gapped[window].replace("-", ""))
    ]


def build(db_json_path: Path, output_dir: Path) -> None:
    """Build IgBLAST protein BLAST databases from *db_json_path* into
    *output_dir*: the build's staging directory, never the live one.

    Raises:
        FileNotFoundError: if database.json is missing
        RuntimeError:      if makeblastdb fails
    """
    makeblastdb, db = _load_db(db_json_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    # V and J are stored in one 128-column frame: V in the first 108, J after.
    groups = [
        (_fasta_entries(db, "V", slice(None, 108)), "V"),
        (_fasta_entries(db, "J", slice(108, None)), "J"),
    ]
    _run_makeblastdb(makeblastdb, groups, output_dir, "prot")


def build_nt(db_json_path: Path, output_dir: Path) -> None:
    """Build IgBLAST nucleotide BLAST databases and auxiliary file for
    igblastn from *db_json_path* into *output_dir*, as :func:`build` does.

    Reads NT sequences from the V_nt / J_nt / D_nt sections of database.json
    (populated by alignments.formatting when fasta_nt/ is present at build time).
    The auxiliary file is IgBLAST's J-gene file (see ``_j_aux_line``), derived
    from J_nt and the IMGT-gapped J sequences in the J section.

    Raises:
        FileNotFoundError: if database.json is missing
        RuntimeError:      if database.json has no nucleotide germlines (protein-only
                           sources) or makeblastdb fails
    """
    makeblastdb, db = _load_db(db_json_path)

    if "V_nt" not in db:
        raise RuntimeError(
            "database.json has no nucleotide germlines (its sources gave protein "
            "sequences only), so there is nothing to build an igblastn database from."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    aux_lines: list[str] = []
    for chain, species_data in db.get("J_nt", {}).items():
        for species_label, alleles in species_data.items():
            gapped = db.get("J", {}).get(chain, {}).get(species_label, {})
            sp = label_to_key(species_label)
            for allele, nt_seq in alleles.items():
                line = _j_aux_line(f"{sp}_{allele}", chain, nt_seq, gapped.get(allele, ""))
                if line:
                    aux_lines.append(line)

    groups = [(_fasta_entries(db, f"{gene}_nt"), gene) for gene in "VJD"]
    _run_makeblastdb(makeblastdb, groups, output_dir, "nucl")

    (output_dir / "auxiliary.txt").write_text("\n".join(aux_lines) + "\n")
