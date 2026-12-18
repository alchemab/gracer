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
        internal_data.ndm.imgt – each V's FWR1-FWR3 by database.json's IMGT gapping,
                    for igblastn -custom_internal_data (when every V has one)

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
from ...paths import IGBLAST_NT_INTERNAL_DATA
from .. import label_to_key
from .._imgt import J_118_MOTIFS
from ..translate import _CODON_TABLE, _translate_with_stops
from ._common import _examples, _report, _warn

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

# IgBLAST's chain-type column in the V internal data, by GRACER chain type.
_V_NDM_CHAIN = {"H": "VH", "K": "VK", "L": "VL", "A": "VA", "B": "VB", "G": "VG", "D": "VD"}
# FWR1, CDR1, FWR2, CDR2 and FWR3 as IMGT codon ranges; FWR3 ends with Cys 104.
_IMGT_V_REGIONS = ((1, 26), (27, 38), (39, 55), (56, 65), (66, 104))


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


def _v_region_coordinates(gapped_aa: str, nt: str) -> tuple[int, ...] | None:
    """FWR1-FWR3 start and stop (1-based, in *nt*) and the coding frame's
    start (0-based) of a V, as IgBLAST's internal data gives them, from its
    IMGT-gapped amino acids (database.json's V, column k = IMGT position
    k + 1) laid on its nucleotides. A codon the gapping leaves out (a residue
    in an insertion column the build's repair dropped) falls in the region it
    sits in, or the next one at a boundary. None when Cys 104's column is
    empty, a region has no residue, or the residues are not *nt*'s codons in
    order in any frame."""
    gapped_aa = gapped_aa[:104]
    if len(gapped_aa) < 104 or gapped_aa[103] in "-.":
        return None
    residues = [(k + 1, aa) for k, aa in enumerate(gapped_aa) if aa not in "-."]
    for frame in range(3):
        translation = _translate_with_stops(nt, frame)
        # Each residue's index in the translation, matched in order.
        index, at = [], 0
        for _, aa in residues:
            while at < len(translation) and aa != "X" and translation[at] != aa:
                at += 1
            if at == len(translation):
                break
            index.append(at)
            at += 1
        if len(index) < len(residues):
            continue
        coords: list[int] = []
        start = 1
        for lo, hi in _IMGT_V_REGIONS:
            last = [i for (pos, _), i in zip(residues, index) if lo <= pos <= hi]
            if not last:
                return None
            stop = frame + 3 * last[-1] + 3
            coords += [start, stop]
            start = stop + 1
        return (*coords, frame)
    return None


def _v_region_coordinates_nt(gapped_nt: str) -> tuple[int, ...] | None:
    """The same from an IMGT-gapped nucleotide V, codon by codon; the only
    way to place a V whose gapping holds a frameshift (a base missing within
    a codon, as in human IGHV5-10-1*02). None unless codon 104 is a whole Cys
    codon: a V left in a source gapping off the IMGT frame (regap.py) has
    another residue there."""
    gapped = gapped_nt.upper().replace("-", ".")
    if len(gapped) < 312 or _CODON_TABLE.get(gapped[309:312]) != "C":
        return None
    spans: list[list[int]] = [[] for _ in _IMGT_V_REGIONS]
    first = pos = 0
    for i, base in enumerate(gapped[:312]):
        if base == ".":
            continue
        pos += 1
        if pos == 1:
            first = i
        for span, (lo, hi) in zip(spans, _IMGT_V_REGIONS):
            if lo <= i // 3 + 1 <= hi:
                span.append(pos)
    if not all(spans):
        return None
    return (*(x for span in spans for x in (span[0], span[-1])), -first % 3)


def _v_internal_data(
    db: dict[str, Any], v_fasta: Path, germlines_dir: Path | None = None
) -> tuple[list[str], list[str]]:
    """igblastn internal-data lines for every V in *v_fasta* (the FASTA the V
    database was made from), from database.json's gapped V and V_nt, and the
    ids it cannot annotate. A V the gapped amino acids cannot be laid on (a
    frameshift) takes its IMGT-gapped nucleotides from *germlines_dir*
    (``germlines/gracer/<species>/<LOCUS>V.fasta``, matched by sequence). A
    TRAVx/DVy V, in two chains' sets, is written once, as the first chain's
    (GRACER names TRA or TRD by the J call)."""
    gapped_nt: dict[str, str] = {}
    for path in sorted(germlines_dir.glob("*/*V.fasta")) if germlines_dir else []:
        for record in path.read_text().split(">")[1:]:
            gapped = "".join(record.split("\n")[1:]).strip().upper()
            gapped_nt.setdefault(gapped.replace(".", "").replace("-", ""), gapped)
    by_id: dict[str, str | None] = {}
    for chain, by_species in db.get("V_nt", {}).items():
        for species, alleles in by_species.items():
            gapped = db.get("V", {}).get(chain, {}).get(species, {})
            for allele, nt in alleles.items():
                name = f"{label_to_key(species)}_{allele}"
                if name in by_id or chain not in _V_NDM_CHAIN or allele not in gapped:
                    by_id.setdefault(name, None)
                    continue
                seq = nt.replace("-", "").upper()
                coords = _v_region_coordinates(gapped[allele], seq)
                if coords is None and seq in gapped_nt:
                    coords = _v_region_coordinates_nt(gapped_nt[seq])
                by_id[name] = (
                    "\t".join([name, *map(str, coords[:-1]), _V_NDM_CHAIN[chain], str(coords[-1])])
                    if coords
                    else None
                )
    lines, missing = [], []
    for header in v_fasta.read_text().splitlines():
        if header.startswith(">"):
            name = header[1:].split()[0]
            line = by_id.get(name)
            if line is None:
                missing.append(name)
            else:
                lines.append(line)
    return lines, missing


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


def build_nt(db_json_path: Path, output_dir: Path, germlines_dir: Path | None = None) -> None:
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

    # igblastn otherwise takes FWR/CDR boundaries from the closest V of its
    # own -organism's (human for any species it does not ship), and a V hit
    # missing from the file loses its J, regions and junction altogether, so
    # the file is written only when it covers every V.
    v_fasta = output_dir / "V.fasta"
    if not v_fasta.is_file():
        return
    lines, missing = _v_internal_data(db, v_fasta, germlines_dir)
    if missing:
        _report(
            f"  igblastn keeps IgBLAST's own V region annotation: {len(missing)} V allele(s) "
            f"cannot be laid on their IMGT gapping through Cys 104: {_examples(missing)}"
        )
        return
    (output_dir / IGBLAST_NT_INTERNAL_DATA).write_text("\n".join(lines) + "\n")
