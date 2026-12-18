"""IgBLAST (igblastp / igblastn) runner for antibody/TCR annotation.

Provides an alternative to the HMM + numpy-matching pipeline when
``--backend igblastp`` or ``--backend igblastn`` is passed on the CLI.

igblastp output format: ``-outfmt "7 <cols>"`` (tabular with comment lines).
J genes are searched via ``-db J_db`` as a regular BLAST protein database
because igblastp is V-only by architectural design — J-gene assignment in
IgBLAST relies on nucleotide-level junction analysis (via the ``.aux`` file
encoding CDR3-stop codon positions in nucleotide coordinates) which a
protein query has already lost.  Verified against every historical
igblastp release from 1.3.0 through 1.22.0: none exposes
``-germline_db_J``.  FWR/CDR regions are derived from the per-query
alignment-summary block that igblastp writes above the hit table.

Database path layout (built by germline_db.builder.igblast.build()):
    germline_db/database/igblast/
        V.*   – BLAST prot DB for V genes
        J.*   – BLAST prot DB for J genes

igblastp calls no D genes; use igblastn or hmmer for D calls.

Gene names in the BLAST databases are prefixed with species:
    Homo_sapiens_IGHV1-1*01
"""

from __future__ import annotations

import functools
import math
import re
import shlex
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, TypeVar

from .. import _ncbi
from .._parallel import map_chunks
from ..exceptions import GracerError
from ..germline_db import key_to_label, require_database
from ..germline_db._imgt import J_118_MOTIFS
from ..loci import IG_CHAINS, LOCUS_TO_CHAIN, TCR_CHAINS
from ..models import DomainResult, GermlinesDict, SequenceResult
from ..numbering import MAX_NUCLEOTIDES, MAX_RESIDUES, is_alignable
from ..numbering.compact import _CompactNumbering
from ..output.regions import REGION_LABELS
from ..paths import (
    DB_DIR,
    GERMLINE_JSON,
    IGBLAST_DB_DIR,
    IGBLAST_NT_DB_DIR,
    IGBLAST_NT_INTERNAL_DATA,
)
from .germline import GermlineHit

_SPECIES_TO_IGBLAST_ORG: dict[str, str] = {
    "Homo sapiens": "human",
    "Mus musculus": "mouse",
    "Rattus norvegicus": "rat",
    "Oryctolagus cuniculus": "rabbit",
    "Macaca mulatta": "rhesus_monkey",
}

_R = TypeVar("_R")

# Tabular fields requested from igblastp. outfmt 7 also prepends a hit-type
# column (V/J/N/A) which we read explicitly.
_TABULAR_COLS = "qseqid sseqid pident qstart qend sstart send qseq sseq evalue bitscore slen"

# Germline residues BLAST may trim from the V alignment's start on a
# negative-scoring mismatch, for igblastp's complete_vdj.
_MAX_V_TRIM = 2


# ── Per-query parsed structures ───────────────────────────────────────────────


@dataclass
class _Hit:
    hit_type: str  # "V", "J", or "N/A"
    sseqid: str
    pident: float
    qstart: int  # 1-based ungapped query
    qend: int
    sstart: int  # 1-based ungapped subject
    send: int
    qseq: str  # aligned query (may contain "-")
    sseq: str  # aligned subject (may contain "-")
    evalue: float
    bitscore: float
    slen: int = 0  # germline length; 0 when unknown


@dataclass
class _QueryResult:
    """Parsed output for one query sequence."""

    # {region_name: (from_1based, to_1based)} — from alignment-summary block
    region_coords: dict[str, tuple[int, int]] = field(default_factory=dict)
    v_hits: list[_Hit] = field(default_factory=list)
    j_hits: list[_Hit] = field(default_factory=list)


# ── Output parser ─────────────────────────────────────────────────────────────

_REGION_LINE = re.compile(r"^(FR[1-4]-IMGT|CDR[1-3]-IMGT(?: \(germline\))?)\t(\d+)\t(\d+)")
_GENE_PREFIX = re.compile(r"^(IGH|IGK|IGL|TRA|TRB|TRG|TRD)[VDJ]")


def _parse_tabular(output: str) -> dict[str, _QueryResult]:
    """Parse igblastp -outfmt 7 output into per-query _QueryResult objects."""
    results: dict[str, _QueryResult] = {}
    current_qid: str | None = None
    current_qr: _QueryResult | None = None
    in_summary = False

    for line in output.splitlines():
        if line.startswith("# Query:"):
            current_qid = line.split("# Query:", 1)[1].strip()
            if current_qid in results:
                raise GracerError(f"igblastp reported query {current_qid!r} twice.")
            current_qr = _QueryResult()
            results[current_qid] = current_qr
            in_summary = False

        elif line.startswith("# Alignment summary"):
            in_summary = True

        elif in_summary and not line.startswith("#"):
            m = _REGION_LINE.match(line)
            if m and current_qr is not None:
                # Normalise region name: "FR1-IMGT" → "fwr1", "CDR3-IMGT (germline)" → "cdr3"
                raw = m.group(1)
                name = (
                    raw.replace("FR", "fwr")
                    .replace("CDR", "cdr")
                    .replace("-IMGT", "")
                    .replace(" (germline)", "")
                    .lower()
                )
                current_qr.region_coords[name] = (int(m.group(2)), int(m.group(3)))
            elif line.startswith("Total"):
                in_summary = False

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
                    slen=int(parts[12]) if len(parts) > 12 else 0,
                )
            except (ValueError, IndexError):
                continue

            # Classify by hit_type. N/A hits come from the J genes searched as
            # a plain BLAST -db; the gene name's 4th letter (IGHJ) says so.
            if hit_type == "V":
                current_qr.v_hits.append(hit)
            elif hit_type == "J" or _parse_species_gene(hit.sseqid)[1][3:4] == "J":
                current_qr.j_hits.append(hit)

    return results


# ── Region extraction ─────────────────────────────────────────────────────────


def _fwr4_start_in_query(j_hit: _Hit) -> int | None:
    """Return 1-based query position where FWR4 begins: the J motif at IMGT
    118, tried in the order J gapping uses (W/F-G-x-G first)."""
    sseq = j_hit.sseq
    ungapped = sseq.replace("-", "")
    m = next((h for motif in J_118_MOTIFS if (h := motif.search(ungapped))), None)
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


def _j_query_end(j_hit: _Hit, seq_len: int) -> int:
    """1-based query position of the J germline's last residue: the J hit's
    end, extended over germline residues its local alignment left off (a
    mismatched last codon), as far as the query reaches. igblastp's J is a
    plain BLAST hit, which IgBLAST's -extend_align3end does not reach."""
    return min(j_hit.qend + max(j_hit.slen - j_hit.send, 0), seq_len)


def _extract_regions(seq: str, qr: _QueryResult, fwr4_start: int | None) -> dict[str, str]:
    """Slice FWR/CDR sequences from *seq* using igblastp alignment-summary coords,
    and *fwr4_start* (:func:`_fwr4_start_in_query` on the top J hit) for FWR4.

    CDR3 and FWR4 end with the J alignment (CDR3 with the V alignment when
    there is no J hit), so a tag or a second domain after it is not taken in.
    """
    rc = qr.region_coords  # {name: (from_1based, to_1based)}

    def _slice(name: str) -> str:
        if name not in rc:
            return ""
        f, t = rc[name]
        return seq[f - 1 : t]  # convert to 0-based slice

    fwr1 = _slice("fwr1")
    cdr1 = _slice("cdr1")
    fwr2 = _slice("fwr2")
    cdr2 = _slice("cdr2")
    fwr3 = _slice("fwr3")

    # CDR3: from alignment-summary CDR3-germline start to just before FWR4
    cdr3_start = rc.get("cdr3", (None, None))[0]
    if cdr3_start is None and "fwr3" in rc and qr.v_hits:
        # A V alignment that stops at Cys 104 (IGHV's germline AR/AK at 105-106
        # mutated or junctional) gets no CDR3 row from IgBLAST; FWR3 then ends
        # at that Cys, and CDR3 starts after it. On 15,196 10x heavy chains
        # (OAS Jaffe 1279050) this was 439, and the CDR3 so placed matched
        # IgBLAST's nucleotide one on 433 of the 435 with a J motif.
        fwr3_end = rc["fwr3"][1]
        if qr.v_hits[0].qend == fwr3_end and seq[fwr3_end - 1 : fwr3_end] == "C":
            cdr3_start = fwr3_end + 1
    cdr3 = fwr4 = ""
    if cdr3_start is not None and qr.j_hits:
        j_hit = qr.j_hits[0]
        # Without the J motif, the whole J hit is taken as FWR4.
        split = fwr4_start if fwr4_start is not None else j_hit.qstart
        cdr3 = seq[cdr3_start - 1 : split - 1]
        fwr4 = seq[split - 1 : _j_query_end(j_hit, len(seq))]
    elif cdr3_start is not None:
        cdr3 = seq[cdr3_start - 1 : qr.v_hits[0].qend]

    return {
        "fwr1": fwr1,
        "cdr1": cdr1,
        "fwr2": fwr2,
        "cdr2": cdr2,
        "fwr3": fwr3,
        "cdr3": cdr3,
        "fwr4": fwr4,
    }


# ── Domain builder ────────────────────────────────────────────────────────────


# A database sequence id: the species key, then the allele from its locus on.
# Split at the locus rather than at the second underscore, so a species key of
# one word (Chondrichthyes) or three (Mus_musculus_castaneus) parses too.
_SPECIES_GENE = re.compile(r"^(.+?)_((?:IG[HKL]|TR[ABGD])[VDJC].*)$")


def _parse_species_gene(prefixed: str) -> tuple[str, str]:
    """'Homo_sapiens_IGHV1-1*01' → ('Homo sapiens', 'IGHV1-1*01')."""
    m = _SPECIES_GENE.match(prefixed)
    if m:
        return key_to_label(m.group(1)), m.group(2)
    parts = prefixed.split("_", 2)
    if len(parts) == 3:
        return f"{parts[0]} {parts[1]}", parts[2]
    return "", prefixed


def _count_mismatches(query: str, germline: str, gaps: str = "-") -> int:
    """Aligned positions where both sides carry a residue and they differ."""
    return sum(1 for a, b in zip(query, germline) if a != b and a not in gaps and b not in gaps)


def _make_germline_hit(hit: _Hit) -> GermlineHit:
    species, gene = _parse_species_gene(hit.sseqid)
    return GermlineHit(species, gene, hit.pident / 100.0, [(species, gene)])


def _set_region_lens(
    germlines: GermlinesDict, n_aa: int, v_end: int | None, j_start: int | None
) -> None:
    """Record ``v_region_len`` / ``j_region_len`` from IgBLAST's V alignment
    end and J alignment start, as residue offsets into the domain's ``n_aa``
    region residues (the V region is ``[:v_end]``, the J region
    ``[j_start:]``)."""
    if "v_gene" in germlines and v_end is not None:
        germlines["v_region_len"] = min(max(v_end, 0), n_aa)
    if "j_gene" in germlines and j_start is not None:
        germlines["j_region_len"] = n_aa - min(max(j_start, 0), n_aa)


def _query_result_to_domain(seq: str, qr: _QueryResult) -> DomainResult | None:
    if not qr.v_hits:
        return None

    v_hit = qr.v_hits[0]
    j_hit = qr.j_hits[0] if qr.j_hits else None
    species, v_gene_name = _parse_species_gene(v_hit.sseqid)

    # Locus from V gene name prefix (IGHV → IGH → H)
    locus_match = _GENE_PREFIX.match(v_gene_name)
    locus = locus_match.group(1) if locus_match else ""
    chain_type = LOCUS_TO_CHAIN.get(locus, "H")
    if j_hit is not None:
        chain_type = _tra_or_trd(chain_type, _parse_species_gene(j_hit.sseqid)[1])

    germlines: GermlinesDict = {
        "v_gene": _make_germline_hit(v_hit),
        "v_aa_mismatch": _count_mismatches(v_hit.qseq, v_hit.sseq),
    }
    if j_hit:
        germlines["j_gene"] = _make_germline_hit(j_hit)
        germlines["j_aa_mismatch"] = _count_mismatches(j_hit.qseq, j_hit.sseq)

    fwr4_start = _fwr4_start_in_query(j_hit) if j_hit else None
    regions = _extract_regions(seq, qr, fwr4_start)
    germlines["_igblast_regions"] = regions
    if qr.region_coords:
        # The regions run contiguously from the first one IgBLAST reports.
        first = min(f for f, _ in qr.region_coords.values())
        _set_region_lens(
            germlines,
            sum(map(len, regions.values())),
            v_hit.qend - first + 1,
            j_hit.qstart - first if j_hit else None,
        )
    start = v_hit.qstart - 1  # 0-based
    end = (_j_query_end(j_hit, len(seq)) if j_hit else v_hit.qend) - 1
    # Read off the domain, not the regions: when the V alignment ends before
    # Cys 104, IgBLAST reports no CDR3, so the regions stop at FWR3 while
    # the domain runs on to the end of the J alignment.
    domain_aa = seq[start : end + 1]
    # igblastp sees no nucleotides, so productivity is unknown, not false
    # (DomainResult.productive still makes a stop codon unproductive).
    germlines["_igblast_productive"] = None
    # Past a domain that stops before FWR4, the residues are what should have
    # been the rest of the V(D)J (a read frameshifted before J), so a stop
    # there counts, as on the numbered backends. igblastp finds one domain per
    # query, so they run to the end of the read.
    germlines["_igblast_stop_codon"] = "*" in domain_aa or (
        fwr4_start is None and "*" in seq[end + 1 :]
    )
    germlines["_igblast_contains_x"] = "X" in domain_aa
    # The junction runs from FWR3's last residue (Cys 104) to the J motif's
    # first (Trp/Phe 118); without the motif FWR4's start is a guess, so
    # there is none, as on the numbered backends.
    anchored = fwr4_start is not None and bool(regions["fwr3"] and regions["cdr3"])
    germlines["_igblast_junction_aa"] = (
        regions["fwr3"][-1] + regions["cdr3"] + regions["fwr4"][0] if anchored else None
    )
    # Complete from FWR1's first residue (the query has a residue for each
    # germline one before the V alignment's start, which BLAST may trim on a
    # mismatch) to FWR4, placed at the J motif. The V alignment must also
    # start within _MAX_V_TRIM residues of the germline's first: the residues
    # before it are not checked, so a tag in front of a truncated FWR1 would
    # otherwise stand in for the missing residues. The FWR4 region must be
    # there too: with no CDR3 placed (a V alignment ending before Cys 104)
    # the regions stop at FWR3, and a domain reported complete would have no
    # CDR3, FWR4 or junction.
    germlines["_igblast_complete_vdj"] = (
        v_hit.qstart >= v_hit.sstart
        and v_hit.sstart <= _MAX_V_TRIM + 1
        and fwr4_start is not None
        and bool(regions["fwr4"])
    )
    germlines["_igblast_v_germline_start"] = v_hit.sstart
    germlines["_igblast_v_germline_end"] = v_hit.send
    if j_hit:
        germlines["_igblast_j_germline_start"] = j_hit.sstart
        germlines["_igblast_j_germline_end"] = j_hit.send + end + 1 - j_hit.qend

    return DomainResult(
        numbering=_CompactNumbering.from_pairs([]),
        start=start,
        end=end,
        chain_type=chain_type,
        species=species,
        scheme="imgt",
        evalue=v_hit.evalue,
        bitscore=v_hit.bitscore,
        top_score=0.0,
        germlines=germlines,
    )


# ── Shared runner plumbing ────────────────────────────────────────────────────


# Rebuilds the installed database from the lockfile every build installs
# beside it. `gracer db export-lock` first would overwrite any
# ./gracer-build.lock.yml without asking.
_REBUILD = (
    f"gracer db build --build-config {shlex.quote(str(DB_DIR / 'gracer-build.lock.yml'))} --force"
)


def _rebuild_hint() -> str:
    """How to rebuild the installed database with its IgBLAST databases: from
    its lockfile when it has one. Without one (no database yet, or one built
    before lockfiles) the lockfile the hint named did not exist."""
    if (DB_DIR / "gracer-build.lock.yml").is_file():
        return f"rebuild the same database: '{_REBUILD}'"
    return (
        "rebuild the database, naming everything it should hold (for example "
        "'gracer db build --preset antibody --force')"
    )


def _missing_db_hint(nucleotide: bool) -> str:
    """What to do about a missing BLAST database. Installing makeblastdb was
    suggested even when it was on PATH, or when the germlines were protein
    only, which no igblastn database can be built from."""
    if nucleotide:
        try:
            with open(GERMLINE_JSON, encoding="utf-8") as fh:
                has_nt = '"V_nt"' in fh.read()
        except OSError:
            has_nt = True
        if not has_nt:
            return (
                "This database's germlines are protein sequences only (from custom "
                "FASTA), so no igblastn database can be built from them: use "
                "--backend igblastp, or add nucleotide germlines and rebuild."
            )
    if _ncbi.find_tool("makeblastdb"):
        return (
            f"makeblastdb is on PATH, so a build would make them; {_rebuild_hint()}. "
            "If the build then warns that the IgBLAST database build failed, that "
            "says why."
        )
    return f"Put makeblastdb (NCBI BLAST+) on PATH and {_rebuild_hint()}."


def _check_available(tool: str) -> str:
    """The absolute path of *tool* (igblastp / igblastn) on PATH; GracerError
    if it is not there."""
    path = _ncbi.find_tool(tool)
    if not path:
        raise GracerError(
            f"{tool} not found in PATH. --backend {tool} needs NCBI IgBLAST and "
            "BLAST+ ('conda install bioconda::igblast==1.22.0 "
            "bioconda::blast==2.16.0'), then a database rebuild so it includes "
            f"the IgBLAST databases; {_rebuild_hint()}."
        )
    return path


# The BLAST databases are refused while a build is swapping them in, or after
# one died doing so: they may come from two builds. A missing one gets its own
# message from the caller, which names the backend.
def _igblast_db_dir() -> Path:
    require_database(DB_DIR)
    return IGBLAST_DB_DIR


def _igblast_nt_db_dir() -> Path:
    require_database(DB_DIR)
    return IGBLAST_NT_DB_DIR


def _organism(species: list[str] | None) -> str:
    """IgBLAST ``-organism`` for the first species it knows; human otherwise.

    Only species IgBLAST ships ``internal_data`` for belong in the map: any
    other ``-organism`` value (pig, say) makes igblastp/igblastn exit with
    "Germline annotation database ... could not be found"."""
    for sp in species or []:
        if sp in _SPECIES_TO_IGBLAST_ORG:
            return _SPECIES_TO_IGBLAST_ORG[sp]
    return "human"


@contextmanager
def _temp_fasta(seqs: list[tuple[str, str]], suffix: str) -> Iterator[Path]:
    """*seqs* written to a temporary FASTA, deleted on exit."""
    fh = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False)
    path = Path(fh.name)
    try:
        with fh:
            for seq_id, seq in seqs:
                fh.write(f">{seq_id}\n{seq}\n")
        yield path
    finally:
        path.unlink(missing_ok=True)


@contextmanager
def _species_seqidlists(
    db_dir: Path, segments: tuple[str, ...], species: list[str] | None
) -> Iterator[dict[str, Path]]:
    """Per segment, a seqid list of ``species``' germlines in ``db_dir``, for
    IgBLAST's ``-germline_db_<segment>_seqidlist``; deleted on exit.

    The databases hold every species of the build. Searched whole, they cost
    ~40% more time on human heavy chains (1,482 V genes against 763), lost the
    V call of the ~0.2% whose best V was another species' allele (the species
    filter then dropped them), and took D and J from any species: igblastn
    gave a shark, ray, mouse or alpaca D to 35% of human reads, and igblastp a
    non-human J to 14%. A segment gets no list when no species is asked for,
    or none of its V germlines are from one (the V filter afterwards then
    leaves no call). A D or J segment with none of the species' germlines gets
    a list of one id no database holds, named ``<segment>_none``, so the search
    gives no call rather than another species' (the filter reads V only);
    that one needs ``blastdb_aliastool``, as IgBLAST reads it only in binary
    form. Other lists are converted to binary when the tool is on PATH, and
    IgBLAST also reads them as text.
    """
    if not species:
        yield {}
        return
    wanted = set(species)
    aliastool = _ncbi.find_tool("blastdb_aliastool")
    with tempfile.TemporaryDirectory(prefix="gracer_seqids_") as tmp:
        lists: dict[str, Path] = {}
        for segment in segments:
            fasta = db_dir / f"{segment}.fasta"
            if not fasta.is_file():
                continue
            with open(fasta) as fh:
                ids = [
                    line[1:].split()[0]
                    for line in fh
                    if line.startswith(">")
                    and _parse_species_gene(line[1:].split()[0])[0] in wanted
                ]
            if not ids:
                if segment == "V":
                    continue  # the V filter after the search drops such hits
                # No germline of the species for this segment: searched whole,
                # it gave a D or J call from another species, which the V-only
                # filter afterwards kept. A list of one id no database holds
                # gives none; IgBLAST refuses an empty list, and reads this one
                # only in binary form. The "_none" name tells callers.
                ids = ["gracer_no_germline_of_the_species"]
                text = Path(tmp) / f"{segment}_none.txt"
                text.write_text(ids[0] + "\n")
                binary = text.with_suffix(".bsl")
                if aliastool:
                    done = _ncbi.run([aliastool, "-seqid_file_in", text, "-seqid_file_out", binary])
                    if done.returncode == 0 and binary.is_file():
                        lists[segment] = binary
                continue
            text = Path(tmp) / f"{segment}.txt"
            text.write_text("\n".join(ids) + "\n")
            lists[segment] = text
            if aliastool:
                binary = Path(tmp) / f"{segment}.bsl"
                done = _ncbi.run([aliastool, "-seqid_file_in", text, "-seqid_file_out", binary])
                if done.returncode == 0 and binary.is_file():
                    lists[segment] = binary
        yield lists


def _species_alias_db(db: Path, seqidlist: Path | None) -> Path | None:
    """A protein alias database of ``db`` holding only the ids in
    ``seqidlist``, written beside the list; None when there is no list or
    ``blastdb_aliastool`` cannot make one. igblastp searches J as a plain
    ``-db``, which takes no seqid list."""
    aliastool = _ncbi.find_tool("blastdb_aliastool")
    if seqidlist is None or aliastool is None or seqidlist.suffix != ".bsl":
        return None
    alias = seqidlist.with_name(f"{db.name}_species")
    # Run beside the list, naming it bare, so the alias records it relative
    # to itself. Given a path, it recorded that path, which BLAST splits at a
    # space: under a TMPDIR with one, no alias was made and J went
    # unrestricted.
    done = _ncbi.run(
        [
            aliastool,
            "-db",
            db,
            "-dbtype",
            "prot",
            "-seqidlist",
            seqidlist.name,
            "-out",
            alias.name,
            "-title",
            alias.name,
        ],
        cwd=seqidlist.parent,
    )
    return alias if done.returncode == 0 and alias.with_suffix(".pal").is_file() else None


@functools.lru_cache(maxsize=8)
def _v_chains(v_fasta: Path, mtime_ns: int) -> frozenset[tuple[str, str]]:
    """(species, chain type) of every V germline in an IgBLAST database's
    ``V.fasta``. Cached per file and modification time: a stream calls the
    runner once a batch."""
    found: set[tuple[str, str]] = set()
    with open(v_fasta) as fh:
        for line in fh:
            if line.startswith(">"):
                species, gene = _parse_species_gene(line[1:].split()[0])
                chain = LOCUS_TO_CHAIN.get(gene[:3])
                if chain is not None:
                    found.add((species, chain))
    return frozenset(found)


def _db_chains(db_dir: Path, species: list[str] | None) -> frozenset[str] | None:
    """The chain types ``db_dir``'s V germlines cover, those of ``species``
    only when given; None when the database has no ``V.fasta`` to read."""
    v_fasta = db_dir / "V.fasta"
    if not v_fasta.is_file():
        return None
    pairs = _v_chains(v_fasta, v_fasta.stat().st_mtime_ns)
    wanted = set(species) if species else None
    return frozenset(c for sp, c in pairs if wanted is None or sp in wanted)


# Each IgBLAST process runs one thread (see _fan_out). Said explicitly: left to
# its default, igblastp 1.22.0 now and then aborted (SIGABRT/SIGTRAP) when
# several ran at once, in 2 of 40 three-chunk runs against 0 of 40 with it.
_ONE_THREAD = ("-num_threads", "1")

# IgBLAST's V and J alignments are local, so a mismatch in the first or last
# codons (somatic mutation, a missing allele) ends them short, and the domain,
# which runs from V start to J end, loses those residues. Extending them to the
# germline's ends keeps them: on 1,600 productive 10x contigs (vdj_v1_hs_pbmc3)
# FR1 or FR4 lost residues on 1-4% per locus without, none with, and calls,
# CDRs and junctions did not change. igblastp takes the V flag only: its J is a
# plain BLAST hit, extended by _j_query_end instead.
_EXTEND_V_START = "-extend_align5end"
_EXTEND_J_END = "-extend_align3end"


def _fan_out(
    sequences: list[tuple[str, str]],
    ncpu: int,
    suffix: str,
    restrict: frozenset[str] | set[str] | None,
    run_once: Callable[[Path, str], dict[str, _R]],
    max_length: int = MAX_RESIDUES,
    available: frozenset[str] | None = None,
) -> tuple[dict[str, _R], dict[str, _R]]:
    """The (Ig, TCR) results of *run_once* (a FASTA path and an IgBLAST
    seqtype) over ncpu chunks of *sequences*, each chunk written once as a
    temporary *suffix* FASTA. A seqtype whose chains *restrict* excludes is
    not run, since its results would only be filtered out; nor is one whose
    chains the database (or the species asked for) has no V germline of, in
    *available* (None: assume both). An antibody-only database thus runs the
    Ig pass alone, where the TCR pass had cost as much again: igblastn on
    20k 10x reads took 79.6 s with both, 44.5 s with Ig only.

    Only sequences :func:`~gracer.numbering.is_alignable` passes (up to
    *max_length* letters, nothing else) are written, so none gets no result:
    a newline and '>' in a tabular cell would otherwise add a query of its
    own. A result for a query the chunk did not hold is an error.

    Each chunk runs single-threaded IgBLAST subprocesses (``_ONE_THREAD``);
    ``-num_threads`` scales poorly (igblastp 1.22.0: 2.2× on 10 threads),
    while ncpu concurrent single-threaded processes scale near-linearly. The
    threads here only wait on subprocesses, so the GIL is not a bottleneck.
    """
    wanted = frozenset(restrict) if restrict else IG_CHAINS | TCR_CHAINS
    if available is not None:
        wanted &= available
    run_ig = bool(wanted & IG_CHAINS)
    run_tcr = bool(wanted & TCR_CHAINS)

    def run_chunk(chunk: list[tuple[str, str]]) -> tuple[dict[str, _R], dict[str, _R]]:
        with _temp_fasta(chunk, suffix) as fasta:
            parts = (
                run_once(fasta, "Ig") if run_ig else {},
                run_once(fasta, "TCR") if run_tcr else {},
            )
        names = {name for name, _ in chunk}
        for part in parts:
            unknown = part.keys() - names
            if unknown:
                raise GracerError(f"IgBLAST reported unknown queries: {sorted(unknown)[:5]!r}.")
        return parts

    sequences = [(name, seq) for name, seq in sequences if is_alignable(seq, max_length)]
    ig: dict[str, _R] = {}
    tcr: dict[str, _R] = {}
    if sequences:
        for ig_part, tcr_part in map_chunks(run_chunk, sequences, ncpu):
            ig.update(ig_part)
            tcr.update(tcr_part)
    return ig, tcr


def _receptor(gene: str) -> str | None:
    """The receptor of a gene named in IMGT's scheme, "Ig" (IGHV1-2*01) or
    "TCR" (TRAV12-2*01); None for any other name (a custom FASTA's)."""
    m = _GENE_PREFIX.match(gene)
    if m is None:
        return None
    return "Ig" if m.group(1).startswith("IG") else "TCR"


def _tra_or_trd(chain_type: str, j_gene: str) -> str:
    """*chain_type*, except that a TRA or TRD read takes the locus of its J
    (TRAJ or TRDJ). The two loci share V genes (TRAVx/DVy), and IgBLAST names
    the locus from the V call, so a TRD read on a shared V came back TRA; the
    numbered backends decide the same way (germline.j_locus)."""
    if chain_type not in ("A", "D"):
        return chain_type
    m = _GENE_PREFIX.match(j_gene)
    if m is None or m.group(1) not in ("TRA", "TRD"):
        return chain_type
    return LOCUS_TO_CHAIN[m.group(1)]


def _merge_ig_tcr(
    ig: dict[str, _R],
    tcr: dict[str, _R],
    has_v: Callable[[_R], bool],
    v_identity: Callable[[_R], float],
    v_gene: Callable[[_R], str],
) -> dict[str, _R]:
    """Per sequence, the Ig or TCR result with the higher V identity; Ig wins
    ties. Results without a V hit are dropped, and so are results whose V gene
    belongs to the other receptor: both passes search the same V database, so
    a TCR read ties on V in the Ig pass, whose J and D searches then draw on
    IG genes alone (a TRAJ read came back IGKJ, or with no J)."""

    def keep(r: _R, seqtype: str) -> bool:
        return has_v(r) and _receptor(v_gene(r)) in (seqtype, None)

    merged = {seq_id: r for seq_id, r in ig.items() if keep(r, "Ig")}
    for seq_id, r in tcr.items():
        if not keep(r, "TCR"):
            continue
        existing = merged.get(seq_id)
        if existing is None or v_identity(r) > v_identity(existing):
            merged[seq_id] = r
    return merged


def _sequence_result(
    sequence: str, domain: DomainResult | None, nucleotide: bool = False
) -> SequenceResult:
    return SequenceResult(
        sequence=sequence,
        domains=[domain] if domain is not None else [],
        top_score=0.0,
        hit_table=[],
        nucleotide=nucleotide,
    )


# ── igblastp runner ───────────────────────────────────────────────────────────


def _run_igblastp_once(
    fasta_path: Path,
    db_dir: Path,
    seqtype: str,
    organism: str,
    seqidlists: dict[str, Path] | None = None,
    species_j_db: Path | None = None,
) -> dict[str, _QueryResult]:
    """Run igblastp for one seqtype, single-threaded (see :func:`_fan_out`).
    Returns {sequence_id → _QueryResult}."""
    v_db = db_dir / "V"
    j_db = db_dir / "J"

    # Paths stay Path: _ncbi.run makes them absolute before leaving the cwd.
    cmd: list[str | Path] = [
        _check_available("igblastp"),
        "-query",
        fasta_path,
        "-germline_db_V",
        v_db,
        "-organism",
        organism,
        "-ig_seqtype",
        seqtype,
        "-domain_system",
        "imgt",
        "-outfmt",
        f"7 {_TABULAR_COLS}",
        "-num_alignments_V",
        "5",
        _EXTEND_V_START,
        *_ONE_THREAD,
    ]
    if seqidlists and "V" in seqidlists:
        cmd += ["-germline_db_V_seqidlist", seqidlists["V"]]
    # J searched as an auxiliary BLAST database because igblastp is V-only
    # by architectural design — J-gene assignment in IgBLAST relies on
    # nucleotide-level junction analysis (via the .aux file) that a protein
    # query has already lost.  Verified against igblastp 1.3.0–1.22.0: none
    # of those versions exposes -germline_db_J.  D genes are not searched
    # (see the module docstring).
    j_exists = j_db.with_suffix(".pdb").exists() or j_db.with_suffix(".pin").exists()
    # A species with no J germlines gets no J call, not one from another
    # species (an alias of none cannot be made, so the whole database was
    # searched).
    no_species_j = (seqidlists or {}).get("J", Path()).stem == "J_none"
    if j_exists and not no_species_j:
        # The requested species' J genes only, when an alias could be made.
        cmd += ["-db", species_j_db or j_db, "-num_alignments", "3"]

    result = _ncbi.run(cmd)
    if result.returncode != 0:
        raise GracerError(f"igblastp failed ({seqtype}):\n{result.stderr.strip()}")

    return _every_query(_parse_tabular(result.stdout), fasta_path, "igblastp", result.stderr)


def run_igblastp(
    sequences: list[tuple[str, str]],
    db_dir: Path | None = None,
    species: list[str] | None = None,
    restrict: frozenset[str] | set[str] | None = None,
    ncpu: int = 1,
) -> list[SequenceResult]:
    """Run igblastp on a list of (id, sequence) tuples.

    Runs once for Ig chains and once for TCR chains (each only when the
    database has V germlines of them; see :func:`_fan_out`), keeping the hit
    with the higher V identity per sequence.  Returns list[SequenceResult] in input order.

    Parallelism model: see :func:`_fan_out`. On 5k oas_heavy, ten single-threaded
    processes take 6.1 s vs 18.9 s for one process with -num_threads 10 (3.1×).
    """
    _check_available("igblastp")

    if db_dir is None:
        db_dir = _igblast_db_dir()

    if not (db_dir / "V.pin").exists() and not (db_dir / "V.pdb").exists():
        raise GracerError(
            f"IgBLAST databases not found in {db_dir}. {_missing_db_hint(nucleotide=False)}"
        )

    organism = _organism(species)
    with _species_seqidlists(db_dir, ("V", "J"), species) as seqidlists:
        species_j_db = _species_alias_db(db_dir / "J", seqidlists.get("J"))
        ig_qrs, tcr_qrs = _fan_out(
            sequences,
            ncpu,
            ".faa",
            restrict,
            lambda fasta, seqtype: _run_igblastp_once(
                fasta, db_dir, seqtype, organism, seqidlists, species_j_db
            ),
            available=_db_chains(db_dir, species),
        )
    merged = _merge_ig_tcr(
        ig_qrs,
        tcr_qrs,
        has_v=lambda qr: bool(qr.v_hits),
        v_identity=lambda qr: qr.v_hits[0].pident,
        v_gene=lambda qr: _parse_species_gene(qr.v_hits[0].sseqid)[1],
    )

    def _chain(qr: _QueryResult) -> str:
        _, gene = _parse_species_gene(qr.v_hits[0].sseqid)
        lm = _GENE_PREFIX.match(gene)
        chain = LOCUS_TO_CHAIN.get(lm.group(1) if lm else "", "")
        if not qr.j_hits:
            return chain
        return _tra_or_trd(chain, _parse_species_gene(qr.j_hits[0].sseqid)[1])

    if restrict:
        merged = {k: qr for k, qr in merged.items() if _chain(qr) in restrict}
    if species:
        # Exact species match: a prefix test would let 'Mus musculus' take
        # Mus_musculus_castaneus hits too.
        wanted = set(species)
        merged = {
            k: qr
            for k, qr in merged.items()
            if _parse_species_gene(qr.v_hits[0].sseqid)[0] in wanted
        }

    results: list[SequenceResult] = []
    for seq_id, seq in sequences:
        qr = merged.get(seq_id)
        results.append(_sequence_result(seq, _query_result_to_domain(seq, qr) if qr else None))
    return results


# ── igblastn runner (nucleotide) ──────────────────────────────────────────────


def _run_igblastn_once(
    fasta_path: Path,
    db_dir: Path,
    seqtype: str,
    organism: str,
    seqidlists: dict[str, Path] | None = None,
) -> dict[str, dict[str, str]]:
    """Run igblastn for one seqtype, single-threaded (see :func:`_fan_out`).
    Returns {sequence_id → AIRR row dict}."""
    v_db = db_dir / "V"
    j_db = db_dir / "J"
    d_db = db_dir / "D"
    aux = db_dir / "auxiliary.txt"

    # Paths stay Path: _ncbi.run makes them absolute before leaving the cwd.
    cmd: list[str | Path] = [
        _check_available("igblastn"),
        "-query",
        fasta_path,
        "-germline_db_V",
        v_db,
        "-germline_db_J",
        j_db,
        "-organism",
        organism,
        "-ig_seqtype",
        seqtype,
        "-outfmt",
        "19",
        "-num_alignments_V",
        "5",
        "-num_alignments_J",
        "3",
        _EXTEND_V_START,
        _EXTEND_J_END,
        *_ONE_THREAD,
    ]
    searched = ["V", "J"]
    if d_db.with_suffix(".ndb").exists() or d_db.with_suffix(".nin").exists():
        cmd += ["-germline_db_D", d_db, "-num_alignments_D", "3"]
        searched.append("D")
    else:
        # No D genes in this build (light chains, TRA/TRG, a V/J custom
        # FASTA). Without -germline_db_D igblastn falls back to human_gl_D and
        # exits, so the J database stands in, searched for no alignments.
        cmd += ["-germline_db_D", j_db, "-num_alignments_D", "0"]
    for segment in searched:
        if seqidlists and segment in seqidlists:
            cmd += [f"-germline_db_{segment}_seqidlist", seqidlists[segment]]
    if aux.is_file():
        cmd += ["-auxiliary_data", aux]
    # FWR1-FWR3 from GRACER's IMGT gapping of each V, not from the closest V
    # of IgBLAST's own -organism (human for any species it does not ship).
    internal_data = db_dir / IGBLAST_NT_INTERNAL_DATA
    if internal_data.is_file():
        cmd += ["-custom_internal_data", internal_data]

    result = _ncbi.run(cmd)
    if result.returncode != 0:
        raise GracerError(f"igblastn failed ({seqtype}):\n{result.stderr.strip()}")

    rows: dict[str, dict[str, str]] = {}
    lines = result.stdout.splitlines() or [""]
    header = lines[0].split("\t")
    for line in lines[1:]:
        fields = line.split("\t")
        row = dict(zip(header, fields))
        seq_id = row.get("sequence_id", "")
        if seq_id:
            if seq_id in rows:
                raise GracerError(f"igblastn reported query {seq_id!r} twice.")
            rows[seq_id] = row
    return _every_query(rows, fasta_path, "igblastn", result.stderr)


def _every_query(results: dict[str, _R], fasta_path: Path, tool: str, stderr: str) -> dict[str, _R]:
    """*results*, checked to cover every query in *fasta_path*.

    igblastp and igblastn report each query, hit or not, but a worker thread
    that throws (``CEXCEPTION`` on stderr) drops its batch and the tool still
    exits 0, so a short result is a failure, not a set of queries without hits."""
    with open(fasta_path) as fh:
        expected = sum(1 for line in fh if line.startswith(">"))
    if len(results) != expected:
        raise GracerError(
            f"{tool} reported {len(results)} of {expected} queries:\n{stderr.strip()}"
        )
    return results


def _str_field(val: str) -> str | None:
    s = str(val).strip()
    return s if s and s not in ("nan", "N/A") else None


def _int_field(val: str) -> int | None:
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _float_field(val: str) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return math.nan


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


def _igblastn_chain(row: dict[str, str]) -> str:
    """The chain of an igblastn AIRR row: its locus, TRA/TRD by the J call
    (see _tra_or_trd); "" for a locus gracer does not know."""
    chain = LOCUS_TO_CHAIN.get(_str_field(row.get("locus", "")) or "", "")
    j_call = _str_field(row.get("j_call", "")) or ""
    return _tra_or_trd(chain, _parse_species_gene(j_call.split(",")[0])[1])


# IgBLAST's AIRR coordinates and N/P lengths that igblastn passes through as
# they are, beside the ones it also reads (v_sequence_start etc.). Change-O's
# DefineClones and CreateGermlines need them.
_AIRR_COORDINATES = (
    "v_sequence_end",
    "np1_length",
    "d_sequence_start",
    "d_sequence_end",
    "d_germline_start",
    "d_germline_end",
    "np2_length",
    "j_sequence_start",
)


def _airr_row_to_domain(row: dict[str, str]) -> DomainResult | None:
    """Convert one igblastn AIRR TSV row to a DomainResult."""
    v_gene = _parse_gene_call(row.get("v_call", ""), row.get("v_identity", ""))
    if v_gene is None:
        return None

    chain_type = _igblastn_chain(row) or "H"

    j_gene = _parse_gene_call(row.get("j_call", ""), row.get("j_identity", ""))
    d_gene = _parse_gene_call(row.get("d_call", ""), row.get("d_identity", ""))

    v_seq_start = _int_field(row.get("v_sequence_start", ""))
    j_seq_end = _int_field(row.get("j_sequence_end", ""))
    start = (v_seq_start - 1) if v_seq_start is not None else None
    end = (j_seq_end - 1) if j_seq_end is not None else None

    v_germ_start = _int_field(row.get("v_germline_start", ""))
    v_germ_end = _int_field(row.get("v_germline_end", ""))
    j_germ_start = _int_field(row.get("j_germline_start", ""))
    j_germ_end = _int_field(row.get("j_germline_end", ""))

    def _region(key: str) -> str:
        return _str_field(row.get(f"{key}_aa", row.get(key, ""))) or ""

    regions = {r: _region(r) for r in REGION_LABELS}
    aa = "".join(regions.values())

    def _mismatches(q_key: str, g_key: str) -> int:
        return _count_mismatches(row.get(q_key, ""), row.get(g_key, ""), gaps=".-")

    germlines: GermlinesDict = {
        "v_gene": v_gene,
        "v_aa_mismatch": _mismatches("v_sequence_alignment_aa", "v_germline_alignment_aa"),
    }
    if j_gene:
        germlines["j_gene"] = j_gene
        germlines["j_aa_mismatch"] = _mismatches(
            "j_sequence_alignment_aa", "j_germline_alignment_aa"
        )
    if d_gene:
        germlines["d_gene"] = d_gene

    germlines["_igblast_regions"] = regions
    # The regions are the in-frame translation from the first one present;
    # V keeps the codons it fully covers, J those it fully covers, and a
    # codon split between a gene and N additions goes to d_region.
    first = next((r for r in regions if regions[r]), None)
    origin = _int_field(row.get(f"{first}_start", "")) if first else None
    if origin is not None:
        v_seq_end = _int_field(row.get("v_sequence_end", ""))
        j_seq_start = _int_field(row.get("j_sequence_start", ""))
        _set_region_lens(
            germlines,
            len(aa),
            (v_seq_end - origin + 1) // 3 if v_seq_end is not None else None,
            -((origin - j_seq_start) // 3) if j_seq_start is not None else None,
        )
    germlines["_igblast_productive"] = _bool_field(row.get("productive", "F"))
    germlines["_igblast_stop_codon"] = _bool_field(row.get("stop_codon", "F"))
    # The regions, not sequence_aa, which runs on past J to the end of the read.
    germlines["_igblast_contains_x"] = "X" in aa
    germlines["_igblast_junction_aa"] = _str_field(row.get("junction_aa", ""))
    germlines["_igblast_complete_vdj"] = _bool_field(row.get("complete_vdj", "F"))
    germlines["_igblast_v_germline_start"] = v_germ_start
    germlines["_igblast_v_germline_end"] = v_germ_end
    germlines["_igblast_j_germline_start"] = j_germ_start
    germlines["_igblast_j_germline_end"] = j_germ_end
    germlines["_igblast_nucleotide"] = True
    germlines["_igblast_sequence"] = _str_field(row.get("sequence", ""))
    germlines["_igblast_sequence_aa"] = _str_field(row.get("sequence_aa", ""))
    germlines["_igblast_rev_comp"] = _bool_field(row.get("rev_comp", "F"))
    germlines["_igblast_junction"] = _str_field(row.get("junction", ""))
    germlines["_igblast_sequence_alignment"] = _str_field(row.get("sequence_alignment", ""))
    germlines["_igblast_germline_alignment"] = _str_field(row.get("germline_alignment", ""))
    germlines["_igblast_v_cigar"] = _str_field(row.get("v_cigar", ""))
    germlines["_igblast_d_cigar"] = _str_field(row.get("d_cigar", ""))
    germlines["_igblast_j_cigar"] = _str_field(row.get("j_cigar", ""))
    germlines["_igblast_airr"] = {
        **{key: _int_field(row.get(key, "")) for key in _AIRR_COORDINATES},
        **{key: _str_field(row.get(key, "")) for key in ("np1", "np2")},
    }
    # IgBLAST's AIRR v_score / v_support: the V alignment's bit score and e-value.
    bitscore = _float_field(row.get("v_score", ""))

    return DomainResult(
        numbering=_CompactNumbering.from_pairs([]),
        start=start,
        end=end,
        chain_type=chain_type,
        species=v_gene.species,
        scheme="imgt",
        evalue=_float_field(row.get("v_support", "")),
        bitscore=bitscore,
        top_score=bitscore,
        germlines=germlines,
    )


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

    Parallelism model: see :func:`_fan_out`. igblastn's -num_threads 10 scales
    ~5.5×; running ncpu single-threaded processes over ncpu chunks recovers a
    further ~27% (13.94 s → 10.19 s on 5k oas_heavy).
    """
    _check_available("igblastn")

    if db_dir is None:
        db_dir = _igblast_nt_db_dir()

    if not (db_dir / "V.nin").exists() and not (db_dir / "V.ndb").exists():
        raise GracerError(
            f"IgBLAST nucleotide databases not found in {db_dir}. "
            f"{_missing_db_hint(nucleotide=True)}"
        )

    organism = _organism(species)

    def _identity(row: dict[str, str]) -> float:
        try:
            return float(row.get("v_identity", 0))
        except (ValueError, TypeError):
            return 0.0

    with _species_seqidlists(db_dir, ("V", "D", "J"), species) as seqidlists:
        ig_rows, tcr_rows = _fan_out(
            sequences,
            ncpu,
            ".fna",
            restrict,
            lambda fasta, seqtype: _run_igblastn_once(fasta, db_dir, seqtype, organism, seqidlists),
            max_length=MAX_NUCLEOTIDES,
            available=_db_chains(db_dir, species),
        )
    merged = _merge_ig_tcr(
        ig_rows,
        tcr_rows,
        has_v=lambda row: bool(row.get("v_call", "").strip()),
        v_identity=_identity,
        v_gene=lambda row: _parse_species_gene(row.get("v_call", "").split(",")[0])[1],
    )

    if restrict:
        merged = {k: row for k, row in merged.items() if _igblastn_chain(row) in restrict}
    if species:
        wanted = set(species)
        merged = {
            k: row
            for k, row in merged.items()
            if _parse_species_gene(row.get("v_call", "").split(",")[0])[0] in wanted
        }

    results: list[SequenceResult] = []
    for seq_id, nt_seq in sequences:
        row = merged.get(seq_id)
        domain = None
        if row is not None:
            domain = _airr_row_to_domain(row)
        results.append(_sequence_result(nt_seq, domain, nucleotide=True))
    return results
