"""IMGT germline FASTA conventions shared by the fetchers, the custom FASTA
reader and alignment formatting: the header field layout, the allele-prefix
and region vocabularies, the J motif that marks IMGT 118, and the header
gracer writes for every record."""

import re
from collections.abc import Mapping

# The J motif whose first residue is IMGT 118, in the order to try them: the
# canonical W/F-G-x-G, then the W/F-x-x-G some J genes carry instead (human
# TRGJP1 FAEG), then any residue before G-x-G, for the shark J genes with no
# J-PHE/J-TRP (Orectolobus KGAG, Ginglymostoma CGDG) and human TRBJ2-7*02
# VGPG. Tried in order, so a later one can only place a J that no earlier one
# does. Shared by J gapping, the IgBLAST auxiliary file and igblastp regions,
# so the three agree on where FR4 starts.
J_118_MOTIFS = (re.compile(r"[FW]G.G"), re.compile(r"[FW]..G"), re.compile(r"[A-Z]G.G"))

# The characters a gapped germline amino-acid sequence may carry: the 20 amino
# acids and the IMGT gap '.'. alignments.formatting drops any record with
# another character, so the custom FASTA reader rejects them up front.
GERMLINE_AA_CHARS = frozenset("ACDEFGHIKLMNPQRSTVWY.")

# An allele name gracer will write into a call column (v_call, ...): a locus
# prefix, then letters, digits and * / . _ ( ) -. Every IMGT and OGRDB name
# fits (IGHV(II)-1-1*01, TRAV14/DV4*02, IGKV-YKPT_NZB-BlNJ, the D frames'
# IGHD1-1*01_rf2); a quote, comma, space, newline, '=' or Rich markup does
# not, so a name from a compromised source cannot become a spreadsheet
# formula, split a call list or inject a FASTA record.
_ALLELE_NAME = re.compile(r"(?:IG[HKL]|TR[ABGD])[A-Z0-9*/._()-]*\Z", re.IGNORECASE)


# Subdirectory of a build's fasta/ for the TRA V alleles a source writes only
# to gap a TRD set's TRAVx/DVy genes, when the build has TRD without TRA
# (regap.regap_nonconforming). Nothing builds a model or a reference from it.
TRA_CONTEXT_DIR = "tra_context"


def valid_allele_name(name: str) -> bool:
    return _ALLELE_NAME.match(name) is not None


# Pipe-separated fields of an IMGT reference FASTA header, in order.
IMGT_FIELDS = (
    "accession_number",
    "allele",
    "species",
    "functionality",
    "region",
    "start_and_end_positions_IMGT/LIGM-DB_accession_number",
    "number_of_nucleotides",
    "codon_start",
    "number_nucleotides_added_in_5'_compared_IMGT/LIGM-DB",
    "number_nucleotides_added_in_3'_compared_IMGT/LIGM-DB",
    "number_nucleotides_to_correct_sequencing_errors",
    "number_of_amino_acids",
    "number_of_characters",
    "partial",
    "reverse",
)

# IMGT allele prefix → (chain_type, gene_type) for the V, D and J genes the
# remote sources supply. Custom FASTA adds IGHC on top (see custom_fasta).
GENE_PREFIXES: dict[str, tuple[str, str]] = {
    "IGHV": ("H", "V"),
    "IGHJ": ("H", "J"),
    "IGHD": ("H", "D"),
    "IGKV": ("K", "V"),
    "IGKJ": ("K", "J"),
    "IGLV": ("L", "V"),
    "IGLJ": ("L", "J"),
    "TRAV": ("A", "V"),
    "TRAJ": ("A", "J"),
    "TRBV": ("B", "V"),
    "TRBJ": ("B", "J"),
    "TRBD": ("B", "D"),
    "TRGV": ("G", "V"),
    "TRGJ": ("G", "J"),
    "TRDV": ("D", "V"),
    "TRDJ": ("D", "J"),
    "TRDD": ("D", "D"),
}


def allele_loci(allele: str) -> list[tuple[str, str]]:
    """The (chain_type, gene_type) of each locus an IMGT allele rearranges
    in, from its prefix; [] for an unknown prefix. A TRAV gene IMGT names
    TRAVx/DVy (human TRAV14/DV4, mouse TRAV15-1/DV6-1, ...) rearranges with
    TRDJ as well as TRAJ, so it is a TRD V gene too."""
    locus = GENE_PREFIXES.get(allele[:4].upper())
    if locus is None:
        return []
    if locus == ("A", "V") and "/DV" in allele.split("*")[0].upper():
        return [locus, ("D", "V")]
    return [locus]


# IMGT region field → gene type, for the regions the remote sources supply.
REGION_GENE: dict[str, str] = {"V-REGION": "V", "J-REGION": "J", "D-REGION": "D"}


def make_header(
    source: str,
    allele: str,
    species_label: str,
    functional: str,
    region: str,
    partial: str = "",
) -> str:
    """The IMGT-shaped header gracer writes for every fetched record: only the
    fields alignments.formatting reads are filled, the rest left empty. *partial*
    is IMGT's own text for the field ("partial in 5'", ...)."""
    return f"{source}|{allele}|{species_label}|{functional}|{region}|||||||||{partial}|| | |"


def d_stops_excluded(sequence: str) -> bool:
    """Whether alignment formatting drops a D gene's amino-acid *sequence* for
    its stops ('X'): two or more, or one in a D with fewer than 4 other
    residues."""
    n_stops = sequence.count("X")
    return n_stops >= 2 or (n_stops == 1 and len(sequence) - 1 < 4)


# How exclude_partial treats IMGT's partial flag: keep every record, drop the
# ones partial at the 5' end (they lack the start of FWR1, which skews V
# identity and leaves nothing to fill FWR1 from), or drop every partial one.
# 3'-partial references only lack the end of FR3, and some sets are almost
# all 3'-partial (66 of 73 alpaca IGHV in GENE-DB 2026-09-14), so 5prime is
# the default. One that stops before IMGT 104 is still dropped from the HMM
# and the germline references, by formatting.format_v_genes, so it is never
# called.
PARTIAL_MODES = ("none", "5prime", "all")


def partial_excluded(partial: str, mode: str) -> bool:
    """Whether a record whose IMGT partial field reads *partial* is dropped
    under *mode* (one of PARTIAL_MODES)."""
    partial = partial.strip()
    if not partial or mode == "none":
        return False
    return mode == "all" or "5'" in partial


def excluded_by_filters(
    fields: Mapping[str, str], exclude_pseudogenes: bool, exclude_partial: str
) -> bool:
    """Whether the build filters drop a record with these IMGT header
    ``fields`` (see :data:`IMGT_FIELDS`); a missing functionality or partial
    field reads as empty. The one rule for amino-acid, nucleotide and custom
    FASTA records, so every germline section of a build keeps the same alleles.

    IMGT functionality: "F" = functional; "(F)" and "[F]" = functional with
    weaker germline evidence (cDNA-only, or potentially deleterious change),
    still functional; "P" = pseudogene, "ORF" = open reading frame. V-QUEST
    ships ~93% of Chondrichthyes IGHV as "(F)".

    An empty functionality is unknown, not non-functional, so
    ``exclude_pseudogenes`` keeps it: a user's own germline set without the
    field lost every record. Every GENE-DB, V-QUEST and OGRDB record carries
    one, so only custom FASTA reaches this.
    """
    functionality = fields.get("functionality", "").strip()
    if exclude_pseudogenes and functionality and functionality.strip("()[]") != "F":
        return True
    return partial_excluded(fields.get("partial", ""), exclude_partial)
