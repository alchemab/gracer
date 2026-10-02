"""IMGT germline FASTA conventions shared by the fetchers, the custom FASTA
reader and alignment formatting: the header field layout, the allele-prefix
and region vocabularies, and the header gracer writes for every record."""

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
    "IGHV": ("H", "V"), "IGHJ": ("H", "J"), "IGHD": ("H", "D"),
    "IGKV": ("K", "V"), "IGKJ": ("K", "J"),
    "IGLV": ("L", "V"), "IGLJ": ("L", "J"),
    "TRAV": ("A", "V"), "TRAJ": ("A", "J"),
    "TRBV": ("B", "V"), "TRBJ": ("B", "J"), "TRBD": ("B", "D"),
    "TRGV": ("G", "V"), "TRGJ": ("G", "J"),
    "TRDV": ("D", "V"), "TRDJ": ("D", "J"), "TRDD": ("D", "D"),
}

# IMGT region field → gene type, for the regions the remote sources supply.
REGION_GENE: dict[str, str] = {"V-REGION": "V", "J-REGION": "J", "D-REGION": "D"}


def make_header(source: str, allele: str, species_label: str, functional: str, region: str) -> str:
    """The IMGT-shaped header gracer writes for every fetched record: only the
    fields format_alignments reads are filled, the rest left empty."""
    return f"{source}|{allele}|{species_label}|{functional}|{region}||||||||||| | |"
