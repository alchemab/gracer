"""
Process user-supplied custom FASTA files (nucleotide or amino acid) and
distribute them into the per-species per-chain FASTA files expected by
format_alignments.py.

Headers must follow IMGT format:
    ACCESSION|ALLELE|SPECIES|FUNCTIONALITY|REGION|...(10 fields)|partial|...

NT sequences are translated codon-by-codon; IMGT gap characters (.) in
V-REGION sequences are preserved in the AA output.
"""

from pathlib import Path

from Bio import SeqIO
from Bio.Data import CodonTable

from . import label_to_key

_bt = CodonTable.unambiguous_dna_by_id[1]
_CODON_TABLE = {**_bt.forward_table, **{c: "*" for c in _bt.stop_codons}}

_ALLELE_CHAIN: dict[str, str] = {
    "IGHV": "H", "IGHJ": "H", "IGHD": "H", "IGHC": "H",
    "IGKV": "K", "IGKJ": "K",
    "IGLV": "L", "IGLJ": "L",
    "TRAV": "A", "TRAJ": "A",
    "TRBV": "B", "TRBJ": "B", "TRBD": "B",
    "TRGV": "G", "TRGJ": "G",
    "TRDV": "D", "TRDJ": "D", "TRDD": "D",
}

_REGION_GENE: dict[str, str] = {
    "V-REGION": "V",
    "J-REGION": "J",
    "D-REGION": "D",
    "C-REGION": "C",
}

_IMGT_FIELDS = [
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
]


def _infer_chain(allele: str) -> str | None:
    return _ALLELE_CHAIN.get(allele[:4].upper())


def _is_nt(sequence: str) -> bool:
    chars = set(sequence.upper()) - {".", "-"}
    return chars <= {"A", "T", "G", "C", "N"}


def _translate_gapped_nt(nt: str) -> str:
    """Translate IMGT-gapped NT to gapped AA, mapping '...' codons to '.'."""
    nt = nt.upper()
    aa = []
    i = 0
    while i + 2 < len(nt):
        codon = nt[i : i + 3]
        if "." in codon:
            aa.append(".")
        else:
            aa.append(_CODON_TABLE.get(codon, "X"))
        i += 3
    result = "".join(aa)
    if "*" in result:
        result = result[: result.index("*")]
    return result


def _translate_ungapped_nt(nt: str) -> str:
    """Translate NT, stripping any gap characters first."""
    nt = nt.upper().replace(".", "").replace("-", "")
    aa = []
    for i in range(0, len(nt) - 2, 3):
        aa.append(_CODON_TABLE.get(nt[i : i + 3], "X"))
    result = "".join(aa)
    if "*" in result:
        result = result[: result.index("*")]
    return result


def process_custom_fasta(
    file_path: str | Path,
    output_dir: str | Path,
    is_nt: bool | None = None,
) -> set[str]:
    """
    Parse *file_path* (IMGT-formatted FASTA, NT or AA) and append each
    sequence to the correct ``{species_key}_{chain}{gene_type}.fasta`` file
    under *output_dir*/fasta/.

    *is_nt*  None = auto-detect from sequence content, True/False = override.

    Returns the set of species keys (e.g. ``"Homo_sapiens"``) encountered.
    """
    fasta_dir = Path(output_dir) / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    custom_species: set[str] = set()
    written = skipped = 0

    with open(file_path, "r") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            fields = dict(zip(_IMGT_FIELDS, record.description.split("|")))

            allele = fields.get("allele", "").strip()
            species_label = fields.get("species", "").strip()
            region = fields.get("region", "").strip()

            if not allele or not species_label:
                skipped += 1
                continue

            chain_type = _infer_chain(allele)
            gene_type = _REGION_GENE.get(region)

            if chain_type is None or gene_type is None:
                skipped += 1
                continue

            sequence = str(record.seq)
            seq_is_nt = _is_nt(sequence) if is_nt is None else is_nt
            if seq_is_nt:
                sequence = (
                    _translate_gapped_nt(sequence)
                    if gene_type == "V"
                    else _translate_ungapped_nt(sequence)
                )

            species_key = label_to_key(species_label)
            custom_species.add(species_key)

            target = fasta_dir / f"{species_key}_{chain_type}{gene_type}.fasta"
            with open(target, "a") as out:
                print(f">{record.description}", file=out)
                print(sequence, file=out)

            written += 1

    if skipped:
        print(
            f"  Warning: {Path(file_path).name} — skipped {skipped} record(s) "
            "(unrecognised format or missing chain/region fields)"
        )
    print(f"  {Path(file_path).name}: wrote {written} sequences")

    return custom_species
