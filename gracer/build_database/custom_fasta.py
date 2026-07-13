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

from gracer.exceptions import CustomFastaError

from . import label_to_key
from .translate import _translate, _translate_gapped_nt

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

# Validation thresholds
_HEADER_SKIP_MAX_RATIO = 0.25  # fail if >25% of records have unusable headers
_J_MIN_AA_LEN = 8
_J_MAX_AA_LEN = 30
_EXAMPLE_LIMIT = 5  # examples per failure category in error message


def _infer_chain(allele: str) -> str | None:
    return _ALLELE_CHAIN.get(allele[:4].upper())


def _is_nt(sequence: str) -> bool:
    chars = set(sequence.upper()) - {".", "-"}
    return chars <= {"A", "T", "G", "C", "N"}


def _fmt_examples(items: list[str]) -> str:
    if not items:
        return ""
    head = ", ".join(items[:_EXAMPLE_LIMIT])
    extra = f" (and {len(items) - _EXAMPLE_LIMIT} more)" if len(items) > _EXAMPLE_LIMIT else ""
    return f"{head}{extra}"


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

    Raises ``CustomFastaError`` if any of these conditions hold for *file_path*:
      * no usable records were written;
      * more than 25% of records had unrecognisable headers;
      * any V-REGION lacks the conserved Cys at IMGT position 23 or 104
        (indicates the sequence is not IMGT-gapped);
      * any J-REGION has an implausible AA length outside 8-30 residues.
    """
    fasta_dir = Path(output_dir) / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    file_name = Path(file_path).name
    custom_species: set[str] = set()
    written = 0
    header_skips: list[str] = []
    bad_v: list[str] = []
    bad_j: list[str] = []

    with open(file_path, "r") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            parts = record.description.split("|")
            fields = dict(zip(_IMGT_FIELDS, parts))

            allele = fields.get("allele", "").strip()
            species_label = fields.get("species", "").strip()
            region = fields.get("region", "").strip()

            record_id = record.id or "<unnamed>"

            if not allele or not species_label or len(parts) < 5:
                header_skips.append(record_id)
                continue

            chain_type = _infer_chain(allele)
            gene_type = _REGION_GENE.get(region)

            if chain_type is None or gene_type is None:
                header_skips.append(allele or record_id)
                continue

            sequence = str(record.seq)
            seq_is_nt = _is_nt(sequence) if is_nt is None else is_nt
            if seq_is_nt:
                sequence = (
                    _translate_gapped_nt(sequence)
                    if gene_type == "V"
                    else _translate(sequence)
                )

            if gene_type == "V":
                pos23 = sequence[22] if len(sequence) > 22 else "-"
                pos104 = sequence[103] if len(sequence) > 103 else "-"
                if len(sequence) < 104 or pos23 != "C" or pos104 != "C":
                    bad_v.append(f"{allele} (len={len(sequence)}, pos23={pos23}, pos104={pos104})")
                    continue
            elif gene_type == "J":
                ungapped = sequence.replace(".", "").replace("-", "")
                if not (_J_MIN_AA_LEN <= len(ungapped) <= _J_MAX_AA_LEN):
                    bad_j.append(f"{allele} (aa_len={len(ungapped)})")
                    continue

            species_key = label_to_key(species_label)
            custom_species.add(species_key)

            target = fasta_dir / f"{species_key}_{chain_type}{gene_type}.fasta"
            with open(target, "a") as out:
                print(f">{record.description}", file=out)
                print(sequence, file=out)

            written += 1

    total_seen = written + len(header_skips) + len(bad_v) + len(bad_j)
    errors: list[str] = []

    if written == 0:
        hint = (
            " Check that FASTA headers follow the IMGT pipe-delimited format "
            "(>ACC|ALLELE|SPECIES|F|V-REGION|...)."
            if header_skips
            else ""
        )
        errors.append(f"No usable sequences found in {file_name}.{hint}")
    elif header_skips and len(header_skips) > _HEADER_SKIP_MAX_RATIO * total_seen:
        errors.append(
            f"{len(header_skips)}/{total_seen} records in {file_name} had unrecognisable "
            "headers or unknown allele/region fields. Expected IMGT pipe-delimited format "
            "(>ACC|ALLELE|SPECIES|F|V-REGION|...). "
            f"Examples: {_fmt_examples(header_skips)}"
        )

    if bad_v:
        errors.append(
            f"{len(bad_v)} V-REGION sequence(s) in {file_name} are not IMGT-gapped: "
            "missing the conserved Cys at IMGT position 23 and/or 104. V-REGIONs must be "
            "aligned to the 108-column IMGT scheme (use gap dots '.' for insertion positions). "
            f"Examples: {_fmt_examples(bad_v)}"
        )

    if bad_j:
        errors.append(
            f"{len(bad_j)} J-REGION sequence(s) in {file_name} have implausible length "
            f"(expected {_J_MIN_AA_LEN}-{_J_MAX_AA_LEN} AA). Examples: {_fmt_examples(bad_j)}"
        )

    if errors:
        raise CustomFastaError("\n  - " + "\n  - ".join(errors))

    if header_skips:
        print(
            f"  Warning: {file_name} — skipped {len(header_skips)} record(s) "
            "(unrecognised format or missing chain/region fields)"
        )
    print(f"  {file_name}: wrote {written} sequences")

    return custom_species
