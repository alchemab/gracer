"""
Formats IMGT germline V and J gene alignments into the inputs required to build
the HMM database and germline lookup used at numbering time.

Two outputs are produced:

  alignments/alignments.stockholm
      A single Stockholm multiple-sequence alignment containing every species/chain
      combination.  Each entry is a putative full-length sequence formed by
      concatenating one V gene with one J gene (all V×J combinations are included).
      hmmbuild reads this file to produce the HMMs.

  alignments/database.json
      A JSON lookup keyed by {gene_type → chain_type → species → allele → gapped_sequence}
      used at runtime for germline assignment.

Alignment rules
---------------
V genes
    Trimmed to 108 characters (IMGT positions 1–108, three residues past the
    conserved Cys at position 104).  Species- or chain-specific gap corrections
    are applied before trimming (rhesus lambda, mouse alpha/delta).

J genes
    The last 14 residues of the ungapped sequence are right-justified into a
    20-character window.  This works because IMGT J-REGION sequences are already
    anchored at the conserved C-terminal end.

Combined sequences
    The 108-character V and 20-character J windows are concatenated, giving a
    fixed 128-column alignment that matches the IMGT state-space used by the HMMs.

Attribution: ``format_v_genes``, ``format_j_genes``, ``mouse_delta``, ``rhesus_lambda``,
``mouse_alpha``, ``combine_sequences``, and ``make_putative_alignments`` derived from
ANARCI. See LICENSE.ANARCI.
"""

import json
from pathlib import Path
from typing import IO, Any

from Bio import SeqIO

from . import key_to_label, label_to_key

amino_acids = sorted(list("QWERTYIPASDFGHKLCVNM"))
acid_set = set(amino_acids + ["."])

_DEFAULT_BASE = Path(__file__).parent

all_species = [
    "Homo_sapiens",
    "Mus_musculus",
    "Rattus_norvegicus",
    "Oryctolagus_cuniculus",
    "Macaca_mulatta",
    "Sus_scrofa",
    "Vicugna_pacos",
    "Bos_taurus",
]

all_tr_species = ["Homo_sapiens", "Mus_musculus"]

# (species, allele) → sequence
GeneDict = dict[tuple[str, str], str]
# (species, chain_type) → GeneDict
Alignments = dict[tuple[str, str], GeneDict]


def read_alignment(
    input_file: str | Path,
    read_all: bool = False,
    region_name: str = "",
    exclude_pseudogenes: bool = False,
    exclude_partial: bool = False,
    allow_stops: bool = False,
) -> GeneDict:
    imgt_fields = [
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

    records: GeneDict = {}
    try:
        with open(input_file, "r") as handle:
            region = ""
            for record in SeqIO.parse(handle, "fasta"):
                fields = dict(zip(imgt_fields, record.description.split("|")))
                sequence = str(record.seq)
                try:
                    if fields["accession_number"] == "None":
                        continue
                    # IMGT functionality convention: "F" = functional; "(F)"
                    # and "[F]" = functional with weaker germline evidence
                    # (cDNA-only, or potentially deleterious change) — still
                    # functional. "P" = pseudogene, "ORF" = open reading frame.
                    # V-QUEST ships ~93% of Chondrichthyes IGHV as "(F)".
                    if exclude_pseudogenes and fields["functionality"].strip("()[]") != "F":
                        continue
                    if exclude_partial and fields["partial"].strip():
                        continue
                    if not read_all and fields["allele"].split("*")[-1].strip() != "01":
                        continue
                    allowed = acid_set | {"X"} if allow_stops else acid_set
                    if set(sequence) - allowed:
                        continue
                    if allow_stops:
                        n_stops = sequence.count("X")
                        if n_stops >= 2 or (n_stops == 1 and len(sequence) - 1 < 4):
                            continue

                    if fields["region"] == region_name:
                        records[(fields["species"], fields["allele"])] = sequence
                    elif region_name.startswith("C"):
                        if len(sequence) < 100:
                            continue
                    elif region and fields["region"] != region:
                        raise RuntimeError(
                            f"The region for some entries is different: expected {region!r}, got {fields['region']!r}"
                        )

                    region = fields["region"]
                    records[(fields["species"], fields["allele"])] = sequence
                except KeyError:
                    print(f"Something wrong with the file {input_file}")
                    continue
    except IOError:
        stem = Path(input_file).stem  # e.g. "Mus_musculus_KJ"
        if len(stem) >= 2 and stem[-1] in "VJD" and stem[-2] in "HKLABGD":
            species_str = key_to_label(stem[:-2])
            chain, gene_type = stem[-2], stem[-1]
            if gene_type == "J":
                print(
                    f"  Warning: {species_str} {chain} — no J genes found, chain will be V-only"
                )
            else:
                print(f"  Warning: {species_str} {chain} {gene_type} genes not found")
        else:
            print(f"  Warning: file {Path(input_file).name} could not be found")
    return records


def read_fasta(filename: str | Path) -> list[list[str]]:
    with open(filename, "r") as handle:
        return [
            [s.description, str(s.seq).replace(" ", "")]
            for s in SeqIO.parse(handle, "fasta")
        ]


_SHORT_J_CHAINS = frozenset({"K", "L", "B"})  # IMGT positions 1–127 (10-residue FR4)


def format_j_genes(jalignments: Alignments) -> Alignments:
    # VL (kappa/lambda) and TRB chains use IMGT positions 1–127; VH, TRA, TRG,
    # TRD use 1–128. J-region window is 19 chars for the short-FR4 chains and
    # 20 for the rest.
    return {
        (species, chain_type): {
            (sp, allele): seq.replace(".", "")[-14:]
            .rjust(19 if chain_type in _SHORT_J_CHAINS else 20)
            .replace(" ", ".")
            for (sp, allele), seq in genes.items()
        }
        for (species, chain_type), genes in jalignments.items()
    }


def format_v_genes(valignments: Alignments) -> tuple[Alignments, list[str]]:
    new_valignments: Alignments = {}
    skipped: list[str] = []
    for entry in valignments:
        species, chain_type = entry
        new_valignments[entry] = {}
        for seq in valignments[entry]:
            sequence = valignments[entry][seq]
            if chain_type == "L" and species == "Macaca_mulatta":
                sequence = rhesus_lambda(sequence)
            elif chain_type == "A" and species == "Mus_musculus":
                sequence = mouse_alpha(sequence)
            elif chain_type == "D" and species == "Mus_musculus":
                sequence = mouse_delta(sequence)
            formatted = sequence[:108].ljust(108).replace(" ", ".")
            if formatted[103] != "C" or formatted[22] != "C":
                skipped.append(f"{seq[1]} ({species}, {chain_type})")
                continue
            new_valignments[entry][seq] = formatted
    return new_valignments, skipped


def mouse_delta(sequence: str) -> str:
    if sequence[103] != "C" or sequence[22] != "C":
        return sequence[:8] + sequence[9:85] + sequence[86:]
    return sequence


def rhesus_lambda(sequence: str) -> str:
    if sequence[22] == "C":
        return sequence
    return sequence[:20] + sequence[21:51] + sequence[53:]


def mouse_alpha(sequence: str) -> str:
    return sequence[:8] + sequence[9:85] + sequence[86:]


def combine_sequences(vsequences: GeneDict, jsequences: GeneDict) -> dict[str, str]:
    combined_sequences: dict[str, str] = {}
    for v in vsequences:
        vspecies, vallele = v
        for j in jsequences:
            _, jallele = j
            combined_sequences[label_to_key(f"{vspecies}_{vallele}_{jallele}")] = (
                vsequences[v] + jsequences[j]
            )
    return combined_sequences


def make_putative_alignments(
    vsequences: Alignments,
    jsequences: Alignments,
    curated_path: str | Path | None = None,
) -> None:
    all_sequences: dict[tuple[str, str], dict[str, str]] = {}
    for species, chain_type in vsequences:
        if (species, chain_type) not in jsequences:
            continue
        combined_sequences = combine_sequences(
            vsequences[(species, chain_type)], jsequences[(species, chain_type)]
        )
        if not combined_sequences:
            continue
        all_sequences[(species, chain_type)] = combined_sequences

    output_stockholm_all(all_sequences, path=curated_path)


def read_nt_alignment(input_file: str | Path) -> GeneDict:
    """Read ungapped NT sequences from a fasta_nt/ FASTA file.

    Headers follow the OGRDB/GENEDB pipe-delimited format:
        >SOURCE|allele|species label|functional|region|...

    Returns {(species_key, allele): ungapped_nt_seq}.
    """
    records: GeneDict = {}
    try:
        with open(input_file) as fh:
            for record in SeqIO.parse(fh, "fasta"):
                parts = record.description.split("|")
                if len(parts) < 3:
                    continue
                allele = parts[1].strip()
                species_key = label_to_key(parts[2].strip())
                nt_seq = str(record.seq).replace(".", "").replace("-", "")
                if nt_seq:
                    records[(species_key, allele)] = nt_seq
    except IOError:
        pass
    return records


def write_germlines(
    vsequences: Alignments,
    jsequences: Alignments,
    dsequences: Alignments | None = None,
    csequences: Alignments | None = None,
    v_nt: Alignments | None = None,
    j_nt: Alignments | None = None,
    d_nt: Alignments | None = None,
    curated_path: str | Path | None = None,
) -> None:
    all_gene_alignments: dict[str, Any] = {"J": {}, "V": {}}

    for species, chain_type in vsequences:
        species_key = key_to_label(species)
        v_genes = (
            all_gene_alignments["V"]
            .setdefault(chain_type, {})
            .setdefault(species_key, {})
        )
        for (_, gene), seq in vsequences[(species, chain_type)].items():
            if len(seq) != 108:
                raise RuntimeError(
                    f"V-gene sequence length mismatch: {species} {gene} {chain_type} expected 108, got {len(seq)}: {seq}"
                )
            v_genes[gene] = seq.replace(".", "-") + "-" * 20

        j_genes = (
            all_gene_alignments["J"]
            .setdefault(chain_type, {})
            .setdefault(species_key, {})
        )
        _expected_j_len = 19 if chain_type in _SHORT_J_CHAINS else 20
        for (_, gene), seq in jsequences.get((species, chain_type), {}).items():
            if len(seq) != _expected_j_len:
                raise RuntimeError(
                    f"J-gene sequence length mismatch: {species} {gene} {chain_type} expected {_expected_j_len}, got {len(seq)}"
                )
            j_seq = "-" * 108 + seq.replace(".", "-")
            if chain_type in _SHORT_J_CHAINS:
                j_seq += "-"  # pad to 128 so get_hmm_length strips to 127
            j_genes[gene] = j_seq

    if dsequences:
        for (species, chain_type), genes in dsequences.items():
            species_key = key_to_label(species)
            d_genes = (
                all_gene_alignments.setdefault("D", {})
                .setdefault(chain_type, {})
                .setdefault(species_key, {})
            )
            for (_, gene), seq in genes.items():
                d_genes[gene] = seq.replace(".", "-")

    if csequences:
        for (species, chain_type), genes in csequences.items():
            species_key = key_to_label(species)
            c_genes = (
                all_gene_alignments.setdefault("C", {})
                .setdefault(chain_type, {})
                .setdefault(species_key, {})
            )
            for (_, gene), seq in genes.items():
                c_genes[gene] = seq.replace(".", "-")

    for nt_section, nt_data in (("V_nt", v_nt), ("J_nt", j_nt), ("D_nt", d_nt)):
        if not nt_data:
            continue
        for (species, chain_type), genes in nt_data.items():
            species_label = key_to_label(species)
            nt_genes = (
                all_gene_alignments.setdefault(nt_section, {})
                .setdefault(chain_type, {})
                .setdefault(species_label, {})
            )
            for (_, allele), seq in genes.items():
                if seq:
                    nt_genes[allele] = seq

    output_json_lookup(all_gene_alignments, path=curated_path)


def output_json_lookup(
    all_gene_alignments: dict[str, Any],
    path: str | Path | None = None,
) -> None:
    path = Path(path) if path else _DEFAULT_BASE / "alignments"
    filename = path / "database.json"
    with open(filename, "w") as outfile:
        json.dump(all_gene_alignments, outfile, indent=2)


def write_stockholm(sequences: dict[str, str], ID: str, outfile: IO[str]) -> None:
    print("# STOCKHOLM 1.0", file=outfile)
    print(f"#=GF ID {ID}", file=outfile)

    pad_length = max(map(len, sequences.keys())) + 1
    for s in sequences:
        print(
            label_to_key(s).ljust(pad_length),
            sequences[s].replace(".", "-"),
            file=outfile,
        )
    print("#=GC RF".ljust(pad_length), "x" * len(sequences[s]), file=outfile)
    print("//", file=outfile)


def output_stockholm_all(
    all_sequences: dict[tuple[str, str], dict[str, str]],
    path: str | Path | None = None,
) -> Path:
    path = Path(path) if path else _DEFAULT_BASE / "alignments"
    filename = path / "alignments.stockholm"
    with open(filename, "w") as outfile:
        for species, chain_type in all_sequences:
            sequences = all_sequences[(species, chain_type)]
            seq_len = len(list(sequences.values())[0])
            if not all(len(sequences[s]) == seq_len for s in sequences):
                raise RuntimeError(
                    f"Not all sequences in alignment are the same length for {species}_{chain_type}"
                )
            write_stockholm(sequences, f"{species}_{chain_type}", outfile)
    return filename


def main(
    work_dir: str | Path | None = None,
    exclude_pseudogenes: bool = False,
    exclude_partial: bool = False,
) -> None:
    """
    *work_dir* – working directory containing fasta/ and alignments/ subdirectories.
                 Defaults to the directory containing this file (useful when run standalone).
    """
    base = Path(work_dir) if work_dir else _DEFAULT_BASE
    fasta_path = base / "fasta"
    curated_path = base / "alignments"

    print("\nFormatting alignments\n")
    valignments: Alignments = {}
    jalignments: Alignments = {}
    all_valignments: Alignments = {}
    all_jalignments: Alignments = {}
    all_dalignments: Alignments = {}
    all_calignments: Alignments = {}

    # Discover any custom species present in fasta/ that aren't in the hardcoded lists
    _known_ig = set(all_species)
    _known_tr = set(all_tr_species)
    custom_ig = sorted({f.stem[:-3] for f in fasta_path.glob("*_[HKL]V.fasta") if f.stem[:-3] not in _known_ig})
    custom_tr = sorted({f.stem[:-3] for f in fasta_path.glob("*_[ABGD]V.fasta") if f.stem[:-3] not in _known_tr})

    ig_species = list(all_species) + custom_ig
    tr_species = list(all_tr_species) + custom_tr

    print("IGs")
    for species in ig_species:
        for chain_type in "HKL":
            if not (fasta_path / f"{species}_{chain_type}V.fasta").is_file():
                continue

            print(species, chain_type)
            valignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}V.fasta",
                region_name="V-REGION",
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
            jalignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}J.fasta",
                region_name="J-REGION",
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
            all_valignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}V.fasta",
                region_name="V-REGION",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
            all_jalignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}J.fasta",
                region_name="J-REGION",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )

    tr_found = any(
        (fasta_path / f"{species}_{chain_type}V.fasta").is_file()
        for species in tr_species
        for chain_type in "ABGD"
    )
    print("\nTRs")
    if not tr_found:
        print("  No TR species specified — skipping\n")
    for species in tr_species:
        for chain_type in "ABGD":
            if not (fasta_path / f"{species}_{chain_type}V.fasta").is_file():
                continue

            print(species, chain_type)
            valignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}V.fasta",
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
            jalignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}J.fasta",
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
            all_valignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}V.fasta",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
            all_jalignments[(species, chain_type)] = read_alignment(
                fasta_path / f"{species}_{chain_type}J.fasta",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )

    # D genes (V-D-J chains only: IGH=H, TRB=B, TRD=D)
    print("\nD genes")
    d_chains_ig = ["H"]
    d_chains_tr = ["B", "D"]
    for species in ig_species:
        for chain_type in d_chains_ig:
            d_fasta = fasta_path / f"{species}_{chain_type}D.fasta"
            if not d_fasta.is_file():
                continue
            print(species, chain_type)
            all_dalignments[(species, chain_type)] = read_alignment(
                d_fasta,
                region_name="D-REGION",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
                allow_stops=True,
            )
    for species in tr_species:
        for chain_type in d_chains_tr:
            d_fasta = fasta_path / f"{species}_{chain_type}D.fasta"
            if not d_fasta.is_file():
                continue
            print(species, chain_type)
            all_dalignments[(species, chain_type)] = read_alignment(
                d_fasta,
                region_name="D-REGION",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
                allow_stops=True,
            )

    # C genes (all chains)
    print("\nC genes")
    for species in ig_species:
        for chain_type in "HKL":
            c_fasta = fasta_path / f"{species}_{chain_type}C.fasta"
            if not c_fasta.is_file():
                continue
            print(species, chain_type)
            all_calignments[(species, chain_type)] = read_alignment(
                c_fasta,
                region_name="C",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )
    for species in tr_species:
        for chain_type in "ABGD":
            c_fasta = fasta_path / f"{species}_{chain_type}C.fasta"
            if not c_fasta.is_file():
                continue
            print(species, chain_type)
            all_calignments[(species, chain_type)] = read_alignment(
                c_fasta,
                region_name="C",
                read_all=True,
                exclude_pseudogenes=exclude_pseudogenes,
                exclude_partial=exclude_partial,
            )

    valignments, _ = format_v_genes(valignments)
    jalignments = format_j_genes(jalignments)

    all_valignments, skipped = format_v_genes(all_valignments)
    all_jalignments = format_j_genes(all_jalignments)

    if skipped:
        print(
            f"\nWarning: {len(skipped)} V gene allele(s) skipped — missing conserved CYS "
            f"at IMGT position 23 and/or 104:\n  " + "\n  ".join(skipped)
        )

    # Read NT sequences from fasta_nt/ if present (written by fetch modules when nt_output_dir is set)
    fasta_nt_path = base / "fasta_nt"
    v_nt_alignments: Alignments = {}
    j_nt_alignments: Alignments = {}
    d_nt_alignments: Alignments = {}

    if fasta_nt_path.is_dir():
        all_chain_species = [
            (sp, ct)
            for sp in ig_species for ct in "HKL"
        ] + [
            (sp, ct)
            for sp in tr_species for ct in "ABGD"
        ]
        nt_header_printed = False
        for species, chain_type in all_chain_species:
            loaded = []
            for gene_type, storage in (("V", v_nt_alignments), ("J", j_nt_alignments), ("D", d_nt_alignments)):
                nt_file = fasta_nt_path / f"{species}_{chain_type}{gene_type}.fasta"
                if nt_file.is_file():
                    genes = read_nt_alignment(nt_file)
                    if genes:
                        storage[(species, chain_type)] = genes
                        loaded.append(gene_type)
            if loaded:
                if not nt_header_printed:
                    print("\nNT sequences")
                    nt_header_printed = True
                print(species, chain_type)

    write_germlines(
        all_valignments,
        all_jalignments,
        dsequences=all_dalignments or None,
        csequences=all_calignments or None,
        v_nt=v_nt_alignments or None,
        j_nt=j_nt_alignments or None,
        d_nt=d_nt_alignments or None,
        curated_path=curated_path,
    )

    make_putative_alignments(valignments, jalignments, curated_path=curated_path)
