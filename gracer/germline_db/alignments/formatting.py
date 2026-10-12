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
import re
from pathlib import Path
from typing import IO, Any

from Bio import SeqIO

from .. import key_to_label, label_to_key
from . import regap
from .._imgt import IMGT_FIELDS, partial_excluded
from ...paths import PIPELINE_DIR

amino_acids = sorted(list("QWERTYIPASDFGHKLCVNM"))
acid_set = set(amino_acids + ["."])

_DEFAULT_BASE = PIPELINE_DIR

# Known species in a fixed order, ahead of any other species found in fasta/
# (see main). The order is load-bearing: it sets the order of database.json and
# of the HMMs in germline.hmm, and so the hmm_sha256 every lockfile records.
# Deriving the list from the directory instead would reorder the output and
# break reproduction of existing lockfiles.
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
    exclude_partial: str = "none",
    allow_stops: bool = False,
) -> GeneDict:
    """Read one per-species/chain/gene FASTA into ``{(species, allele): seq}``.

    *region_name* is the region every record is expected to carry. A record
    with a different region is an error, unless all records so far shared
    that region (TR files pass ``""`` and so accept any one region), or the
    file holds C genes, whose records span several regions (CH1, CH2, ...)
    and are kept only when near-complete. *read_all* keeps every allele
    rather than only ``*01``. *exclude_partial* is one of
    :data:`._imgt.PARTIAL_MODES`.
    """
    allowed = acid_set | {"X"} if allow_stops else acid_set
    records: GeneDict = {}
    try:
        with open(input_file, "r") as handle:
            region = ""
            for record in SeqIO.parse(handle, "fasta"):
                fields = dict(zip(IMGT_FIELDS, record.description.split("|")))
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
                    if partial_excluded(fields["partial"], exclude_partial):
                        continue
                    if not read_all and fields["allele"].split("*")[-1].strip() != "01":
                        continue
                    if set(sequence) - allowed:
                        continue
                    if allow_stops:
                        n_stops = sequence.count("X")
                        if n_stops >= 2 or (n_stops == 1 and len(sequence) - 1 < 4):
                            continue

                    record_region = fields["region"]
                    if record_region != region_name:
                        if region_name.startswith("C"):
                            if len(sequence) < 100:
                                continue
                        elif region and record_region != region:
                            raise RuntimeError(
                                f"The region for some entries is different: expected {region!r}, got {record_region!r}"
                            )
                    region = record_region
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


_SHORT_J_CHAINS = frozenset({"K", "L", "B"})  # IMGT positions 1–127 (10-residue FR4)

# The J motif whose first residue is IMGT 118: the canonical W/F-G-x-G, then
# the W/F-x-x-G some J genes carry instead (human TRGJP1 FAEG), then any
# residue before G-x-G, for the shark J genes with no J-PHE/J-TRP (Orectolobus
# KGAG, Ginglymostoma CGDG). Tried in order, so the last one can only place a
# J that neither aromatic motif does.
_J_MOTIFS = (re.compile(r"[FW]G.G"), re.compile(r"[FW]..G"), re.compile(r"[A-Z]G.G"))


def _fr4_length(chain_type: str) -> int:
    """IMGT 118 to the end of the J window: 118–127 or 118–128."""
    return 10 if chain_type in _SHORT_J_CHAINS else 11


def _j_anchor(aa: str, chain_type: str) -> int | None:
    """Index of IMGT 118 in an ungapped J amino-acid sequence.

    The first motif hit whose FR4 (motif to the end of the J) is within one
    residue of the chain's usual length. That length alone used to place 118
    (the last 11 or 10 residues are FR4), which is right for nearly every J
    but one residue off where FR4 is a residue shorter or longer: human TRGJ1,
    TRGJ2 and TRGJP end at IMGT 127, TRGJP1/P2 at 129, alpaca IGHJ5*01 at 127.
    None when no motif qualifies (a few shark J genes with no G-x-G, or one
    too short at the 3' end), so the caller keeps that length rule.
    """
    usual = _fr4_length(chain_type)
    for motif in _J_MOTIFS:
        for hit in motif.finditer(aa):
            if abs(len(aa) - hit.start() - usual) <= 1:
                return hit.start()
    return None


def _format_j(seq: str, chain_type: str) -> str:
    """One J allele in the IMGT 109–128 window (109–127 on the short-FR4 chains).

    Fourteen J residues, as ever: 118 onward (padded or cut to the window),
    preceded by the residues before 118 that make up fourteen (IMGT 115–117,
    or 114–117 on the short-FR4 chains).
    """
    aa = seq.replace(".", "")
    fr4 = _fr4_length(chain_type)
    anchor = _j_anchor(aa, chain_type)
    if anchor is None:
        return aa[-14:].rjust(fr4 + 9).replace(" ", ".")
    head = 14 - fr4
    return (
        "." * (fr4 + 9 - 14)
        + aa[max(0, anchor - head):anchor].rjust(head, ".")
        + aa[anchor:anchor + fr4].ljust(fr4, ".")
    )


def format_j_genes(jalignments: Alignments) -> Alignments:
    return {
        (species, chain_type): {
            key: _format_j(seq, chain_type) for key, seq in genes.items()
        }
        for (species, chain_type), genes in jalignments.items()
    }


def j_cdr3_heads(jalignments: Alignments) -> Alignments:
    """The CDR3 part of each J (everything before IMGT 118).

    format_j_genes keeps only three or four residues before 118, which drops most of a
    long J's CDR3 contribution (IGHJ6's YYYYYGMDV becomes MDV). D calling needs
    all of it to tell J-encoded residues from D.
    """
    def head(seq: str, chain_type: str) -> str:
        aa = seq.replace(".", "")
        anchor = _j_anchor(aa, chain_type)
        return aa[:anchor] if anchor is not None else aa[: -_fr4_length(chain_type)]

    return {
        (species, chain_type): {key: head(seq, chain_type) for key, seq in genes.items()}
        for (species, chain_type), genes in jalignments.items()
    }


def species_fixup(species: str, chain_type: str, sequence: str) -> str:
    """ANARCI's per-species corrections to IMGT gapping, applied before the
    conserved-Cys check. Sets that regap.py re-gaps skip them."""
    if chain_type == "L" and species == "Macaca_mulatta":
        return rhesus_lambda(sequence)
    if chain_type == "A" and species == "Mus_musculus":
        return mouse_alpha(sequence)
    if chain_type == "D" and species == "Mus_musculus":
        return mouse_delta(sequence)
    return sequence


def format_v_genes(
    valignments: Alignments, regapped: set[tuple[str, str]] | None = None,
) -> tuple[Alignments, list[str]]:
    new_valignments: Alignments = {}
    skipped: list[str] = []
    for entry, genes in valignments.items():
        species, chain_type = entry
        new_valignments[entry] = {}
        for seq, sequence in genes.items():
            if not regapped or entry not in regapped:
                sequence = species_fixup(species, chain_type, sequence)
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
    j_cdr3: Alignments | None = None,
    curated_path: str | Path | None = None,
) -> None:
    # J before V: the key order is part of database.json, and so of every
    # lockfile's reproducibility.
    all_gene_alignments: dict[str, Any] = {"J": {}, "V": {}}

    def genes_for(section: str, chain_type: str, species: str) -> dict[str, str]:
        """The ``section → chain → species label`` dict that holds alleles."""
        genes: dict[str, str] = (
            all_gene_alignments.setdefault(section, {})
            .setdefault(chain_type, {})
            .setdefault(key_to_label(species), {})
        )
        return genes

    for species, chain_type in vsequences:
        v_genes = genes_for("V", chain_type, species)
        for (_, gene), seq in vsequences[(species, chain_type)].items():
            if len(seq) != 108:
                raise RuntimeError(
                    f"V-gene sequence length mismatch: {species} {gene} {chain_type} expected 108, got {len(seq)}: {seq}"
                )
            v_genes[gene] = seq.replace(".", "-") + "-" * 20

        j_genes = genes_for("J", chain_type, species)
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

    # D and C keep every allele, gaps as '-'; the NT and CDR3 sections are
    # ungapped and skip empty sequences.
    for section, section_data in (("D", dsequences), ("C", csequences)):
        for (species, chain_type), genes in (section_data or {}).items():
            target = genes_for(section, chain_type, species)
            for (_, gene), seq in genes.items():
                target[gene] = seq.replace(".", "-")

    for section, section_data in (("V_nt", v_nt), ("J_nt", j_nt), ("D_nt", d_nt), ("J_cdr3", j_cdr3)):
        for (species, chain_type), genes in (section_data or {}).items():
            target = genes_for(section, chain_type, species)
            for (_, allele), seq in genes.items():
                if seq:
                    target[allele] = seq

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
    exclude_partial: str = "none",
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

    # IG and TR differ only in the species list, the chain letters, and whether
    # read_alignment is told which region to expect. TR deliberately passes no
    # region_name, which leaves read_alignment's mixed-region guard armed for it.
    for species_list, chains, banner, empty_note, use_region in (
        (ig_species, "HKL", "IGs", "", True),
        (tr_species, "ABGD", "\nTRs", "  No TR species specified — skipping\n", False),
    ):
        print(banner)
        found = False
        for species in species_list:
            for chain_type in chains:
                if not (fasta_path / f"{species}_{chain_type}V.fasta").is_file():
                    continue
                found = True

                print(species, chain_type)
                for gene, single, every in (
                    ("V", valignments, all_valignments),
                    ("J", jalignments, all_jalignments),
                ):
                    # Every allele goes to database.json; the HMMs are built
                    # from the *01 alleles alone.
                    alleles = read_alignment(
                        fasta_path / f"{species}_{chain_type}{gene}.fasta",
                        region_name=f"{gene}-REGION" if use_region else "",
                        read_all=True,
                        exclude_pseudogenes=exclude_pseudogenes,
                        exclude_partial=exclude_partial,
                    )
                    every[(species, chain_type)] = alleles
                    single[(species, chain_type)] = {
                        key: seq for key, seq in alleles.items()
                        if key[1].split("*")[-1].strip() == "01"
                    }
        if empty_note and not found:
            print(empty_note)

    # D genes exist on the V-D-J chains only (IGH=H, TRB=B, TRD=D); C genes on
    # all. D-REGIONs are six-frame translations, so stop codons are allowed.
    for gene, ig_chains, tr_chains, region_name, store in (
        ("D", "H", "BD", "D-REGION", all_dalignments),
        ("C", "HKL", "ABGD", "C", all_calignments),
    ):
        print(f"\n{gene} genes")
        for species_list, chains in ((ig_species, ig_chains), (tr_species, tr_chains)):
            for species in species_list:
                for chain_type in chains:
                    gene_fasta = fasta_path / f"{species}_{chain_type}{gene}.fasta"
                    if not gene_fasta.is_file():
                        continue
                    print(species, chain_type)
                    store[(species, chain_type)] = read_alignment(
                        gene_fasta,
                        region_name=region_name,
                        read_all=True,
                        exclude_pseudogenes=exclude_pseudogenes,
                        exclude_partial=exclude_partial,
                        allow_stops=gene == "D",
                    )

    # Sets gapped outside the IMGT frame are re-gapped against the seed HMMs;
    # the *01 subset the HMMs are built from takes the same re-gapped alleles.
    all_valignments, regapped, regap_report = regap.regap_nonconforming(
        all_valignments, species_fixup,
    )
    for entry in regapped:
        valignments[entry] = {
            key: all_valignments[entry][key] for key in valignments.get(entry, {})
        }
    if regap_report:
        print("\nRe-gapped V germlines outside the IMGT frame:\n  " + "\n  ".join(regap_report))

    valignments, _ = format_v_genes(valignments, regapped)
    jalignments = format_j_genes(jalignments)

    all_valignments, skipped = format_v_genes(all_valignments, regapped)
    j_cdr3 = j_cdr3_heads(all_jalignments)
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
        j_cdr3=j_cdr3 or None,
        curated_path=curated_path,
    )

    make_putative_alignments(valignments, jalignments, curated_path=curated_path)
