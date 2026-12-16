"""
Formats IMGT germline V and J gene alignments into the inputs required to build
the HMM database and germline lookup used at numbering time.

Two outputs are produced:

  putative alignments (returned by ``main``)
      One alignment per species/chain combination. Each entry is a putative
      full-length sequence formed by concatenating one V gene with one J gene
      (all V×J combinations are included). The builder turns each into an HMM.

  alignments/database.json
      A JSON lookup keyed by {gene_type → chain_type → species → allele → gapped_sequence}
      used at runtime for germline assignment.

Alignment rules
---------------
V genes
    Trimmed to 108 characters (IMGT positions 1–108, three residues past the
    conserved Cys at position 104).  Sets gapped outside the IMGT frame are
    repaired first (see regap.py).

J genes
    Fourteen residues in the IMGT 109-128 window, anchored on IMGT 118 (the
    F/W of the F/W-G-x-G motif; see ``_format_j``). Kappa, lambda and TRB end
    at 127, one column short.

Combined sequences
    The 108-character V and J windows are concatenated into the 128-column
    (127 for K/L/B) alignment that matches the IMGT state space of the HMMs.
"""

import itertools
import json
from pathlib import Path
from typing import Any

from ...io import parse_fasta
from ...loci import CHAIN_TYPE_TO_LOCUS
from .. import key_to_label, label_to_key
from .._imgt import (
    GERMLINE_AA_CHARS,
    IMGT_FIELDS,
    J_118_MOTIFS,
    TRA_CONTEXT_DIR,
    allele_loci,
    d_stops_excluded,
    excluded_by_filters,
    valid_allele_name,
)
from ..builder._common import _examples, _report, _warn
from . import nt_germlines, regap
from .regap import Alignments, GeneDict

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

# GeneDict: (species, allele) → sequence; Alignments: (species, chain_type) →
# GeneDict. Declared in regap, which this module imports.


def read_alignment(
    input_file: str | Path,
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
    and are kept only when near-complete. Every allele is kept, not only
    ``*01``. *exclude_partial* is one of
    :data:`._imgt.PARTIAL_MODES`. An allele seen twice with different
    sequences keeps the later one, with a warning. A header without the
    first five IMGT fields (accession to region) is skipped as malformed.
    """
    allowed = GERMLINE_AA_CHARS | {"X"} if allow_stops else GERMLINE_AA_CHARS
    records: GeneDict = {}
    conflicting: dict[tuple[str, str], None] = {}
    bad_names = 0
    with open(input_file, "r", encoding="utf-8") as handle:
        region = ""
        for title, sequence in parse_fasta(handle):
            fields = dict(zip(IMGT_FIELDS, title.split("|")))
            try:
                # Custom FASTA headers may stop after the region (custom_fasta
                # accepts five fields); a missing partial field is unflagged.
                if excluded_by_filters(fields, exclude_pseudogenes, exclude_partial):
                    continue
                if set(sequence) - allowed:
                    continue
                if allow_stops and d_stops_excluded(sequence):
                    continue

                if not valid_allele_name(fields["allele"]):
                    bad_names += 1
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
                key = (fields["species"], fields["allele"])
                if records.get(key, sequence) != sequence:
                    conflicting[key] = None
                records[key] = sequence
            except KeyError:
                _warn(f"skipped a record with a malformed header in {Path(input_file).name}")
                continue
    if bad_names:
        # Counted, not named: the name itself is what cannot be trusted.
        _warn(
            f"{Path(input_file).name}: skipped {bad_names} record(s) whose allele name "
            "is not a locus prefix (IGH, IGK, IGL, TRA, TRB, TRG, TRD) followed by "
            "letters, digits and * / . _ ( ) -"
        )
    if conflicting:
        names = ", ".join(f"{allele} ({species})" for species, allele in conflicting)
        _warn(
            f"{Path(input_file).name} — {len(conflicting)} allele(s) appear "
            f"more than once with different sequences; the last one is kept: {names}"
        )
    return records


_SHORT_J_CHAINS = frozenset({"K", "L", "B"})  # IMGT positions 1–127 (10-residue FR4)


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
    Failing that, a full F/W-G-x-G motif with a shorter FR4 after it: a J
    IMGT records without its 3' end (mouse TRAJ45*02, FGKGTQLII), which the
    length rule would shift right by the residues it lacks. None when neither
    qualifies (a few shark J genes with no G-x-G), so the caller keeps that
    length rule.
    """
    usual = _fr4_length(chain_type)
    for motif in J_118_MOTIFS:
        for hit in motif.finditer(aa):
            if abs(len(aa) - hit.start() - usual) <= 1:
                return hit.start()
    for hit in J_118_MOTIFS[0].finditer(aa):
        if len(aa) - hit.start() < usual - 1:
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
        + aa[max(0, anchor - head) : anchor].rjust(head, ".")
        + aa[anchor : anchor + fr4].ljust(fr4, ".")
    )


def format_j_genes(jalignments: Alignments) -> Alignments:
    return {
        (species, chain_type): {key: _format_j(seq, chain_type) for key, seq in genes.items()}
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


def format_v_genes(valignments: Alignments) -> tuple[Alignments, list[tuple[str, bool]]]:
    """Each V in the IMGT 1–108 window, and the alleles left out for lacking
    the conserved Cys at 23 or 104, each with whether its reference stops
    before IMGT 104 (IMGT's references flagged partial in 3')."""
    formatted: Alignments = {}
    skipped: list[tuple[str, bool]] = []
    for (species, chain_type), genes in valignments.items():
        kept = formatted[(species, chain_type)] = {}
        for key, sequence in genes.items():
            window = sequence[:108].ljust(108, ".")
            if window[22] == "C" and window[103] == "C":
                kept[key] = window
            else:
                ends_early = window[22] == "C" and not window[103:].strip(".")
                skipped.append((f"{key[1]} ({species}, {chain_type})", ends_early))
    return formatted, skipped


def _allele_number(allele: str) -> int:
    """The number after ``*`` (``IGHV1-2*03`` → 3); 0 when there is none."""
    _, _, number = allele.partition("*")
    digits = "".join(itertools.takewhile(str.isdigit, number.strip()))
    return int(digits) if digits else 0


def hmm_alleles(alleles: GeneDict) -> GeneDict:
    """The alleles a species/chain's HMM is built from: its ``*01`` alleles,
    one per gene in IMGT naming.

    A set with no ``*01`` at all (OGRDB names many alleles with temporary
    labels, ``IGKV-YZJK``, and none carries a number) takes one allele per
    gene instead: the lowest-numbered one, or, for a label with no ``*``, the
    allele itself, which is all that label names. A set with any ``*01`` is
    unchanged, so IMGT builds keep their HMMs byte for byte.
    """
    star01 = {key: seq for key, seq in alleles.items() if key[1].split("*")[-1].strip() == "01"}
    if star01:
        return star01
    chosen: dict[str, tuple[str, str]] = {}  # gene -> representative key
    for key in alleles:
        gene = key[1].split("*")[0]
        best = chosen.get(gene)
        if best is None or _allele_number(key[1]) < _allele_number(best[1]):
            chosen[gene] = key
    keep = set(chosen.values())
    return {key: seq for key, seq in alleles.items() if key in keep}


def _without_tra_v(alleles: GeneDict) -> GeneDict:
    """TRD V alleles less the TRAVx/DVy genes it shares with TRA, for the TRD
    HMM. In a TRD HMM those genes outscore TRA's on a read that stops before
    its J, where the J cannot decide the locus (germline.j_locus), and draw
    plain TRAV reads with them; mostly they rearrange as α, so the TRA HMM
    alone should claim them. The germline references keep them under TRD."""
    return {key: seq for key, seq in alleles.items() if ("A", "V") not in allele_loci(key[1])}


def putative_alignments(
    vsequences: Alignments,
    jsequences: Alignments,
) -> dict[str, dict[str, str]]:
    """Every V joined to every J of its species and chain, one alignment per
    ``{species}_{chain}`` (its HMM's name), in *vsequences* order."""
    alignments: dict[str, dict[str, str]] = {}
    for (species, chain_type), vs in vsequences.items():
        js = jsequences.get((species, chain_type), {})
        joined = {
            label_to_key(f"{species}_{v_allele}_{j_allele}"): v + j
            for (_, v_allele), v in vs.items()
            for (_, j_allele), j in js.items()
        }
        if joined:
            alignments[f"{species}_{chain_type}"] = joined
    return alignments


def read_nt_records(
    input_file: str | Path,
    exclude_pseudogenes: bool = False,
    exclude_partial: str = "none",
) -> nt_germlines.NtRecords:
    """Read a fasta_nt/ FASTA file as its source wrote it: V genes IMGT-gapped
    where the source gaps them, D and J ungapped.

    Headers follow the OGRDB/GENEDB pipe-delimited format:
        >SOURCE|allele|species label|functional|region|...

    *exclude_pseudogenes* and *exclude_partial* drop the records they drop
    from the amino-acid germlines (see :func:`._imgt.excluded_by_filters`).

    Returns {(species_key, allele): (header, nt_seq)}, records with no
    nucleotides left out.
    """
    records: nt_germlines.NtRecords = {}
    with open(input_file, encoding="utf-8") as fh:
        for title, nt in parse_fasta(fh):
            fields = dict(zip(IMGT_FIELDS, title.split("|")))
            if "species" not in fields:
                continue
            if excluded_by_filters(fields, exclude_pseudogenes, exclude_partial):
                continue
            allele = fields["allele"].strip()
            species_key = label_to_key(fields["species"].strip())
            if nt.replace(".", "").replace("-", ""):
                records[(species_key, allele)] = (title, nt)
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
    *,
    curated_path: str | Path,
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
                j_seq += "-"  # pad to 128 so germline.usual_j_end strips to 127
            j_genes[gene] = j_seq

    # D and C keep every allele, gaps as '-'; the NT and CDR3 sections are
    # ungapped and skip empty sequences.
    for section, section_data in (("D", dsequences), ("C", csequences)):
        for (species, chain_type), genes in (section_data or {}).items():
            target = genes_for(section, chain_type, species)
            for (_, gene), seq in genes.items():
                target[gene] = seq.replace(".", "-")

    for section, section_data in (
        ("V_nt", v_nt),
        ("J_nt", j_nt),
        ("D_nt", d_nt),
        ("J_cdr3", j_cdr3),
    ):
        for (species, chain_type), genes in (section_data or {}).items():
            target = genes_for(section, chain_type, species)
            for (_, allele), seq in genes.items():
                if seq:
                    target[allele] = seq

    output_json_lookup(all_gene_alignments, path=curated_path)


def output_json_lookup(
    all_gene_alignments: dict[str, Any],
    path: str | Path,
) -> None:
    filename = Path(path) / "database.json"
    with open(filename, "w") as outfile:
        json.dump(all_gene_alignments, outfile, indent=2)


def main(
    work_dir: str | Path,
    exclude_pseudogenes: bool = False,
    exclude_partial: str = "none",
) -> dict[str, dict[str, str]]:
    """
    *work_dir* – working directory containing fasta/ and alignments/ subdirectories.

    Writes database.json and returns the putative V-J alignments the HMMs
    are built from (see putative_alignments).
    """
    base = Path(work_dir)
    fasta_path = base / "fasta"
    curated_path = base / "alignments"

    valignments: Alignments = {}
    jalignments: Alignments = {}
    all_valignments: Alignments = {}
    all_jalignments: Alignments = {}
    all_dalignments: Alignments = {}
    all_calignments: Alignments = {}

    # Discover any custom species present in fasta/ that aren't in the hardcoded lists
    _known_ig = set(all_species)
    _known_tr = set(all_tr_species)
    custom_ig = sorted(
        {f.stem[:-3] for f in fasta_path.glob("*_[HKL]V.fasta") if f.stem[:-3] not in _known_ig}
    )
    custom_tr = sorted(
        {f.stem[:-3] for f in fasta_path.glob("*_[ABGD]V.fasta") if f.stem[:-3] not in _known_tr}
    )

    ig_species = list(all_species) + custom_ig
    tr_species = list(all_tr_species) + custom_tr

    # IG and TR differ only in the species list, the chain letters, and whether
    # read_alignment is told which region to expect. TR deliberately passes no
    # region_name, which leaves read_alignment's mixed-region guard armed for it.
    for species_list, chains, banner, use_region in (
        (ig_species, "HKL", "IG", True),
        (tr_species, "ABGD", "TR", False),
    ):
        found: list[tuple[str, str]] = []
        for species in species_list:
            for chain_type in chains:
                if not (fasta_path / f"{species}_{chain_type}V.fasta").is_file():
                    continue
                found.append((species, chain_type))
                for gene, single, every in (
                    ("V", valignments, all_valignments),
                    ("J", jalignments, all_jalignments),
                ):
                    # Every allele goes to database.json; the HMMs are built
                    # from one allele per gene (hmm_alleles).
                    # A chain may have no J file; _warn_without_hmm reports it.
                    path = fasta_path / f"{species}_{chain_type}{gene}.fasta"
                    alleles = (
                        read_alignment(
                            path,
                            region_name=f"{gene}-REGION" if use_region else "",
                            exclude_pseudogenes=exclude_pseudogenes,
                            exclude_partial=exclude_partial,
                        )
                        if path.is_file()
                        else {}
                    )
                    every[(species, chain_type)] = alleles
                    single[(species, chain_type)] = hmm_alleles(
                        _without_tra_v(alleles) if (chain_type, gene) == ("D", "V") else alleles
                    )
        _report_species_chains(f"{banner} V/J", found)

    # D genes exist on the V-D-J chains only (IGH=H, TRB=B, TRD=D); C genes on
    # all. D-REGIONs are six-frame translations, so stop codons are allowed.
    for gene, ig_chains, tr_chains, region_name, store in (
        ("D", "H", "BD", "D-REGION", all_dalignments),
        ("C", "HKL", "ABGD", "C", all_calignments),
    ):
        for species_list, chains in ((ig_species, ig_chains), (tr_species, tr_chains)):
            for species in species_list:
                for chain_type in chains:
                    gene_fasta = fasta_path / f"{species}_{chain_type}{gene}.fasta"
                    if not gene_fasta.is_file():
                        continue
                    store[(species, chain_type)] = read_alignment(
                        gene_fasta,
                        region_name=region_name,
                        exclude_pseudogenes=exclude_pseudogenes,
                        exclude_partial=exclude_partial,
                        allow_stops=gene == "D",
                    )
        _report_species_chains(f"{gene} genes", list(store))

    # A species is found by its V files, so D or C genes for one with no V
    # (custom FASTA only; remote species are listed) were dropped unseen.
    listed = {(sp, c) for sp in ig_species for c in "HKL"} | {
        (sp, c) for sp in tr_species for c in "ABGD"
    }
    orphans = sorted(
        f"{key_to_label(f.stem[:-3])} {CHAIN_TYPE_TO_LOCUS[f.stem[-2]]}{f.stem[-1]}"
        for f in fasta_path.glob("*_[HKLABGD][DC].fasta")
        if (f.stem[:-3], f.stem[-2]) not in listed
    )
    if orphans:
        _warn(
            f"left out {len(orphans)} D/C gene file(s) for species with no V genes in "
            f"this build, which nothing can be numbered against: {_examples(orphans)}"
        )
    # A chain is found by its V file, so one with J genes but no V (an OGRDB
    # J-only set) built no HMM, and the no-HMM warning, which starts from the
    # V files, never named it.
    j_only = sorted(
        f"{key_to_label(f.stem[:-3])} {CHAIN_TYPE_TO_LOCUS[f.stem[-2]]}"
        for f in fasta_path.glob("*_[HKLABGD]J.fasta")
        if not (fasta_path / f"{f.stem[:-1]}V.fasta").is_file()
    )
    if j_only:
        _warn(
            f"no HMM for {len(j_only)} locus/loci with J genes but no V genes: {_examples(j_only)}"
        )

    # Sets gapped outside the IMGT frame are repaired (see regap.py); the
    # subset the HMMs are built from takes the same repaired alleles.
    # TRA V alleles a source wrote only to gap a TRD set's TRAVx/DVy genes,
    # for a species whose TRA the build does not have (TRA_CONTEXT_DIR).
    tra_context: Alignments = {
        (species, "A"): read_alignment(
            path,
            exclude_pseudogenes=exclude_pseudogenes,
            exclude_partial=exclude_partial,
        )
        for (species, chain_type) in all_valignments
        if chain_type == "D"
        and (species, "A") not in all_valignments
        and (path := fasta_path / TRA_CONTEXT_DIR / f"{species}_AV.fasta").is_file()
    }
    all_valignments, regapped, regap_report = regap.regap_nonconforming(
        all_valignments, tra_context
    )
    for entry in regapped:
        valignments[entry] = {
            key: all_valignments[entry][key] for key in valignments.get(entry, {})
        }
    if regap_report:
        _report(
            "  Repaired V germlines outside the IMGT frame:\n    " + "\n    ".join(regap_report)
        )

    valignments, _ = format_v_genes(valignments)
    jalignments = format_j_genes(jalignments)

    all_valignments, skipped = format_v_genes(all_valignments)
    # The HMM's alleles are picked before the conserved-Cys check, so a chain
    # whose every *01 lacks a Cys built no HMM though other alleles had both
    # (Bos taurus_Hereford IGH with exclude_pseudogenes off). Re-picked from
    # the usable alleles only then, so a chain that has an HMM keeps it byte
    # for byte.
    for entry, usable in all_valignments.items():
        if usable and not valignments.get(entry):
            candidates = _without_tra_v(usable) if entry[1] == "D" else usable
            valignments[entry] = hmm_alleles(candidates)
    j_cdr3 = j_cdr3_heads(all_jalignments)
    all_jalignments = format_j_genes(all_jalignments)

    # A reference that stops before 104 is IMGT's partial-in-3' record, not
    # a data error; said so, since the bare count read like one.
    short = [name for name, ends_early in skipped if ends_early]
    lacking = [name for name, ends_early in skipped if not ends_early]
    if short:
        _report(
            f"  Skipped {len(short)} V allele(s) whose reference ends before the "
            f"conserved Cys at IMGT 104 (IMGT's references partial in 3'): {_examples(short)}"
        )
    if lacking:
        _report(
            f"  Skipped {len(lacking)} V allele(s) without the conserved Cys at IMGT 23 "
            f"and/or 104: {_examples(lacking)}"
        )

    # Read NT sequences from fasta_nt/ if present (written by fetch modules when nt_output_dir is set)
    fasta_nt_path = base / "fasta_nt"
    v_nt_alignments: Alignments = {}
    j_nt_alignments: Alignments = {}
    d_nt_alignments: Alignments = {}
    # The same records as read, V genes gapped, for the germlines/ trees.
    nt_records: dict[tuple[str, str, str], nt_germlines.NtRecords] = {}

    if fasta_nt_path.is_dir():
        all_chain_species = [(sp, ct) for sp in ig_species for ct in "HKL"] + [
            (sp, ct) for sp in tr_species for ct in "ABGD"
        ]
        nt_found: list[tuple[str, str]] = []
        for species, chain_type in all_chain_species:
            loaded = []
            for gene_type, storage in (
                ("V", v_nt_alignments),
                ("J", j_nt_alignments),
                ("D", d_nt_alignments),
            ):
                nt_file = fasta_nt_path / f"{species}_{chain_type}{gene_type}.fasta"
                if nt_file.is_file():
                    records = read_nt_records(
                        nt_file,
                        exclude_pseudogenes=exclude_pseudogenes,
                        exclude_partial=exclude_partial,
                    )
                    if records:
                        nt_records[(species, chain_type, gene_type)] = records
                        storage[(species, chain_type)] = {
                            key: nt.replace(".", "").replace("-", "")
                            for key, (_, nt) in records.items()
                        }
                        loaded.append(gene_type)
            if loaded:
                nt_found.append((species, chain_type))
        _report_species_chains("NT sequences", nt_found)
        # igblastn calls from V_nt, so it holds the V alleles V does: the
        # filters drop the same records from both, but format_v_genes and
        # read_alignment's residue checks drop some from V alone. Matched on
        # the allele name: the two key their species differently.
        for entry in list(v_nt_alignments):
            in_v = {allele for _, allele in all_valignments.get(entry, {})}
            kept = {key: seq for key, seq in v_nt_alignments[entry].items() if key[1] in in_v}
            if kept:
                v_nt_alignments[entry] = kept
            else:
                del v_nt_alignments[entry]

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

    nt_germlines.write(
        base / "germlines",
        nt_records,
        all_valignments,
        {"V": v_nt_alignments, "J": j_nt_alignments, "D": d_nt_alignments},
    )

    alignments = putative_alignments(valignments, jalignments)
    _warn_without_hmm(all_valignments, valignments, jalignments, alignments)
    return alignments


# Skipped alleles named in the build output; the rest are counted.


def _report_species_chains(section: str, found: list[tuple[str, str]]) -> None:
    """One line per section naming each species once with its loci, e.g.
    ``IG V/J: Homo sapiens (IGH, IGK, IGL)``, as a config names them; nothing
    when *found* is empty."""
    if not found:
        return
    chains: dict[str, list[str]] = {}
    for species, chain_type in found:
        chains.setdefault(species, []).append(CHAIN_TYPE_TO_LOCUS[chain_type])
    _report(
        f"  {section}: "
        + "; ".join(f"{key_to_label(sp)} ({', '.join(cs)})" for sp, cs in chains.items())
    )


def _warn_without_hmm(
    all_valignments: Alignments,
    valignments: Alignments,
    jalignments: Alignments,
    alignments: dict[str, dict[str, str]],
) -> None:
    """Name the species/chains whose germlines reach database.json but get no
    HMM, which is built from the *01 V and J alleles (see hmm_alleles)."""
    missing = []
    for species, chain_type in all_valignments:
        if f"{species}_{chain_type}" in alignments:
            continue
        lacking = [
            gene
            for gene, single in (("V", valignments), ("J", jalignments))
            if not single.get((species, chain_type))
        ]
        missing.append(
            f"{key_to_label(species)} {chain_type} (no usable {' or '.join(lacking)} allele)"
        )
    if missing:
        _warn(
            f"no HMM for {len(missing)} species/chain(s), which are built "
            "from one V and one J allele per gene. Sequences are aligned against the "
            "other species' HMMs for that chain (and not numbered if there are none); "
            "these alleles still compete in germline calls:\n    " + "\n    ".join(missing)
        )
