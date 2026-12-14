"""Nucleotide V, D and J germlines installed beside the database, for other tools.

Two trees, each with one directory per species::

    germlines/source/<Species_key>/<LOCUS>V.fasta, <LOCUS>D.fasta, <LOCUS>J.fasta
    germlines/gracer/<Species_key>/...

V genes are IMGT-gapped nucleotides (``...`` for each empty IMGT codon); D and
J are ungapped, as in IMGT's own files. The trees differ only in V gapping.

* ``source`` keeps each V's gapping as its source published it.
* ``gracer`` gaps each V as database.json gaps its amino-acid V. That differs
  only where the build repaired a set gapped outside the IMGT frame
  (regap.py). A V in two chains' sets (TRAVx/DVy) is gapped as in the first,
  TRA, in both files.

A V whose codons cannot be laid on gracer's gapping keeps its source gapping
in both trees. That happens to an allele that filled an insertion column the
repair dropped. A V its source gave ungapped (custom FASTA) carries gracer's
gapping in both.

Every allele is the one database.json holds (``V_nt``, ``J_nt``, ``D_nt``),
filtered the same way, and every V ungaps to its ``V_nt`` sequence, which the
igblastn database holds. Change-O's MakeDb needs exactly that to gap
IgBLAST's alignments. Change-O keys germlines by allele name alone, which
species share, so a species gets its own directory, which ``MakeDb -r`` takes
as it is.
"""

from __future__ import annotations

from pathlib import Path

from ...loci import CHAIN_TYPE_TO_LOCUS
from .. import key_to_label
from ..builder._common import _examples, _report
from ..translate import _CODON_TABLE, _translate_gapped_nt

# (species key, allele) → (FASTA header, nucleotide sequence as the source gave it)
NtRecords = dict[tuple[str, str], tuple[str, str]]

TREES = ("source", "gracer")
_V_COLUMNS = 108


def _ungap(nt: str) -> str:
    return nt.replace(".", "").replace("-", "")


def gap_like(nt: str, aa: str) -> str | None:
    """*nt*, a V's nucleotides as its source gave them (IMGT-gapped or not),
    gapped as the amino-acid *aa* is ('.' = an empty IMGT position).

    Each complete codon goes to the column of the residue it encodes, in
    order. A partial codon (the first of a 5'-partial V, ``..g``) goes to the
    empty column just before the next residue. The nucleotides after the
    last residue *aa* places (past IMGT 108, or after a stop codon) follow it
    as they are. None when the codons do not encode *aa*'s residues, or a
    partial codon has no free column. The result always ungaps to *nt*'s
    nucleotides.
    """
    nt = nt.replace("-", ".")
    chunks = [nt[i : i + 3] for i in range(0, len(nt), 3)]
    residues = [i for i, c in enumerate(chunks) if len(c) == 3 and "." not in c]
    columns = [j for j, a in enumerate(aa) if a not in ".-"]
    if not columns or len(columns) > len(residues):
        return None
    out = ["..."] * (columns[-1] + 1)
    for i, j in zip(residues, columns):
        if _CODON_TABLE.get(chunks[i].upper(), "X") != aa[j]:
            return None
        out[j] = chunks[i]
    last = residues[len(columns) - 1]
    next_residue = 0
    for i, chunk in enumerate(chunks[:last]):
        if i in residues or not chunk.strip("."):
            continue
        while residues[next_residue] < i:
            next_residue += 1
        column = columns[next_residue] - 1
        floor = columns[next_residue - 1] if next_residue else -1
        if column <= floor or out[column] != "...":
            return None
        out[column] = chunk
    gapped = ("".join(out) + "".join(chunks[last + 1 :])).rstrip(".")
    return gapped if _ungap(gapped) == _ungap(nt) else None


def _gracer_gapping(nt: str, aa: str) -> str | None:
    """*nt* as it is when database.json's *aa* keeps its source's gapping;
    else :func:`gap_like`."""
    if "." in nt or "-" in nt:
        source_aa = _translate_gapped_nt(nt.replace("-", "."))[:_V_COLUMNS]
        if source_aa.rstrip(".") == aa.rstrip("."):
            return nt
    return gap_like(nt, aa)


def write(
    out_dir: Path,
    records: dict[tuple[str, str, str], NtRecords],
    v_aa: dict[tuple[str, str], dict[tuple[str, str], str]],
    kept: dict[str, dict[tuple[str, str], dict[tuple[str, str], str]]],
) -> None:
    """Write both trees under *out_dir*.

    *records*: (species key, chain, gene type) → that fasta_nt/ file's
    records. *v_aa*: database.json's amino-acid V alleles, 108 columns, by
    (species key, chain). *kept*: gene type → the alleles database.json keeps,
    by (species key, chain); only those are written."""
    # Named once each, though a TRAVx/DVy V is written in two files.
    source_gapping: dict[str, None] = {}
    left_out: dict[str, None] = {}
    # A V in two chains' sets (TRAVx/DVy in TRA and TRD) takes the first
    # chain's gapping in both files, in database.json's chain order: the two
    # sets may be repaired differently, and a tool reading the species'
    # directory (Change-O) keeps one record per allele name.
    first_gapping: dict[tuple[str, str, str], str | None] = {}
    for (species, chain, gene_type), recs in records.items():
        alleles = kept.get(gene_type, {}).get((species, chain), {})
        aa_by_allele = {allele: aa for (_, allele), aa in v_aa.get((species, chain), {}).items()}
        lines: dict[str, list[str]] = {tree: [] for tree in TREES}
        for key, (header, nt) in recs.items():
            if key not in alleles:
                continue
            if gene_type != "V":
                source = gracer = _ungap(nt)
            else:
                if (species, key[1], nt) not in first_gapping:
                    aa = aa_by_allele.get(key[1])
                    first_gapping[(species, key[1], nt)] = (
                        _gracer_gapping(nt, aa) if aa is not None else None
                    )
                gapped = first_gapping[(species, key[1], nt)]
                name = f"{key[1]} ({key_to_label(species)})"
                if "." in nt or "-" in nt:
                    source = nt.replace("-", ".")
                    gracer = gapped or source
                    if gapped is None:
                        source_gapping[name] = None
                elif gapped is not None:
                    source = gracer = gapped
                else:
                    # No gapping to give it: an ungapped V among gapped ones
                    # would mislead every tool that reads IMGT columns.
                    left_out[name] = None
                    continue
            lines["source"].append(f">{header}\n{source}\n")
            lines["gracer"].append(f">{header}\n{gracer}\n")
        for tree, entries in lines.items():
            if not entries:
                continue
            species_dir = out_dir / tree / species
            species_dir.mkdir(parents=True, exist_ok=True)
            path = species_dir / f"{CHAIN_TYPE_TO_LOCUS[chain]}{gene_type}.fasta"
            path.write_text("".join(entries), encoding="utf-8")
    if source_gapping:
        _report(
            f"  Nucleotide germlines: {len(source_gapping)} V allele(s) keep their "
            "source's gapping in germlines/gracer/ too, since their codons do not fit "
            f"gracer's: {_examples(list(source_gapping))}"
        )
    if left_out:
        _report(
            f"  Nucleotide germlines: left out {len(left_out)} ungapped V allele(s) "
            f"whose codons do not fit gracer's gapping: {_examples(list(left_out))}"
        )
