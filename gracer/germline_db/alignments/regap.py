"""Re-gap V germlines whose IMGT gapping is not in the IMGT unique-numbering frame.

The HMMs are trained on IMGT-gapped V germlines, one column per IMGT position
1–108, so a germline gapped in any other frame trains a shifted model. Two
upstream conventions break the frame:

* IMGT/GENE-DB and the IMGT/V-QUEST reference give some species a column for
  every insertion any allele carries, gapped in all other alleles (macaque
  IGHV has columns at 16 and 28 that one and two alleles fill). Every allele
  then misses the conserved Cys at 23 and 104, so ``format_v_genes`` used to
  drop the whole set: no HMM for macaque, rat, cat, horse or trout IGHV.
  ANARCI ships a ``rhesus_H`` HMM trained on such an alignment.
* A source can place a framework deletion where IMGT does not: OGRDB puts the
  macaque lambda FWR1 deletion at IMGT 20 instead of 10, which shifts IMGT
  10–19 on every lambda that HMM numbers.

A species/chain set whose alleles mostly break the frame is repaired in one of
two ways. When the frame breaks only on insertion columns, framework columns
that a few alleles fill and the rest gap (mouse TRAV has them at 9 and 86),
those columns are dropped and the set keeps IMGT's own gapping; the alleles
that filled one lose that residue, as any insertion does in the 108-column
frame. Otherwise the set is re-gapped: each ungapped V is aligned to a V-only seed HMM for its chain and numbered with the
IMGT scheme, which places CDR gaps by IMGT's length rules. The seed is a
fixed file (``seed_v.hmm``, human IMGT/GENE-DB 2026-09-14), so re-gapping
does not depend on which other species a build contains and a lockfile
still reproduces its database byte for byte. Re-gapping human, mouse and
alpaca germlines this way gives back IMGT's own gapping for 1,084 of 1,089
alleles; the rest differ by one framework position in a rare allele.

Sets that conform keep IMGT's gapping, so the default build is unchanged.
VNAR sets are left alone: they have no CDR2 and their own framework.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pyhmmer
from pyhmmer.easel import Alphabet, DigitalSequenceBlock, TextMSA, TextSequence
from pyhmmer.plan7 import Background, Builder, HMMFile

from ...loci import IG_CHAINS, VNAR_SPECIES_LABELS
from ...paths import PIPELINE_DIR
from .. import key_to_label

SEED_HMM = PIPELINE_DIR / "seed_v.hmm"

# IMGT framework positions. Internal gaps elsewhere (CDR1, CDR2, the CDR3 head
# at 105-108) are placed by IMGT's length rules and say nothing about the frame.
_FRAMEWORK = frozenset(range(1, 27)) | frozenset(range(39, 56)) | frozenset(range(66, 105))
# The framework positions human and mouse IG V germlines leave gapped:
# IGHV 10 and 73, IGKV 73, 81 and 82, IGLV 10, 73, 81 and 82 (GENE-DB
# 2026-09-14; every other internal framework gap is in <= 0.5% of alleles).
_IG_FRAMEWORK_GAPS = frozenset({10, 73, 81, 82})

_V_COLUMNS = 108
_GAP = "."
# A framework column filled by at most this share of a set's alleles is taken
# for an insertion column (mouse TRAV: 2 and 1 of 235 alleles).
_INSERTION_COLUMN_SHARE = 0.1

# (species key, allele) → gapped amino-acid V, as alignments.formatting reads it.
GeneDict = dict[tuple[str, str], str]
Alignments = dict[tuple[str, str], GeneDict]


def _in_frame(sequence: str, chain_type: str) -> bool:
    """Whether a gapped V has the conserved Cys at IMGT 23 and 104 and, for
    IG chains, no internal framework gap outside IMGT's usual positions."""
    if len(sequence) < 104 or sequence[22] != "C" or sequence[103] != "C":
        return False
    if chain_type not in IG_CHAINS:
        return True  # TCR framework gapping varies too much to judge by position
    first = next((i for i, c in enumerate(sequence) if c != _GAP), 0)
    return not any(
        c == _GAP and i > first and i + 1 in _FRAMEWORK and i + 1 not in _IG_FRAMEWORK_GAPS
        for i, c in enumerate(sequence[:104])
    )


def _mostly_out_of_frame(genes: GeneDict, chain_type: str) -> bool:
    out = sum(not _in_frame(s, chain_type) for s in genes.values())
    return 2 * out > len(genes)


def needs_regap(species: str, chain_type: str, genes: GeneDict) -> bool:
    """A set is repaired when most of its alleles are out of frame."""
    if not genes or key_to_label(species) in VNAR_SPECIES_LABELS:
        return False
    return _mostly_out_of_frame(genes, chain_type)


def _drop_insertion_columns(
    genes: GeneDict,
    chain_type: str,
) -> tuple[GeneDict, list[int]] | None:
    """*genes* without its insertion columns, and their IMGT positions as
    gapped (1-based), when dropping them puts most alleles in frame."""
    width = max(map(len, genes.values()))
    filled = [0] * width
    for s in genes.values():
        for i, c in enumerate(s):
            if c not in ".-":
                filled[i] += 1
    limit = _INSERTION_COLUMN_SHARE * len(genes)
    drop = [i for i in range(min(width, 104)) if i + 1 in _FRAMEWORK and 0 < filled[i] <= limit]
    if not drop:
        return None
    dropped = set(drop)
    out = {k: "".join(c for i, c in enumerate(s) if i not in dropped) for k, s in genes.items()}
    if _mostly_out_of_frame(out, chain_type):
        return None
    return out, [i + 1 for i in drop]


def _gapped_from_numbering(numbering: list[Any], start: int, sequence: str) -> str:
    """The 108-column IMGT-gapped V from an IMGT numbering.

    Positions 1–104 come from the numbering; residues on insertion codes have
    no column and are left out. The residues after Cys104 run on from 105, as
    in IMGT's germline files: the scheme's CDR3 rules assume a full junction,
    and a germline V stops a few residues into it.
    """
    cols: dict[int, str] = {}
    index, index_104 = start, None
    for (position, code), residue in numbering:
        if residue == "-":
            continue
        if code == " " and position <= 104:
            cols[position] = residue
            if position == 104:
                index_104 = index
        index += 1
    if index_104 is not None:
        for offset, residue in enumerate(sequence[index_104 + 1 : index_104 + 5]):
            cols[105 + offset] = residue
    return "".join(cols.get(p, _GAP) for p in range(1, _V_COLUMNS + 1))


def _load_seeds() -> dict[str, pyhmmer.plan7.HMM[Alphabet]]:
    with HMMFile(SEED_HMM) as fh:
        hmms = list(fh)
    return {hmm_name(h).rsplit("_", 1)[1]: h for h in hmms}


def hmm_name(hmm: Any) -> str:
    name = hmm.name
    return name.decode() if isinstance(name, bytes) else str(name)


def regap_sequences(sequences: list[str], seed: pyhmmer.plan7.HMM[Alphabet]) -> list[str | None]:
    """IMGT-gap each ungapped V against *seed*; None where it does not align."""
    # Imported here: the numbering package loads germline tables lazily and is
    # not otherwise needed to build a database.
    from ...numbering.hmm import _hmm_alignment_to_states
    from ...numbering.schemes import number_imgt

    alphabet = Alphabet.amino()
    block: DigitalSequenceBlock[Alphabet] = DigitalSequenceBlock(
        alphabet,
        [
            TextSequence(name=str(i).encode(), sequence=s).digitize(alphabet)
            for i, s in enumerate(sequences)
        ],
    )
    out: list[str | None] = [None] * len(sequences)
    for hits in pyhmmer.hmmer.hmmsearch([seed], block, E=1e5, domE=1e5, Z=1, domZ=1, cpus=1):
        for hit in hits:
            i = int(hit.name.decode() if isinstance(hit.name, bytes) else hit.name)
            domain = max(hit.domains, key=lambda d: d.score)
            states = _hmm_alignment_to_states(domain, 0, 1, len(sequences[i]), seed.M)
            numbering, start, _end = number_imgt(states, sequences[i])
            if numbering and start is not None:
                out[i] = _gapped_from_numbering(numbering, start, sequences[i])
    return out


def regap_nonconforming(
    all_v: Alignments,
) -> tuple[Alignments, set[tuple[str, str]], list[str]]:
    """Repair every out-of-frame set in *all_v*.

    Returns the updated alignments, the (species, chain) sets that changed,
    and report lines. Alleles the seed cannot align keep their original
    gapping, so the conserved-Cys check still drops them.
    """
    seeds: dict[str, pyhmmer.plan7.HMM[Alphabet]] | None = None
    regapped: set[tuple[str, str]] = set()
    report: list[str] = []
    result: Alignments = dict(all_v)
    for (species, chain_type), genes in all_v.items():
        if not needs_regap(species, chain_type, genes):
            continue
        collapsed = _drop_insertion_columns(genes, chain_type)
        if collapsed is not None:
            result[(species, chain_type)], positions = collapsed
            regapped.add((species, chain_type))
            report.append(
                f"{species} {chain_type}: dropped insertion columns at "
                f"{', '.join(map(str, positions))}"
            )
            continue
        if seeds is None:
            seeds = _load_seeds()
        seed = seeds.get(chain_type)
        if seed is None:
            report.append(f"{species} {chain_type}: out of IMGT frame, no seed HMM for this chain")
            continue
        keys = list(genes)
        new = regap_sequences([genes[k].replace(_GAP, "").replace("-", "") for k in keys], seed)
        result[(species, chain_type)] = {
            k: (n if n is not None else genes[k]) for k, n in zip(keys, new)
        }
        regapped.add((species, chain_type))
        aligned = sum(n is not None for n in new)
        report.append(f"{species} {chain_type}: re-gapped {aligned} of {len(keys)} V alleles")
    return result, regapped, report


def build_seed(database_json: Path, out: Path = SEED_HMM) -> None:
    """Write V-only seed HMMs (columns 1–108) from the human V germlines of a
    database.json: the *01 alleles with both conserved Cys, one HMM per chain."""
    import json

    db = json.loads(database_json.read_text())
    alphabet = Alphabet.amino()
    builder = Builder(alphabet, architecture="hand")
    background = Background(alphabet)
    hmms = []
    for chain_type in ("H", "K", "L", "A", "B", "G", "D"):
        alleles = db["V"].get(chain_type, {}).get("Homo sapiens", {})
        rows = [
            TextSequence(name=allele.encode(), sequence=seq[:_V_COLUMNS])
            for allele, seq in alleles.items()
            if allele.endswith("*01") and seq[22] == "C" and seq[103] == "C"
        ]
        if not rows:
            continue
        msa = TextMSA(name=f"seed_{chain_type}".encode(), sequences=rows)
        msa.reference = "x" * _V_COLUMNS
        hmm, _, _ = builder.build_msa(msa.digitize(alphabet), background)
        hmm.creation_time = None
        hmm.command_line = None
        hmms.append(hmm)
    with open(out, "wb") as fh:
        for hmm in hmms:
            hmm.write(fh)


if __name__ == "__main__":
    # python -m gracer.germline_db.alignments.regap <database.json>  — regenerate seed_v.hmm
    build_seed(Path(sys.argv[1]))
