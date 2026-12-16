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

import math
import sys
from pathlib import Path
from typing import Any

import pyhmmer
from pyhmmer.easel import Alphabet, DigitalSequenceBlock, TextMSA, TextSequence
from pyhmmer.plan7 import Background, Builder, HMMFile

from ...loci import CHONDRICHTHYES_LABELS, IG_CHAINS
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

# The FR1 column IMGT leaves empty in a short IG FR1 (human IGHV3, IGLV).
_IG_FR1_GAP = 10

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
    if not genes or key_to_label(species) in CHONDRICHTHYES_LABELS:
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
    return {h.name.rsplit("_", 1)[1]: h for h in hmms}


def _residue_columns(numbering: list[Any], start: int) -> dict[int, int]:
    """IMGT column (1–104, insertions left out) → sequence index of its residue."""
    cols: dict[int, int] = {}
    index = start
    for (position, code), residue in numbering:
        if residue == "-":
            continue
        if code == " " and position <= 104:
            cols[position] = index
        index += 1
    return cols


def _pinned_prefix(prefix: str, anchor: int, seed: Any) -> dict[int, int] | None:
    """Residue index → IMGT column (1 to ``anchor - 1``) for *prefix*, the
    residues of a V-REGION before the one on column *anchor*: the seed's
    Viterbi path, with the first residue on IMGT 1 and the path ending in the
    anchor's match state. A residue the path inserts is left out. None when
    no path fits.

    The path inserts only when the residues outnumber the columns and
    deletes only when the columns outnumber the residues, so no residue loses
    its column to make room for a gap: IMGT puts length variation in the
    CDRs, not in a framework the seed happens to gap. On an IG chain the
    first column left empty is IMGT 10, IMGT's FR1 gap, wherever the seed's
    emissions would put it (fish IGHV9 FR1 ``VVLTQSEQS.V``); only further
    empty columns follow the seed."""
    n, last = len(prefix), anchor - 1
    if not n or last < 1:
        return None
    alphabet = seed.alphabet
    background = Background(alphabet).residue_frequencies
    codes = [alphabet.symbols.index(c) if c in alphabet.symbols[:20] else -1 for c in prefix]
    t = [
        [math.log(p) if p > 0 else -math.inf for p in row] for row in seed.transition_probabilities
    ]
    mm, mi, md, im, ii, dm, dd = range(7)

    def emit(table: Any, k: int, x: int) -> float:
        return math.log(table[k][x] / background[x]) if x >= 0 else 0.0

    neg = -math.inf
    may_insert, may_delete = n > last, n < last
    ig_chain = str(seed.name).rsplit("_", 1)[-1] in IG_CHAINS
    empty = _IG_FR1_GAP if ig_chain and may_delete and last >= _IG_FR1_GAP else None
    # M/I/D[i][k]: best score with residue i last emitted (M or I, after node
    # k) or with node k deleted after residue i; back-pointers alongside.
    m = [[neg] * (last + 1) for _ in range(n)]
    ins = [[neg] * (last + 1) for _ in range(n)]
    d = [[neg] * (last + 1) for _ in range(n)]
    back: dict[tuple[str, int, int], tuple[str, int, int] | None] = {("M", 0, 1): None}
    m[0][1] = emit(seed.match_emissions, 1, codes[0])
    for i in range(n):
        for k in range(1, last + 1):
            if i and k > 1 and k != empty:
                options = [
                    (m[i - 1][k - 1] + t[k - 1][mm], ("M", i - 1, k - 1)),
                    (ins[i - 1][k - 1] + t[k - 1][im], ("I", i - 1, k - 1)),
                    (d[i - 1][k - 1] + t[k - 1][dm], ("D", i - 1, k - 1)),
                ]
                score, prev = max(options, key=lambda o: o[0])
                if score > neg:
                    m[i][k] = score + emit(seed.match_emissions, k, codes[i])
                    back[("M", i, k)] = prev
            if i and may_insert:
                options = [
                    (m[i - 1][k] + t[k][mi], ("M", i - 1, k)),
                    (ins[i - 1][k] + t[k][ii], ("I", i - 1, k)),
                ]
                score, prev = max(options, key=lambda o: o[0])
                if score > neg:
                    ins[i][k] = score + emit(seed.insert_emissions, k, codes[i])
                    back[("I", i, k)] = prev
            if k > 1 and may_delete:
                options = [
                    (m[i][k - 1] + t[k - 1][md], ("M", i, k - 1)),
                    (d[i][k - 1] + t[k - 1][dd], ("D", i, k - 1)),
                ]
                score, prev = max(options, key=lambda o: o[0])
                if score > neg:
                    d[i][k] = score
                    back[("D", i, k)] = prev
    # Into the anchor's match state from the last prefix residue.
    ends = [
        (m[n - 1][last] + t[last][mm], ("M", n - 1, last)),
        (ins[n - 1][last] + t[last][im], ("I", n - 1, last)),
        (d[n - 1][last] + t[last][dm], ("D", n - 1, last)),
    ]
    score, state = max(ends, key=lambda o: o[0])
    if score == neg:
        return None
    columns: dict[int, int] = {}
    node: tuple[str, int, int] | None = state
    while node is not None:
        kind, i, k = node
        if kind == "M":
            columns[i] = k
        node = back[node]
    return columns


def _pin_first_residue(
    numbering: list[Any], start: int, sequence: str, seed: pyhmmer.plan7.HMM[Alphabet]
) -> tuple[list[Any], int]:
    """*numbering* with the V-REGION's first residue on IMGT 1.

    The seed's local alignment may start a few residues in and leave the
    first ones out: IMGT 1 of rabbit IGHV, a salmonid IGHV's leading Gly, a
    whole FR1 the human seed does not recognise. The residues before the
    first one on column 11 or later are laid onto the columns before it by
    the seed's own path, with the first residue pinned to IMGT 1; the rest of
    the numbering is kept."""
    cols = _residue_columns(numbering, start)
    if cols.get(1) == 0:
        return numbering, start
    first = min(cols, default=None)
    if first is None:
        return numbering, start
    anchor = min((c for c in cols if c >= max(11, first)), default=None)
    if anchor is None:
        return numbering, start
    head = _pinned_prefix(sequence[: cols[anchor]], anchor, seed)
    if head is None:
        return numbering, start
    # Residues the path inserts stay in the numbering, on an insertion code,
    # so the residues after Cys104 are still counted from the right index.
    pinned: list[Any] = []
    column = 1
    for i in range(cols[anchor]):
        if i in head:
            column = head[i]
            pinned.append(((column, " "), sequence[i]))
        else:
            pinned.append(((column, "A"), sequence[i]))
    rest = [entry for entry in numbering if entry[1] != "-" and entry[0][0] >= anchor]
    return pinned + rest, 0


def regap_sequences(
    sequences: list[str],
    seed: pyhmmer.plan7.HMM[Alphabet],
    starts_at_one: list[bool] | None = None,
) -> list[str | None]:
    """IMGT-gap each ungapped V against *seed*; None where it does not align.

    Where *starts_at_one* says a V's first residue is IMGT 1 (IMGT's own
    gapping fills column 1, so the V-REGION is not 5'-partial), the first
    residue is kept on IMGT 1 (see :func:`_pin_first_residue`)."""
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
            i = int(hit.name)
            domain = max(hit.domains, key=lambda d: d.score)
            states = _hmm_alignment_to_states(domain, 0, 1, len(sequences[i]), seed.M)
            numbering, start, _end = number_imgt(states, sequences[i])
            if numbering and start is not None:
                if starts_at_one is not None and starts_at_one[i]:
                    numbering, start = _pin_first_residue(numbering, start, sequences[i], seed)
                out[i] = _gapped_from_numbering(numbering, start, sequences[i])
    return out


def _drop_columns(genes: GeneDict, positions: list[int]) -> GeneDict:
    dropped = {p - 1 for p in positions}
    return {k: "".join(c for i, c in enumerate(s) if i not in dropped) for k, s in genes.items()}


def _repair(
    species: str,
    chain_type: str,
    genes: GeneDict,
    seeds: dict[str, pyhmmer.plan7.HMM[Alphabet]],
    tra_columns: list[int] | None = None,
) -> tuple[GeneDict, list[str], list[int] | None]:
    """*genes* repaired when out of frame, report lines, and the insertion
    columns dropped (None when none were).

    *tra_columns*, for a TRD set, are the insertion columns its species' TRA
    set dropped. IMGT/V-QUEST gaps mouse TRDV with TRA's columns, left empty,
    which the fill-share test cannot see; dropping TRA's puts them in frame.
    """
    if not needs_regap(species, chain_type, genes):
        return genes, [], None
    if tra_columns and all(
        len(s) >= max(tra_columns) and all(s[p - 1] in (_GAP, "-") for p in tra_columns)
        for s in genes.values()
    ):
        out = _drop_columns(genes, tra_columns)
        if not _mostly_out_of_frame(out, chain_type):
            columns = ", ".join(map(str, tra_columns))
            return (
                out,
                [f"{species} {chain_type}: dropped TRA's insertion columns at {columns}"],
                None,
            )
    collapsed = _drop_insertion_columns(genes, chain_type)
    if collapsed is not None:
        repaired, positions = collapsed
        line = (
            f"{species} {chain_type}: dropped insertion columns at {', '.join(map(str, positions))}"
        )
        return repaired, [line], positions
    if not seeds:
        seeds.update(_load_seeds())
    seed = seeds.get(chain_type)
    if seed is None:
        return (
            genes,
            [f"{species} {chain_type}: out of IMGT frame, no seed HMM for this chain"],
            None,
        )
    keys = list(genes)
    new = regap_sequences(
        [genes[k].replace(_GAP, "").replace("-", "") for k in keys],
        seed,
        [genes[k][:1] not in (_GAP, "-", "") for k in keys],
    )
    repaired = {k: (n if n is not None else genes[k]) for k, n in zip(keys, new)}
    aligned = sum(n is not None for n in new)
    return repaired, [f"{species} {chain_type}: re-gapped {aligned} of {len(keys)} V alleles"], None


def regap_nonconforming(
    all_v: Alignments,
    tra_context: Alignments | None = None,
) -> tuple[Alignments, set[tuple[str, str]], list[str]]:
    """Repair every out-of-frame set in *all_v*.

    Returns the updated alignments, the (species, chain) sets that changed,
    and report lines. Alleles the seed cannot align keep their original
    gapping, so the conserved-Cys check still drops them.

    *tra_context* holds TRA V alleles, keyed ``(species, "A")``, for species
    whose TRD the build has without TRA: they are repaired as the TRA set
    would be, to gap the TRD set's TRAVx/DVy genes, and are not returned.
    """
    seeds: dict[str, pyhmmer.plan7.HMM[Alphabet]] = {}
    regapped: set[tuple[str, str]] = set()
    report: list[str] = []
    result: Alignments = dict(all_v)
    # TRA's repair, original alleles and dropped insertion columns, per species.
    tra: dict[str, tuple[GeneDict, GeneDict, list[int] | None]] = {}
    # TRD after TRA: a TRAVx/DVy V in a TRD set is the TRA allele, gapped
    # with TRA's insertion columns. It takes TRA's repaired gapping, and only
    # the TRD set's own alleles decide whether that set is out of frame.
    # Judged with them, mouse TRD (32 TRAV/DV of 43) was re-gapped whole,
    # which moved the gaps of TRD alleles IMGT had in frame (TRDV2 gained an
    # FR2 gap). A TRD-only build takes TRA from *tra_context*.
    for species, chain_type in sorted(all_v, key=lambda entry: entry[1] == "D"):
        genes = all_v[(species, chain_type)]
        shared: GeneDict = {}
        tra_columns: list[int] | None = None
        if chain_type == "D":
            context = (tra_context or {}).get((species, "A"))
            if species not in tra and context:
                repaired_context, _, columns = _repair(species, "A", context, seeds)
                tra[species] = (context, repaired_context, columns)
            if species in tra:
                original, repaired_tra, tra_columns = tra[species]
                shared = {
                    key: repaired_tra[key]
                    for key, seq in genes.items()
                    if original.get(key) == seq and key in repaired_tra
                }
        own = {key: seq for key, seq in genes.items() if key not in shared}
        repaired, lines, columns = _repair(species, chain_type, own, seeds, tra_columns)
        report.extend(lines)
        if chain_type == "A":
            tra[species] = (genes, repaired, columns)
        updated = {key: shared[key] if key in shared else repaired[key] for key in genes}
        if updated != genes:
            result[(species, chain_type)] = updated
            regapped.add((species, chain_type))
            if any(shared[key] != genes[key] for key in shared):
                report.append(
                    f"{species} {chain_type}: {len(shared)} TRAVx/DVy V alleles take "
                    "TRA's repaired gapping"
                )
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
