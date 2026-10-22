"""Renumber the antibody / TCR chains of a PDB or mmCIF structure.

:func:`renumber` reads a structure, numbers every protein chain in one
:func:`~gracer.runner.core.number` call, and rewrites each residue's id to its
position under the scheme, so structures can be compared position by
position. Nothing about the numbering itself is specific to structures: a
domain's numbered residues are exactly ``sequence[start:end + 1]`` in order,
so sequence index *i* is the *i*-th protein residue of the chain.

Residues outside a numbered domain keep a number that cannot collide:

- before the first domain (tags, signal peptide): counting down to 0, so the
  residue just before the domain is 0 whatever position the domain starts at;
- after a domain (constant domain, linker, tags): counting up from one past
  the scheme's last position (IMGT 129, Kabat light 108, ...), or one past the
  domain's last numbered position if that is higher;
- every further domain in a chain (scFv, bispecific, single-chain TCR) is
  offset by 1000, so an scFv's second domain starts at 1001 and the linker
  continues the first domain's numbering.

Chains with no numbered domain are left untouched. Hetero residues that are
not amino acids (waters, ligands) keep their numbers, except one whose number
a protein residue now holds, which moves past the chain's highest number.
Only the first model is kept.
"""

from __future__ import annotations

import gzip
import io
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Iterable

from .exceptions import AlignmentError, GracerError, SchemeError
from .loci import CHAIN_TYPE_TO_LOCUS
from .output.regions import _REGION_DEFS, _region_key

if TYPE_CHECKING:
    from Bio.PDB.Structure import Structure

    from .models import SequenceResult

__all__ = ["ChainBreak", "RenumberedStructure", "ResidueMapping", "renumber"]

#: Added to the numbers of the k-th domain of a chain (k = 0, 1, ...).
DOMAIN_OFFSET = 1000

# A peptide C-N bond is 1.33 Å; anything past 2 Å is not bonded. Without
# backbone C/N atoms, consecutive CA atoms sit 3.8 Å apart.
_MAX_PEPTIDE_CN = 2.0
_MAX_CONSECUTIVE_CA = 4.2

_FORMATS = {".pdb": "pdb", ".ent": "pdb", ".cif": "cif", ".mmcif": "cif"}

ResidueId = tuple[int, str]


@dataclass(frozen=True)
class ResidueMapping:
    """One residue of a renumbered chain: its id before and after.

    ``domain`` indexes the chain's ``SequenceResult.domains`` (None outside
    every domain); ``locus`` is that domain's AIRR locus.
    """

    chain: str
    resname: str
    old_resseq: int
    old_icode: str
    new_resseq: int
    new_icode: str
    domain: int | None
    locus: str | None


@dataclass(frozen=True)
class ChainBreak:
    """Two residues adjacent in a domain's sequence but not bonded in the
    structure (missing density). ``before`` / ``after`` are original ids."""

    chain: str
    domain: int
    before: ResidueId
    after: ResidueId
    distance: float


@dataclass
class RenumberedStructure:
    """What :func:`renumber` returns.

    ``structure`` is the renumbered Biopython structure; ``chains`` holds the
    numbering result of every protein chain, keyed by chain id; ``residues``
    maps each protein residue of a numbered chain to its new id, plus any
    hetero residue (water, ligand) that had to move.
    """

    structure: Structure
    scheme: str
    chains: dict[str, SequenceResult]
    residues: list[ResidueMapping]
    chain_breaks: list[ChainBreak]

    def save(self, path: str | Path | IO[str], fmt: str | None = None) -> None:
        """Write the structure as PDB or mmCIF (``fmt`` "pdb" / "cif"), by
        default inferred from the file extension; ``.gz`` compresses."""
        if fmt is None:
            if not isinstance(path, (str, Path)):
                raise GracerError("Pass fmt='pdb' or fmt='cif' when writing to a stream.")
            fmt, _ = _format_of(path)
        if fmt not in ("pdb", "cif"):
            raise GracerError(f"Unknown structure format {fmt!r}; expected 'pdb' or 'cif'.")
        if fmt == "pdb":
            self._check_pdb_limits()
        from Bio.PDB.mmcifio import MMCIFIO
        from Bio.PDB.PDBIO import PDBIO

        writer: Any = PDBIO() if fmt == "pdb" else MMCIFIO()
        writer.set_structure(self.structure)
        # PDBIO seeks in its handle, which a pipe cannot do.
        buf = io.StringIO()
        writer.save(buf)
        if isinstance(path, (str, Path)):
            with _open(path, "wt") as fh:
                fh.write(buf.getvalue())
        else:
            path.write(buf.getvalue())

    def save_mapping(self, path: str | Path | IO[str]) -> None:
        """Write ``residues`` as TSV, one row per residue."""
        lines = ["chain\tresname\told_number\tnew_number\tdomain\tlocus"]
        for r in self.residues:
            lines.append(
                "\t".join(
                    (
                        r.chain,
                        r.resname,
                        f"{r.old_resseq}{r.old_icode.strip()}",
                        f"{r.new_resseq}{r.new_icode.strip()}",
                        "" if r.domain is None else str(r.domain),
                        r.locus or "",
                    )
                )
            )
        text = "\n".join(lines) + "\n"
        if isinstance(path, (str, Path)):
            with _open(path, "wt") as fh:
                fh.write(text)
        else:
            path.write(text)

    def _check_pdb_limits(self) -> None:
        for chain in self.structure[0]:
            if len(chain.id) > 1:
                raise GracerError(
                    f"Chain id {chain.id!r} does not fit the PDB format's one character; "
                    "write mmCIF instead."
                )
            for residue in chain:
                if not -999 <= residue.id[1] <= 9999:
                    raise GracerError(
                        f"Chain {chain.id} residue {residue.id[1]} does not fit the PDB "
                        "format's four columns; write mmCIF instead."
                    )


def renumber(
    structure: str | Path | Structure,
    scheme: str = "imgt",
    *,
    restrict: Iterable[str] | None = None,
    species: list[str] | None = None,
    score_threshold: float | None = None,
    backend: str = "hmmer",
    database: str = "germline",
) -> RenumberedStructure:
    """Renumber the antibody / TCR chains of a structure under ``scheme``.

    ``structure`` is a PDB (.pdb/.ent) or mmCIF (.cif/.mmcif) path, optionally
    gzipped, or a Biopython ``Structure`` (copied, not modified). The numbering
    options are those of :func:`gracer.number`; both the ``hmmer`` and ``nw``
    backends number every domain of a multi-domain chain.
    See the module docstring for how residues outside a domain are numbered.

    Gaps in the structure (missing density) are numbered as the observed
    sequence: the alignment treats the missing residues as deletions, which
    places the residues either side correctly in all but unusual cases. Every
    such gap inside a domain is listed in ``chain_breaks``.

    Raises SchemeError when a residue would need a two-letter insertion code
    (more than 26 insertions at one position), which PDB and mmCIF readers
    cannot hold.
    """
    if backend in ("igblastp", "igblastn"):
        raise GracerError(f"renumber needs a numbering backend (hmmer or nw), not {backend!r}.")
    from Bio.Data.PDBData import protein_letters_3to1_extended
    from Bio.PDB.Polypeptide import is_aa

    from .runner.core import number

    if isinstance(structure, (str, Path)):
        struct = _read(structure)
    else:
        struct = structure.copy()
    for extra in list(struct)[1:]:
        struct.detach_child(extra.id)
    if not len(struct):
        raise GracerError("The structure has no models.")
    model = struct[0]

    protein: dict[str, list[Any]] = {}
    for chain in model:
        residues = [r for r in chain if is_aa(r)]
        if residues:
            protein[chain.id] = residues
    sequences = [
        (cid, "".join(protein_letters_3to1_extended.get(r.get_resname().upper(), "X") for r in rs))
        for cid, rs in protein.items()
    ]
    results = number(
        sequences,
        ncpu=1,
        scheme=scheme,
        database=database,
        restrict=restrict,
        species=species,
        score_threshold=score_threshold,
        backend=backend,
    )

    mapping: list[ResidueMapping] = []
    breaks: list[ChainBreak] = []
    chains: dict[str, SequenceResult] = {}
    for (cid, _), result in zip(sequences, results):
        chains[cid] = result
        if not result.domains:
            continue
        chain, residues = model[cid], protein[cid]
        new_ids, domain_of = _assign(cid, residues, result, scheme)
        breaks.extend(_breaks(cid, residues, domain_of))
        mapping.extend(_apply(chain, residues, new_ids, domain_of, result))
    return RenumberedStructure(struct, scheme, chains, mapping, breaks)


def _assign(
    cid: str, residues: list[Any], result: SequenceResult, scheme: str
) -> tuple[list[ResidueId], list[int | None]]:
    """New ids for a chain's protein residues, and the domain each falls in."""
    n = len(residues)
    ids: list[ResidueId | None] = [None] * n
    domain_of: list[int | None] = [None] * n
    order = sorted(range(len(result.domains)), key=lambda k: result.domains[k].start or 0)
    for rank, k in enumerate(order):
        d = result.domains[k]
        if d.start is None or d.end is None:
            raise AlignmentError(f"Chain {cid}: domain {k} has no residue span to renumber.")
        offset = rank * DOMAIN_OFFSET
        i = d.start
        last = 0
        for (pos, ins), aa in d.numbering:
            if aa == "-":
                continue
            if len(ins) > 1:
                raise SchemeError(
                    f"Chain {cid} residue {_label(residues[i].id)} "
                    f"({residues[i].get_resname()}) numbers as {scheme} {pos}{ins}, which "
                    "needs a two-letter insertion code that PDB and mmCIF cannot hold."
                )
            ids[i] = (pos + offset, ins)
            domain_of[i] = k
            last = max(last, pos)
            i += 1
        if i != d.end + 1:
            raise AlignmentError(
                f"Chain {cid}: domain {k} numbers {i - d.start} residues "
                f"but spans {d.end + 1 - d.start}."
            )
        # The residues after this domain, up to the next one, continue from
        # past the scheme's last position.
        rd = _REGION_DEFS.get(_region_key(scheme, d.chain_type))
        next_number = max(last, rd["fwr4"][1] if rd else 0) + 1 + offset
        j = d.end + 1
        while j < n and ids[j] is None and domain_of[j] is None:
            if any(result.domains[m].start == j for m in order):
                break
            ids[j] = (next_number, " ")
            next_number += 1
            j += 1
    first = min(result.domains[k].start or 0 for k in order)
    for i in range(first):
        ids[i] = (i - first + 1, " ")

    assigned = [x for x in ids if x is not None]
    if len(assigned) != n:
        # Not an assert: under -O it would vanish and the ids would be
        # zipped onto the wrong residues.
        raise AlignmentError(f"Chain {cid}: {n - len(assigned)} residue(s) got no number.")
    if len(set(assigned)) != n:
        raise GracerError(
            f"Chain {cid}: residues between its domains run into the next domain's "
            f"numbers (offset {DOMAIN_OFFSET})."
        )
    return assigned, domain_of


def _breaks(cid: str, residues: list[Any], domain_of: list[int | None]) -> list[ChainBreak]:
    """Adjacent residues of one domain that are not bonded in the structure."""
    found = []
    for i in range(len(residues) - 1):
        k = domain_of[i]
        if k is None or domain_of[i + 1] != k:
            continue
        a, b = residues[i], residues[i + 1]
        if "C" in a and "N" in b:
            dist, limit = a["C"] - b["N"], _MAX_PEPTIDE_CN
        elif "CA" in a and "CA" in b:
            dist, limit = a["CA"] - b["CA"], _MAX_CONSECUTIVE_CA
        else:
            continue
        if dist > limit:
            found.append(ChainBreak(cid, k, a.id[1:], b.id[1:], round(float(dist), 2)))
    return found


def _apply(
    chain: Any,
    residues: list[Any],
    new_ids: list[ResidueId],
    domain_of: list[int | None],
    result: SequenceResult,
) -> list[ResidueMapping]:
    """Rewrite the chain's residue ids; returns a mapping row per protein
    residue and per hetero residue that moved."""
    from Bio.PDB.Polypeptide import is_aa

    taken = set(new_ids)
    others = [r for r in chain if not is_aa(r)]
    other_ids = [r.id[1:] for r in others]
    # A hetero residue whose number a protein residue now holds moves past
    # every number in the chain; the rest keep theirs.
    next_free = max(x[0] for x in [*new_ids, *other_ids]) + 1
    for i, x in enumerate(other_ids):
        if x in taken:
            other_ids[i] = (next_free, " ")
            next_free += 1

    targets = residues + others
    old = [r.id for r in targets]
    new = [(r.id[0], *x) for r, x in zip(targets, new_ids + other_ids)]
    # Two passes, so no residue ever takes an id a sibling still holds.
    for i, r in enumerate(targets):
        _set_id(chain, r, (r.id[0], -(10**7) - i, " "))
    for r, rid in zip(targets, new):
        _set_id(chain, r, rid)

    rows = []
    for i, (r, (_, oseq, oins), (_, nseq, nins)) in enumerate(zip(targets, old, new)):
        if i >= len(residues) and (oseq, oins) == (nseq, nins):
            continue  # a hetero residue that kept its number
        k = domain_of[i] if i < len(residues) else None
        locus = None if k is None else CHAIN_TYPE_TO_LOCUS.get(result.domains[k].chain_type)
        rows.append(ResidueMapping(chain.id, r.get_resname(), oseq, oins, nseq, nins, k, locus))
    return rows


def _set_id(chain: Any, residue: Any, rid: tuple[str, int, str]) -> None:
    from Bio.PDB.Residue import DisorderedResidue

    if isinstance(residue, DisorderedResidue):
        # The wrapper's id is a plain attribute: move the chain's entry and
        # every alternative residue by hand.
        del chain.child_dict[residue.id]
        chain.child_dict[rid] = residue
        residue.id = rid
        for alt in residue.disordered_get_list():
            alt._id = rid
    else:
        residue.id = rid


def _label(rid: tuple[str, int, str]) -> str:
    return f"{rid[1]}{rid[2].strip()}"


def _format_of(path: str | Path) -> tuple[str, bool]:
    """(format, gzipped) from a path's extension."""
    suffixes = [s.lower() for s in Path(path).suffixes]
    gz = bool(suffixes) and suffixes[-1] == ".gz"
    ext = suffixes[-2] if gz and len(suffixes) > 1 else (suffixes[-1] if suffixes else "")
    fmt = _FORMATS.get(ext)
    if fmt is None:
        raise GracerError(
            f"Cannot tell the structure format of {str(path)!r}: "
            "expected .pdb, .ent, .cif or .mmcif (optionally .gz)."
        )
    return fmt, gz


def _open(path: str | Path, mode: str) -> IO[str]:
    if Path(path).suffix.lower() == ".gz":
        return gzip.open(path, mode)  # type: ignore[return-value]
    return open(path, mode)


def _read(path: str | Path) -> Structure:
    from Bio.PDB.MMCIFParser import MMCIFParser
    from Bio.PDB.PDBParser import PDBParser

    fmt, _ = _format_of(path)
    parser: Any = PDBParser(QUIET=True) if fmt == "pdb" else MMCIFParser(QUIET=True)
    with _open(path, "rt") as fh:
        structure: Structure = parser.get_structure(Path(path).name.split(".")[0], fh)
    return structure
