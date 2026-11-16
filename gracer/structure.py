"""Renumber the antibody / TCR chains of a PDB or mmCIF structure.

:func:`renumber` reads a structure, numbers every protein chain in one
:func:`~gracer.runner.core.number` call, and rewrites each residue's id to its
position under the scheme, so structures can be compared position by
position. Nothing about the numbering itself is specific to structures: a
domain's numbered residues are exactly ``sequence[start:end + 1]`` in order,
so sequence index *i* is the *i*-th residue of the chain as deposited.

Residues missing from the model (no density) are part of that sequence when
the file lists them (mmCIF ``_pdbx_poly_seq_scheme``, PDB ``REMARK 465``): a
CDR's numbering depends on its length, so numbering only the observed
residues shifts the ones next to a gap. They take their numbers in the
alignment and are then left out, as they are absent from the model.

Residues outside a numbered domain keep a number that cannot collide:

- before the first domain (tags, signal peptide): counting down to 0, so the
  residue just before the domain is 0 whatever position the domain starts at;
- after a domain (constant domain, linker, tags): counting up from one past
  the scheme's last position (IMGT 129, Kabat light 108, ...), or one past the
  domain's last numbered position if that is higher;
- every further domain in a chain (scFv, bispecific, single-chain TCR) is
  offset by 1000, so an scFv's second domain starts at 1001 and the linker
  continues the first domain's numbering.

Chains with no numbered domain are left untouched. A domain the scheme cannot
number in one-letter insertion codes is an error, not a chain left as it was,
so a renumbered structure is always complete. Hetero residues that
are not amino acids (waters, ligands) keep their numbers, except one whose
number a protein residue now holds, which moves past the chain's highest
number. Only the first model is kept.

A PDB file's other records go with it when it is written as PDB: the ones that
name residues (SSBOND, LINK, HELIX, SHEET, CISPEP, SITE, HET, MODRES, SEQADV,
DBREF, REMARK 465/470/610) with those residues' new numbers, CONECT unchanged
(atom serials are kept), the rest as they were. A free-text REMARK that cites
residues (REMARK 500, a REMARK 3 TLS range, ...) cannot be rewritten and is
left out with a notice. mmCIF output keeps the coordinates and unit cell only.
"""

from __future__ import annotations

import gzip
import io
import re
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Iterable, NamedTuple

from .exceptions import AlignmentError, GracerError, GracerWarning, SchemeError
from .loci import CHAIN_TYPE_TO_LOCUS
from .output.regions import region_bounds

if TYPE_CHECKING:
    from Bio.PDB.Structure import Structure

    from .models import DomainResult, SequenceResult

__all__ = ["ChainBreak", "RenumberedStructure", "ResidueMapping", "renumber"]

#: Added to the numbers of the k-th domain of a chain (k = 0, 1, ...).
DOMAIN_OFFSET = 1000

# A peptide C-N bond is 1.33 Å; anything past 2 Å is not bonded. Without
# backbone C/N atoms, consecutive CA atoms sit 3.8 Å apart.
_MAX_PEPTIDE_CN = 2.0
_MAX_CONSECUTIVE_CA = 4.2

_FORMATS = {".pdb": "pdb", ".ent": "pdb", ".cif": "cif", ".mmcif": "cif"}

# Largest structure file renumber reads, decompressed, in characters. An
# atom_site row is ~80-100 bytes, so this holds ~10M atoms: several times the
# largest cryo-EM assemblies in the PDB (a few million atoms), while a few KB
# of gzip can no longer inflate into all of memory.
_MAX_STRUCTURE_CHARS = 1 << 30
# Longest PDB line read. Records are 80 columns; Biopython's header regexes
# are quadratic in line length (a 40k-character HEADER takes 4 s).
_MAX_PDB_LINE = 1_000

ResidueId = tuple[int, str]


class _Missing(NamedTuple):
    """A residue of the deposited sequence that the model lacks; stands in
    for a Biopython residue where only ``id`` and the name are read."""

    resname: str
    id: tuple[str, int, str]

    def get_resname(self) -> str:
        return self.resname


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
    structure: missing density the file does not list, so the numbers next to
    it may be shifted. ``before`` / ``after`` are original ids."""

    chain: str
    domain: int
    before: ResidueId
    after: ResidueId
    distance: float


@dataclass
class RenumberedStructure:
    """What :func:`renumber` returns.

    ``structure`` is the renumbered Biopython structure; ``chains`` holds the
    numbering result of every protein chain, keyed by chain id, for its
    deposited sequence (missing residues included when the file lists them);
    ``residues`` maps each protein residue of a renumbered chain to its new
    id, plus any hetero residue (water, ligand) that had to move.
    """

    structure: Structure
    scheme: str
    chains: dict[str, SequenceResult]
    residues: list[ResidueMapping]
    chain_breaks: list[ChainBreak]
    # (chain, old resseq, old icode) -> (new resseq, new icode) for every
    # residue of a renumbered chain, missing ones included: what save()
    # rewrites the PDB records that name residues with.
    _renamed: dict[tuple[str, int, str], ResidueId] = field(default_factory=dict, repr=False)

    def save(self, path: str | Path | IO[str], fmt: str | None = None) -> None:
        """Write the structure as PDB or mmCIF (``fmt`` "pdb" / "cif"), by
        default inferred from the file extension; ``.gz`` compresses.

        The coordinates are written, with the unit cell and space group when
        the input file had them. A PDB file written as PDB keeps its other
        records too: those naming residues (SSBOND, LINK, HELIX, SHEET, ...)
        with the new numbers, CONECT as it was, since atom serials are kept.
        A record that cannot be rewritten is left out, with a GracerWarning
        naming it. mmCIF output, and PDB output of an mmCIF input, carry the
        unit cell only."""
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

        header = getattr(self.structure, "header", {})
        records = header.get("pdb_records") if fmt == "pdb" else None
        writer: Any = PDBIO() if fmt == "pdb" else MMCIFIO()
        writer.set_structure(self.structure)
        # PDBIO seeks in its handle, which a pipe cannot do.
        buf = io.StringIO()
        if records is not None:
            # Original serials, so the file's CONECT records still hold.
            writer.save(buf, write_end=False, preserve_atom_numbering=True)
            head, conect, dropped = _carry_records(records, self._renamed)
            body = _clear_ter_serials(buf.getvalue())
            text = "".join(head) + body + "".join(conect) + "END\n"
            if dropped:
                warnings.warn(
                    "renumbered PDB written without these records, which cite residues "
                    "by their old numbers and could not be rewritten: "
                    + ", ".join(f"{k} ({n} line{'s' * (n > 1)})" for k, n in dropped.items()),
                    GracerWarning,
                    stacklevel=2,
                )
        else:
            writer.save(buf)
            text = buf.getvalue()
            cell = header.get("cell")
            if cell is not None:
                text = _cryst1(cell) + text if fmt == "pdb" else text + _cif_cell(cell)
        _write(path, text)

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
        _write(path, text)

    def _check_pdb_limits(self) -> None:
        for chain in self.structure.child_list[0]:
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
) -> RenumberedStructure:
    """Renumber the antibody / TCR chains of a structure under ``scheme``.

    ``structure`` is a PDB (.pdb/.ent) or mmCIF (.cif/.mmcif) path, optionally
    gzipped, or a Biopython ``Structure`` (copied, not modified). The numbering
    options are those of :func:`gracer.number`; both the ``hmmer`` and ``nw``
    backends number every domain of a multi-domain chain.
    See the module docstring for how residues outside a domain are numbered.

    Residues with no density are numbered as part of the deposited sequence
    when the file lists them (mmCIF ``_pdbx_poly_seq_scheme``, PDB
    ``REMARK 465``, or a Biopython structure's ``header["missing_residues"]``).
    A gap the file does not account for is numbered from the observed residues
    alone, so the residues next to it can shift by a position or two; each
    one inside a domain is listed in ``chain_breaks``.

    Raises SchemeError, before anything is renumbered, when a domain needs a
    two-letter insertion code (more than 26 insertions at one position), which
    PDB and mmCIF readers cannot hold, or when the scheme cannot number it at
    all; the message names the chain and a scheme that covers it.
    """
    if backend in ("igblastp", "igblastn"):
        raise GracerError(f"renumber needs a numbering backend (hmmer or nw), not {backend!r}.")
    from .runner.core import number
    from .runner.domains import _validate_scheme

    # number() lower-cases the scheme itself, but the tail numbering and
    # insertion-code limits below key on it too.
    scheme = _validate_scheme(scheme)
    if isinstance(structure, (str, Path)):
        struct = _read(structure)
    else:
        struct = structure.copy()
    for extra in list(struct)[1:]:
        struct.detach_child(extra.id)
    if not len(struct):
        raise GracerError("The structure has no models.")
    # By position: struct[0] looks up model id 0, and a Structure built or
    # edited in Biopython can start at any id.
    model = struct.child_list[0]

    missing = getattr(struct, "header", {}).get("missing_residues") or []
    protein: dict[str, list[Any]] = {}
    deposited: dict[str, list[Any]] = {}
    for chain in model:
        residues = [r for r in chain if _is_amino_acid(r)]
        if residues:
            protein[chain.id] = residues
            deposited[chain.id] = _deposited(chain.id, residues, missing)
    sequences = [
        (cid, "".join(_one_letter(r.get_resname()) for r in rs)) for cid, rs in deposited.items()
    ]
    # number()'s notices wait until every chain is known to be renumberable:
    # its "domains left out" notice would contradict the error below.
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        results = number(
            [seq for _, seq in sequences],
            ncpu=1,
            scheme=scheme,
            restrict=restrict,
            species=species,
            score_threshold=score_threshold,
            backend=backend,
        )
    _check_numberable([cid for cid, _ in sequences], results, deposited, scheme)
    for w in notices:
        warnings.warn(w.message, w.category, stacklevel=2)

    mapping: list[ResidueMapping] = []
    breaks: list[ChainBreak] = []
    chains: dict[str, SequenceResult] = {}
    renamed: dict[tuple[str, int, str], ResidueId] = {}
    for (cid, _), result in zip(sequences, results):
        chains[cid] = result
        if not result.domains:
            continue
        items = deposited[cid]
        new_ids, domain_of = _assign(cid, items, result, scheme)
        breaks.extend(_breaks(cid, items, domain_of))
        seen = [i for i, x in enumerate(items) if not isinstance(x, _Missing)]
        for i, x in enumerate(items):
            if isinstance(x, _Missing):
                renamed[(cid, x.id[1], x.id[2] or " ")] = new_ids[i]
        before = [(r, r.id) for r in model[cid]]
        mapping.extend(
            _apply(
                model[cid],
                protein[cid],
                [new_ids[i] for i in seen],
                [domain_of[i] for i in seen],
                result,
            )
        )
        for r, (_, oseq, oins) in before:
            renamed[(cid, oseq, oins)] = (r.id[1], r.id[2])
    return RenumberedStructure(struct, scheme, chains, mapping, breaks, renamed)


def _check_numberable(
    cids: list[str], results: Iterable[SequenceResult], deposited: dict[str, list[Any]], scheme: str
) -> None:
    """Raise SchemeError, before anything is renumbered, when a chain has a
    domain the scheme could not number or that needs a two-letter insertion
    code: renumbering the rest would leave a structure that looks complete."""
    problems = []
    dropped = False
    for cid, result in zip(cids, results):
        if result.unnumbered_domains:
            dropped = True
            problems.append(f"chain {cid} has a domain {scheme} could not number at all")
        for d in result.domains:
            long_code = _long_insertion_code(d)
            if long_code is not None:
                i, (pos, ins) = long_code
                r = deposited[cid][i]
                problems.append(
                    f"chain {cid} residue {_label(r.id)} ({r.get_resname()}) numbers as {pos}{ins}"
                )
    if not problems:
        return
    from .runner.notices import _cdr3_limit

    # PDB and mmCIF hold one-letter insertion codes only.
    limit, best = _cdr3_limit(scheme, 26), _cdr3_limit("imgt", 26)
    raise SchemeError(
        f"Cannot renumber under {scheme}: {'; '.join(problems)}. PDB and mmCIF hold "
        f"one-letter insertion codes only, which under {scheme} cover a heavy CDR3 "
        f"(IMGT definition) of up to {limit} residues"
        + (
            f"; the imgt scheme covers {best}."
            if limit < best
            else ", the longest any scheme covers."
        )
        # imgt numbers a VNAR, so a domain it dropped is not one.
        + (" (A shark VNAR numbers under imgt only.)" if dropped and scheme != "imgt" else "")
        + " Nothing was renumbered."
    )


def _deposited(cid: str, residues: list[Any], missing: list[dict[str, Any]]) -> list[Any]:
    """The chain's residues in sequence order, with a :class:`_Missing` for
    each residue the file lists as unobserved.

    Placement goes by residue number, so a chain whose numbers do not
    increase along it (an IMGT-numbered file, whose CDR3 insertions run
    112B, 112A, 112) keeps only its observed residues."""
    first_model = min((m["model"] for m in missing if m.get("model") is not None), default=None)
    gaps = [m for m in missing if m["chain"] == cid and m.get("model") == first_model]
    if not gaps:
        return residues
    keys = [(r.id[1], r.id[2].strip()) for r in residues]
    if any(a >= b for a, b in zip(keys, keys[1:])):
        return residues
    absent = {
        (m["ssseq"], (m.get("insertion") or "").strip()): _Missing(
            m["res_name"], (" ", m["ssseq"], m.get("insertion") or " ")
        )
        for m in gaps
    }
    if len(absent) != len(gaps) or not absent.keys().isdisjoint(keys):
        return residues
    merged = sorted([*zip(keys, residues), *absent.items()], key=lambda kv: kv[0])
    return [x for _, x in merged]


def _assign(
    cid: str, residues: list[Any], result: SequenceResult, scheme: str
) -> tuple[list[ResidueId], list[int | None]]:
    """New ids for a chain's residues, and the domain each falls in."""
    n = len(residues)
    ids: list[ResidueId | None] = [None] * n
    domain_of: list[int | None] = [None] * n
    usable: list[tuple[int, int, int]] = []  # (start, domain, end)
    for k, d in enumerate(result.domains):
        if d.start is None or d.end is None:
            raise AlignmentError(f"Chain {cid}: domain {k} has no residue span to renumber.")
        usable.append((d.start, k, d.end))
    usable.sort()
    starts = {start for start, _, _ in usable}
    for rank, (start, k, end) in enumerate(usable):
        d = result.domains[k]
        offset = rank * DOMAIN_OFFSET
        i = start
        last = 0
        for (pos, ins), aa in d.numbering:
            if aa == "-":
                continue
            ids[i] = (pos + offset, ins)
            domain_of[i] = k
            last = max(last, pos)
            i += 1
        if i != end + 1:
            raise AlignmentError(
                f"Chain {cid}: domain {k} numbers {i - start} residues but spans {end + 1 - start}."
            )
        # The residues after this domain, up to the next one, continue from
        # past the scheme's last position.
        rd = region_bounds(scheme, d.chain_type)
        next_number = max(last, rd["fwr4"][1] if rd else 0) + 1 + offset
        j = end + 1
        while j < n and ids[j] is None and domain_of[j] is None:
            if j in starts:
                break
            ids[j] = (next_number, " ")
            next_number += 1
            j += 1
    first = usable[0][0]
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
    """Adjacent residues of one domain that are not bonded in the structure;
    a gap filled with listed missing residues has none adjacent across it."""
    found = []
    for i in range(len(residues) - 1):
        k = domain_of[i]
        if k is None or domain_of[i + 1] != k:
            continue
        a, b = residues[i], residues[i + 1]
        if isinstance(a, _Missing) or isinstance(b, _Missing):
            continue
        if "C" in a and "N" in b:
            dist, limit = a["C"] - b["N"], _MAX_PEPTIDE_CN
        elif "CA" in a and "CA" in b:
            dist, limit = a["CA"] - b["CA"], _MAX_CONSECUTIVE_CA
        else:
            continue
        if dist > limit:
            found.append(ChainBreak(cid, k, a.id[1:], b.id[1:], round(float(dist), 2)))
    return found


# Forcefield names for protonation and bonding states (AMBER, CHARMM,
# GROMACS, MOE), which molecular dynamics and modelling tools write in place
# of the standard ones. Biopython's table does not know most of them (HIE,
# CYX), and maps two to other residues: HSE is homoserine and GLH glutamine
# in the PDB's chemical component dictionary. These take precedence, so a
# real homoserine (HSE) reads as H: rare in an antibody, unlike CHARMM output.
_FORCEFIELD_LETTERS = {
    **dict.fromkeys(
        ("HID", "HIE", "HIP", "HSD", "HSE", "HSP", "HISD", "HISE", "HISH", "HISA", "HISB"), "H"
    ),
    **dict.fromkeys(("CYX", "CYM", "CYS2"), "C"),
    **dict.fromkeys(("ASH", "ASPH"), "D"),
    **dict.fromkeys(("GLH", "GLUH"), "E"),
    **dict.fromkeys(("LYN", "LYSN"), "K"),
    "ARN": "R",
    "TYM": "Y",
}
_BACKBONE = ("N", "CA", "C")


def _one_letter(name: str) -> str:
    """One-letter code of a residue name; X for one neither table knows."""
    from Bio.Data.PDBData import protein_letters_3to1_extended

    name = name.strip().upper()
    return _FORCEFIELD_LETTERS.get(name) or protein_letters_3to1_extended.get(name, "X")


def _is_amino_acid(residue: Any) -> bool:
    """A residue of the protein chain: one Biopython knows as an amino acid
    (modified ones written as HETATM included), or an ATOM record with a
    backbone, whatever its name. Without the second test a residue named by
    a forcefield (HIE, CYX) left the sequence and shifted every number after
    it."""
    from Bio.PDB.Polypeptide import is_aa

    if is_aa(residue):
        return True
    return residue.id[0] == " " and all(atom in residue for atom in _BACKBONE)


def _apply(
    chain: Any,
    residues: list[Any],
    new_ids: list[ResidueId],
    domain_of: list[int | None],
    result: SequenceResult,
) -> list[ResidueMapping]:
    """Rewrite the chain's residue ids; returns a mapping row per protein
    residue and per hetero residue that moved."""
    taken = set(new_ids)
    others = [r for r in chain if not _is_amino_acid(r)]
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


def _long_insertion_code(domain: "DomainResult") -> tuple[int, tuple[int, str]] | None:
    """(sequence index, position) of a domain's first residue whose
    insertion code is longer than one character, if any."""
    if domain.start is None:
        return None
    i = domain.start
    for (pos, ins), aa in domain.numbering:
        if aa == "-":
            continue
        if len(ins) > 1:
            return i, (pos, ins)
        i += 1
    return None


# ── PDB records PDBIO does not write ─────────────────────────────────────────
# PDBIO writes atoms, TER and END only. renumber() keeps the rest of a PDB
# file's lines and save() writes them back around the atoms, rewriting the
# residues they name. Record layouts follow the PDB format 3.3.

# Written by PDBIO, or meaningless once the coordinates are rewritten (MASTER
# counts records; ANISOU and friends sit between atoms, which PDBIO reorders).
_COORDINATE_RECORDS = tuple("ATOM HETATM ANISOU SIGATM SIGUIJ TER MODEL ENDMDL END MASTER".split())

# Each residue a record names: (chain column, resseq slice, icode column).
_ResidueField = tuple[int, tuple[int, int], int]
_RESIDUE_FIELDS: dict[str, tuple[_ResidueField, ...]] = {
    "SSBOND": ((15, (17, 21), 21), (29, (31, 35), 35)),
    "LINK": ((21, (22, 26), 26), (51, (52, 56), 56)),
    "LINKR": ((21, (22, 26), 26), (51, (52, 56), 56)),
    "CISPEP": ((15, (17, 21), 21), (29, (31, 35), 35)),
    "HELIX": ((19, (21, 25), 25), (31, (33, 37), 37)),
    "SHEET": ((21, (22, 26), 26), (32, (33, 37), 37), (49, (50, 54), 54), (64, (65, 69), 69)),
    "SITE": ((22, (23, 27), 27), (33, (34, 38), 38), (44, (45, 49), 49), (55, (56, 60), 60)),
    "MODRES": ((16, (18, 22), 22),),
    "SEQADV": ((16, (18, 22), 22),),
    "HET": ((12, (13, 17), 17),),
    "DBREF": ((12, (14, 18), 18), (12, (20, 24), 24)),
    "DBREF1": ((12, (14, 18), 18), (12, (20, 24), 24)),
    "REMARK 465": ((19, (21, 26), 26),),
    "REMARK 470": ((19, (20, 24), 24),),
    "REMARK 610": ((19, (21, 25), 25),),
}

# REMARKs that cite residues in free text, which cannot be rewritten safely:
# geometry outliers, special positions, zero-occupancy and distant atoms,
# missing hetero atoms at zero occupancy, metal coordination, sites.
_FREE_TEXT_RESIDUE_REMARKS = frozenset(
    f"REMARK {n}" for n in (375, 475, 480, 500, 525, 615, 620, 800)
)
# REMARK 3 is refinement statistics; only its TLS / NCS group selections name
# residues.
_REMARK3_RESIDUES = re.compile(r"\b(RESIDUE RANGE|RESID|RESSEQ)\b")


def _clear_ter_serials(text: str) -> str:
    """Blank the serial of a TER that repeats an atom's. With the original
    serials kept, PDBIO numbers a TER one past the chain's last atom, which
    another atom holds when the file numbered, say, its waters after every
    chain. Nothing refers to a TER's serial, so a blank one loses nothing."""
    lines = text.splitlines(keepends=True)
    taken = {ln[6:11] for ln in lines if ln.startswith(("ATOM", "HETATM"))}
    return "".join(
        ln[:6] + " " * 5 + ln[11:] if ln.startswith("TER") and ln[6:11] in taken else ln
        for ln in lines
    )


def _record_key(line: str) -> str:
    """ "REMARK 465", "REMARK 3" (from "REMARK   3"), or the record name."""
    if line.startswith("REMARK"):
        return f"REMARK {line[6:10].strip()}"
    return line[:6].rstrip()


def _carry_records(
    records: list[str], renamed: dict[tuple[str, int, str], ResidueId]
) -> tuple[list[str], list[str], dict[str, int]]:
    """A PDB file's non-coordinate lines, split into the header and CONECT,
    with the residues they name renumbered, and the count of each kind of
    record left out because a residue it names could not be renumbered."""
    chains = {chain for chain, _, _ in renamed}
    head: list[str] = []
    conect: list[str] = []
    dropped: dict[str, int] = {}
    for line in records:
        key = _record_key(line)
        if key == "CONECT":
            conect.append(line)
            continue
        if chains and (
            key in _FREE_TEXT_RESIDUE_REMARKS
            or (key == "REMARK 3" and _REMARK3_RESIDUES.search(line))
        ):
            dropped[key] = dropped.get(key, 0) + 1
            continue
        fields = _RESIDUE_FIELDS.get(key)
        if fields is not None:
            rewritten = _rewrite_residues(line, fields, renamed, chains)
            if rewritten is None:
                dropped[key] = dropped.get(key, 0) + 1
                continue
            line = rewritten
        head.append(line)
    return head, conect, dropped


def _rewrite_residues(
    line: str,
    fields: tuple[_ResidueField, ...],
    renamed: dict[tuple[str, int, str], ResidueId],
    chains: set[str],
) -> str | None:
    """``line`` with each residue it names renumbered; None when one is in a
    renumbered chain but has no new number (it would be left pointing at a
    stale one). A field that holds no number (a REMARK's column header, an
    unused SITE slot) is left alone."""
    width = max(icode for _, _, icode in fields) + 1
    chars = list(line.rstrip("\n").ljust(width))
    for chain_col, (lo, hi), icode_col in fields:
        number = "".join(chars[lo:hi]).strip()
        if not number.lstrip("-").isdigit():
            continue
        chain = chars[chain_col]
        if chain not in chains:
            continue
        new = renamed.get((chain, int(number), chars[icode_col]))
        if new is None:
            return None
        seq = f"{new[0]:>{hi - lo}}"
        if len(seq) > hi - lo:
            return None
        chars[lo:hi] = seq
        chars[icode_col] = new[1] or " "
    return "".join(chars).rstrip() + "\n"


_CELL_KEYS = ("a", "b", "c", "alpha", "beta", "gamma")
# Their mmCIF _cell items, and their (start, end) slices in a CRYST1 record.
_CIF_CELL = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
_CRYST1_COLUMNS = ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))


def _cell_from_cryst1(line: str) -> dict[str, Any] | None:
    try:
        cell: dict[str, Any] = {
            k: float(line[lo:hi]) for k, (lo, hi) in zip(_CELL_KEYS, _CRYST1_COLUMNS)
        }
    except ValueError:
        return None
    return _with_symmetry(cell, line[55:66].strip(), line[66:70].strip())


def _cell_from_cif(d: dict[str, list[str]]) -> dict[str, Any] | None:
    try:
        cell: dict[str, Any] = {k: float(d[f"_cell.{n}"][0]) for k, n in zip(_CELL_KEYS, _CIF_CELL)}
    except (KeyError, ValueError):
        return None
    sg = d.get("_symmetry.space_group_name_H-M", ["?"])[0]
    z = d.get("_cell.Z_PDB", ["?"])[0]
    return _with_symmetry(cell, sg, z)


# A Hermann-Mauguin symbol as PDB and mmCIF write it ('P 1 21 1', 'H 3 2',
# 'P 43 21 2', 'I 41/a', 'R 3 :H', 'P -1'), within CRYST1's 11 columns, and Z.
_SPACE_GROUP = re.compile(r"[A-Za-z0-9 ():/.\-]{1,11}\Z")
_Z = re.compile(r"\d{1,4}\Z")


def _with_symmetry(cell: dict[str, Any], space_group: str, z: str) -> dict[str, Any]:
    """``cell`` with its space group and Z, each "" when absent or not of
    the expected form: both are written back verbatim, into CRYST1's fixed
    columns or a quoted mmCIF value, where a quote or newline would end the
    field and inject records of its own."""
    # mmCIF writes an unknown or inapplicable value as '?' or '.'.
    known = space_group not in (".", "?") and _SPACE_GROUP.match(space_group)
    cell["space_group"] = space_group if known else ""
    cell["z"] = z if _Z.match(z) else ""
    return cell


def _cryst1(cell: dict[str, Any]) -> str:
    return (
        f"CRYST1{cell['a']:9.3f}{cell['b']:9.3f}{cell['c']:9.3f}"
        f"{cell['alpha']:7.2f}{cell['beta']:7.2f}{cell['gamma']:7.2f} "
        f"{cell['space_group']:<11}{cell['z']:>4}\n"
    )


def _cif_cell(cell: dict[str, Any]) -> str:
    lines = [f"_cell.{n} {cell[k]}" for n, k in zip(_CIF_CELL, _CELL_KEYS)]
    if cell["z"]:
        lines.append(f"_cell.Z_PDB {cell['z']}")
    lines.append("#")
    if cell["space_group"]:
        lines += [f"_symmetry.space_group_name_H-M '{cell['space_group']}'", "#"]
    return "\n".join(lines) + "\n"


def _cif_missing(d: dict[str, list[str]]) -> list[dict[str, Any]]:
    """The unobserved residues of ``_pdbx_poly_seq_scheme``, in the form
    Biopython's PDB header gives ``REMARK 465`` (author numbering)."""
    k = "_pdbx_poly_seq_scheme."
    try:
        cols = [d[k + c] for c in ("pdb_strand_id", "mon_id", "pdb_seq_num", "pdb_ins_code")]
        observed = d[k + "pdb_mon_id"]
    except KeyError:
        return []
    missing = []
    for (chain, name, num, ins), seen in zip(zip(*cols), observed):
        if seen != "?" or not num.lstrip("-").isdigit():
            continue
        missing.append(
            {
                "model": None,
                "res_name": name,
                "chain": chain,
                "ssseq": int(num),
                "insertion": None if ins in ".?" else ins,
            }
        )
    return missing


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


def _write(path: str | Path | IO[str], text: str) -> None:
    """Write ``text`` to a path (``.gz`` compresses) or an open stream."""
    if isinstance(path, (str, Path)):
        with _open(path, "wt") as fh:
            fh.write(text)
    else:
        path.write(text)


def _open(path: str | Path, mode: str) -> IO[str]:
    """``path`` as text, plain or gzipped, in UTF-8 whatever the locale, as
    FASTA input is read; a byte-order mark is dropped on reading."""
    encoding = "utf-8-sig" if "r" in mode else "utf-8"
    if Path(path).suffix.lower() == ".gz":
        return gzip.open(path, mode, encoding=encoding)  # type: ignore[return-value]
    return open(path, mode, encoding=encoding)


def _read(path: str | Path) -> Structure:
    """Parse a structure file. Its header gains ``cell`` (the unit cell and
    space group, or None) and, for mmCIF, ``missing_residues`` as the PDB
    parser gives them, so :func:`renumber` and ``save`` read both formats
    alike."""
    from Bio.PDB.MMCIFParser import MMCIFParser
    from Bio.PDB.PDBExceptions import PDBConstructionException
    from Bio.PDB.PDBParser import PDBParser

    fmt, _ = _format_of(path)
    name = Path(path).name.split(".")[0]
    try:
        with _open(path, "rt") as fh:
            # One character more than the cap, to tell a file at it from one past it.
            text = fh.read(_MAX_STRUCTURE_CHARS + 1)
    except zlib.error as e:
        # A corrupt gzip stream, which unlike a bad header or a truncated
        # file is not an OSError.
        raise GracerError(f"{str(path)!r} is not a readable {fmt} file: {e}") from e
    if len(text) > _MAX_STRUCTURE_CHARS:
        raise ValueError(
            f"{str(path)!r} is larger than {_MAX_STRUCTURE_CHARS >> 30} GiB uncompressed; "
            "renumber reads structures up to that size."
        )
    if fmt == "pdb":
        lineno, longest = max(enumerate(map(len, text.split("\n")), 1), key=lambda x: x[1])
        if longest > _MAX_PDB_LINE:
            raise ValueError(
                f"{str(path)!r} line {lineno} is {longest:,} characters long; PDB records "
                f"are 80 columns, and renumber reads lines of up to {_MAX_PDB_LINE:,}."
            )
    # Any: Biopython leaves get_structure unannotated, and its stubs leave
    # out the header the parsers attach.
    parser: Any = PDBParser(QUIET=True) if fmt == "pdb" else MMCIFParser(QUIET=True)
    structure: Any
    try:
        structure = parser.get_structure(name, io.StringIO(text))
    except (KeyError, PDBConstructionException) as e:
        # A bare KeyError is how MMCIFParser reports a missing category,
        # such as an mmCIF without atom records.
        raise GracerError(f"{str(path)!r} is not a readable {fmt} file: {e}") from e
    if fmt == "pdb":
        cryst1 = next((ln for ln in text.splitlines() if ln.startswith("CRYST1")), None)
        structure.header["cell"] = None if cryst1 is None else _cell_from_cryst1(cryst1)
        structure.header["pdb_records"] = [
            ln + "\n"
            for ln in text.splitlines()
            if ln.strip() and not ln.startswith(_COORDINATE_RECORDS)
        ]
    else:
        # The parser keeps the file's categories here, the only place it
        # exposes them without parsing the file a second time.
        d = getattr(parser, "_mmcif_dict", {})
        structure.header["cell"] = _cell_from_cif(d)
        structure.header["missing_residues"] = _cif_missing(d)
    parsed: Structure = structure
    return parsed
