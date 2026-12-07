"""Renumber the antibody / TCR chains of a PDB or mmCIF structure.

:func:`renumber` reads a structure, numbers every protein chain in one
:func:`~gracer.runner.core.number` call, and rewrites each residue's id to its
position under the scheme, so structures can be compared position by
position. Nothing about the numbering itself is specific to structures: a
domain's numbered residues are exactly ``sequence[start:end + 1]`` in order,
so sequence index *i* is the *i*-th residue of the chain as deposited.

The deposited sequence, missing residues included, is built in
:mod:`gracer.structure.deposited`; reading and writing the files, in
:mod:`gracer.structure.files`.

Residues outside a numbered domain keep a number that cannot collide:

- before the first domain (tags, signal peptide): counting down to 0, so the
  residue just before the domain is 0 whatever position the domain starts at;
- after a domain (constant domain, linker, tags): counting up from one past
  the scheme's last position (IMGT 129, Kabat light 108, ...), or one past the
  domain's last numbered position if that is higher;
- every further domain in a chain (scFv, bispecific, single-chain TCR) is
  offset by 1000, so an scFv's second domain starts at 1001 and the linker
  continues the first domain's numbering.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Iterable, Literal

from ..exceptions import AlignmentError, GracerError, GracerWarning, SchemeError
from ..loci import CHAIN_TYPE_TO_LOCUS
from ..output.regions import region_bounds
from .deposited import (
    _deposited,
    _Fill,
    _fill_gaps,
    _from_seqres,
    _has_break,
    _is_amino_acid,
    _letter,
    _Missing,
)
from .files import (
    ResidueId,
    _carry_records,
    _cif_cell,
    _clear_ter_serials,
    _cryst1,
    _format_of,
    _read,
    _write,
)

if TYPE_CHECKING:
    from Bio.PDB.Structure import Structure

    from ..models import DomainResult, SequenceResult

__all__ = ["DOMAIN_OFFSET", "ChainBreak", "RenumberedStructure", "ResidueMapping", "renumber"]

#: Added to the numbers of the k-th domain of a chain (k = 0, 1, ...).
DOMAIN_OFFSET = 1000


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
    """Two consecutive observed residues of a domain that are not bonded,
    with missing density the file does not account for (neither listed nor in
    SEQRES). ``before`` / ``after`` are original ids; ``distance`` is their
    C-N distance (CA-CA without backbone C/N).

    ``missing`` unknown residues were numbered between them: the jump in
    residue numbers (``missing_from`` "numbering"), or the fewest that span
    the CA-CA distance ("distance") when neither residue may carry an
    insertion code or the jump is too short. A wrong count shifts the numbers
    next to the break."""

    chain: str
    domain: int
    before: ResidueId
    after: ResidueId
    distance: float
    missing: int
    missing_from: Literal["numbering", "distance"]


@dataclass
class RenumberedStructure:
    """What :func:`renumber` returns.

    ``structure`` is the renumbered Biopython structure; ``chains`` holds the
    numbering result of every protein chain, keyed by chain id, for its
    deposited sequence (missing residues included: listed by the file, from
    its SEQRES, or an X for each one assumed at a break);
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
    A break these do not cover takes its missing residues from the full
    sequence the file gives (PDB ``SEQRES``, mmCIF ``_pdbx_poly_seq_scheme``,
    or ``header["seqres"]``), aligned to the observed residues; failing that, it is
    filled with unknown residues, counted from the residue numbers or the
    distance across it. Each break filled that way inside a domain is listed
    in ``chain_breaks`` and named in a GracerWarning, since a wrong count
    shifts the residues next to it.

    Raises SchemeError, before anything is renumbered, when a domain needs a
    two-letter insertion code (more than 26 insertions at one position), which
    PDB and mmCIF readers cannot hold, or when the scheme cannot number it at
    all; the message names the chain and a scheme that covers it.
    """
    if backend in ("igblastp", "igblastn"):
        raise GracerError(f"renumber needs a numbering backend (hmmer or nw), not {backend!r}.")
    from ..runner.core import number
    from ..runner.domains import _validate_scheme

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

    header = getattr(struct, "header", {})
    missing = header.get("missing_residues") or []
    seqres: dict[str, list[str]] = header.get("seqres") or {}
    protein: dict[str, list[Any]] = {}
    deposited: dict[str, list[Any]] = {}
    fills: list[_Fill] = []
    for chain in model:
        residues = [r for r in chain if _is_amino_acid(r)]
        if not residues:
            continue
        protein[chain.id] = residues
        items = _deposited(chain.id, residues, missing)
        if _has_break(items):
            # Breaks the listed residues do not cover: SEQRES, else estimates.
            placed = None
            if chain.id in seqres:
                placed = _from_seqres(chain.id, items, seqres[chain.id])
            if placed is not None:
                items = placed
            else:
                items, filled = _fill_gaps(chain.id, items)
                fills.extend(filled)
        deposited[chain.id] = items
    sequences = [(cid, "".join(map(_letter, rs))) for cid, rs in deposited.items()]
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
        breaks.extend(_breaks(cid, items, domain_of, fills))
        seen = [i for i, x in enumerate(items) if not isinstance(x, _Missing)]
        for i, x in enumerate(items):
            if isinstance(x, _Missing) and x.kind == "listed":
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
    if breaks:
        warnings.warn(_breaks_notice(breaks), GracerWarning, stacklevel=2)
    return RenumberedStructure(struct, scheme, chains, mapping, breaks, renamed)


def _breaks_notice(breaks: list[ChainBreak]) -> str:
    parts = []
    for b in breaks:
        how = "residue numbers" if b.missing_from == "numbering" else "fewest the distance allows"
        parts.append(
            f"chain {b.chain} {_label((' ', *b.before))}-{_label((' ', *b.after))} "
            f"({b.missing}, {how})"
        )
    n = len(breaks)
    # A strained bond in an unminimised prediction is usually counted from the
    # distance, since a predictor's residue numbers rarely jump across it.
    predicted = (
        " If this is a predicted model that has not been energy-minimised, the breaks "
        "counted from the distance are probably strained bonds, not missing residues: "
        "minimise it before renumbering."
        if any(b.missing_from == "distance" for b in breaks)
        else ""
    )
    return (
        f"{n} chain break{'s' * (n > 1)} inside a domain whose missing residues the file "
        f"does not give (by REMARK 465, mmCIF poly_seq_scheme or SEQRES), numbered with an "
        f"assumed count of unknown residues: {'; '.join(parts)}. A wrong count shifts the residues next to "
        f"{'that break' if n == 1 else 'a break'}; renumber the original PDB/mmCIF entry, "
        f"which lists its missing residues, to number them exactly.{predicted}"
    )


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
                what = (
                    f"residue {_label(r.id)} ({r.get_resname()})"
                    if not isinstance(r, _Missing) or r.kind == "listed"
                    else f"an unobserved residue after {_label(r.id)}"
                )
                problems.append(f"chain {cid} {what} numbers as {pos}{ins}")
    if not problems:
        return
    from ..runner.notices import _cdr3_limit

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


def _breaks(
    cid: str, items: list[Any], domain_of: list[int | None], fills: list[_Fill]
) -> list[ChainBreak]:
    """The chain's filled breaks whose two residues fall in one domain."""
    index = {id(x): i for i, x in enumerate(items)}
    found = []
    for f in fills:
        if f.chain != cid:
            continue
        k = domain_of[index[id(f.before)]]
        if k is None or domain_of[index[id(f.after)]] != k:
            continue
        found.append(
            ChainBreak(
                cid, k, f.before.id[1:], f.after.id[1:], f.distance, f.missing, f.missing_from
            )
        )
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
