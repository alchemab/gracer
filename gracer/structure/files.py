"""Reading and writing structure files for :func:`~gracer.structure.renumber`:
PDB / mmCIF parsing (with the unit cell, SEQRES or ``_pdbx_poly_seq_scheme``
and listed missing residues), and the PDB records PDBIO does not write.

Chains with no numbered domain are left untouched. A domain the scheme cannot
number in one-letter insertion codes is an error, not a chain left as it was,
so a renumbered structure is always complete. Hetero residues that
are not amino acids (waters, ligands) keep their numbers, except one whose
number a protein residue now holds, which moves past the chain's highest
number. Only the first model is kept.
"""

from __future__ import annotations

import gzip
import io
import re
import zlib
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from ..exceptions import GracerError

if TYPE_CHECKING:
    from Bio.PDB.Structure import Structure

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


def _seqres(records: list[str]) -> dict[str, list[str]]:
    """Residue names per chain from a PDB file's SEQRES records."""
    chains: dict[str, list[str]] = {}
    for line in records:
        if line.startswith("SEQRES") and len(line) > 19:
            chains.setdefault(line[11], []).extend(line[19:].split())
    return chains


def _cif_seqres(d: dict[str, list[str]]) -> dict[str, list[str]]:
    """Residue names per chain (author chain id) from
    ``_pdbx_poly_seq_scheme``, observed or not: the mmCIF counterpart of
    SEQRES. A position with several residues (microheterogeneity) gives its
    first."""
    k = "_pdbx_poly_seq_scheme."
    try:
        cols = zip(d[k + "pdb_strand_id"], d[k + "seq_id"], d[k + "mon_id"])
    except KeyError:
        return {}
    chains: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for chain, seq_id, name in cols:
        if (chain, seq_id) not in seen:
            seen.add((chain, seq_id))
            chains.setdefault(chain, []).append(name)
    return chains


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
    space group, or None); ``seqres``, residue names per chain from SEQRES
    or ``_pdbx_poly_seq_scheme``; for PDB, ``pdb_records``; and for mmCIF,
    ``missing_residues`` as the PDB parser gives them, so :func:`renumber` and ``save`` read both formats alike."""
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
        structure.header["seqres"] = _seqres(structure.header["pdb_records"])
    else:
        # The parser keeps the file's categories here, the only place it
        # exposes them without parsing the file a second time.
        d = getattr(parser, "_mmcif_dict", {})
        structure.header["cell"] = _cell_from_cif(d)
        structure.header["missing_residues"] = _cif_missing(d)
        structure.header["seqres"] = _cif_seqres(d)
    parsed: Structure = structure
    return parsed
