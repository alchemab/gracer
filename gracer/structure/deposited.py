"""The deposited sequence of a structure's chain: its observed residues and
the ones the model lacks, in order, for :func:`~gracer.structure.renumber`
to number.

Residues missing from the model (no density) are part of that sequence when
the file lists them (mmCIF ``_pdbx_poly_seq_scheme``, PDB ``REMARK 465``): a
CDR's numbering depends on its length, so numbering only the observed
residues shifts the ones next to a gap. They take their numbers in the
alignment and are then left out, as they are absent from the model.

A chain with a break the listed residues do not cover (two consecutive
residues not bonded) takes its missing residues from the full sequence the
file gives (PDB ``SEQRES``, mmCIF ``_pdbx_poly_seq_scheme``) instead: the
observed residues are aligned to it. This also places them in a file whose
numbers do not increase along the chain (IMGT-numbered), where the listed
ones cannot be placed by number. Without either, each such break is filled
with unknown residues (X): as many as the jump in residue numbers across it,
or the fewest that span its CA-CA distance when the numbers cannot say. That
count can be wrong (insertion codes inside the gap hide residues), so each
filled break inside a domain is reported in ``chain_breaks`` and a
GracerWarning.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal, NamedTuple

import numpy as np

from ..exceptions import GracerWarning

# A peptide C-N bond is 1.33 Å; anything past 2 Å is not bonded. Without
# backbone C/N atoms, consecutive CA atoms sit 3.8 Å apart.
_MAX_PEPTIDE_CN = 2.0
_MAX_CONSECUTIVE_CA = 4.2
# Farthest two CA atoms can be apart per peptide bond between them (a fully
# extended chain): a break whose CA atoms are d apart lacks at least
# ceil(d / 3.8) - 1 residues.
_CA_STEP = 3.8
# Largest jump in residue numbers read as a count of missing residues. No gap
# inside a V domain is this long; a larger jump is an offset in the file's
# numbering (a new segment), not missing density.
_MAX_NUMBERED_GAP = 100
# Fewest of a chain's residues that must match SEQRES for it to be used.
_MIN_SEQRES_IDENTITY = 0.9


class _Missing(NamedTuple):
    """A residue of the deposited sequence that the model lacks; stands in
    for a Biopython residue where only ``id`` and the name are read.

    ``kind`` is where it came from: "listed" by the file (``id`` is the
    file's own), "seqres" (aligned from SEQRES) or "gap" (an X filling a
    break). The last two carry the id of the observed residue before them,
    which no record names."""

    resname: str
    id: tuple[str, int, str]
    kind: Literal["listed", "seqres", "gap"] = "listed"

    def get_resname(self) -> str:
        return self.resname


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


def _gap(a: Any, b: Any) -> tuple[float, int] | None:
    """(distance, fewest residues missing) between two consecutive observed
    residues that are not bonded; None when they are bonded or either is
    missing or lacks the atoms to tell."""
    if isinstance(a, _Missing) or isinstance(b, _Missing):
        return None
    if "C" in a and "N" in b:
        dist, limit = float(a["C"] - b["N"]), _MAX_PEPTIDE_CN
    elif "CA" in a and "CA" in b:
        dist, limit = float(a["CA"] - b["CA"]), _MAX_CONSECUTIVE_CA
    else:
        return None
    if dist <= limit:
        return None
    if "CA" not in a or "CA" not in b:
        return dist, 0
    return dist, max(0, math.ceil(float(a["CA"] - b["CA"]) / _CA_STEP) - 1)


def _has_break(items: list[Any]) -> bool:
    return any(_gap(a, b) is not None for a, b in zip(items, items[1:]))


def _from_seqres(cid: str, items: list[Any], names: list[str]) -> list[Any] | None:
    """The chain as its SEQRES sequence: ``items`` (observed residues, and
    any listed missing ones) aligned to it, with a ``_Missing`` of kind
    "seqres" at every position nothing was placed on.

    Residues bonded to each other (or next to a listed missing residue) take
    consecutive positions; across a break, at least as many positions are
    skipped as its CA-CA distance needs. Of those placements, the one
    matching the most residues wins (X matches anything). None, with a
    GracerWarning, when no placement exists or too few residues match: the
    file's SEQRES is then not this chain's sequence."""
    m, n = len(items), len(names)
    letters = "".join(map(_letter, items))
    full = "".join(map(_one_letter, names))
    at: list[int] | None = None
    why = ""
    if m > n:
        why = f"lists {n} residues, fewer than the chain's {m}"
    else:
        at, matched = _align(items, letters, full)
        if at is None:
            why = "cannot hold the chain's runs of bonded residues in order"
        elif matched < _MIN_SEQRES_IDENTITY * m:
            why = f"matches only {matched} of the chain's {m} residues"
    if at is None or why:
        warnings.warn(
            f"chain {cid}: the full sequence the file gives (SEQRES, mmCIF poly_seq_scheme) "
            f"{why}, so it was not used to place the missing residues.",
            GracerWarning,
            stacklevel=3,
        )
        return None
    placed = dict(zip(at, items))
    out: list[Any] = []
    last = items[0].id
    for k, name in enumerate(names):
        if k in placed:
            out.append(placed[k])
            last = placed[k].id
        else:
            out.append(_Missing(name, last, "seqres"))
    return out


def _align(items: list[Any], letters: str, full: str) -> tuple[list[int] | None, int]:
    """(position in ``full`` of each item, residues matched) of the best
    placement :func:`_from_seqres` describes; (None, 0) when none exists.

    Dynamic programming over (item, position): ``score[i, j]`` is the most
    matches with item i at position j."""
    m, n = len(letters), len(full)
    have = np.frombuffer(letters.encode(), dtype=np.uint8)
    want = np.frombuffer(full.encode(), dtype=np.uint8)
    x = ord("X")
    match = ((have[:, None] == want) | (have[:, None] == x) | (want == x)).astype(np.int64)
    worst = np.iinfo(np.int64).min // 2
    score = np.full((m, n), worst, dtype=np.int64)
    back = np.zeros((m, n), dtype=np.int64)
    score[0] = match[0]
    cols = np.arange(n)
    for i in range(1, m):
        a, b = items[i - 1], items[i]
        prev = score[i - 1]
        best = np.full(n, worst, dtype=np.int64)
        arg = np.zeros(n, dtype=np.int64)
        gap = _gap(a, b)
        bonded = gap is None and (
            isinstance(a, _Missing)
            or isinstance(b, _Missing)
            or ("C" in a and "N" in b)
            or ("CA" in a and "CA" in b)
        )
        if bonded:
            best[1:], arg[1:] = prev[:-1], cols[:-1]
        else:
            # Any later position that leaves room for the fewest missing.
            step = 1 + (gap[1] if gap is not None else 0)
            if step < n:
                running = np.maximum.accumulate(prev)
                where = np.maximum.accumulate(np.where(prev == running, cols, 0))
                best[step:], arg[step:] = running[:-step], where[:-step]
        score[i] = np.where(best > worst, best + match[i], worst)
        back[i] = arg
    j = int(np.argmax(score[-1]))
    matched = int(score[-1, j])
    if matched <= worst:
        return None, 0
    at = [0] * m
    for i in range(m - 1, -1, -1):
        at[i] = j
        j = int(back[i, j])
    return at, matched


class _Fill(NamedTuple):
    """A break filled with unknown residues."""

    chain: str
    before: Any
    after: Any
    distance: float
    missing: int
    missing_from: Literal["numbering", "distance"]


def _fill_gaps(cid: str, items: list[Any]) -> tuple[list[Any], list[_Fill]]:
    """``items`` with unknown residues (``_Missing`` of kind "gap") in each
    break between two observed residues, and a record of each break.

    The count is the jump in residue numbers when the numbers increase along
    the chain, neither residue has an insertion code, and the jump is at
    least the fewest residues that span the CA-CA distance; otherwise it is
    that fewest."""
    observed = [x for x in items if not isinstance(x, _Missing)]
    keys = [(r.id[1], r.id[2].strip()) for r in observed]
    ordered = all(a < b for a, b in zip(keys, keys[1:]))
    out: list[Any] = items[:1]
    fills: list[_Fill] = []
    for a, b in zip(items, items[1:]):
        gap = _gap(a, b)
        if gap is not None:
            dist, fewest = gap
            jump = b.id[1] - a.id[1] - 1
            numbered = (
                ordered
                and not a.id[2].strip()
                and not b.id[2].strip()
                and fewest <= jump <= _MAX_NUMBERED_GAP
            )
            count = jump if numbered else fewest
            out.extend(_Missing("UNK", a.id, "gap") for _ in range(count))
            fills.append(
                _Fill(cid, a, b, round(dist, 2), count, "numbering" if numbered else "distance")
            )
        out.append(b)
    return out, fills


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


def _letter(residue: Any) -> str:
    """One-letter code of an item of a deposited sequence; X for an unknown
    residue filling a break."""
    if isinstance(residue, _Missing) and residue.kind == "gap":
        return "X"
    return _one_letter(residue.get_resname())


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
