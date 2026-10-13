"""Apply a scheme table (:mod:`gracer.numbering.schemes.tables`) to a state vector.

Attribution: ``get_imgt_cdr`` derived from ANARCI. See LICENSE.ANARCI.
"""
from __future__ import annotations

import functools
from typing import Literal

from ..compact import _CompactNumbering
from . import _base
from ._base import CDR3_LAST_STATE, _MAX_INS_LETTERS, alphabet, cdr_is_bounded, gap_missing
from .tables import IMGT, Anchored, FromStart, Rule, Scheme, Symmetric

_Label = tuple[int, str]
_Pair = tuple[_Label, str]
_StateVector = list[tuple[tuple[int, str], int | None]]

# What a rule makes of a region: new labels, or keep the aligned ones, or
# decline the whole domain (more insertions than A–Z, AA–ZZ can code).
_KEEP: Literal["keep"] = "keep"
_DECLINE: Literal["decline"] = "decline"
_Outcome = list[_Label] | Literal["keep", "decline"]


@functools.lru_cache(maxsize=4096)
def _anchored_labels(
    gap_order: tuple[int, ...], insert_at: int, max_gaps: int | None, length: int,
) -> _Outcome:
    """Labels for a region of ``length`` residues under an :class:`Anchored`
    rule (or a :class:`FromStart` rule resolved to one)."""
    gaps = len(gap_order) - length
    if max_gaps is not None and gaps > max_gaps:
        return _KEEP
    labels = [(p, " ") for p in sorted(gap_order[max(gaps, 0):])]
    if gaps < 0:
        if -gaps > _MAX_INS_LETTERS:
            return _DECLINE
        if (insert_at, " ") not in labels:
            return _KEEP
        # Spliced in, not sorted: a string sort would put AA between A and B.
        at = labels.index((insert_at, " ")) + 1
        labels[at:at] = [(insert_at, a) for a in alphabet[:-gaps]]
    return labels


@functools.lru_cache(maxsize=256)
def get_imgt_cdr(length: int, maxlength: int, start: int, end: int) -> list[tuple[int, str] | None]:
    """Symmetric IMGT labels for a CDR of ``length`` residues.

    ``maxlength`` is the CDR's position count before insertions (12 for CDR1,
    10 for CDR2, 13 for CDR3); ``start`` and ``end`` are its first and
    one-past-last positions. Residues fill from both ends inwards, then
    insertions go either side of the centre. A ``None`` entry is a gap.
    """
    annotations: list[tuple[int, str] | None] = [None] * max(length, maxlength)
    if length == 0:
        return annotations
    elif length == 1:
        annotations[0] = (start, " ")
        return annotations

    front, back = 0, -1
    az = alphabet[:-1]
    za = az[::-1]

    for i in range(min(length, maxlength)):
        if i % 2:
            annotations[back] = (end + back, " ")
            back -= 1
        else:
            annotations[front] = (start + front, " ")
            front += 1

    # Add insertions around the centre point
    centrepoint = [i for i, v in enumerate(annotations) if v is None]
    if not centrepoint:
        return annotations

    _ann_left = annotations[min(centrepoint) - 1]
    _ann_right = annotations[max(centrepoint) + 1]
    assert _ann_left is not None and _ann_right is not None
    centre_left = _ann_left[0]  # Get the index right before the first None
    centre_right = _ann_right[0]  # Get the index right after the first None

    # For cases with an even max length
    if not maxlength % 2:
        frontfactor, backfactor = maxlength // 2, maxlength // 2
    # For cases with an odd max length
    else:
        frontfactor, backfactor = (maxlength // 2) + 1, maxlength // 2

    for i in range(max(0, length - maxlength)):
        if not i % 2:
            annotations[back] = (centre_right, za[back + backfactor])
            back -= 1
        else:
            annotations[front] = (centre_left, az[front - frontfactor])
            front += 1

    return annotations


def _relabel(
    rule: Rule,
    regions: list[list[_Pair]],
    index: int,
    state_vector: _StateVector,
) -> _Outcome:
    region = regions[index]
    length = len(region)
    if isinstance(rule, Symmetric):
        if region and not cdr_is_bounded(regions, index, state_vector, CDR3_LAST_STATE):
            return _KEEP
        maxlength = rule.last - rule.first + 1
        if length > maxlength + 2 * _MAX_INS_LETTERS:
            return _DECLINE
        return [a for a in get_imgt_cdr(length, maxlength, rule.first, rule.last + 1) if a is not None]
    if isinstance(rule, FromStart):
        if not region:
            return _KEEP
        start = region[0][0][0]
        gf = rule.gap_first
        order = (
            ((gf,) if gf is not None and start <= gf <= rule.last else ())
            + tuple(p for p in range(start, rule.last + 1) if p != gf)
        )
        return _anchored_labels(order, rule.insert_at, rule.max_gaps, length)
    if rule.bounded and region and not cdr_is_bounded(regions, index, state_vector, CDR3_LAST_STATE):
        return _KEEP
    return _anchored_labels(rule.gap_order, rule.insert_at, rule.max_gaps, length)


def scheme_regions(
    state_vector: _StateVector, sequence: str, scheme: Scheme,
) -> tuple[list[list[_Pair]] | None, int | None, int | None]:
    """The scheme's numbered regions, ungapped, and the 0-based inclusive start
    and end of the numbered stretch. Regions are None when the scheme declines
    the domain (a region needs more insertion codes than there are)."""
    # Through the module so tests can spy on smooth_insertions inside it.
    regions, start, end = _base._number_regions(sequence, state_vector, scheme)
    for index, region_def in enumerate(scheme.regions):
        if region_def.rule is None:
            continue
        labels = _relabel(region_def.rule, regions, index, state_vector)
        if labels == _DECLINE:
            return None, start, end
        if labels != _KEEP:
            regions[index] = [(label, aa) for label, (_old, aa) in zip(labels, regions[index])]
    return regions, start, end


def _extend(
    numbering: list[_Pair], end: int | None, sequence: str, scheme: Scheme,
) -> int | None:
    """AHo's extra C-terminal position; see ``Scheme.extend_to``."""
    ext = scheme.extend_to
    if (
        ext is not None and numbering and end is not None
        and numbering[-1][0] == (ext - 1, " ") and numbering[-1][1] != "-"
        and end + 1 < len(sequence)
    ):
        numbering.append(((ext, " "), sequence[end + 1]))
        end += 1
    return end


def number(
    state_vector: _StateVector, sequence: str, scheme: Scheme,
) -> tuple[list[_Pair], int | None, int | None]:
    """Number one aligned domain: the gapped ``((position, insertion), aa)``
    pairs (empty when the scheme declines it) and the 0-based inclusive start
    and end of the numbered stretch in ``sequence``."""
    regions, start, end = scheme_regions(state_vector, sequence, scheme)
    if regions is None:
        return [], start, end
    numbering = gap_missing(regions)
    return numbering, start, _extend(numbering, end, sequence, scheme)


def number_compact(
    state_vector: _StateVector, sequence: str, scheme: Scheme,
) -> tuple[_CompactNumbering | list[_Pair], int | None, int | None]:
    """:func:`number` producing a :class:`_CompactNumbering` directly.

    Skips materialising the gapped list of tuples, which was ~40 % of the
    per-domain numbering cost on the hot path. A declined domain is still an
    empty list.

    A numbering that repeats a ``(position, code)`` goes through
    :func:`gap_missing`, whose re-coding keeps the output identical: the
    writer keys columns by label and would drop all but one residue of each
    repeat. The check costs ~5 µs a domain; no read in 100K OAS repeats one.
    """
    regions, start, end = scheme_regions(state_vector, sequence, scheme)
    if regions is None:
        return [], start, end
    if scheme.extend_to is not None or (
        len({pos for region in regions for pos, _ in region}) != sum(map(len, regions))
    ):
        numbering = gap_missing(regions)
        end = _extend(numbering, end, sequence, scheme)
        return _CompactNumbering.from_pairs(numbering), start, end
    return _CompactNumbering.from_regions(regions), start, end


def number_imgt(
    state_vector: _StateVector, sequence: str,
) -> tuple[list[_Pair], int | None, int | None]:
    """:func:`number` under IMGT."""
    return number(state_vector, sequence, IMGT)


def number_imgt_compact(
    state_vector: _StateVector, sequence: str,
) -> tuple[_CompactNumbering | list[_Pair], int | None, int | None]:
    """:func:`number_compact` under IMGT."""
    return number_compact(state_vector, sequence, IMGT)
