"""AIRR nucleotide alignment fields for nucleotide reads on hmmer and nw.

A read numbered with ``nucleotide=True`` has its V and J calls from Phase 2
(germline.py) and an IMGT numbering of its chosen frame. This module lays the
read's bases against the called alleles' nucleotides and writes the fields an
aligner such as IgBLAST gives, in the form Change-O's MakeDb writes them, so
DefineClones and CreateGermlines read gracer's output as they read MakeDb's
(docs/changeo.md):

* ``sequence_alignment``: the read IMGT-gapped over V (``.`` for an empty
  IMGT position, also before the read's first V base; ``-`` for a germline
  base the read lacks; a read base the germline lacks is left out), then the
  read as it is through the end of J.
* ``germline_alignment``: the V germline gapped the same way, ``N`` for each
  N/P base, the D and J germline bases.
* ``v_germline_start`` is 1 and ``v_germline_end`` the last V base in the
  gapped germline, as MakeDb sets them. D and J germline coordinates count
  the ungapped allele. CIGARs are ungapped, ``=``/``X`` per base, with ``S``
  for the read's bases before and ``N`` for the germline's; as in MakeDb's,
  ``I`` is a germline base the read lacks and ``D`` a read base the germline
  lacks, the reverse of SAM's.
* A read codon short of its germline in a CDR sits where IMGT numbering puts
  the gap, mid-CDR; IgBLAST puts it wherever its alignment scores best, so the
  two can place the same indel a few codons apart.
* ``v_identity``, ``d_identity``, ``j_identity``: nucleotide identity over
  each alignment, indels included in the length.

Inside V and J the alignment is the numbering's, codon by codon. Its ends are
extended base by base, with IgBLAST's default scores so the boundaries land
where igblastn and MakeDb put them: V's 5' end and J's 3' end out to the
germline's ends whatever they hold (igblastn's -extend_align5end and
-extend_align3end), V's 3' end and J's 5' end into the junction as far as a
run scoring +1 per matching base, and -1 (V) or -2 (J) per other base, first
peaks, so exonuclease trimming and N additions end them. D is seeded as
IgBLAST seeds it: each 5-base word (-min_D_match) the bases between V's and
J's ends share with a D allele, extended both ways without gaps to the
score's peak (+1, -2).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np

from ..numbering import MATCH
from . import germline as G

# IgBLAST's default nucleotide scores: +1 a match, -V_penalty / -D_penalty /
# -J_penalty a mismatch.
_MATCH = 1
_V_MISMATCH, _D_MISMATCH, _J_MISMATCH = -1, -2, -2
# The fewest consecutive matching bases a D alignment needs (-min_D_match).
_D_MIN_RUN = 5
# IMGT 104 (Cys) and 118 (Trp/Phe), 1-based: V's 3' end and J's 5' end are
# extended from them.
_V_ANCHOR, _J_ANCHOR = 104, 118
_D_CHAINS = frozenset(("H", "B", "D"))


@lru_cache(maxsize=None)
def _gapped_v(chain: str, species: str, allele: str) -> str | None:
    """The allele's IMGT-gapped nucleotides, as the database's
    ``germlines/gracer/`` export gaps them (nt_germlines.gap_like), upper
    case; None when its codons do not fit its amino-acid row."""
    from ..germline_db.alignments.nt_germlines import gap_like

    row = G.all_germlines["V"].get(chain, {}).get(species, {}).get(allele)
    nt = G.all_germlines.get("V_nt", {}).get(chain, {}).get(species, {}).get(allele)
    if not row or not nt:
        return None
    gapped = gap_like(nt, row) or _gapped_split(row, nt)
    return gapped.upper() if gapped else None


def _gapped_split(row: str, nt: str) -> str | None:
    """``nt`` gapped as ``row`` where its residues sit in two frames of it
    (G._split_offsets): each codon in its residue's column, and the one or
    two bases between the runs in the empty column between them, padded with
    ``.``, as IMGT writes a codon its sequence lost a base of
    (IGHV5-10-1*02's ``gc.``). Whole codons between the runs are left out,
    as the row leaves out their residues: an insertion the build dropped
    (mouse TRAV13D-3*02's second P after IMGT 8, alignments.regap), which a
    read numbers on an insertion code and the alignment shows as bases the
    germline lacks. None when a residue is not placed, or 1-2 bases between
    runs have no empty column, or more than 2 bases are not whole codons."""
    offsets = G._split_offsets(row, nt)
    cols = [i for i, c in enumerate(row) if c != "-"]
    if not cols or len(offsets) != len(cols) or offsets[cols[0]] >= 3:
        return None
    nt = nt.upper()
    out = ["..."] * (cols[-1] + 1)
    first = offsets[cols[0]]
    if first:  # a 5'-partial V's first bases, in the column before
        if cols[0] == 0:
            return None
        out[cols[0] - 1] = "." * (3 - first) + nt[:first]
    for a, b in zip(cols, cols[1:]):
        out[a] = nt[offsets[a] : offsets[a] + 3]
        extra = nt[offsets[a] + 3 : offsets[b]]
        if not extra or len(extra) % 3 == 0:
            continue
        if len(extra) > 2 or b - a < 2:
            return None
        out[a + 1] = extra + "." * (3 - len(extra))
    out[cols[-1]] = nt[offsets[cols[-1]] : offsets[cols[-1]] + 3]
    return "".join(out) + nt[offsets[cols[-1]] + 3 :]


@lru_cache(maxsize=None)
def _j_germline(chain: str, species: str, allele: str) -> tuple[str, dict[int, int]] | None:
    """The J allele's nucleotides (upper case) and the offset in them of each
    of its row's residues' codons, by 0-based IMGT column."""
    row = G.all_germlines["J"].get(chain, {}).get(species, {}).get(allele)
    nt = G.all_germlines.get("J_nt", {}).get(chain, {}).get(species, {}).get(allele)
    placed = G._codon_placement(row, nt) if row and nt else None
    if placed is None:
        return None
    cols, seq, start, _ = placed
    return seq, {c: start + 3 * i for i, c in enumerate(cols)}


@lru_cache(maxsize=None)
def _d_germlines(chain: str, species: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The species' D alleles of ``chain``, their nucleotides as base codes
    (_BASES order) padded with -1 into one matrix, and their lengths."""
    alleles = G.all_germlines.get("D_nt", {}).get(chain, {}).get(species, {})
    names = sorted(alleles)
    width = max((len(s) for s in alleles.values()), default=0)
    codes = np.full((len(names), width), -1, dtype=np.int8)
    for i, name in enumerate(names):
        b = _codes(alleles[name])
        codes[i, : len(b)] = b
    return names, codes, np.array([len(alleles[n]) for n in names], dtype=np.intp)


def _codes(seq: str) -> np.ndarray:
    """Base codes of ``seq`` (_BASES order), -1 for anything else."""
    b = G._BASE_INDEX[np.frombuffer(seq.upper().encode("latin-1"), dtype=np.uint8)]
    return np.where(b < 4, b.astype(np.int8), -1)


def _extend(read: str, germ: str, mismatch: int) -> int:
    """How many of the leading bases of ``read`` against ``germ`` to take:
    where a run scoring _MATCH per same base and ``mismatch`` per other first
    peaks (0 when it never rises above 0)."""
    best = score = taken = 0
    for k, (a, b) in enumerate(zip(read, germ)):
        score += _MATCH if a == b and a in "ACGT" else mismatch
        if score > best:
            best, taken = score, k + 1
    return taken


_RUNS = re.compile(r"=+|X+|I+|D+")


def _cigar(ops: str, clipped: int, skipped: int) -> str:
    """A CIGAR string: ``clipped`` read bases (S), ``skipped`` germline bases
    (N), then ``ops`` (one of ``=XID`` per base) run-length encoded."""
    out = [f"{clipped}S"] if clipped else []
    if skipped:
        out.append(f"{skipped}N")
    out += [f"{len(run)}{run[0]}" for run in _RUNS.findall(ops)]
    return "".join(out)


def _identity(ops: str) -> float | None:
    return ops.count("=") / len(ops) if ops else None


def _same(a: np.ndarray, b: np.ndarray) -> str:
    """``=``/``X`` per position of two equal-length byte arrays."""
    return np.where(a == b, ord("="), ord("X")).astype(np.uint8).tobytes().decode()


@lru_cache(maxsize=None)
def _v_germline(
    chain: str, species: str, allele: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The gapped V germline (_gapped_v) as bytes, and per IMGT column
    (0-127) whether it holds a codon, and whether it holds part of one (a
    codon its sequence lost a base of, ``gc.``)."""
    gapped = _gapped_v(chain, species, allele)
    if gapped is None:
        return None
    arr = np.frombuffer(gapped.encode("latin-1"), dtype=np.uint8)
    n_cols = len(gapped) // 3
    has = np.zeros(G.IMGT_N_STATES, dtype=bool)
    part = np.zeros(G.IMGT_N_STATES, dtype=bool)
    bases = (arr[: 3 * n_cols].reshape(n_cols, 3) != ord("."))[: G.IMGT_N_STATES]
    has[: len(bases)] = bases.all(axis=1)
    part[: len(bases)] = bases.any(axis=1) & ~bases.all(axis=1)
    return arr, has, part


@lru_cache(maxsize=None)
def _j_columns(chain: str, species: str, allele: str) -> tuple[np.ndarray, np.ndarray] | None:
    """The J allele's nucleotides as bytes, and per IMGT column (0-127) the
    offset in them of its row's codon there, -1 where it has none."""
    found = _j_germline(chain, species, allele)
    if found is None:
        return None
    nt, offsets = found
    by_col = np.full(G.IMGT_N_STATES, -1, dtype=np.int64)
    for c, at in offsets.items():
        by_col[c] = at
    return np.frombuffer(nt.encode("latin-1"), dtype=np.uint8), by_col


@lru_cache(maxsize=None)
def _d_seeds(chain: str, species: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every _D_MIN_RUN-base word of the species' D alleles of ``chain`` (upper
    case, A/C/G/T only): the alleles (rows of _d_germlines) holding it and
    its start in each."""
    names, _, _ = _d_germlines(chain, species)
    alleles = G.all_germlines.get("D_nt", {}).get(chain, {}).get(species, {})
    found: dict[str, tuple[list[int], list[int]]] = {}
    for i, name in enumerate(names):
        seq = alleles[name].upper()
        for k in range(len(seq) - _D_MIN_RUN + 1):
            word = seq[k : k + _D_MIN_RUN]
            if all(c in "ACGT" for c in word):
                rows, starts = found.setdefault(word, ([], []))
                rows.append(i)
                starts.append(k)
    return {
        w: (np.array(r, dtype=np.intp), np.array(k, dtype=np.intp)) for w, (r, k) in found.items()
    }


def _best_d(region: str, chain: str, species: str) -> tuple[list[str], int, int, int, int] | None:
    """The best ungapped alignment of the species' D alleles in ``region``
    that holds _D_MIN_RUN consecutive matching bases (IgBLAST's
    -min_D_match, the word its D search seeds from): (tied alleles, region
    start, region end, germline start, germline end), 0-based, ends
    exclusive, for the first tied allele; None when no allele shares such a
    run with the region. Each seed is extended both ways as far as the score
    (+1 a match, -2 a mismatch) peaks."""
    names, germ, _ = _d_germlines(chain, species)
    region = region.upper()
    n, width = len(region), germ.shape[1]
    seeds = _d_seeds(chain, species)
    found = ((seeds.get(region[i : i + _D_MIN_RUN]), i) for i in range(n - _D_MIN_RUN + 1))
    hits = [(h, i) for h, i in found if h is not None]
    if not hits:
        return None
    allele = np.concatenate([h[0] for h, _ in hits])
    seed = np.concatenate([h[1] for h, _ in hits])  # the word's germline start
    shift = np.concatenate([i - h[1] for h, i in hits])  # read index = germline index + shift
    read = _codes(region)
    k = np.arange(width)
    ri = k[None, :] + shift[:, None]  # (seeds, width)
    inside = (ri >= 0) & (ri < n)
    r = np.where(inside, read[np.clip(ri, 0, n - 1)], -1)
    g = germ[allele]
    valid = inside & (g >= 0) & (r >= 0)
    score = np.where(valid, np.where(r == g, _MATCH, _D_MISMATCH), _D_MISMATCH * 4)
    # Prefix sums: a stretch [b, e) scores cum[e] - cum[b]; it must hold the
    # seed, so b <= seed and e >= seed + _D_MIN_RUN.
    cum = np.concatenate(
        [np.zeros((len(seed), 1), dtype=np.int64), np.cumsum(score, axis=1)], axis=1
    )
    cols = np.arange(width + 1)
    ends = np.where(cols[None, :] >= (seed + _D_MIN_RUN)[:, None], cum, np.iinfo(np.int64).min)
    starts = np.where(cols[None, :] <= seed[:, None], cum, np.iinfo(np.int64).max)
    best = ends.max(axis=1) - starts.min(axis=1)
    per_allele = np.full(len(names), np.iinfo(np.int64).min)
    np.maximum.at(per_allele, allele, best)
    top = per_allele.max()
    tied_rows = np.flatnonzero(per_allele == top)
    tied = [names[i] for i in tied_rows]
    # The first tied allele's leftmost top-scoring seed; its first peak end
    # and its last running minimum before the seed, so a tie takes the
    # shorter stretch, as IgBLAST does.
    cand = np.flatnonzero((allele == tied_rows[0]) & (best == top))
    t = int(cand[np.argmin(shift[cand])])
    g_end = int(ends[t].argmax())
    g_start = int(seed[t]) - int(np.argmin(starts[t, : seed[t] + 1][::-1]))
    r_start = g_start + int(shift[t])
    return tied, r_start, r_start + (g_end - g_start), g_start, g_end


def alignment_fields(
    read: str,
    offset: int,
    sv: Any,
    chain: str,
    germlines: dict[str, Any],
    assign_d: bool,
) -> dict[str, Any] | None:
    """The AIRR nucleotide fields of one domain (see the module docstring),
    or None when its V or J call, or the called alleles' nucleotides, are
    missing. ``read`` is the read oriented to its frame, ``offset`` its frame
    offset (``frame % 3``) and ``sv`` the domain's IMGT state vector data
    (state, kind, residue index in the frame's translation; see
    runner.domains._imgt_state_vector). Coordinates are 1-based in ``read``.
    With ``assign_d`` on a chain with a D gene, D is aligned too and ``d_*``
    fields replace the amino-acid D call's."""
    v_hit, j_hit = germlines.get("v_gene"), germlines.get("j_gene")
    if v_hit is None or j_hit is None:
        return None
    v_germ = _v_germline(chain, v_hit.species, v_hit.gene)
    j_germ = _j_columns(chain, j_hit.species, j_hit.gene)
    if v_germ is None or j_germ is None:
        return None
    gapped, has_codon, has_part = v_germ
    j_nt, j_by_col = j_germ
    read = read.upper()
    rb = np.frombuffer(read.encode("latin-1"), dtype=np.uint8)
    state, kind, si = (np.asarray(x) for x in sv)
    col = np.clip(state - 1, 0, G.IMGT_N_STATES - 1)
    at = offset + 3 * si  # each residue's codon start in read
    if len(at) == 0 or at[-1] + 3 > len(rb):
        return None
    match = kind == MATCH
    v_aligned = match & (state <= _V_ANCHOR) & has_codon[col]
    j_aligned = match & (j_by_col[col] >= 0)
    if not v_aligned.any() or not j_aligned.any():
        return None
    vi = np.flatnonzero(v_aligned)
    ji = np.flatnonzero(j_aligned)
    first, anchor = int(vi[0]), int(vi[-1])
    j_first = next((int(i) for i in ji if state[i] >= _J_ANCHOR), int(ji[0]))
    j_last = int(ji[-1])
    if at[j_first] <= at[anchor]:
        return None
    first_col, anchor_col = int(col[first]), int(col[anchor])
    first_at, anchor_at = int(at[first]), int(at[anchor])
    three = np.arange(3)

    # ── V: codon by codon from its first aligned residue to IMGT 104 ──
    seq_aln = np.full(3 * (anchor_col + 1), ord("."), dtype=np.uint8)
    v_cols = col[vi]
    read_idx = (at[vi][:, None] + three).ravel()
    germ_idx = (3 * v_cols[:, None] + three).ravel()
    seq_aln[germ_idx] = rb[read_idx]
    span_aligned = v_aligned[first : anchor + 1]
    cols_in = np.arange(first_col, anchor_col + 1)
    seen = np.zeros(G.IMGT_N_STATES, dtype=bool)
    seen[v_cols] = True
    deleted = cols_in[(has_codon | has_part)[cols_in] & ~seen[cols_in]]
    if span_aligned.all() and not len(deleted):
        ops = _same(rb[read_idx], gapped[germ_idx])
    else:
        # An indel: walk the residues in read order (rare, so plain Python).
        parts: list[str] = []
        next_col = first_col
        for i in range(first, anchor + 1):
            c = int(col[i])
            partial = bool(match[i] and state[i] <= _V_ANCHOR and has_part[c])
            if not v_aligned[i] and not partial:
                parts.append("DDD")  # a read codon the germline has no codon for
                continue
            for gap in range(next_col, c):
                if has_codon[gap]:
                    parts.append("III")  # a germline codon the read lacks
                    seq_aln[3 * gap : 3 * gap + 3] = ord("-")
                elif has_part[gap]:
                    g = 3 * gap + np.flatnonzero(gapped[3 * gap : 3 * gap + 3] != ord("."))
                    parts.append("I" * len(g))
                    seq_aln[g] = ord("-")
            if partial:
                # The germline's bases against the read codon's first ones;
                # the read's extra base is one the germline lacks.
                g = 3 * c + np.flatnonzero(gapped[3 * c : 3 * c + 3] != ord("."))
                r = rb[at[i] : at[i] + len(g)]
                seq_aln[g] = r
                parts.append(_same(r, gapped[g]) + "D" * (3 - len(g)))
            else:
                parts.append(_same(rb[at[i] : at[i] + 3], gapped[3 * c : 3 * c + 3]))
            next_col = c + 1
        ops = "".join(parts)
    # Base by base: before the first codon to the germline's 5' end, after
    # IMGT 104 into the junction, short of J's anchor codon.
    before = np.flatnonzero(gapped[: 3 * first_col] != ord("."))
    k5 = min(first_at, len(before))
    if k5:
        seq_aln[before[-k5:]] = rb[first_at - k5 : first_at]
        ops = _same(rb[first_at - k5 : first_at], gapped[before[-k5:]]) + ops
    after = 3 * (anchor_col + 1) + np.flatnonzero(gapped[3 * (anchor_col + 1) :] != ord("."))
    v_tail = anchor_at + 3
    k3 = _extend(read[v_tail : int(at[j_first])], gapped[after].tobytes().decode(), _V_MISMATCH)
    if k3:
        tail_idx = after[:k3]
        grown = np.full(int(tail_idx[-1]) + 1, ord("."), dtype=np.uint8)
        grown[: len(seq_aln)] = seq_aln
        grown[tail_idx] = rb[v_tail : v_tail + k3]
        seq_aln = grown
        ops += _same(rb[v_tail : v_tail + k3], gapped[tail_idx])
    v_start, v_end = first_at - k5, v_tail + k3  # v_end exclusive
    v_germ_end = (int(after[k3 - 1]) if k3 else 3 * anchor_col + 2) + 1

    # ── J: codon by codon from its anchor to its last aligned residue ──
    jj = ji[(ji >= j_first) & (ji <= j_last)]
    j_read = (at[jj][:, None] + three).ravel()
    j_ops = _same(rb[j_read], j_nt[(j_by_col[col[jj]][:, None] + three).ravel()])
    g_first, g_last = int(j_by_col[col[j_first]]), int(j_by_col[col[j_last]]) + 3
    j_from = int(at[j_first])
    j_nt_s = j_nt.tobytes().decode()
    j5 = _extend(read[v_end:j_from][::-1], j_nt_s[:g_first][::-1], _J_MISMATCH)
    j_to = int(at[j_last]) + 3
    j3 = min(len(read) - j_to, len(j_nt) - g_last)  # to the germline's 3' end
    j_ops = (
        _same(rb[j_from - j5 : j_from], j_nt[g_first - j5 : g_first])
        + j_ops
        + _same(rb[j_to : j_to + j3], j_nt[g_last : g_last + j3])
    )
    j_start, j_end = j_from - j5, j_to + j3  # j_end exclusive
    j_germ_start, j_germ_end = g_first - j5, g_last + j3

    # ── D, then the N/P regions ──
    fields: dict[str, Any] = {}
    np1_end = j_start
    d_found = None
    if assign_d and chain in _D_CHAINS:
        d_found = _best_d(read[v_end:j_start], chain, v_hit.species)
        if d_found is not None:
            np1_end = v_end + d_found[1]
    np1 = read[v_end:np1_end]
    germ_v = gapped[: len(seq_aln)].tobytes().decode()
    germ_tail = "N" * len(np1)
    if d_found is not None:
        tied, r0, r1, g0, g1 = d_found
        d_nt = G.all_germlines["D_nt"][chain][v_hit.species][tied[0]].upper()
        d_start, d_end = v_end + r0, v_end + r1
        np2 = read[d_end:j_start]
        d_ops = _same(rb[d_start:d_end], np.frombuffer(d_nt[g0:g1].encode("latin-1"), np.uint8))
        germ_tail += d_nt[g0:g1] + "N" * len(np2)
        fields.update(
            {
                "d_call": ",".join(tied),
                "d_sequence_start": d_start + 1,
                "d_sequence_end": d_end,
                "d_germline_start": g0 + 1,
                "d_germline_end": g1,
                "d_cigar": _cigar(d_ops, d_start, g0),
                "d_identity": _identity(d_ops),
                "np2": np2,
                "np2_length": len(np2),
            }
        )
    germ_tail += j_nt_s[j_germ_start:j_germ_end]
    fields.update(
        {
            "sequence_alignment": seq_aln.tobytes().decode() + read[v_end:j_end],
            "germline_alignment": germ_v + germ_tail,
            "v_sequence_start": v_start + 1,
            "v_sequence_end": v_end,
            "v_germline_start": 1,
            "v_germline_end": v_germ_end,
            "v_cigar": _cigar(ops, v_start, len(before) - k5),
            "v_identity": _identity(ops),
            "np1": np1,
            "np1_length": len(np1),
            "j_sequence_start": j_start + 1,
            "j_sequence_end": j_end,
            "j_germline_start": j_germ_start + 1,
            "j_germline_end": j_germ_end,
            "j_cigar": _cigar(j_ops, j_start, j_germ_start),
            "j_identity": _identity(j_ops),
        }
    )
    return fields
