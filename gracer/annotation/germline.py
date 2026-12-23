"""
Germline database loading and vectorised V/J gene identity scoring.

database.json and numpy matrices are loaded lazily on first use via _ensure_loaded(),
so importing this module has no RAM cost until germline data is actually needed.
"""

import json as _json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..numbering import INSERT, MATCH, StateVector
from ..numbering.germline_layout import _INNER, _RIGHT, _V_LAST
from ..paths import GERMLINE_JSON, HMM_DIR

if TYPE_CHECKING:
    from ..models import GermlinesDict


@dataclass
class GermlineHit:
    """A single germline gene assignment result."""

    species: str
    gene: str
    identity: float
    tied: list[tuple[str, str]]

    @property
    def call(self) -> str:
        """AIRR-format gene call: comma-joined tied alleles, or the top-hit gene name."""
        return ",".join(a for _, a in self.tied) if self.tied else self.gene

    @property
    def call_species(self) -> str:
        """The species of each of :attr:`call`'s alleles, comma-joined in the
        same order, so the k-th species is the k-th allele's: alleles of two
        species can tie on a V call. The first is ``species``, the one J, D
        and C were scored against."""
        return ",".join(sp for sp, _ in self.tied) if self.tied else self.species


@dataclass(frozen=True)
class _DHit:
    """Intermediate D-gene scoring hit (window + frame, before GermlineHit wrap)."""

    allele: str
    identity: float
    window: str
    frame: int | None
    tied: list[tuple[str, str]]


class _DomainSpec(NamedTuple):
    """Input row for _batch_germline_assignment. It carries no species: V
    alleles of every allowed species compete, whatever the aligner's best
    profile was, and J, D and C follow the V call's species."""

    state_vector: StateVector
    sequence: str
    chain_type: str
    c_tail_aa: str
    # Nucleotide input: the read, oriented and starting at its frame, so
    # sequence[i]'s codon is codons[3 * i : 3 * i + 3]. Empty for protein.
    codons: str = ""


def _imgt_cdr3(entry: _DomainSpec) -> str:
    """The domain's IMGT CDR3 (states 105-117), whatever scheme it is reported in.

    D scoring sets aside the CDR3 ends the V and J germlines explain, and those
    ends are cut from IMGT-gapped germlines. A scheme's shorter CDR3 (Chothia's
    stops before IMGT 117) leaves J residues unexplained, to be called D."""
    sv = entry.state_vector
    si = sv.si[(sv.state >= 105) & (sv.state <= 117) & (sv.si >= 0)]
    # The path runs along the read, so CDR3's residues are one stretch of it.
    return entry.sequence[si[0] : si[-1] + 1] if len(si) else ""


# ── IMGT state-space constants ────────────────────────────────────────────────

# IMGT defines 128 match states; germline sequences are padded/trimmed to this length.
IMGT_N_STATES = 128

# ── Germline data ─────────────────────────────────────────────────────────────

# Mutable containers kept as stable objects so importing modules holding references see
# the populated data after _ensure_loaded() is called.
all_germlines: dict[str, dict[str, dict[str, dict[str, str]]]] = {}
all_species: list[str] = []

# Layout: _germline_np[(gene_type, chain_type)] = {'names': [(sp, gene), ...],
#                                                   'matrix': ndarray (n_genes, 128),
#                                                   'nongap': ndarray (n_genes, 128) float32,
#                                                   'cdr3_len': ndarray (n_genes,) int32,
#                                                   'last': ndarray (n_genes,) int32, last IMGT position,
#                                                   'junction': ndarray (n_genes, 128) bool, added by _junction}
_germline_np: dict[tuple[str, str], Any] = {}

# D/C genes use variable-length raw AA sequences rather than the 128-state
# IMGT matrices used for V/J.
# Layout: _dc_germlines_np[("D", chain_type, species)] = [one dict] (see _d_table):
#   {"alleles": [[(allele, frame), ...] per row],
#    "matrix_t": (d_max, n) uint8, "miss_t": (d_max, n, 1) int8}
# and _dc_germlines_np[("C", chain_type, species)] = list of dicts (one per unique c_len):
#   {"c_len": int, "alleles": [str, ...], "c_matrix": (n, c_len) uint8}
_dc_germlines_np: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

# Cache of boolean species masks: (germline_key, frozenset_of_species) -> ndarray.
# Avoids rebuilding the mask (one list-comprehension per sequence) at scale.
_species_mask_cache: dict[Any, Any] = {}

_loaded = False

# Where each gene's share of CDR3 sits in the 128-state layout: IMGT 105-108
# for V (indices 104-107) and 109-117 for J (indices 108-116; FWR4 starts at 118).
_CDR3_SLICE = {"V": slice(104, 108), "J": slice(108, 117)}


def _forget_database() -> None:
    """Drop the loaded germlines and everything derived from them, so the next
    call reads database.json again. Run after a build replaces the database
    in this process (see germline_db.builder.pipeline)."""
    global _loaded
    _loaded = False
    # Cleared in place: other modules hold references to these containers.
    all_germlines.clear()
    all_species.clear()
    for cache in (
        _germline_np,
        _dc_germlines_np,
        _species_mask_cache,
        _j_motif_cache,
        _j_end_cache,
        _encoding_cache,
        _v_score_cache,
    ):
        cache.clear()


def _ensure_loaded() -> None:
    """Load database.json and build numpy matrices on first call; no-op thereafter."""
    global _loaded
    if _loaded:
        return
    # Marked loaded only once everything is built: a missing file (no
    # database built yet) is retried on the next call, and a corrupt one
    # raises on every call rather than leaving a silently empty or partial
    # germline set; a build that fails empties the containers again, so the
    # retry starts clean.
    try:
        with open(GERMLINE_JSON) as fh:
            data: dict[str, Any] = _json.load(fh)
    except FileNotFoundError:
        # No database yet: numbering reports that itself. HMMs without it is
        # a damaged one, and germlines were then skipped without a word.
        if (HMM_DIR / "germline.hmm").exists():
            from ..exceptions import DatabaseError

            raise DatabaseError(
                f"{GERMLINE_JSON} is missing though the HMMs beside it are there, so "
                "germlines cannot be assigned. Rebuild the database (gracer db "
                "export-lock, then gracer db build --build-config <lockfile> --force)."
            ) from None
        return
    try:
        all_germlines.update(data)
        # Every species with V genes for any chain, heavy first: a TCR-only or
        # TCR-only-species build has none (or not all) of its species under "H".
        v_by_chain = all_germlines.get("V", {})
        all_species.extend(
            dict.fromkeys(sp for chain in ("H", *v_by_chain) for sp in v_by_chain.get(chain, {}))
        )
        for gene_type in ("V", "J"):
            for chain_type, by_species in all_germlines.get(gene_type, {}).items():
                entry = _vj_matrix(gene_type, by_species)
                if entry is not None:
                    _germline_np[(gene_type, chain_type)] = entry
        for gene_type, build in (("D", _d_table), ("C", _c_length_groups)):
            for chain_type, by_species in all_germlines.get(gene_type, {}).items():
                for species, alleles in by_species.items():
                    _dc_germlines_np[(gene_type, chain_type, species)] = build(alleles)
    except BaseException:
        _forget_database()
        raise
    _loaded = True


def has_c_references(species: list[str] | None = None) -> bool:
    """Whether the database carries C-gene references for any of *species*
    (any species when None). C genes come from IMGT/GENE-DB (the first exon
    only), OGRDB or a custom FASTA with C-REGION records."""
    _ensure_loaded()
    return any(
        gene_type == "C" and (species is None or sp in species)
        for gene_type, _chain, sp in _dc_germlines_np
    )


def _vj_matrix(gene_type: str, by_species: dict[str, dict[str, str]]) -> dict[str, Any] | None:
    """The (n_genes, 128) matrix, its non-gap mask and per-gene CDR3 counts for
    one V or J chain type. Its junction mask is built on first use (_junction)."""
    names: list[tuple[str, str]] = []
    rows: list[Any] = []
    for species, alleles in by_species.items():
        for gene, seq in alleles.items():
            names.append((species, gene))
            rows.append(np.frombuffer(seq.encode("ascii"), dtype=np.uint8))
    if not rows:
        return None
    mat: Any = np.vstack(rows)
    return {
        "names": names,
        "matrix": mat,
        "nongap": (mat != ord("-")).astype(np.float32),
        "cdr3_len": (mat[:, _CDR3_SLICE[gene_type]] != ord("-")).sum(axis=1).astype(np.int32),
        # IMGT position of each gene's last residue (its last non-gap column).
        "last": (mat.shape[1] - np.argmax(mat[:, ::-1] != ord("-"), axis=1)).astype(np.int32),
    }


def _junction(gene_type: str, chain_type: str) -> Any:
    """The (n_genes, 128) junction mask (see _junction_columns) of
    ``_germline_np[(gene_type, chain_type)]``, built on first use, together
    with its ``codon_states`` (see _codon_states). Only germline calling
    reads them, and building them translates every nucleotide germline in
    pure Python: ~60 ms of every process's start-up otherwise."""
    entry = _germline_np[(gene_type, chain_type)]
    if "junction" not in entry:
        rows = all_germlines[gene_type][chain_type]
        nt = all_germlines.get(f"{gene_type}_nt", {}).get(chain_type, {})
        # The rows the tie-break compares: J's carry their CDR3 head.
        called = _j_head_rows(chain_type) if gene_type == "J" else entry["matrix"]
        mask = np.zeros(entry["matrix"].shape, dtype=bool)
        states = np.empty(entry["matrix"].shape, dtype=np.int16)
        for i, (species, gene) in enumerate(entry["names"]):
            seq_nt = nt.get(species, {}).get(gene)
            row = rows[species][gene]
            mask[i, _junction_columns(gene_type, chain_type, row, seq_nt)] = True
            states[i] = _codon_states(row, seq_nt, called[i])
        entry["junction"] = mask
        entry["codon_states"] = states
        if gene_type == "V":
            tails = [
                _v_tail(rows[sp][gene], nt.get(sp, {}).get(gene)) for sp, gene in entry["names"]
            ]
            entry["tail_col"] = np.array([c for c, _ in tails], dtype=np.intp)
            entry["tail"] = np.vstack([b for _, b in tails])
        # Where the tie-break compares a read's own codons: the stored row's
        # residues off the junction (J's CDR3 head is not in its stored row).
        entry["nt_cols"] = (entry["matrix"] != ord("-")) & ~mask
    return entry["junction"]


# ── Junction-adjacent positions ───────────────────────────────────────────────

# The standard genetic code, codons in TCAG order; stops are '*'.
_BASES = "TCAG"
_CODE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_CODONS = {
    a + b + c: _CODE[16 * i + 4 * j + k]
    for i, a in enumerate(_BASES)
    for j, b in enumerate(_BASES)
    for k, c in enumerate(_BASES)
}

# IMGT CDR3, the only states a junction exclusion may touch (0-based columns).
_CDR3_COLUMNS = range(104, 117)


@lru_cache(maxsize=None)
def _codon_placement(row: str, nt: str | None) -> tuple[list[int], str, int, int] | None:
    """Where a V or J germline row's residues sit in its nucleotide germline:
    ``(columns, nt, start, n_codons)``, the row's residue columns, the
    upper-cased nucleotides, the offset of the first residue's codon, and the
    complete codons in that reading frame. None when the residues are not one
    stretch of the translation in any frame, or there is no nucleotide
    germline. Cached on the strings: the junction mask and the codon states
    both place every row."""
    if not nt:
        return None
    cols = [i for i, c in enumerate(row) if c != "-"]
    residues = "".join(row[i] for i in cols)
    nt = nt.upper()
    for frame in range(3):
        aa = "".join(_CODONS.get(nt[i : i + 3], "X") for i in range(frame, len(nt) - 2, 3))
        k = aa.find(residues)
        if k >= 0:
            return cols, nt, frame + 3 * k, len(aa)
    return None


# Bases of a V gene past its row's last residue (IMGT 108 at most) that the
# tie-break compares on nucleotide input: light-chain V genes run on into CDR3,
# and alleles such as IGKV1-12*01 and *02 differ only there.
_V_TAIL = 9
# Columns a V row's last residue may sit in for its tail to count.
_V_TAIL_COLS = range(96, 108)


def _v_tail(row: str, nt: str | None) -> tuple[int, Any]:
    """``(column, bases)``: a V row's last residue column and the
    ``_V_TAIL`` germline bases after its codon (as _BASES indices, -1 past
    the gene's end); column -1 when the row cannot be placed whole
    (_codon_placement) or ends outside ``_V_TAIL_COLS``."""
    out = np.full(_V_TAIL, -1, dtype=np.int8)
    placed = _codon_placement(row, nt)
    if placed is None or placed[0][-1] not in _V_TAIL_COLS:
        return -1, out
    cols, seq, start, _ = placed
    tail = _BASE_INDEX[np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)]
    tail = tail[start + 3 * len(cols) : start + 3 * len(cols) + _V_TAIL]
    out[: len(tail)] = np.where(tail < 4, tail.astype(np.int8), -1)
    return cols[-1], out


def _read_tails(domains: Sequence[_DomainSpec]) -> np.ndarray | None:
    """(n_domains, len(_V_TAIL_COLS), _V_TAIL) int8: the read's bases after
    its codon at each column of _V_TAIL_COLS, in read order, -1 where there is
    none (no codon at the column, the read's end, an ambiguity code). None
    when no domain carries codons."""
    flat = _flat_read_residues(domains)
    if flat is None:
        return None
    row, state, pos, end, bases = flat
    out = np.full((len(domains), len(_V_TAIL_COLS), _V_TAIL), -1, dtype=np.int8)
    first = _V_TAIL_COLS[0]
    m = (state - 1 >= first) & (state - 1 <= _V_TAIL_COLS[-1])
    at = pos[m][:, None] + 3 + np.arange(_V_TAIL)
    got = np.where(at < end[m][:, None], bases[np.minimum(at, len(bases) - 1)], 255)
    out[row[m], state[m] - 1 - first] = np.where(got < 4, got.astype(np.int8), -1)
    return out


# The fewest residues _split_placement places in a run: a shorter match could
# be a chance hit anywhere in a frame's translation.
_MIN_PLACED_RUN = 8


def _split_offsets(row: str, nt: str | None) -> dict[int, int]:
    """Where the codons of a row whose residues are not one stretch of its
    nucleotide germline's translation (:func:`_codon_placement` gives None)
    start in ``nt``: column -> offset, for its longest leading run of
    residues found in one frame, then for the longest trailing run of the
    rest found in one frame past it. A run under ``_MIN_PLACED_RUN``
    residues is not placed; the columns left keep their residue. GENE-DB's IGHV5-10-1*02 carries a one-base deletion
    ten codons from its 3' end that its protein does not follow: unplaced,
    its residues scored every synonymous change as a match where other
    alleles' codons counted it, and it drew heavily mutated reads' calls."""
    if not nt:
        return {}
    cols = [i for i, c in enumerate(row) if c != "-"]
    residues = "".join(row[i] for i in cols)
    nt = nt.upper()
    frames = [
        "".join(_CODONS.get(nt[i : i + 3], "X") for i in range(f, len(nt) - 2, 3)) for f in range(3)
    ]
    out: dict[int, int] = {}
    # Leading run: (length, frame, residue offset in the frame's translation).
    lead = (0, 0, 0)
    for f, aa in enumerate(frames):
        n = 0
        while n < len(residues) and aa.find(residues[: n + 1]) >= 0:
            n += 1
        if n > lead[0]:
            lead = (n, f, aa.find(residues[:n]))
    n_lead, f, k = lead
    if n_lead < _MIN_PLACED_RUN:
        n_lead = 0
    for j in range(n_lead):
        out[cols[j]] = f + 3 * (k + j)
    lead_end = f + 3 * (k + n_lead) if n_lead else 0
    rest = residues[n_lead:]
    tail = (0, 0, 0)
    for f, aa in enumerate(frames):
        n = 0
        while n < len(rest) and aa.rfind(rest[len(rest) - n - 1 :]) >= 0:
            n += 1
        at = aa.rfind(rest[len(rest) - n :]) if n else -1
        if n > tail[0] and f + 3 * at >= lead_end:
            tail = (n, f, at)
    n_tail, f, k = tail
    if n_tail >= _MIN_PLACED_RUN:
        tail_cols = cols[len(cols) - n_tail :]
        for j, c in enumerate(tail_cols):
            out[c] = f + 3 * (k + j)
    elif n_lead and rest:
        # A rest too short to search for anywhere (rat IGHV2-39*01 keeps
        # only YCAT past the FR3 residue the build dropped) is placed where
        # it must sit: right after the leading run, past up to two codons.
        for skip in range(1, 7):
            at = lead_end + skip
            if (
                "".join(_CODONS.get(nt[at + 3 * j : at + 3 * j + 3], "X") for j in range(len(rest)))
                == rest
            ):
                for j, c in enumerate(cols[n_lead:]):
                    out[c] = at + 3 * j
                break
    return out


def _split_placement(row: str, nt: str | None) -> dict[int, str]:
    """Column -> codon for the residues :func:`_split_offsets` places."""
    seq = (nt or "").upper()
    return {c: seq[at : at + 3] for c, at in _split_offsets(row, nt).items()}


def _codon_distances(row: str, nt: str | None, gene_type: str) -> list[tuple[int, int]] | None:
    """``(column, codons)`` for each residue of a V or J germline row: how many
    complete codons of the gene lie between the residue's codon and the end
    that recombines (the 3' end of V, the 5' end of J). 0 is the codon at that
    end. None when the row cannot be placed (see _codon_placement).

    A row is not the gene: V rows stop at IMGT 108, so a light-chain V gene
    carries codons past its row, and J rows start at IMGT 115 or 116, so a long
    J (IGHJ6) carries codons before its row.
    """
    placed = _codon_placement(row, nt)
    if placed is None:
        return None
    cols, _, start, n_codons = placed
    k = start // 3
    if gene_type == "V":
        return [(c, n_codons - 1 - (k + i)) for i, c in enumerate(cols)]
    return [(c, k + i) for i, c in enumerate(cols)]


def _junction_columns(gene_type: str, chain_type: str, row: str, nt: str | None) -> list[int]:
    """The columns of a V or J germline row whose comparison against a read
    does not say whether the residue mutated: the codons next to the
    recombination junction, where exonuclease trimming and N/P addition change
    residues as somatic hypermutation does, indistinguishably on amino acids.

    These are the V gene's last complete codon, and the J gene's first two
    complete codons (three on chains with a D gene, whose J side of the
    junction carries N2 and deeper trimming). Measured on human 10x and bulk
    repertoires, as the mismatch rate of reads without V mutations outside
    CDR3: 15% at the last V codon against 1% one codon in; 36% and 5% at the
    first two light-chain J codons against 0.2% at the third; 42% and 9% at
    the second and third heavy J codons (no heavy J row holds the first).
    The D-chain grouping of TRB / TRD is untested.

    A row whose codons cannot be placed (no nucleotide germline) loses its
    last V residue, or its first two J residues, instead. Only CDR3 columns are
    ever excluded.
    """
    dist = _codon_distances(row, nt, gene_type)
    if dist is None:
        cols = [i for i, c in enumerate(row) if c != "-"]
        picked = cols[-1:] if gene_type == "V" else cols[:2]
    else:
        last = 0 if gene_type == "V" else (2 if chain_type in _D_CHAINS else 1)
        picked = [c for c, d in dist if d <= last]
    return [c for c in picked if c in _CDR3_COLUMNS]


# ── Tie-break on germline codons ──────────────────────────────────────────────
#
# Alleles tied for a call are told apart by their codons: the call keeps the
# tied alleles whose germline codons need the fewest nucleotide changes, summed
# over the read's positions, to give the read's residues. A residue that
# matches neither of two tied alleles is likelier to come from the one a
# single change away. See docs/how_it_works.md (Germline assignment).

# Codon index (0-63, TCAG order, as _CODE) of each codon.
_CODON_INDEX = {codon: i for i, codon in enumerate(_CODONS)}
# A germline column without a codon has state _NO_CODON + its residue byte.
_NO_CODON = 64
_STANDARD = "ACDEFGHIKLMNPQRSTVWY"


@lru_cache(maxsize=1)
def _change_cost_table() -> Any:
    """(64 + 256, 256) uint8: the fewest nucleotide changes from a germline
    state to a codon of the read's residue (column: its byte). A codon's row
    counts changes from it. A residue without a codon (no nucleotide germline)
    takes the fewest changes between any of its codons and the read
    residue's; a gap or nonstandard residue opposite a read residue costs 3.
    A read byte outside the 20 amino acids (X, a gap) costs nothing."""
    codons = list(_CODONS)
    by_aa = {aa: [c for c in codons if _CODONS[c] == aa] for aa in _STANDARD}
    changes = np.array([[sum(x != y for x, y in zip(a, b)) for b in codons] for a in codons])
    table = np.zeros((_NO_CODON + 256, 256), dtype=np.uint8)
    read_cols = [ord(aa) for aa in _STANDARD]
    for aa in _STANDARD:
        to_aa = changes[:, [_CODON_INDEX[c] for c in by_aa[aa]]].min(axis=1)
        table[:_NO_CODON, ord(aa)] = to_aa
    table[_NO_CODON:, read_cols] = 3
    for g in _STANDARD:
        rows = [_CODON_INDEX[c] for c in by_aa[g]]
        table[_NO_CODON + ord(g), read_cols] = table[rows][:, read_cols].min(axis=0)
    return table


def _codon_states(row: str, nt: str | None, called: Any) -> Any:
    """One germline's 128 states for the tie-break: each column's codon index
    where the nucleotide germline gives it, else ``_NO_CODON`` + the residue
    byte of ``called``, the row the tie-break compares (J's carries its CDR3
    head).
    Head residues before the stored row take the codons before its first one,
    while those translate to them."""
    states = _NO_CODON + called.astype(np.int16)
    placed = _codon_placement(row, nt)
    if placed is None:
        for c, codon in _split_placement(row, nt).items():
            states[c] = _CODON_INDEX.get(codon, states[c])
        return states
    cols, seq, start, _ = placed
    for j, c in enumerate(cols):
        states[c] = _CODON_INDEX.get(seq[start + 3 * j : start + 3 * j + 3], states[c])
    offset = start
    for c in range(cols[0] - 1, -1, -1):
        offset -= 3
        codon = seq[offset : offset + 3] if offset >= 0 else ""
        if called[c] == ord("-") or _CODONS.get(codon) != chr(called[c]):
            break
        states[c] = _CODON_INDEX[codon]
    return states


# Read codons: each base's index in _BASES (U as T), 255 for anything else
# (N, other IUPAC codes).
_BASE_INDEX = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(_BASES):
    _BASE_INDEX[ord(_b)] = _BASE_INDEX[ord(_b.lower())] = _i
_BASE_INDEX[ord("U")] = _BASE_INDEX[ord("u")] = _BASES.index("T")
_NO_READ_CODON = -1


def _flat_read_residues(
    domains: Sequence[_DomainSpec],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Every matched residue of the domains that carry codons, in one set of
    arrays: (domain row, IMGT state, its codon's start, the end of its read,
    all reads' bases as _BASE_INDEX codes), positions into the reads'
    concatenation. None when no domain carries codons (protein input)."""
    rows = [r for r, d in enumerate(domains) if d.codons]
    if not rows:
        return None
    reads = [domains[r].codons.encode("latin-1") for r in rows]
    lengths = np.fromiter((len(b) for b in reads), dtype=np.int64, count=len(reads))
    starts = np.cumsum(lengths) - lengths
    data = [domains[r].state_vector.data for r in rows]
    n = np.fromiter((len(st) for st, _, _ in data), dtype=np.int64, count=len(data))
    state = np.concatenate([st for st, _, _ in data])
    kind = np.concatenate([k for _, k, _ in data])
    si = np.concatenate([x for _, _, x in data])
    which = np.repeat(np.arange(len(rows)), n)
    m = (kind == MATCH) & (si >= 0)
    which = which[m]
    bases = _BASE_INDEX[np.frombuffer(b"".join(reads), dtype=np.uint8)]
    return (
        np.asarray(rows)[which],
        state[m],
        starts[which] + 3 * si[m].astype(np.int64),
        (starts + lengths)[which],
        bases,
    )


def _read_codon_matrix(domains: Sequence[_DomainSpec]) -> np.ndarray | None:
    """One row per domain, beside :func:`_build_state_matrix`'s: the codon
    index (as _CODON_INDEX) of the read's codon at each of the 128 IMGT
    states, ``_NO_READ_CODON`` where there is none (no residue, a codon with
    an ambiguity code). None when no domain carries codons (protein input)."""
    flat = _flat_read_residues(domains)
    if flat is None:
        return None
    row, state, pos, end, bases = flat
    out = np.full((len(domains), IMGT_N_STATES), _NO_READ_CODON, dtype=np.int16)
    m = (state >= 1) & (state <= IMGT_N_STATES) & (pos + 3 <= end)
    trip = bases[pos[m][:, None] + np.arange(3)].astype(np.int16)
    ok = (trip < 4).all(axis=1)
    code = 16 * trip[:, 0] + 4 * trip[:, 1] + trip[:, 2]
    # A state matched twice keeps the later residue, as the state matrix does.
    out[row[m][ok], state[m][ok] - 1] = code[ok]
    return out


@lru_cache(maxsize=1)
def _read_change_table() -> Any:
    """(64 + 256, 64) uint8: nucleotide changes from a germline state to the
    read's codon (column: its index). A germline codon counts the bases that
    differ; a germline residue without a codon takes the fewest over its
    codons; a gap or nonstandard residue costs 3."""
    codons = list(_CODONS)
    changes = np.array([[sum(x != y for x, y in zip(a, b)) for b in codons] for a in codons])
    table = np.full((_NO_CODON + 256, 64), 3, dtype=np.uint8)
    table[:_NO_CODON] = changes
    for g in _STANDARD:
        rows = [_CODON_INDEX[c] for c in codons if _CODONS[c] == g]
        table[_NO_CODON + ord(g)] = changes[rows].min(axis=0)
    return table


def _tie_costs(
    query_arr: Any,
    rank: Any,
    states: Any,
    names: list[tuple[str, str]],
    read_codons: Any = None,
    nt_cols: Any = None,
    tails: Any = None,
) -> Any:
    """(n_queries, n_germlines) nucleotide changes (see _change_cost_table)
    from each germline tied for a row's best ``rank`` to the row's residues,
    summed over the read's positions that every tied germline covers, less
    the fewest any tied germline of its species needs: 0 marks the alleles
    the call keeps. 0 too for every other pair and for rows with a single
    best germline.

    With ``read_codons`` (nucleotide input; see _read_codon_matrix), a
    position where the read has a codon and every tied germline has it in
    ``nt_cols`` (its stored row, off the junction) counts the bases that
    differ from the read's own codon (_read_change_table), which tells apart
    alleles that differ only in synonymous codons. With ``tails`` (V on
    nucleotide input: the reads' bases past each column, _read_tails, and
    each germline's last column and tail, _v_tail), a tied V allele also
    costs the tail bases it fails to match in a run from its last codon on:
    the run stops at the first difference, so N additions past a trimmed end
    tell the alleles apart only by chance, as they do on any aligner.

    Within a species only: alleles tied across species are left to the J
    call to order (see _batch_germline_assignment), and the tie-break was
    measured on single-species runs."""
    cost = np.zeros(rank.shape, dtype=np.int64)
    best = rank.max(axis=1, initial=0)[:, None]
    tied = (rank == best) & (best > 0)
    tied &= tied.sum(axis=1, keepdims=True) > 1
    qi, gi = np.nonzero(tied)
    if not len(qi):
        return cost
    pair_cost = _change_cost_table()[states[gi], query_arr[qi]]
    if read_codons is not None and nt_cols is not None:
        # The read's own codon, where every tied germline compares it.
        off = np.zeros(query_arr.shape, dtype=bool)
        np.logical_or.at(off, qi, ~nt_cols[gi])
        rc = read_codons[qi]
        use = (rc != _NO_READ_CODON) & ~off[qi]
        nt_cost = _read_change_table()[states[gi], np.maximum(rc, 0)]
        pair_cost = np.where(use, nt_cost, pair_cost)
    # Only the columns every germline tied for the row covers: a read residue
    # opposite one germline's gap may be N or D, and counting it against that
    # germline alone favours long ones (IGHJ5 or IGHJ1 over IGHJ4).
    gap = np.zeros(query_arr.shape, dtype=bool)
    np.logical_or.at(gap, qi, states[gi] == _NO_CODON + ord("-"))
    cost[qi, gi] = np.where(gap[qi], 0, pair_cost).sum(axis=1)
    if tails is not None:
        read_tails, tail_col, germ_tail = tails
        col = tail_col[gi]
        has = col >= 0
        rt = read_tails[qi[has], col[has] - _V_TAIL_COLS[0]]
        gt = germ_tail[gi[has]]
        run = np.cumprod((rt == gt) & (gt >= 0), axis=1).sum(axis=1)
        cost[qi[has], gi[has]] += _V_TAIL - run
    species = np.unique([sp for sp, _ in names], return_inverse=True)[1]
    for s in np.unique(species[gi]):
        in_species = tied & (species == s)
        fewest = np.where(in_species, cost, np.iinfo(np.int64).max).min(axis=1, keepdims=True)
        cost = np.where(in_species, cost - fewest, cost)
    return cost


def _d_table(alleles: dict[str, str]) -> list[dict[str, Any]]:
    """D translations of one chain type and species in the three forward frames
    (``_f1`` … ``_f3``, see translate._d_six_frame), as one padded matrix with
    one row per distinct translation.

    The database also holds the reverse-complement frames (``_rf1`` … ``_rf3``),
    which are skipped: inverted D cannot be told from chance on amino acids
    (benchmarks/qualitative/d_call_agreement.py), and leaving them in the build
    keeps existing lockfiles valid. A D given as amino acids (custom FASTA)
    has no frame suffix, nor a reading frame: it is scored as given, with
    frame None. ``miss`` is what a non-matching position
    scores: -1, or -d_max at a stop codon so that no stretch runs through one.
    Padding is 0 and stops are 1, so neither ever matches a residue.
    """
    by_seq: dict[str, list[tuple[str, int | None]]] = defaultdict(list)
    for allele, d_seq in alleles.items():
        if _D_REVERSE_FRAME_RE.search(allele):
            continue
        m = _D_ALLELE_FRAME_RE.search(allele)
        if m is None:
            by_seq[d_seq].append((allele, None))
        else:
            by_seq[d_seq].append((_D_ALLELE_FRAME_RE.sub("", allele), int(m.group(1))))
    if not by_seq:
        return []

    def order(hit: tuple[str, int | None]) -> tuple[str, int]:
        return hit[0], hit[1] or 0

    rows = sorted(
        ((sorted(hits, key=order), d_seq) for d_seq, hits in by_seq.items()),
        key=lambda row: ([order(h) for h in row[0]], row[1]),
    )
    d_max = max(len(d_seq) for _, d_seq in rows)
    matrix = np.zeros((len(rows), d_max), dtype=np.uint8)
    for i, (_, d_seq) in enumerate(rows):
        matrix[i, : len(d_seq)] = np.frombuffer(
            d_seq.replace("X", "\x01").encode("ascii"), dtype=np.uint8
        )
    miss = np.where(matrix == 1, -d_max, -1).astype(np.int8)
    # Stored transposed, (d_max, n_rows): see _d_scores.
    return [
        {
            "alleles": [hits for hits, _ in rows],
            "matrix_t": np.ascontiguousarray(matrix.T),
            "miss_t": np.ascontiguousarray(miss.T)[:, :, None],
        }
    ]


def _c_length_groups(alleles: dict[str, str]) -> list[dict[str, Any]]:
    """C alleles of one chain type and species, grouped by length."""
    by_len: dict[int, list[tuple[str, Any]]] = defaultdict(list)
    for allele, c_seq in alleles.items():
        c_arr = np.frombuffer(c_seq.encode("ascii"), dtype=np.uint8)
        by_len[len(c_arr)].append((allele, c_arr))
    return [
        {
            "c_len": c_len,
            "alleles": [g[0] for g in grp],
            "c_matrix": np.vstack([g[1] for g in grp]),
        }
        for c_len, grp in sorted(by_len.items())
    ]


# ── Per-domain state encoding ─────────────────────────────────────────────────


def _build_state_matrix(domains: Sequence[_DomainSpec]) -> np.ndarray:
    """One row per domain: the residue matched to each of the 128 IMGT
    states, upper-cased, '-' where none is."""
    out = np.full((len(domains), IMGT_N_STATES), ord("-"), dtype=np.uint8)
    if not domains:
        return out
    data = np.concatenate([d.state_vector.data for d in domains], axis=1)
    lens = [len(d.state_vector) for d in domains]
    row = np.repeat(np.arange(len(domains)), lens)
    # Residues as given: io upper-cases every input on the way in.
    joined = "".join(d.sequence for d in domains).encode("latin-1")
    seq = np.frombuffer(joined, dtype=np.uint8)
    seq_off = np.cumsum([0] + [len(d.sequence) for d in domains[:-1]])
    state, kind, si = data[0], data[1], data[2]
    m = (kind == MATCH) & (si >= 0) & (state >= 1) & (state <= IMGT_N_STATES)
    row, col, res = row[m], state[m] - 1, seq[seq_off[row[m]] + si[m]]
    key = row * IMGT_N_STATES + col
    if len(key) and np.bincount(key).max() > 1:
        # A state matched twice: the later residue wins, as it always has.
        _, last = np.unique(key[::-1], return_index=True)
        keep = len(key) - 1 - last
        row, col, res = row[keep], col[keep], res[keep]
    out[row, col] = res
    return out


def _insert_matrix(domains: Sequence[_DomainSpec]) -> np.ndarray:
    """One row per domain, beside :func:`_build_state_matrix`'s: the residues
    the alignment inserted before each of the 128 IMGT states (an insertion
    is labelled with the state that follows it), which the state row has no
    column for. Reported identity counts them (see _scored_identities). The
    caller passes a non-empty chunk."""
    # One pass over every domain's state vector, as _build_state_matrix does.
    state, kind, si = np.concatenate([d.state_vector.data for d in domains], axis=1)
    row = np.repeat(np.arange(len(domains)), [len(d.state_vector) for d in domains])
    m = (kind == INSERT) & (si >= 0) & (state >= 1) & (state <= IMGT_N_STATES)
    key = row[m] * IMGT_N_STATES + state[m] - 1
    counts = np.bincount(key, minlength=len(domains) * IMGT_N_STATES)
    return counts.reshape(len(domains), IMGT_N_STATES).astype(np.int16)


# ── D / C gene scoring ────────────────────────────────────────────────────────

_D_CHAINS = frozenset(("H", "B", "D"))
_D_ALLELE_FRAME_RE = re.compile(r"_f([123])$")
_D_REVERSE_FRAME_RE = re.compile(r"_rf[123]$")

# A D segment scores +1 per residue matching the germline and -1 per mismatch,
# over the best-scoring stretch of the allele, so trimmed ends cost nothing.
# The minimums leave about one shuffled junction in ten with a D
# (benchmarks/qualitative/d_call_agreement.py); TRB/TRD D genes translate to
# only 3-5 residues and could never reach the IGH bar.
_D_MIN_SCORE = {"H": 4, "B": 3, "D": 3}
# Each D of a D-D pair must reach this on its own. At 4, real repertoires get
# D-D calls about as often as shuffled junctions do.
_D2_MIN_SCORE = 5
# V/J anchoring scores -2 per mismatch, so one somatic mutation does not end
# the germline-explained stretch but a run of N additions does.
_EDGE_MISMATCH = 2
# A C call needs this identity over the tail's ungapped prefix
# (benchmarks/qualitative/c_tail_length.py, against OGRDB's human IGHC set
# on 20-residue tails). Tails that are not a C region score at most 0.40:
# V alleles alone or behind an scFv linker or tag, shuffled C alleles,
# another chain's C; one or two residues out of register, at most 0.30. An
# isotype missing from the references is the closest case, as IgG and IgE
# CH1 share half their first 20 residues: 0.50 on the references, and up
# to 0.55 on 47,286 real 10x heavy reads (Jaffe 2022) scored with their own
# isotype removed, which a floor of 0.5 called IgE. With every isotype in
# the references those reads score at least 0.95 (p1) and get the right
# isotype; a missing IgG subclass scores about 1 against its siblings, a
# right isotype but wrong subclass that no floor can catch.
_C_MIN_IDENTITY = 0.6


def _cdr3_shares(
    result: "GermlinesDict",
    cdr3: str,
    v_tail: str,
    j_head: str,
    v_hit: GermlineHit | None,
    j_hit: GermlineHit | None,
) -> None:
    """Set ``v_cdr3_residues`` / ``j_cdr3_residues`` to the CDR3 residues the
    called V and J germlines explain, as the D call splits CDR3: V from its
    start, then J from its end of what V leaves, so a residue both explain
    is V's. Each starts as its germline's own CDR3 length, which a read
    trimmed by exonuclease (or with a short CDR3) does not carry: an IGHJ4
    read ending CDR3 in AKY has one J residue (Y), not FDY's three. *cdr3*
    is upper-case; *v_tail* / *j_head* come from _cdr3_germline_ends."""
    n_v = _germline_explained(cdr3, v_tail, from_end=False) if v_hit is not None else 0
    if v_hit is not None:
        result["v_cdr3_residues"] = n_v
    if j_hit is not None:
        result["j_cdr3_residues"] = _germline_explained(cdr3[n_v:], j_head, from_end=True)


def _germline_explained(cdr3: str, germline: str, from_end: bool) -> int:
    """How many CDR3 residues, from its start (V) or end (J), *germline* explains:
    the best-scoring stretch anchored at that end."""
    if from_end:
        cdr3, germline = cdr3[::-1], germline[::-1]
    best = best_k = run = 0
    for k, (a, g) in enumerate(zip(cdr3, germline), 1):
        run += 1 if a == g else -_EDGE_MISMATCH
        if run > best:
            best, best_k = run, k
    return best_k


def _cdr3_germline_ends(
    chain_type: str, v_hit: GermlineHit | None, j_hit: GermlineHit | None
) -> tuple[str, str]:
    """The assigned V germline's CDR3 tail and J germline's CDR3 head ("" for
    a gene not called).

    The 128-state J rows keep only the last 14 J residues (IMGT 115-128), so the
    full head comes from the ``J_cdr3`` section; databases built before it
    existed fall back to the truncated one.
    """
    v_tail = ""
    if v_hit is not None:
        v_seq = all_germlines["V"][chain_type][v_hit.species].get(v_hit.gene, "")
        v_tail = v_seq[_CDR3_SLICE["V"]].replace("-", "")
    if j_hit is None:
        return v_tail, ""
    j_head = (
        all_germlines.get("J_cdr3", {}).get(chain_type, {}).get(j_hit.species, {}).get(j_hit.gene)
    )
    if j_head is None:
        j_seq = all_germlines["J"][chain_type][j_hit.species].get(j_hit.gene, "")
        j_head = j_seq[_CDR3_SLICE["J"]].replace("-", "")
    return v_tail, j_head


# Residues of each J allele's CDR3 share that make up its end motif (FDY, MDV, ...).
# IGK/IGL J genes contribute only one or two CDR3 residues, too few to anchor on.
_J_MOTIF_LEN = 3
_j_motif_cache: dict[tuple[str, str], frozenset[str]] = {}


def j_cdr3_end_motifs(chain_type: str, species: str) -> frozenset[str]:
    """The last ``_J_MOTIF_LEN`` CDR3 residues of every *species* J allele for
    *chain_type*; empty when the database has no such J genes or they end CDR3
    on fewer residues. Used to anchor CDR3's end on reads the alignment stopped
    short of FWR4 on (see :mod:`gracer.numbering.cdr3_tail`)."""
    key = (chain_type, species)
    cached = _j_motif_cache.get(key)
    if cached is not None:
        return cached
    _ensure_loaded()
    heads = dict(all_germlines.get("J_cdr3", {}).get(chain_type, {}).get(species, {}))
    for gene, seq in all_germlines.get("J", {}).get(chain_type, {}).get(species, {}).items():
        heads.setdefault(gene, seq[_CDR3_SLICE["J"]].replace("-", ""))
    motifs = frozenset(h[-_J_MOTIF_LEN:] for h in heads.values() if len(h) >= _J_MOTIF_LEN)
    _j_motif_cache[key] = motifs
    return motifs


_j_end_cache: dict[tuple[str, str], int | None] = {}


def usual_j_end(chain_type: str, species: str) -> int | None:
    """The IMGT position most of *species*' J alleles for *chain_type* end on
    (127 or 128); None when the database has none.

    127 where FR4 is 10 residues (kappa, lambda, TRB, and most TRG J genes),
    128 where it is 11. Two things read it: the hmmer C-terminal extension
    pads a partial FR4 up to it, and a domain with no J call is judged
    complete against it. It is the most common end rather than the longest:
    human TRGJP1/P2 reach 128 while TRGJ1, TRGJ2 and TRGJP stop at 127, so
    the longest would number the first constant-region residue of most TRG
    chains as 128. A J that does reach 128 still gets it from the alignment.
    A tie takes the earlier end for the same reason; no shipped preset has
    one.
    """
    key = (chain_type, species)
    if key in _j_end_cache:
        return _j_end_cache[key]
    _ensure_loaded()
    alleles = all_germlines.get("J", {}).get(chain_type, {}).get(species, {})
    ends = Counter(len(seq.rstrip("-")) for seq in alleles.values())
    end = max(ends, key=lambda e: (ends[e], -e)) if ends else None
    _j_end_cache[key] = end
    return end


def _d_scores(region: str, table: dict[str, Any]) -> tuple[Any, Any]:
    """Score of the best ungapped stretch of every D translation on every
    diagonal of *region*: ``(score, cumulative)``, score (n_rows, n_diagonals).

    Max-subarray by prefix sums: the best stretch ending at k scores
    ``P[k] - min(P[:k + 1])`` with ``P`` the running sum and ``P[-1] = 0``.
    Position along the allele is the leading axis so that every accumulate
    sweeps whole contiguous (row, diagonal) planes.
    """
    d_max = table["matrix_t"].shape[0]
    pad = b"\x02" * (d_max - 1)  # matches neither residues nor padding
    padded = np.frombuffer(pad + region.encode("ascii") + pad, dtype=np.uint8)
    windows_t = np.lib.stride_tricks.sliding_window_view(padded, d_max).T  # (d_max, n_diagonals)
    steps = np.where(windows_t[:, None, :] == table["matrix_t"][:, :, None], 1, table["miss_t"])
    cumulative = np.cumsum(steps, axis=0, dtype=np.int16)
    run_min = np.minimum(np.minimum.accumulate(cumulative, axis=0), 0)
    return (cumulative - run_min).max(axis=0), cumulative


def _d_spans(cumulative: Any, rows: Any, cols: Any) -> tuple[Any, Any]:
    """[start, end) in region coordinates of the best stretch in each (row, col)
    cell; the shortest one when several share the score."""
    d_max = cumulative.shape[0]
    prefix = np.zeros((len(rows), d_max + 1), dtype=np.int16)
    prefix[:, 1:] = cumulative[:, rows, cols].T
    run_min = np.minimum.accumulate(prefix, axis=1)
    end = (prefix - run_min).argmax(axis=1)
    min_at = np.maximum.accumulate(np.where(prefix == run_min, np.arange(d_max + 1), 0), axis=1)
    start = min_at[np.arange(len(rows)), end]
    offset = cols - (d_max - 1)
    return start + offset, end + offset


def _best(rank: Any, allowed: Any) -> int:
    """Index of the top-ranked allowed candidate (see _score_d_genes), or -1
    when none is allowed."""
    key = np.where(allowed, rank, -1)
    k = int(key.argmax())
    return k if key[k] >= 0 else -1


def _best_pair(
    score: Any,
    start: Any,
    end: Any,
    rank: Any,
    single: int,
    region_len: int,
) -> tuple[int, int] | None:
    """The best two non-overlapping candidates, 5' first, when each reaches
    _D2_MIN_SCORE and together they outscore the best single one."""
    ok = score >= _D2_MIN_SCORE
    if np.count_nonzero(ok) < 2:
        return None
    # Best score of a candidate ending at or before each cut, and starting at or after it.
    ends_by = np.full(region_len + 1, -1, dtype=np.int32)
    np.maximum.at(ends_by, end[ok], score[ok])
    ends_by = np.maximum.accumulate(ends_by)
    starts_from = np.full(region_len + 1, -1, dtype=np.int32)
    np.maximum.at(starts_from, start[ok], score[ok])
    starts_from = np.maximum.accumulate(starts_from[::-1])[::-1]
    total = np.where((ends_by >= 0) & (starts_from >= 0), ends_by + starts_from, -1)
    cut = int(total.argmax())
    if total[cut] <= single:
        return None
    return _best(rank, ok & (end <= cut)), _best(rank, ok & (start >= cut))


def _score_d_genes(
    cdr3_aa: str,
    chain_type: str,
    species: str,
    v_tail: str = "",
    j_head: str = "",
) -> tuple[_DHit | None, _DHit | None]:
    """D segments of a CDR3, 5' first: ``(d1, d2)``.

    The CDR3 is read as V tail, N, D, N, J head, so residues the assigned V
    and J germlines already explain (*v_tail*, *j_head*) are set aside first and
    D is sought only in the junction between them. Every D allele, in its three
    forward frames, is aligned ungapped and locally: its best-scoring stretch
    on each diagonal, since exonuclease trimming removes D ends. The call is
    the best single stretch, or two non-overlapping stretches when both reach _D2_MIN_SCORE
    and together outscore the single one (a D-D fusion is two D genes joined,
    so they cannot share residues).

    Each hit's tie list holds every allele that scores as well on a stretch
    overlapping that hit, never one that matched elsewhere in the CDR3.
    """
    if chain_type not in _D_CHAINS or not cdr3_aa:
        return None, None
    tables = _dc_germlines_np.get(("D", chain_type, species))
    if not tables:
        return None, None
    table = tables[0]

    lo = _germline_explained(cdr3_aa, v_tail, from_end=False)
    hi = len(cdr3_aa) - _germline_explained(cdr3_aa[lo:], j_head, from_end=True)
    min_score = _D_MIN_SCORE[chain_type]
    if hi - lo < min_score:
        return None, None
    region = cdr3_aa[lo:hi]
    score_matrix, cumulative = _d_scores(region, table)
    rows, cols = np.nonzero(score_matrix >= min_score)
    if not len(rows):
        return None, None
    score = score_matrix[rows, cols].astype(np.int32)
    start, end = _d_spans(cumulative, rows, cols)
    # Higher score first, then the longer stretch, then the row that sorts
    # first (argmax takes the first).
    rank = (score * 64 + (end - start)).astype(np.int64)

    def hit(k: int) -> _DHit:
        s, e = int(start[k]), int(end[k])
        tied = (score == score[k]) & (start < e) & (end > s)
        names = sorted({a for r in rows[tied] for a, _ in table["alleles"][r]})
        allele, frame = table["alleles"][rows[k]][0]
        # Every position inside a stretch is a match (+1) or a mismatch (-1).
        identity = (int(score[k]) + e - s) / (2 * (e - s))
        return _DHit(allele, identity, region[s:e], frame, [(species, a) for a in names])

    single = _best(rank, np.ones(len(score), dtype=bool))
    pair = _best_pair(score, start, end, rank, int(score[single]), len(region))
    if pair is None:
        return hit(single), None
    return hit(pair[0]), hit(pair[1])


def _score_c_gene(
    c_tail_aa: str,
    chain_type: str,
    species: str,
) -> tuple[str | None, float, str, list[tuple[str, str]]]:
    """Identity scoring of the post-J sequence tail against C gene references.

    Returns (allele_name, identity, matched_seq, all_tied) where matched_seq is the
    overlap prefix used for scoring and all_tied is the list of (species, allele) tuples
    sharing the best identity. Returns (None, 0.0, "", []) when unavailable
    or below _C_MIN_IDENTITY.
    """
    if len(c_tail_aa) < 20:
        return None, 0.0, "", []

    length_groups = _dc_germlines_np.get(("C", chain_type, species))
    if not length_groups:
        return None, 0.0, "", []

    tail_len = len(c_tail_aa)
    tail_arr = np.frombuffer(c_tail_aa.encode("ascii"), dtype=np.uint8)

    best_identity = 0.0
    # Each allele tied for the best identity, with the window it was scored on.
    tied: dict[str, str] = {}

    for group in length_groups:
        n = min(tail_len, group["c_len"])
        if n < 20:
            continue
        c_matrix = group["c_matrix"][:, :n]  # (n_alleles, n)
        identities = (c_matrix == tail_arr[:n]).sum(axis=1) / n  # (n_alleles,)
        identity = float(identities.max())
        if identity > best_identity:
            best_identity = identity
            tied = {}
        if identity == best_identity and best_identity > 0.0:
            for ai in np.where(identities == identity)[0]:
                tied.setdefault(group["alleles"][int(ai)], c_tail_aa[:n])

    if best_identity < _C_MIN_IDENTITY:
        return None, 0.0, "", []
    all_tied = sorted([(species, a) for a in tied], key=lambda x: x[1])
    # The first allele of the call stands for it, as for V and J.
    best_allele = all_tied[0][1]
    return best_allele, best_identity, tied[best_allele], all_tied


# ── FWR1 fill ─────────────────────────────────────────────────────────────────

# IMGT FWR1 is positions 1-26. A domain whose first residue lands in 2-26 has
# lost the start of FWR1 (typically to an FR1 primer) and can have it filled.
_FWR1_LAST = 26


def _fwr1_fill(query: Any, v_hit: GermlineHit, chain_type: str) -> tuple[str, str, int] | None:
    """The FWR1 residues a domain is missing, taken from its V call:
    ``(fill, ambiguous, unfilled)``, or None when the domain starts past FWR1.

    *query* is the domain's 128-state IMGT row. Every allele tied for the call
    votes at each missing position, and the most common residue wins, ties
    going to the allele that sorts first. ``ambiguous`` lists, as
    comma-joined 1-based indices into ``fill``, the residues the tied alleles
    disagreed on. An allele votes only from its first residue on: some
    references start inside FWR1 without being flagged partial, and a
    position no tied allele reaches is left out and counted in ``unfilled``.
    A position where the winning vote is an IMGT gap (position 10 of most VH,
    for instance) has no residue to fill.
    """
    observed = np.flatnonzero(query != ord("-"))
    if observed.size == 0 or observed[0] >= _FWR1_LAST:
        return None
    first = int(observed[0])
    by_species = all_germlines["V"][chain_type]
    alleles = v_hit.tied or [(v_hit.species, v_hit.gene)]
    refs = [by_species[sp][gene] for sp, gene in alleles]
    leads = [len(ref) - len(ref.lstrip("-")) for ref in refs]
    fill: list[str] = []
    ambiguous: list[str] = []
    unfilled = 0
    for i in range(first):
        votes = [ref[i] for ref, lead in zip(refs, leads) if i >= lead]
        if not votes:
            unfilled += 1
            continue
        # max() keeps the first of equal counts, so ties go to the allele
        # that sorts first.
        residue = max(votes, key=votes.count)
        if residue == "-":
            continue
        fill.append(residue)
        if any(v != residue for v in votes):
            ambiguous.append(str(len(fill)))
    return "".join(fill), ",".join(ambiguous), unfilled


# ── Batched V/J scoring helpers ───────────────────────────────────────────────


def _mutated(query: Any, germline: Any, junction: Any = None) -> Any:
    """Where query and germline both hold a residue and differ: the
    positions ``*_aa_mismatch`` counts and ``*_mutations`` lists. An ``X`` in
    the query is not a mutation, nor is a column in the boolean ``junction``
    mask (see _junction_columns).

    Works on 1D (one domain) or 2D (batched) rows of the 128-state layout.
    """
    out = (query != germline) & (query != ord("-")) & (germline != ord("-"))
    out &= query != ord("X")
    if junction is not None:
        out &= ~junction
    return out


# One-hot germline matrices for _match_counts, per (germline key, species
# subset): a few MB per chain type, built on first use.
_encoding_cache: dict[Any, tuple[Any, Any]] = {}


def _encoding(matrix: Any, cache_key: Any = None) -> tuple[Any, Any]:
    """``(letters, one_hot)`` of a germline matrix: the residues it carries,
    and each row one-hot over them, (n, 128 * len(letters)) float32."""
    cached = _encoding_cache.get(cache_key) if cache_key is not None else None
    if cached is not None:
        return cached
    letters = np.unique(matrix[matrix != ord("-")])
    one_hot = (matrix[:, :, None] == letters).reshape(len(matrix), -1).astype(np.float32)
    if cache_key is not None:
        _encoding_cache[cache_key] = (letters, one_hot)
    return letters, one_hot


def _match_counts(query_arr: Any, encoding: tuple[Any, Any]) -> Any:
    """Per query row and germline, the states where both hold the same
    residue: one matrix product of their one-hot rows, which BLAS runs ~5x
    faster than comparing the (n, G, 128) cube element by element."""
    letters, one_hot = encoding
    query = (query_arr[:, :, None] == letters).reshape(len(query_arr), -1).astype(np.float32)
    return (query @ one_hot.T).astype(np.int64)


def _identities(query_arr: Any, matrix: Any, nongap: Any, encoding: Any = None) -> Any:
    """(n_queries, n_germlines) identity: matches over each germline's
    non-gap states inside the query's observed span (see _best_germlines)."""
    matches = _match_counts(query_arr, encoding if encoding is not None else _encoding(matrix))
    observed = query_arr != ord("-")
    n_states = observed.shape[1]
    first = observed.argmax(axis=1)
    last = n_states - 1 - observed[:, ::-1].argmax(axis=1)
    states = np.arange(n_states)
    span = ((states >= first[:, None]) & (states <= last[:, None])).astype(np.float32)
    in_span = span @ nongap.T  # (n_queries, n_germlines)
    return np.where(in_span > 0, matches / np.maximum(in_span, 1), 0.0)


# ── V call score ──────────────────────────────────────────────────────────────
#
# V alleles are ranked over the best-scoring stretch of IMGT 1-108 (the columns
# V rows fill) of the read's 128-state row, not by identity. A read residue
# scores _V_MATCH_SCORE where it is the germline's, and _V_CHANGE_SCORE per
# nucleotide change from the germline's codon (its V_nt) to the nearest codon
# of the read's residue otherwise; a germline without a codon there counts
# from the nearest codon of its residue (_change_cost_table). A residue
# opposite a gap on either side scores _V_GAP_SCORE, and the stretch drops
# ends that fit badly, as a local alignment does, without realigning. Identity
# is still what the call reports. See docs/how_it_works.md (Germline
# assignment) for the evidence, and BLOSUM62, which this replaced.
_V_SCORE_COLS = 108
# +5 is about BLOSUM62's mean match score, so a stretch drops a badly fitting
# end at much the mismatch density it did under BLOSUM62; -2 per change gave
# the same calls to within 0.2 points.
_V_MATCH_SCORE = 5
_V_CHANGE_SCORE = -1
_V_GAP_SCORE = -8
# The columns a J allele's species support is scored over: its stored rows,
# IMGT 115-128 (see _j_species_support).
_J_SCORE_COLS = slice(114, 128)
# The framework columns _framework_override scores: IMGT
# FR1-FR3 of V (CDR1 27-38, CDR2 56-65 and CDR3's 105-108 score 0) and FR4
# (118-128) of J.
_V_FRAMEWORK = np.ones(_V_SCORE_COLS, dtype=bool)
_V_FRAMEWORK[np.r_[26:38, 55:65, 104:108]] = False
_J_FRAMEWORK_COLS = slice(117, 128)
# Column blocks of the upper bound that spares most germlines the exact scan.
_V_SCORE_BLOCKS = 6
# Germlines scored exactly per read before the bound prunes the rest.
_V_SCORE_SEEDS = 1

# Per (germline key, species subset): what _v_call_scores needs of the
# germlines (see _v_score_germlines).
_v_score_cache: dict[Any, dict[str, Any]] = {}


# Rows of _v_score_table past the read bytes: the read's own codon (index
# _READ_CODON_ROW + its _CODON_INDEX), on nucleotide input (_query_codes).
_READ_CODON_ROW = 256


@lru_cache(maxsize=1)
def _v_score_table() -> Any:
    """(256 + 64, 64 + 256) int16: the V score of a read byte (rows 0-255),
    or of a read codon (rows ``_READ_CODON_ROW`` on), against a germline
    state (column; see _codon_states). A read byte outside the 20 amino
    acids scores -1, a gap against a residue ``_V_GAP_SCORE`` either way
    round, and a gap against a gap 0. A read codon scores _V_MATCH_SCORE
    against its own codon and _V_CHANGE_SCORE per base that differs
    otherwise (_read_change_table), so a synonymous change counts too."""
    changes = _change_cost_table().astype(np.int16).T
    table = np.where(changes == 0, _V_MATCH_SCORE, _V_CHANGE_SCORE * changes).astype(np.int16)
    other = np.ones(256, dtype=bool)
    other[[ord(aa) for aa in _STANDARD]] = False
    table[other] = -1
    gap = _NO_CODON + ord("-")
    table[:, gap] = _V_GAP_SCORE
    table[ord("-")] = _V_GAP_SCORE
    table[ord("-"), gap] = 0
    read = _read_change_table().astype(np.int16).T
    read = np.where(read == 0, _V_MATCH_SCORE, _V_CHANGE_SCORE * read).astype(np.int16)
    read[:, gap] = _V_GAP_SCORE
    return np.vstack([table, read])


def _query_codes(query_arr: Any, read_codons: Any, cols: Any) -> Any:
    """The rows of _v_score_table each read takes at ``cols``: its residue
    byte, or its own codon where ``read_codons`` (nucleotide input; see
    _read_codon_matrix) gives one."""
    codes = query_arr[:, cols].astype(np.intp)
    if read_codons is None:
        return codes
    rc = read_codons[:, cols]
    return np.where(rc != _NO_READ_CODON, _READ_CODON_ROW + rc, codes)


def _v_score_germlines(
    states: Any, names: list[tuple[str, str]], cache_key: Any = None
) -> dict[str, Any]:
    """What _v_call_scores needs of V germlines' codon states, cached per
    ``cache_key``: ``codes``, the states of IMGT 1-108; ``blocks``, per column
    block the (column, state) pairs some germline carries and the germlines'
    one-hot over them, transposed ((pairs, n) float32; a state no germline has
    at a column would only multiply zeros); and ``gene_of``, each germline's
    (species, gene) as an integer."""
    cached = _v_score_cache.get(cache_key) if cache_key is not None else None
    if cached is not None:
        return cached
    codes = states[:, :_V_SCORE_COLS].astype(np.intp)
    n_states = _v_score_table().shape[1]
    edges = np.linspace(0, _V_SCORE_COLS, _V_SCORE_BLOCKS + 1).astype(int)
    blocks = []
    for lo, hi in zip(edges, edges[1:]):
        one_hot = codes[:, lo:hi, None] == np.arange(n_states)  # (n, width, states)
        cols, letters = np.nonzero(one_hot.any(axis=0))
        onehot_t = one_hot[:, cols, letters].T.astype(np.float32)
        blocks.append((cols + lo, letters, np.ascontiguousarray(onehot_t)))
    # A gene is (species, name), as in _top_germlines: the same name in two
    # species is two entries of a top list, so it must count twice here too.
    gene_of = np.unique(
        [(sp, allele.split("*")[0]) for sp, allele in names], axis=0, return_inverse=True
    )[1].ravel()
    out = {"codes": codes, "blocks": blocks, "gene_of": gene_of}
    if cache_key is not None:
        _v_score_cache[cache_key] = out
    return out


def _scored_identities(query_arr: Any, matrix: Any, score: Any, inserts: Any = None) -> Any:
    """The identity a call reports, for the germlines ``score`` scored (0 or
    more), -1 for the rest: the only ones a call or top list can name, so the
    full (n_queries, n_germlines) identity pass is not needed beside the
    score. Pair by pair, which also beats _identities' one-hot product
    outright when there are few germlines (J).

    As :func:`_identities`, matches over the germline's residues inside the
    read's span, except that a read residue the germline has no residue for,
    between its first and last residue, counts as a non-match too: one
    opposite the germline's gap, and one the alignment inserted between two of
    its states (``inserts``, see _insert_matrix). Otherwise a read whose CDR
    is longer than its allele's would look more identical than one of the same
    length. Residues past either end of the germline are not its own (N or D
    on the junction side) and still count for nothing. The V layout keeps
    _identities, which charges no allele for them (see v_layout_alleles)."""
    ident = np.full(score.shape, -1.0)
    qi, gi = np.nonzero(score >= 0)
    if not len(qi):
        return ident
    gap = ord("-")
    observed = query_arr != gap
    n_states = observed.shape[1]
    first = observed.argmax(axis=1)
    last = n_states - 1 - observed[:, ::-1].argmax(axis=1)
    states = np.arange(n_states)
    span = (states >= first[:, None]) & (states <= last[:, None])
    germ = matrix[gi]
    held = germ != gap
    counted = span[qi] & held
    matches = (counted & (query_arr[qi] == germ)).sum(axis=1)
    in_span = counted.sum(axis=1)
    g_first = held.argmax(axis=1)[:, None]
    g_last = n_states - 1 - held[:, ::-1].argmax(axis=1)[:, None]
    inside = (states >= g_first) & (states <= g_last)
    extra = (inside & ~held & observed[qi]).sum(axis=1)
    if inserts is not None:
        # An insertion before state s sits between s - 1 and s: inside the
        # germline when both are.
        between = (states > g_first) & (states <= g_last)
        extra = extra + (inserts[qi] * between).sum(axis=1)
    total = in_span + extra
    ident[qi, gi] = np.where(in_span > 0, matches / np.maximum(total, 1), 0.0)
    return ident


def _stretch_scores(query_codes: Any, germ_codes: Any, qi: Any, gi: Any, keep: Any = None) -> Any:
    """Best-stretch score of query row ``qi[k]`` against germline ``gi[k]``,
    for every pair k: the highest sum over a run of consecutive columns
    (Kadane), 0 when no column scores above 0. The columns are whatever
    ``query_codes`` and ``germ_codes`` hold: IMGT 1-108 for V, the J span
    for :func:`_j_species_support`. Columns that ``keep`` (bool per column)
    leaves out score 0."""
    cols = _v_score_table()[query_codes[qi], germ_codes[gi]].T.copy()  # (columns, pairs)
    if keep is not None:
        cols[~keep] = 0
    run = np.zeros(len(qi), dtype=np.int32)
    best = np.zeros(len(qi), dtype=np.int32)
    for col in cols:
        np.add(run, col, out=run)
        np.maximum(run, 0, out=run)
        np.maximum(best, run, out=best)
    return best


def _j_species_support(
    query_arr: Any, chain_type: str, names: list[tuple[str, str]], span: slice = _J_SCORE_COLS
) -> Any:
    """(n_queries, n_germlines) int32: for each V germline in ``names``, the
    best J score among the J alleles of its species, or None when ``names``
    holds one species (the support would be the same for every germline).

    A J allele scores as V does (_v_score_table), over the best stretch of
    ``span`` of its stored rows (IMGT 115-128 by default) on its codon
    states. The V call adds this to a germline's V score, so the call's
    species is the one whose V and J together explain the read best, and
    within a species the V ranking is unchanged. A species with no J allele
    for ``chain_type`` gets 0."""
    species, species_of = np.unique([sp for sp, _ in names], return_inverse=True)
    if len(species) < 2:
        return None
    n = len(query_arr)
    best = np.zeros((n, len(species)), dtype=np.int32)
    j_data = _germline_np.get(("J", chain_type))
    if j_data is None:
        return best[:, species_of]
    _junction("J", chain_type)  # builds the codon states
    j_codes = j_data["codon_states"][:, span].astype(np.intp)
    query_codes = query_arr[:, span].astype(np.intp)
    j_species = np.array([sp for sp, _ in j_data["names"]])
    for k, sp in enumerate(species):
        rows = np.flatnonzero(j_species == sp)
        if len(rows):
            qi, gi = np.repeat(np.arange(n), len(rows)), np.tile(rows, n)
            scores = _stretch_scores(query_codes, j_codes, qi, gi).reshape(n, len(rows))
            best[:, k] = scores.max(axis=1)
    return best[:, species_of]


# Added to the V call score of the species _framework_override picks: more
# than any V plus J score (IMGT 1-108 and 115-128 at _V_MATCH_SCORE each), so
# its germlines rank first, by the full score, and the rest after them.
_SPECIES_LEAD = 1000
# How far another species' framework score must lead the call's species'
# before it takes the call (_framework_override). Set from natural reads, not
# grafts: on human repertoires against human and rhesus germlines, the
# framework-best species leads a correct call by at most 17 (Thera-SAbDab
# humanised chains called mouse lead by a median of 30).
_FRAMEWORK_MARGIN = 18


def _best_species(scores: Any, species_of: Any) -> Any:
    """(rows, n_species) bool: the species of each row's best germline(s) by
    ``scores``; none for a row with nothing above 0. ``species_of`` gives
    each germline's species as an integer."""
    best = scores.max(axis=1, keepdims=True)
    out = np.zeros((len(scores), species_of.max() + 1), dtype=bool)
    qi, gi = np.nonzero((scores == best) & (best > 0))
    out[qi, species_of[gi]] = True
    return out


def _framework_scores(query_arr: Any, states: Any, fw_j: Any, qi: Any, gi: Any) -> Any:
    """Framework score of read ``qi[k]`` against V germline ``gi[k]``: its
    best stretch over V FR1-FR3 (_V_FRAMEWORK), plus ``fw_j`` (its species'
    best FR4) where that stretch scores above 0, as _v_call_scores adds J."""
    stretch = _stretch_scores(
        query_arr[:, :_V_SCORE_COLS].astype(np.intp),
        states[:, :_V_SCORE_COLS].astype(np.intp),
        qi,
        gi,
        _V_FRAMEWORK,
    )
    return np.where(stretch > 0, stretch + fw_j[qi, gi], stretch)


def _framework_override(
    query_arr: Any,
    chain_type: str,
    states: Any,
    names: list[tuple[str, str]],
    cache_key: Any,
    score: Any,
) -> tuple[Any, Any] | None:
    """The reads whose V call (``score``) should take another species:
    ``(rows, mask)``, ``mask`` (n_rows, n_germlines) True on that species'
    germlines; None when no read changes.

    A humanised chain keeps a human framework and J, but its CDRs, the
    donor's, count for the donor's germlines in the call score as much as
    framework residues count for human ones, and can carry the call. So a
    read is also scored over its frameworks alone (V FR1-FR3 plus its
    species' best FR4, _framework_scores), and where a species none of the
    call's leads there by _FRAMEWORK_MARGIN or more, it takes the call. A
    smaller lead is left to the full score: CDRs are what tell close species
    (human and rhesus) apart. Called with two or more species in ``names``."""
    fw_j = _j_species_support(query_arr, chain_type, names, _J_FRAMEWORK_COLS)
    species_of = np.unique([sp for sp, _ in names], return_inverse=True)[1]
    called = _best_species(score, species_of)
    # The called allele's framework score is a floor for its species', and no
    # germline scores more than _V_MATCH_SCORE per framework residue plus the
    # best FR4: a read whose called allele comes within the margin of that
    # cannot change species. That spares about half of natural reads the
    # framework pass.
    reads = np.arange(len(query_arr))
    own = _framework_scores(query_arr, states, fw_j, reads, score.argmax(axis=1))
    residues = (query_arr[:, :_V_SCORE_COLS][:, _V_FRAMEWORK] != ord("-")).sum(axis=1)
    ceiling = _V_MATCH_SCORE * residues + fw_j.max(axis=1)
    cand = np.flatnonzero(called.any(axis=1) & (ceiling - own >= _FRAMEWORK_MARGIN))
    if not len(cand):
        return None
    # The candidates' framework-best species; those the call does not name
    # are compared with the best framework score of the call's species, over
    # all its germlines (few reads get this far).
    fw = _v_call_scores(query_arr[cand], states, names, 1, cache_key, fw_j[cand], _V_FRAMEWORK)
    fw_best, fw_top = fw.max(axis=1), _best_species(fw, species_of)
    other = np.flatnonzero(~(fw_top & called[cand]).any(axis=1))
    k, gi = np.nonzero(called[cand[other]][:, species_of])
    call_fw = np.zeros(len(other), dtype=np.int32)
    np.maximum.at(call_fw, k, _framework_scores(query_arr, states, fw_j, cand[other][k], gi))
    switch = other[fw_best[other] - call_fw >= _FRAMEWORK_MARGIN]
    if not len(switch):
        return None
    return cand[switch], fw_top[switch][:, species_of]


def _v_call_scores(
    query_arr: Any,
    states: Any,
    names: list[tuple[str, str]],
    n_genes: int = 1,
    cache_key: Any = None,
    support: Any = None,
    keep: Any = None,
    read_codons: Any = None,
) -> Any:
    """(n_queries, n_germlines) V call score of the germlines whose codon
    states (_codon_states) are ``states``: the best-scoring stretch of IMGT
    1-108 (see the section comment), plus ``support`` (each germline's
    species' J score, :func:`_j_species_support`) where that stretch scores
    above 0. A germline with no stretch above 0 keeps 0: J support alone does
    not make a V call.

    Exact for every germline that can be among a row's best ``n_genes``
    genes, and -1 for the rest. Scoring every pair exactly is ~60x slower
    than identity, so each germline first gets an upper bound: per block of
    columns, its full sum (a stretch crossing the block takes all of it) and
    its positive part (a stretch ending inside it takes at most that), chained
    as Kadane chains columns. The germline(s) with the best bound
    (``_V_SCORE_SEEDS``, more for a top list) are then scored exactly, setting
    the score the ``n_genes``-th best gene reaches at least, and only
    germlines whose bound reaches it are scored too. ``keep`` (bool per
    column of IMGT 1-108) scores the columns it leaves out 0. With
    ``read_codons`` (nucleotide input), a column where the read has a codon
    scores that codon against the germline's (_query_codes).
    """
    n = len(query_arr)
    scores = np.full((n, len(states)), -1, dtype=np.int32)
    if n == 0 or len(states) == 0:
        return scores
    table = _v_score_table()
    germ = _v_score_germlines(states, names, cache_key)
    germ_codes = germ["codes"]
    query_codes = _query_codes(query_arr, read_codons, slice(0, _V_SCORE_COLS))
    bound = entering = None
    for cols, letters, onehot_t in germ["blocks"]:
        # Per (column, state) a germline may carry, the score the query's
        # residue there gets; the germlines' one-hot rows sum their own.
        block = table[query_codes[:, cols], letters].astype(np.float32)
        if keep is not None:
            block[:, ~keep[cols]] = 0
        full = block @ onehot_t
        positive = np.maximum(block, 0) @ onehot_t
        ending = positive if entering is None else np.maximum(positive, entering + positive)
        bound = ending if bound is None else np.maximum(bound, ending)
        entering = positive if entering is None else np.maximum(entering + full, positive)
    assert bound is not None
    if support is not None:
        bound = bound + support

    def exact(qi: Any, gi: Any) -> Any:
        stretch = _stretch_scores(query_codes, germ_codes, qi, gi, keep)
        if support is None:
            return stretch
        return np.where(stretch > 0, stretch + support[qi, gi], stretch)

    rows = np.arange(n)
    seeds = min(len(states), max(_V_SCORE_SEEDS, 2 * n_genes))
    if seeds == 1:
        seed = bound.argmax(axis=1)[:, None]
    else:
        seed = np.argpartition(-bound, seeds - 1, axis=1)[:, :seeds]
    qi = np.repeat(rows, seeds)
    gi = seed.ravel()
    scores[qi, gi] = exact(qi, gi)
    # The n_genes-th best gene's score among those scored so far; a gene not
    # scored yet can only enter the top above it.
    gene_of = germ["gene_of"]
    if n_genes <= 1:
        floor = scores.max(axis=1)
    else:
        by_gene = np.full((n, gene_of.max() + 1), -1, dtype=np.int32)
        np.maximum.at(by_gene, (rows[:, None], gene_of[None, :]), scores)
        k = min(n_genes, by_gene.shape[1])
        floor = np.partition(by_gene, -k, axis=1)[:, -k]
    qi, gi = np.nonzero((bound >= floor[:, None] - 0.5) & (scores < 0))
    scores[qi, gi] = exact(qi, gi)
    return scores


def _top_germlines(
    score: Any, names: list[tuple[str, str]], n: int, ident: Any = None, cost: Any = None
) -> list[list[tuple[str, str, float]] | None]:
    """Per query row of ``score`` (the call score; identity when ``ident``
    is None), its ``n`` best genes, best first, each named by its best
    allele: ``(species, allele, identity)``. A gene is an allele's name
    before the ``*`` (``IGHV3-23*04`` is ``IGHV3-23``) and appears once, so
    its other alleles do not crowd the list. Equal scores go by ``cost``
    (:func:`_tie_costs`; the call's alleles, at 0, first) and then in
    allele-name order, as :attr:`GermlineHit.tied` does: within a gene the
    first such allele stands for it, and the first entry is the first
    allele of the call. Germlines scored at or below 0 (nothing in the read's span, or
    excluded or not scored at -1) are never listed; a row with none above 0
    gets None, as its call does."""
    if ident is None:
        ident = score
    if cost is None:
        cost = np.zeros(score.shape, dtype=np.int64)
    genes = [(sp, allele.split("*")[0]) for sp, allele in names]
    # Each germline's rank by allele name, database order between equal
    # names (sorted is stable): the tie-break GermlineHit.tied uses.
    name_rank = np.empty(len(names), dtype=np.int64)
    name_rank[sorted(range(len(names)), key=lambda i: names[i][1])] = np.arange(len(names))
    # Best score first, then fewest changes, then name order (lexsort's last
    # key is primary).
    orders = np.lexsort((np.broadcast_to(name_rank, score.shape), cost, -score), axis=1)
    out: list[list[tuple[str, str, float]] | None] = []
    for row, ident_row, order in zip(score, ident, orders):
        best: dict[tuple[str, str], tuple[str, str, float]] = {}
        for i in order:
            if row[i] <= 0 or len(best) == n:
                break
            best.setdefault(genes[i], (*names[i], float(ident_row[i])))
        out.append(list(best.values()) or None)
    return out


def _best_germlines(
    query_arr: Any,
    matrix: Any,
    names: list[tuple[str, str]],
    ident: Any,
    junction: Any = None,
    score: Any = None,
    cost: Any = None,
) -> list[tuple[GermlineHit, int, int]]:
    """Best germline per query row by ``score`` (the call score; identity
    when None): ``(hit, aa_mismatch, row)``. The hit reports ``ident``.
    Among germlines tied on the score, only those whose ``cost``
    (:func:`_tie_costs`) is 0 stay in the call.

    ``ident`` is :func:`_identities` of the rows against ``matrix``: matches
    over the germline's non-gap positions inside the read's observed span,
    its first to last residue. Positions a truncated read never covered count
    against no germline, so a reference that itself starts or ends inside the
    span the read lacks gains nothing over a full one; a full-length read
    spans every position. A germline scored -1 never wins. ``tied`` lists
    every germline sharing the best score, when that score is above 0.
    ``junction``, the germlines' (n, 128) junction mask, keeps those columns
    out of the mismatch count; identity and the call score still score them.
    """
    if score is None:
        score = ident
    best_indices = score.argmax(axis=1)
    raw_best = score[np.arange(len(query_arr)), best_indices]
    tied_mask = (score == raw_best[:, None]) & (raw_best[:, None] > 0)
    if cost is not None:
        tied_mask &= cost == 0
    # Tied germlines in name order, database order between equal names. The
    # first stands for the call, as the call lists it first: the mismatch
    # count, the mutation list and the J/D/C species all refer to it.
    tied_rows = [
        sorted(np.where(tied_mask[k])[0].tolist(), key=lambda i: names[i][1])
        for k in range(len(query_arr))
    ]
    best_indices = np.array(
        [rows[0] if rows else int(b) for rows, b in zip(tied_rows, best_indices)],
        dtype=np.intp,
    )
    mismatch = _mutated(
        query_arr, matrix[best_indices], None if junction is None else junction[best_indices]
    ).sum(axis=1)

    out: list[tuple[GermlineHit, int, int]] = []
    for k in range(len(query_arr)):
        best = int(best_indices[k])
        species, gene = names[best]
        hit = GermlineHit(
            species=species,
            gene=gene,
            identity=max(0.0, float(ident[k, best])),
            tied=[names[i] for i in tied_rows[k]],
        )
        out.append((hit, int(mismatch[k]), best))
    return out


def _mutation_list(
    query: Any,
    matrix: Any,
    row: int,
    junction: Any,
    hit: GermlineHit,
    index: dict[tuple[str, str], int],
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """``(mutations, ambiguous)`` of one domain against germline ``row``:
    ``(IMGT position, germline residue, query residue)`` for each position
    :func:`_mutated` marks, and the positions among them where another allele
    tied for the call carries the query's residue. Positions are IMGT labels
    (``"35"``); runner.domains relabels them in the output scheme."""
    cols = np.flatnonzero(_mutated(query, matrix[row], junction[row]))
    muts = [(str(c + 1), chr(matrix[row, c]), chr(query[c])) for c in cols]
    others = [index[name] for name in hit.tied if index[name] != row]
    ambiguous = [str(c + 1) for c in cols if others and (matrix[others, c] == query[c]).any()]
    return muts, ambiguous


def _record_calls(
    seg: str,
    query: Any,
    targets: list[int],
    results: list[Any],  # GermlinesDict, keyed by seg below
    ident: Any,
    germ: dict[str, Any],
    mutations: bool,
    top_germlines: int,
    score: Any = None,
    read_codons: Any = None,
    read_tails: Any = None,
) -> list[GermlineHit | None]:
    """Write each query row's ``seg`` ("v" or "j") call into
    ``results[targets[k]]``: the gene, its mismatch count and CDR3 share
    (and for J its last IMGT position; with ``mutations``, the mutation
    lists; with ``top_germlines``, the top list). ``germ`` holds the
    germlines' matrix, names, CDR3 counts, junction mask and codon states,
    row for row with ``ident`` (see :func:`_best_germlines`), which
    ``score`` ranks when given; codons break its ties (_tie_costs), the
    read's own (``read_codons``) on nucleotide input. Returns
    each row's hit, None for a row with no germline residue in its span, or
    no germline scoring above 0: argmax would name the first allele, a call
    nothing supports."""
    names = germ["names"]
    rank = ident if score is None else score
    tails = None
    if read_tails is not None and "tail" in germ:
        tails = (read_tails, germ["tail_col"], germ["tail"])
    cost = _tie_costs(
        query, rank, germ["codon_states"], names, read_codons, germ.get("nt_cols"), tails
    )
    best = _best_germlines(query, germ["matrix"], names, ident, germ["junction"], score, cost)
    if top_germlines:
        tops = _top_germlines(rank, names, top_germlines, ident, cost)
        for t, top in zip(targets, tops):
            results[t][f"{seg}_call_top"] = top
    index = {name: i for i, name in enumerate(names)} if mutations else {}
    gene_k, mismatch_k, cdr3_k, muts_k, ambiguous_k = (
        f"{seg}_{key}"
        for key in ("gene", "aa_mismatch", "cdr3_residues", "mutations", "mutations_ambiguous")
    )
    hits: list[GermlineHit | None] = []
    for k, (t, (hit, mismatch, row)) in enumerate(zip(targets, best)):
        if hit.identity <= 0.0 or not hit.tied:
            hits.append(None)
            continue
        res = results[t]
        res[gene_k] = hit
        res[mismatch_k] = mismatch
        res[cdr3_k] = int(germ["cdr3_len"][row])
        if seg == "j":
            res["j_imgt_end"] = int(germ["last"][row])
        if mutations:
            res[muts_k], res[ambiguous_k] = _mutation_list(
                query[k], germ["matrix"], row, germ["junction"], hit, index
            )
        hits.append(hit)
    return hits


# J alleles are ranked by identity over their stored rows (IMGT 115-128).
# The CDR3 residues each J allele contributes beyond them, back to IMGT 112
# (its J_cdr3 head; a read's last six CDR3 residues sit at 112-117, insertion
# codes going before them), enter only the codon tie-break. IGHJ1, J4 and J5
# share FWR4 and differ there (AEYFQH, YFDY, NWFDP). Scored by identity, a head
# shortened by exonuclease trimming counts against its own gene, so short heads
# won: IGHJ1 reads were called IGHJ4.
_J_HEAD_FIRST_COL = 111


def _j_head_rows(chain_type: str) -> Any:
    """The matrix of ``_germline_np[("J", chain_type)]`` with each
    allele's ``J_cdr3`` head written back over IMGT 112-117, built on first
    use: the rows the codon tie-break compares (_codon_states). The stored
    rows themselves (and so identity, mismatch counts, mutation lists and the
    junction mask) are unchanged. A database without ``J_cdr3`` gets the
    stored rows."""
    entry = _germline_np[("J", chain_type)]
    if "head_matrix" not in entry:
        heads = all_germlines.get("J_cdr3", {}).get(chain_type, {})
        matrix = entry["matrix"].copy()
        last_col = _CDR3_SLICE["J"].stop - 1  # IMGT 117
        for i, (species, allele) in enumerate(entry["names"]):
            head = heads.get(species, {}).get(allele, "")
            cols = range(last_col, _J_HEAD_FIRST_COL - 1, -1)
            for col, residue in zip(cols, reversed(head)):
                matrix[i, col] = ord(residue)
        entry["head_matrix"] = matrix
    return entry["head_matrix"]


# Nucleotide input ranks J alleles over IMGT 112-128 (the stored rows and the
# CDR3 head, _J_HEAD_FIRST_COL on) base by base, as one best stretch: a base
# matching the germline's scores _J_BASE_MATCH, one that differs
# _J_BASE_MISMATCH. Base by base, not codon by codon, because exonuclease
# trimming cuts inside codons: what tells IGLJ2*01 (T GTG GTA TTC) from
# IGLJ3*02 (T TGG GTG TTC) on a read trimmed into IMGT 117 is a base or two
# of a codon the rest of which is N addition, and a codon score drops the
# whole codon. A random base matches a quarter of the time, so N additions
# score below 0 and fall out of the stretch.
_J_CALL_COLS = slice(_J_HEAD_FIRST_COL, 128)
_J_BASE_MATCH = 1
_J_BASE_MISMATCH = -2
# Each codon index's three bases, as indices into _BASES.
_CODON_BASES = np.array([[i // 16, (i // 4) % 4, i % 4] for i in range(64)], dtype=np.int8)


def _bases(codons: Any) -> Any:
    """(rows, 3 * columns) int8: the bases (as _BASES indices) of codon
    indices, -1 for each base of a column without a codon (no read codon,
    a germline residue without one, a gap)."""
    known = (codons >= 0) & (codons < _NO_CODON)
    bases = _CODON_BASES[np.where(known, codons, 0)]
    bases[~known] = -1
    return bases.reshape(len(codons), -1)


def _j_call_scores(query_arr: Any, read_codons: Any, states: Any, mask: Any) -> Any:
    """(n_queries, n_germlines) J call score on nucleotide input: each read's
    best stretch of bases over IMGT 112-128 against each J allele's (the
    stored row and its CDR3 head), _J_BASE_MATCH for a base the allele has,
    _J_BASE_MISMATCH for one it does not; a base either side lacks scores 0.
    -1 for the alleles ``mask`` leaves out."""
    n, g = len(query_arr), len(states)
    read = _bases(read_codons[:, _J_CALL_COLS].astype(np.int16))
    germ = _bases(states[:, _J_CALL_COLS].astype(np.int16))
    qi, gi = np.repeat(np.arange(n), g), np.tile(np.arange(g), n)
    r, gb = read[qi], germ[gi]
    cols = np.where(
        (r < 0) | (gb < 0), 0, np.where(r == gb, _J_BASE_MATCH, _J_BASE_MISMATCH)
    ).T.astype(np.int32)
    run = np.zeros(len(qi), dtype=np.int32)
    best = np.zeros(len(qi), dtype=np.int32)
    for col in cols:
        np.add(run, col, out=run)
        np.maximum(run, 0, out=run)
        np.maximum(best, run, out=best)
    return np.where(mask, best.reshape(n, g), -1)


def _assign_j_genes(
    query_arr: Any,
    chain_type: str,
    j_groups_by_species: dict[tuple[str, ...], list[tuple[int, int]]],
    results: "list[GermlinesDict]",
    mutations: bool = False,
    top_germlines: int = 0,
    inserts: Any = None,
    read_codons: Any = None,
) -> None:
    """Score each group of query rows in ``j_groups_by_species`` (the V
    call's species → [(query row, result index)]) against the J germlines of
    ``chain_type`` from those species only, and record the calls
    (:func:`_record_calls`); j_call_top ranks within them, so j_call leads it.
    On nucleotide input (``read_codons``) J alleles are ranked by
    :func:`_j_call_scores` instead of identity.
    A V call tied across species has J searched in all of its species."""
    j_data = _germline_np.get(("J", chain_type))
    if j_data is None:
        return
    _junction("J", chain_type)  # builds the junction mask and codon states
    for v_species, pairs in j_groups_by_species.items():
        mask = _species_mask(("J", chain_type), list(v_species))
        if not mask.any():
            # The V species has no J genes for this chain: no J call, rather
            # than an identity-0 allele from another species.
            continue
        q_rows = [li for li, _ in pairs]
        q = query_arr[q_rows]
        # A dozen or so J germlines: comparing directly beats the one-hot
        # product _identities uses, whose cost is building the query's one-hot.
        wanted = np.broadcast_to(np.where(mask, 0, -1), (len(q), len(mask)))
        ident = _scored_identities(
            q, j_data["matrix"], wanted, None if inserts is None else inserts[q_rows]
        )
        score = None
        if read_codons is not None:
            score = _j_call_scores(q, read_codons[q_rows], j_data["codon_states"], mask)
        _record_calls(
            "j",
            q,
            [g for _, g in pairs],
            results,
            ident,
            j_data,
            mutations,
            top_germlines,
            score,
            None if read_codons is None else read_codons[q_rows],
        )


def _call_species_set(hit: GermlineHit) -> tuple[str, ...]:
    """The distinct species of *hit*'s alleles, in the call's order."""
    return tuple(dict.fromkeys(sp for sp, _ in hit.tied)) or (hit.species,)


def _lead_with_species(
    hit: GermlineHit,
    species: str,
    query: Any,
    res: Any,  # GermlinesDict
    germ: dict[str, Any],
    mutations: bool,
    identities: Any,
) -> None:
    """Put *species*' alleles first in the V call *hit*, name order kept
    within each species, and redo what refers to the call's first allele:
    its identity (from *identities*, the query's row of the identity matrix;
    alleles tied on the call score can differ in identity), the mismatch
    count, CDR3 share, mutation lists and the top list's lead."""
    hit.tied = [a for a in hit.tied if a[0] == species] + [a for a in hit.tied if a[0] != species]
    hit.species, hit.gene = hit.tied[0]
    index = {name: i for i, name in enumerate(germ["names"])}
    row = index[hit.tied[0]]
    hit.identity = max(0.0, float(identities[row]))
    res["v_aa_mismatch"] = int(_mutated(query, germ["matrix"][row], germ["junction"][row]).sum())
    res["v_cdr3_residues"] = int(germ["cdr3_len"][row])
    if mutations:
        res["v_mutations"], res["v_mutations_ambiguous"] = _mutation_list(
            query, germ["matrix"], row, germ["junction"], hit, index
        )
    top = res.get("v_call_top")
    if top:
        # The entries of the call's genes are the ones tied for the top score.
        called = {(sp, allele.split("*")[0]) for sp, allele in hit.tied}
        lead = [e for e in top if e[0] == species and (e[0], e[1].split("*")[0]) in called]
        if not lead:
            # More genes tie than the list holds, and *species*' sorted after
            # the cut: its first allele, the call's, still leads the list,
            # which keeps its length.
            lead = [(hit.species, hit.gene, hit.identity)]
            top = top[:-1]
        res["v_call_top"] = lead + [e for e in top if e not in lead]


def _species_mask(key: tuple[str, str], allowed_species: Sequence[str]) -> Any:
    """Which rows of ``_germline_np[key]`` belong to *allowed_species*, cached."""
    sp_set = frozenset(allowed_species)
    cache_key = (key, sp_set)
    if cache_key not in _species_mask_cache:
        _species_mask_cache[cache_key] = np.array(
            [sp in sp_set for sp, _ in _germline_np[key]["names"]], dtype=bool
        )
    return _species_mask_cache[cache_key]


def _species_rows(key: tuple[str, str], allowed_species: Sequence[str]) -> Any:
    """Rows of ``_germline_np[key]`` whose species is in *allowed_species*."""
    return np.flatnonzero(_species_mask(key, allowed_species))


def _batch_germline_assignment(
    domain_data: list[_DomainSpec],
    allowed_species: list[str] | None = None,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    fill_fwr1: bool = False,
    mutations: bool = False,
    top_germlines: int = 0,
    _chunk: int = 1024,
) -> "list[GermlinesDict]":
    """
    Vectorised germline assignment for a list of _DomainSpec inputs.

    V alleles of all allowed_species compete, whatever profile the aligner
    picked, each scored with its species' best J (_j_species_support), so the
    V call names the species whose V and J explain the read best, unless
    another species leads over the frameworks alone by _FRAMEWORK_MARGIN
    (_framework_override). J, D and C are then called within the V call's
    species.
    With ``fill_fwr1``, a domain that starts inside FWR1 also gets the missing
    residues from its V call (see _fwr1_fill). With ``mutations``, each V and
    J call also lists the positions where the domain differs from it, by IMGT
    position (see _mutation_list). With ``top_germlines``, each domain also
    gets that many of its best V and J genes, each named by its best allele,
    as v_call_top / j_call_top (see _top_germlines).

    Processes all domains in batched numpy operations grouped by chain_type,
    avoiding per-domain Python call overhead and repeated np.frombuffer allocations.
    Chunks of _chunk domains at a time keep peak memory bounded (~50 MB per chunk).
    D/C gene scoring runs per-domain after V/J assignment.
    """
    _ensure_loaded()
    if allowed_species is None:
        allowed_species = all_species

    n = len(domain_data)
    results: "list[GermlinesDict]" = [{"v_gene": None, "j_gene": None} for _ in range(n)]

    by_chain: dict[str, list[int]] = defaultdict(list)
    for idx, entry in enumerate(domain_data):
        if ("V", entry.chain_type) in _germline_np:
            by_chain[entry.chain_type].append(idx)

    for chain_type, indices in by_chain.items():
        rows = _species_rows(("V", chain_type), allowed_species)
        if not len(rows):
            # No allowed species has V genes for this chain: leave its calls None.
            continue
        # The allowed species' V germlines, row for row.
        v_data = _germline_np[("V", chain_type)]
        v = {key: v_data[key][rows] for key in ("matrix", "nongap", "cdr3_len")}
        v["names"] = [v_data["names"][i] for i in rows]
        v["junction"] = _junction("V", chain_type)[rows]
        v["codon_states"] = v_data["codon_states"][rows]
        v["nt_cols"] = v_data["nt_cols"][rows]
        v["tail_col"] = v_data["tail_col"][rows]
        v["tail"] = v_data["tail"][rows]
        v_key = (("V", chain_type), frozenset(allowed_species))

        for chunk_start in range(0, len(indices), _chunk):
            chunk_idx = indices[chunk_start : chunk_start + _chunk]
            chunk_domains = [domain_data[i] for i in chunk_idx]
            query_arr = _build_state_matrix(chunk_domains)
            inserts = _insert_matrix(chunk_domains)
            read_codons = _read_codon_matrix(chunk_domains)
            read_tails = _read_tails(chunk_domains)
            support = _j_species_support(query_arr, chain_type, v["names"])
            score = _v_call_scores(
                query_arr,
                v["codon_states"],
                v["names"],
                top_germlines,
                v_key,
                support,
                read_codons=read_codons,
            )
            if support is not None:
                switch = _framework_override(
                    query_arr, chain_type, v["codon_states"], v["names"], v_key, score
                )
                if switch is not None:
                    # Rescore those reads with the new species' germlines first.
                    rows_s, mask = switch
                    lead = support[rows_s] + _SPECIES_LEAD * mask
                    score[rows_s] = _v_call_scores(
                        query_arr[rows_s],
                        v["codon_states"],
                        v["names"],
                        top_germlines,
                        v_key,
                        lead,
                        read_codons=None if read_codons is None else read_codons[rows_s],
                    )
            ident = _scored_identities(query_arr, v["matrix"], score, inserts)
            v_hits = _record_calls(
                "v",
                query_arr,
                chunk_idx,
                results,
                ident,
                v,
                mutations,
                top_germlines,
                score,
                read_codons,
                read_tails,
            )
            # J is scored within the V call's species: all of them, when the
            # V alleles tie across species.
            j_groups: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
            for k, (i, hit) in enumerate(zip(chunk_idx, v_hits)):
                if hit is not None:
                    j_groups[_call_species_set(hit)].append((k, i))
            _assign_j_genes(
                query_arr,
                chain_type,
                j_groups,
                results,
                mutations,
                top_germlines,
                inserts,
                read_codons,
            )
            # A V call tied across species takes the species of its J, when
            # the J names one; a J tied across them too decides nothing, and
            # both calls stay in name order.
            for k, (i, hit) in enumerate(zip(chunk_idx, v_hits)):
                j_call = results[i]["j_gene"]
                if hit is None or j_call is None or len(_call_species_set(hit)) < 2:
                    continue
                j_species = _call_species_set(j_call)
                if len(j_species) == 1 and j_species[0] != hit.species:
                    _lead_with_species(
                        hit, j_species[0], query_arr[k], results[i], v, mutations, ident[k]
                    )
            if fill_fwr1:
                for k, i in enumerate(chunk_idx):
                    hit = results[i]["v_gene"]
                    filled = _fwr1_fill(query_arr[k], hit, chain_type) if hit else None
                    if filled is not None:
                        fill, ambiguous, unfilled = filled
                        results[i]["fwr1_fill_aa"] = fill
                        results[i]["fwr1_fill_ambiguous"] = ambiguous
                        results[i]["fwr1_unfilled"] = unfilled

    # D/C gene scoring — per-domain, after V assignment has resolved species
    for idx, entry in enumerate(domain_data):
        chain_type = entry.chain_type
        c_tail_aa = entry.c_tail_aa
        v_hit: GermlineHit | None = results[idx]["v_gene"]
        j_hit: GermlineHit | None = results[idx]["j_gene"]
        if v_hit is None and j_hit is None:
            continue
        # One CDR3 and germline-end lookup serves the V/J shares and the D call.
        cdr3_aa = _imgt_cdr3(entry)
        v_tail, j_head = _cdr3_germline_ends(chain_type, v_hit, j_hit)
        _cdr3_shares(results[idx], cdr3_aa, v_tail, j_head, v_hit, j_hit)
        if v_hit is None:
            continue
        v_species = v_hit.species
        # A nucleotide read's D is aligned on its bases instead
        # (runner.domains._attach_nt_alignment).
        if cdr3_aa and assign_d_gene and chain_type in _D_CHAINS and not entry.codons:
            res: Any = results[idx]
            d_hits = _score_d_genes(cdr3_aa, chain_type, v_species, v_tail, j_head)
            # D2 only beside a D call.
            for prefix, d in zip(("d", "d2"), d_hits):
                if d is None:
                    break
                res[f"{prefix}_gene"] = GermlineHit(v_species, d.allele, d.identity, d.tied)
                res[f"{prefix}_region_seq"] = d.window
                res[f"{prefix}_aa_mismatch"] = round((1 - d.identity) * len(d.window))
                res[f"{prefix}_frame"] = d.frame
        if assign_c_gene and c_tail_aa:
            c_allele, c_id, c_seq, c_tied = _score_c_gene(c_tail_aa, chain_type, v_species)
            if c_allele is not None:
                results[idx]["c_gene"] = GermlineHit(v_species, c_allele, c_id, c_tied)
                results[idx]["c_region_seq"] = c_seq
                results[idx]["c_aa_mismatch"] = round((1 - c_id) * len(c_seq))

    return results


# ── V layout transfer (see numbering.germline_layout) ─────────────────────────

# A V call this weak may be the wrong gene, whose layout would mislabel the read.
_LAYOUT_MIN_V_IDENTITY = 0.75
# The layout transfer's conserved anchors, Cys 23, Trp 41 and Cys 104, as
# 0-based columns.
_ANCHOR_COLS = np.array([col - 1 for col, _, _ in (*_INNER, _RIGHT)])
# The J motif's Trp/Phe, IMGT 118 (0-based column).
_IMGT_118_COL = 117
_ANCHOR_RESIDUES = np.array([ord("C"), ord("W")], dtype=np.uint8)


def v_layout_alleles(
    domains: Sequence[_DomainSpec],
    force: Any,
    allowed_species: list[str] | None = None,
    _chunk: int = 1024,
) -> "list[list[Any] | None]":
    """Per domain, the IMGT-gapped rows (128 uint8) of every V allele tied for
    the best identity (V alleles of every allowed species compete), when the
    domain's V layout may differ from theirs; None when it cannot, or when no
    allele is at least 75% identical.

    Identity, not the V call's score (_v_call_scores): the score is taken on
    the aligner's layout and charges a read residue opposite a germline gap,
    so where the aligner misplaced a gene-specific gap, the one case the
    layout transfer is for, it favours an allele whose gaps match the mistake.
    Identity counts that residue against no allele. On unmutated reads of
    every human and mouse IG and TR V allele, laying out by the score put 3-4
    alleles off their germline's columns (mouse TRAV14D-3/DV8*08 by 6
    residues), identity 0-1; so the layout's alleles can differ from v_call.
    The reported identity (_scored_identities) charges that residue too, and
    laying out by it moved 80 of 20,000 trimmed OAS heavy chains away from
    their untrimmed parent's numbering, 18 closer.

    A domain is checked when its filled IMGT states 1-104, over its own span,
    differ from its most identical allele's, when one of that allele's
    conserved Cys 23, Trp 41 and Cys 104 is not on its column in the domain,
    or when ``force`` says so: an insertion code in the V region, or residues
    before the domain the alignment may have left out. Most domains match
    their allele and are settled here, in numpy.
    """
    _ensure_loaded()
    if allowed_species is None:
        allowed_species = all_species
    out: list[list[Any] | None] = [None] * len(domains)
    force = np.asarray(force, dtype=bool)
    by_chain: dict[str, list[int]] = defaultdict(list)
    for idx, entry in enumerate(domains):
        if ("V", entry.chain_type) in _germline_np:
            by_chain[entry.chain_type].append(idx)
    for chain_type, indices in by_chain.items():
        v = _germline_np[("V", chain_type)]
        rows = _species_rows(("V", chain_type), allowed_species)
        if not len(rows):
            continue
        matrix = v["matrix"][rows]
        encoding = _encoding(matrix, (("V", chain_type), frozenset(allowed_species)))
        filled = matrix[:, :_V_LAST] != ord("-")
        for start in range(0, len(indices), _chunk):
            chunk = np.asarray(indices[start : start + _chunk])
            query = _build_state_matrix([domains[i] for i in chunk.tolist()])
            ident = _identities(query, matrix, v["nongap"][rows], encoding)
            best = ident.argmax(axis=1)
            top = ident[np.arange(len(chunk)), best]
            q_filled = query[:, :_V_LAST] != ord("-")
            first = np.where(q_filled.any(axis=1), q_filled.argmax(axis=1), _V_LAST)
            in_span = np.arange(_V_LAST) >= first[:, None]
            differs = ((q_filled != filled[best]) & in_span).any(axis=1)
            # The same columns filled can still be shifted around them: an
            # anchor column without the allele's anchor residue says so.
            allele_anchor = matrix[best][:, _ANCHOR_COLS]
            off_anchor = (
                (query[:, _ANCHOR_COLS] != allele_anchor)
                & np.isin(allele_anchor, _ANCHOR_RESIDUES)
                & in_span[:, _ANCHOR_COLS]
            ).any(axis=1)
            check = (differs | off_anchor | force[chunk]) & (top >= _LAYOUT_MIN_V_IDENTITY)
            for k in np.flatnonzero(check):
                tied = np.flatnonzero(ident[k] == top[k])
                out[int(chunk[k])] = [matrix[t] for t in tied]
    return out


def j_locus(
    domains: Sequence[_DomainSpec],
    allowed_species: list[str] | None = None,
) -> list[str | None]:
    """Per TRA or TRD domain, the locus ("A" or "D") whose J alleles fit its
    J region best; None for any other chain, a domain that does not reach the
    J motif (IMGT 118), or a tie.

    The two loci share V genes (TRAVx/DVy, see germline_db._imgt.allele_loci)
    but not J genes, so the J tells them apart where the V-J HMMs cannot: the
    V half of a shared-V read fits both loci's HMMs alike. J alleles of every
    allowed species compete, as V alleles do for the V call.
    """
    _ensure_loaded()
    if allowed_species is None:
        allowed_species = all_species
    out: list[str | None] = [None] * len(domains)
    if ("J", "A") not in _germline_np or ("J", "D") not in _germline_np:
        return out
    indices = [i for i, d in enumerate(domains) if d.chain_type in ("A", "D")]
    if not indices:
        return out
    query = _build_state_matrix([domains[i] for i in indices])
    best: dict[str, Any] = {}
    for chain in ("A", "D"):
        key = ("J", chain)
        rows = _species_rows(key, allowed_species)
        if not len(rows):
            return out
        j = _germline_np[key]
        matrix = j["matrix"][rows]
        ident = _identities(
            query, matrix, j["nongap"][rows], _encoding(matrix, (key, frozenset(allowed_species)))
        )
        best[chain] = ident.max(axis=1)
    reaches_j = query[:, _IMGT_118_COL] != ord("-")
    for k, i in enumerate(indices):
        a, d = float(best["A"][k]), float(best["D"][k])
        if reaches_j[k] and a != d and max(a, d) > 0.0:
            out[i] = "A" if a > d else "D"
    return out
