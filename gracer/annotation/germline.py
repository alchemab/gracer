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
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..numbering import MATCH, StateVector
from ..paths import GERMLINE_JSON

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
        """The species of :attr:`call`'s alleles, comma-joined, ``species``
        first: alleles of two species can tie on a V call, and ``species`` is
        the one J, D and C were scored against."""
        others = dict.fromkeys(sp for sp, _ in self.tied if sp != self.species)
        return ",".join([self.species, *others])


@dataclass(frozen=True)
class _DHit:
    """Intermediate D-gene scoring hit (window + frame, before GermlineHit wrap)."""

    allele: str
    identity: float
    window: str
    frame: int | None
    tied: list[tuple[str, str]]


class _DomainSpec(NamedTuple):
    """Input row for _batch_germline_assignment. ``sp_hint`` (the species of
    the winning HMM) is not read: V alleles of every allowed species compete,
    and J, D and C follow the V call's species."""

    state_vector: StateVector
    sequence: str
    chain_type: str
    c_tail_aa: str
    sp_hint: str | None = None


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
# IMGT state >=123 signals the J-region end is fully covered.
IMGT_J_COMPLETE_STATE = 123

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
    (any species when None). IMGT/GENE-DB builds hold V/J/D only; C genes come
    from OGRDB or a custom FASTA with C-REGION records."""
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
    ``_germline_np[(gene_type, chain_type)]``, built on first use. Only
    germline calling reads it, and building it translates every nucleotide
    germline in pure Python: ~60 ms of every process's start-up otherwise."""
    entry = _germline_np[(gene_type, chain_type)]
    if "junction" not in entry:
        rows = all_germlines[gene_type][chain_type]
        nt = all_germlines.get(f"{gene_type}_nt", {}).get(chain_type, {})
        mask = np.zeros(entry["matrix"].shape, dtype=bool)
        for i, (species, gene) in enumerate(entry["names"]):
            seq_nt = nt.get(species, {}).get(gene)
            mask[i, _junction_columns(gene_type, chain_type, rows[species][gene], seq_nt)] = True
        entry["junction"] = mask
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


def _codon_distances(row: str, nt: str | None, gene_type: str) -> list[tuple[int, int]] | None:
    """``(column, codons)`` for each residue of a V or J germline row: how many
    complete codons of the gene lie between the residue's codon and the end
    that recombines (the 3' end of V, the 5' end of J). 0 is the codon at that
    end. None when the row's residues are not one stretch of the nucleotide
    germline's translation in any frame, or there is no nucleotide germline.

    A row is not the gene: V rows stop at IMGT 108, so a light-chain V gene
    carries codons past its row, and J rows start at IMGT 115 or 116, so a long
    J (IGHJ6) carries codons before its row.
    """
    if not nt:
        return None
    cols = [i for i, c in enumerate(row) if c != "-"]
    residues = "".join(row[i] for i in cols)
    nt = nt.upper()
    for frame in range(3):
        aa = "".join(_CODONS.get(nt[i : i + 3], "X") for i in range(frame, len(nt) - 2, 3))
        k = aa.find(residues)
        if k < 0:
            continue
        if gene_type == "V":
            return [(c, len(aa) - 1 - (k + i)) for i, c in enumerate(cols)]
        return [(c, k + i) for i, c in enumerate(cols)]
    return None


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
    # bytes.upper() changes a-z only; clearing bit 5 would also turn a
    # matched stop '*' into a newline.
    joined = "".join(d.sequence for d in domains).encode("latin-1").upper()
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

    cdr3 = cdr3_aa.upper()
    lo = _germline_explained(cdr3, v_tail, from_end=False)
    hi = len(cdr3) - _germline_explained(cdr3[lo:], j_head, from_end=True)
    min_score = _D_MIN_SCORE[chain_type]
    if hi - lo < min_score:
        return None, None
    region = cdr3[lo:hi]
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

    tail_upper = c_tail_aa.upper()
    tail_len = len(tail_upper)
    tail_arr = np.frombuffer(tail_upper.encode("ascii"), dtype=np.uint8)

    best_allele: str | None = None
    best_identity = 0.0
    best_window = ""
    tied: dict[str, None] = {}

    for group in length_groups:
        n = min(tail_len, group["c_len"])
        if n < 20:
            continue
        c_matrix = group["c_matrix"][:, :n]  # (n_alleles, n)
        identities = (c_matrix == tail_arr[:n]).sum(axis=1) / n  # (n_alleles,)
        best_idx = int(identities.argmax())
        identity = float(identities[best_idx])
        if identity > best_identity:
            best_identity = identity
            best_allele = group["alleles"][best_idx]
            best_window = tail_upper[:n]
            tied = {}
        if identity == best_identity and best_identity > 0.0:
            for ai in np.where(identities == identity)[0]:
                tied.setdefault(group["alleles"][int(ai)])

    if best_identity < _C_MIN_IDENTITY:
        return None, 0.0, "", []
    all_tied = sorted([(species, a) for a in tied], key=lambda x: x[1])
    return best_allele, best_identity, best_window, all_tied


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


def _top_germlines(
    ident: Any, names: list[tuple[str, str]], n: int
) -> list[list[tuple[str, str, float]] | None]:
    """Per query row of ``ident``, its ``n`` best genes, best first, each
    named by its best allele: ``(species, allele, identity)``. A gene is an
    allele's name before the ``*`` (``IGHV3-23*04`` is ``IGHV3-23``) and
    appears once, so its other alleles do not crowd the list. Equal
    identities go in allele-name order, as :attr:`GermlineHit.tied` does:
    within a gene the first tied allele by name stands for it, and the first
    entry is the first allele of the call. Germlines at or below 0 (nothing
    in the read's span, or excluded at -1) are never listed; a row with none
    above 0 gets None, as its call does."""
    genes = [(sp, allele.split("*")[0]) for sp, allele in names]
    # Each germline's rank by allele name, database order between equal
    # names (sorted is stable): the tie-break GermlineHit.tied uses.
    name_rank = np.empty(len(names), dtype=np.int64)
    name_rank[sorted(range(len(names)), key=lambda i: names[i][1])] = np.arange(len(names))
    # Best identity first, ties in name order (lexsort's last key is primary).
    orders = np.lexsort((np.broadcast_to(name_rank, ident.shape), -ident), axis=1)
    out: list[list[tuple[str, str, float]] | None] = []
    for row, order in zip(ident, orders):
        best: dict[tuple[str, str], tuple[str, str, float]] = {}
        for i in order:
            score = float(row[i])
            if score <= 0.0 or len(best) == n:
                break
            best.setdefault(genes[i], (*names[i], score))
        out.append(list(best.values()) or None)
    return out


def _best_germlines(
    query_arr: Any,
    matrix: Any,
    nongap: Any,
    names: list[tuple[str, str]],
    exclude: Any = None,
    junction: Any = None,
    encoding: tuple[Any, Any] | None = None,
    ident: Any = None,
) -> list[tuple[GermlineHit, int, int]]:
    """Best-identity germline per query row: ``(hit, aa_mismatch, row)``.

    Identity is matches over the germline's non-gap positions inside the
    read's observed span, its first to last residue. Positions a truncated
    read never covered count against no germline, so a reference that itself
    starts or ends inside the span the read lacks gains nothing over a full
    one; a full-length read spans every position. ``nongap`` is
    the germlines' (n, 128) non-gap mask. Columns in the boolean ``exclude``
    mask are scored -1 so they never win. ``tied`` lists every germline
    sharing the best identity, when that identity is above 0. ``junction``,
    the germlines' (n, 128) junction mask, keeps those columns out of the
    mismatch count; identity, and so the call, still scores them.
    ``encoding`` is ``matrix``'s :func:`_encoding`, cached by the caller.
    ``ident`` is :func:`_identities` already computed by the caller, which
    also ranks it (see :func:`_top_germlines`).
    """
    if ident is None:
        ident = _identities(query_arr, matrix, nongap, encoding)
    if exclude is not None:
        ident = np.where(exclude, -1.0, ident)
    best_indices = ident.argmax(axis=1)
    raw_best = ident[np.arange(len(query_arr)), best_indices]
    best_identities = np.maximum(0.0, raw_best)
    tied_mask = (ident == raw_best[:, None]) & (raw_best[:, None] > 0.0)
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
            identity=float(best_identities[k]),
            tied=sorted([names[i] for i in np.where(tied_mask[k])[0]], key=lambda x: x[1]),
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


def _assign_v_genes(
    query_arr: Any,
    chunk_idx: list[int],
    results: "list[GermlinesDict]",
    v_matrix: Any,
    v_nongap: Any,
    v_names: list[tuple[str, str]],
    v_cdr3_len: Any,
    v_junction: Any,
    mutations: bool = False,
    v_encoding: tuple[Any, Any] | None = None,
    top_germlines: int = 0,
) -> dict[str, list[tuple[int, int]]]:
    """
    Score query_arr against a pre-filtered V germline matrix.
    Writes v_gene / v_aa_mismatch (and, with ``mutations``, v_mutations /
    v_mutations_ambiguous; with ``top_germlines``, v_call_top) into
    results[global_idx] and returns
    j_groups_by_species: species -> [(chunk_local_idx, global_idx)] for J scoring.
    Caller is responsible for pre-filtering v_matrix/v_nongap/v_names to the
    relevant species — no masking is applied here.
    """
    j_groups_by_species: dict[str, list[tuple[int, int]]] = defaultdict(list)
    ident = _identities(query_arr, v_matrix, v_nongap, v_encoding)
    best = _best_germlines(query_arr, v_matrix, v_nongap, v_names, junction=v_junction, ident=ident)
    if top_germlines:
        for global_idx, top in zip(chunk_idx, _top_germlines(ident, v_names, top_germlines)):
            results[global_idx]["v_call_top"] = top
    index = {name: i for i, name in enumerate(v_names)} if mutations else {}
    for chunk_local_idx, (global_idx, (hit, mismatch, row)) in enumerate(zip(chunk_idx, best)):
        if hit.identity <= 0.0:
            # No germline residue in the read's span: argmax would name the
            # first allele, a call nothing supports.
            continue
        results[global_idx]["v_gene"] = hit
        results[global_idx]["v_aa_mismatch"] = mismatch
        results[global_idx]["v_cdr3_residues"] = int(v_cdr3_len[row])
        if mutations:
            muts, ambiguous = _mutation_list(
                query_arr[chunk_local_idx], v_matrix, row, v_junction, hit, index
            )
            results[global_idx]["v_mutations"] = muts
            results[global_idx]["v_mutations_ambiguous"] = ambiguous
        j_groups_by_species[hit.species].append((chunk_local_idx, global_idx))
    return j_groups_by_species


def _assign_j_genes(
    query_arr: Any,
    chain_type: str,
    j_groups_by_species: dict[str, list[tuple[int, int]]],
    results: "list[GermlinesDict]",
    mutations: bool = False,
    top_germlines: int = 0,
) -> None:
    """
    Score each species group in j_groups_by_species against J germlines for chain_type,
    restricted to the V gene's species.
    Writes j_gene / j_aa_mismatch (and, with ``mutations``, j_mutations /
    j_mutations_ambiguous; with ``top_germlines``, j_call_top, ranked within
    the same species, so j_call leads it) into results[global_idx].
    """
    j_data = _germline_np.get(("J", chain_type))
    if j_data is None:
        return
    j_names = j_data["names"]
    index = {name: i for i, name in enumerate(j_names)} if mutations else {}

    for v_species, species_domain_pairs in j_groups_by_species.items():
        j_cache_key = (("J", chain_type), frozenset([v_species]))
        if j_cache_key not in _species_mask_cache:
            _species_mask_cache[j_cache_key] = np.array(
                [sp == v_species for sp, _ in j_names], dtype=bool
            )
        if not _species_mask_cache[j_cache_key].any():
            # The V species has no J genes for this chain: no J call, rather
            # than an identity-0 allele from another species.
            continue
        q = query_arr[[li for li, _ in species_domain_pairs]]
        ident = np.where(
            _species_mask_cache[j_cache_key],
            _identities(
                q,
                j_data["matrix"],
                j_data["nongap"],
                _encoding(j_data["matrix"], ("J", chain_type)),
            ),
            -1.0,
        )
        best = _best_germlines(
            q,
            j_data["matrix"],
            j_data["nongap"],
            j_names,
            junction=_junction("J", chain_type),
            ident=ident,
        )
        if top_germlines:
            tops = _top_germlines(ident, j_names, top_germlines)
            for (_, global_idx), top in zip(species_domain_pairs, tops):
                results[global_idx]["j_call_top"] = top
        for (local_idx, global_idx), (hit, mismatch, row) in zip(species_domain_pairs, best):
            if hit.identity <= 0.0:
                # A read that stops before the J: no call, as for V.
                continue
            results[global_idx]["j_gene"] = hit
            results[global_idx]["j_aa_mismatch"] = mismatch
            results[global_idx]["j_cdr3_residues"] = int(j_data["cdr3_len"][row])
            results[global_idx]["j_imgt_end"] = int(j_data["last"][row])
            if mutations:
                muts, ambiguous = _mutation_list(
                    query_arr[local_idx],
                    j_data["matrix"],
                    row,
                    _junction("J", chain_type),
                    hit,
                    index,
                )
                results[global_idx]["j_mutations"] = muts
                results[global_idx]["j_mutations_ambiguous"] = ambiguous


def _species_rows(key: tuple[str, str], allowed_species: Sequence[str]) -> Any:
    """Rows of ``_germline_np[key]`` whose species is in *allowed_species*."""
    sp_set = frozenset(allowed_species)
    cache_key = (key, sp_set)
    if cache_key not in _species_mask_cache:
        _species_mask_cache[cache_key] = np.array(
            [sp in sp_set for sp, _ in _germline_np[key]["names"]], dtype=bool
        )
    return np.flatnonzero(_species_mask_cache[cache_key])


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

    V scoring competes across all allowed_species regardless of sp_hint, so the
    best-identity V-gene determines the species label independently of what the HMM
    alignment picked.  J/D/C scoring then follows the winning V species as before.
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
        v_data = _germline_np[("V", chain_type)]
        sp_indices = _species_rows(("V", chain_type), allowed_species)
        if not len(sp_indices):
            # No allowed species has V genes for this chain: leave its calls None.
            continue

        v_matrix = v_data["matrix"][sp_indices]
        v_nongap = v_data["nongap"][sp_indices]
        v_names = [v_data["names"][i] for i in sp_indices]
        v_cdr3_len = v_data["cdr3_len"][sp_indices]
        v_junction = _junction("V", chain_type)[sp_indices]

        for chunk_start in range(0, len(indices), _chunk):
            chunk_idx = indices[chunk_start : chunk_start + _chunk]
            query_arr = _build_state_matrix([domain_data[i] for i in chunk_idx])

            j_groups_by_species = _assign_v_genes(
                query_arr,
                chunk_idx,
                results,
                v_matrix,
                v_nongap,
                v_names,
                v_cdr3_len,
                v_junction,
                mutations,
                _encoding(v_matrix, (("V", chain_type), frozenset(allowed_species))),
                top_germlines,
            )
            _assign_j_genes(
                query_arr, chain_type, j_groups_by_species, results, mutations, top_germlines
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
        cdr3_aa = _imgt_cdr3(entry).upper()
        v_tail, j_head = _cdr3_germline_ends(chain_type, v_hit, j_hit)
        _cdr3_shares(results[idx], cdr3_aa, v_tail, j_head, v_hit, j_hit)
        if v_hit is None:
            continue
        v_species = v_hit.species
        if cdr3_aa and assign_d_gene and chain_type in _D_CHAINS:
            d1, d2 = _score_d_genes(cdr3_aa, chain_type, v_species, v_tail, j_head)
            if d1 is not None:
                results[idx]["d_gene"] = GermlineHit(v_species, d1.allele, d1.identity, d1.tied)
                results[idx]["d_region_seq"] = d1.window
                results[idx]["d_aa_mismatch"] = round((1 - d1.identity) * len(d1.window))
                results[idx]["d_frame"] = d1.frame
                if d2 is not None:
                    results[idx]["d2_gene"] = GermlineHit(
                        v_species, d2.allele, d2.identity, d2.tied
                    )
                    results[idx]["d2_region_seq"] = d2.window
                    results[idx]["d2_aa_mismatch"] = round((1 - d2.identity) * len(d2.window))
                    results[idx]["d2_frame"] = d2.frame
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
_V_LAST = 104
# The conserved Cys 23, Trp 41 and Cys 104 (0-based columns).
_ANCHOR_COLS = np.array([22, 40, 103])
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
    its call, when the domain's V layout may differ from theirs; None when it
    cannot, or when the call is under 75% identity.

    The call is the one _batch_germline_assignment makes (V alleles of every
    allowed species compete on the same identity). A domain needs its layout
    checked when its filled IMGT states 1-104, over its own span, differ from
    the best allele's, when one of the allele's conserved Cys 23, Trp 41 and
    Cys 104 is not on its column in the domain, or when ``force`` says so: an insertion code in the V
    region, or residues before the domain the alignment may have left out.
    Most domains match their allele and are settled here, in numpy.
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
