from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Iterator,
    Mapping,
    NoReturn,
    TypedDict,
    TypeVar,
    overload,
)

import numpy as np
import numpy.typing as npt

from .annotation.germline import _D_CHAINS, GermlineHit
from .annotation.vhh_score import compute_vhh_score
from .numbering import unalignable_chars
from .numbering.compact import GAP_BYTE, NumberingList, _CompactNumbering, _label_key
from .output.regions import (
    REGION_LABELS,
    extract_regions,
    fwr4_last_position,
    junction_anchors,
    region_bounds,
)

if TYPE_CHECKING:
    import pandas as pd

_T = TypeVar("_T")


class GermlinesDict(TypedDict, total=False):
    """Shape of :attr:`DomainResult.germlines`.

    All keys optional — presence depends on the ``assign_germline`` /
    ``assign_d_gene`` / ``assign_c_gene`` flags and on whether the domain came
    from the HMM/NW pipeline or from IgBLAST. Prefer the convenience properties
    on :class:`DomainResult` and :class:`SequenceResult` over reaching into
    this dict directly.
    """

    # HMM/NW pipeline — populated by germline assignment.
    # v_gene/j_gene are seeded as None by _batch_germline_assignment and stay
    # None when no germline scores above threshold, so they are Optional even
    # though the key is present; all consumers read them via .get().
    v_gene: GermlineHit | None
    j_gene: GermlineHit | None
    d_gene: GermlineHit
    d2_gene: GermlineHit
    c_gene: GermlineHit
    v_aa_mismatch: int
    j_aa_mismatch: int
    d_aa_mismatch: int
    d2_aa_mismatch: int
    c_aa_mismatch: int
    d_frame: int | None
    d2_frame: int | None
    # CDR3 residues the V germline explains from CDR3's start, and the J
    # germline from its end of what V leaves (germline._cdr3_shares).
    v_cdr3_residues: int
    j_cdr3_residues: int
    j_imgt_end: int  # IMGT position of the J germline's last residue (127 or 128)
    # The domain's residues through the V germline's CDR3 share (IMGT 1-104 plus
    # v_cdr3_residues), and from the J germline's share on (j_cdr3_residues plus
    # IMGT 118-128): counted in IMGT, so they hold under any CDR definition. On
    # igblast backends, IgBLAST's own V alignment end and J alignment start.
    v_region_len: int
    j_region_len: int
    d_region_seq: str
    d2_region_seq: str
    c_region_seq: str
    # fill_fwr1 only, and only for domains that start inside FWR1.
    fwr1_fill_aa: str
    fwr1_fill_ambiguous: str
    fwr1_unfilled: int
    # mutations only: (position, germline residue, query residue) against the
    # V / J call, positions labelled in the domain's scheme; and the positions
    # among them where another tied allele carries the query's residue.
    v_mutations: list[tuple[str, str, str]]
    v_mutations_ambiguous: list[str]
    j_mutations: list[tuple[str, str, str]]
    j_mutations_ambiguous: list[str]
    # top_germlines only: the best V / J genes, each named by its best
    # allele, (species, allele, identity), best first; J within the V call's
    # species. None for a domain with no germline in its span.
    v_call_top: list[tuple[str, str, float]] | None
    j_call_top: list[tuple[str, str, float]] | None

    # IgBLAST pipeline — populated when routed through igblastp/igblastn.
    # Underscore-prefixed to signal "internal cache for convenience properties";
    # documented here so type checkers can see the shape.
    _igblast_regions: dict[str, str]
    _igblast_junction_aa: str | None
    _igblast_contains_x: bool
    _igblast_stop_codon: bool
    _igblast_productive: bool | None
    _igblast_complete_vdj: bool | None
    _igblast_v_germline_start: int | None
    _igblast_v_germline_end: int | None
    _igblast_j_germline_start: int | None
    _igblast_j_germline_end: int | None
    # igblastn only: gene identities are nucleotide, so they go out under the
    # AIRR names (v_identity, ...) rather than the v_aa_identity extensions.
    _igblast_nucleotide: bool
    # igblastn only: IgBLAST's oriented read (reverse-complemented when
    # rev_comp, which DomainResult.start/end index) and its amino-acid translation
    # from the V start in the V frame to the end of the read.
    _igblast_sequence: str | None
    _igblast_sequence_aa: str | None
    _igblast_rev_comp: bool | None
    # igblastn only: IgBLAST's nucleotide junction, alignments and CIGARs,
    # passed through as its AIRR output writes them (CIGARs against _igblast_sequence).
    _igblast_junction: str | None
    _igblast_sequence_alignment: str | None
    _igblast_germline_alignment: str | None
    _igblast_v_cigar: str | None
    _igblast_d_cigar: str | None
    _igblast_j_cigar: str | None
    # igblastn only: IgBLAST's other AIRR coordinates (v_sequence_end,
    # d_sequence_start, ...) and its N/P regions np1, np2 and their lengths.
    _igblast_airr: dict[str, int | str | None]


# ── Read-only accessors ───────────────────────────────────────────────────────
# Most of the result API is one-line reads: a field of a germline hit, a region
# sequence, or (on SequenceResult) the same attribute of the first domain. These
# descriptors let each be declared in one line instead of a five-line property,
# while type checkers still see the value type (``_T | None``).


class _Accessor(Generic[_T]):
    """Read-only computed attribute; subclasses implement ``_read``."""

    name = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, obj: None, owner: type) -> "_Accessor[_T]": ...
    @overload
    def __get__(self, obj: object, owner: type) -> "_T | None": ...
    def __get__(self, obj: object, owner: type) -> Any:
        return self if obj is None else self._read(obj)

    # Defining __set__ makes this a data descriptor, so assignment raises instead
    # of silently shadowing the attribute; typing ``value`` as NoReturn makes
    # type checkers reject the assignment too, as they would for a property.
    def __set__(self, obj: object, value: NoReturn) -> None:
        raise AttributeError(f"{self.name!r} is read-only")

    def _read(self, obj: Any) -> "_T | None":
        raise NotImplementedError


class _Germline(_Accessor[_T]):
    """``germlines[key]``, or with *attr* that attribute of the GermlineHit stored
    there; None when unassigned."""

    def __init__(self, key: str, attr: str | None = None) -> None:
        self.key = key
        self.attr = attr

    def _read(self, obj: "DomainResult") -> Any:
        value = obj.germlines.get(self.key)
        if self.attr is None or value is None:
            return value
        return getattr(value, self.attr)


class _RegionAA(_Accessor[str]):
    """The sequence of the region this attribute is named after (``fwr1_aa`` →
    fwr1), gaps excluded; None when the scheme has no region definition."""

    def _read(self, obj: "DomainResult") -> str | None:
        regions = obj._regions()
        return regions[self.name.removesuffix("_aa")] if regions else None


class _FromDomain0(_Accessor[_T]):
    """The same-named attribute of ``domains[0]``; None when there are none."""

    def _read(self, obj: "SequenceResult") -> Any:
        d = obj._domain0()
        return getattr(d, self.name) if d else None


@dataclass
class DomainResult:
    """Numbering and metadata for a single antibody variable domain.

    ``bitscore`` and ``evalue`` semantics depend on the numbering backend:

    - ``--backend hmmer`` (default): pyhmmer per-domain bitscore (log2
      likelihood ratio vs the null model) and per-domain independent
      e-value.
    - ``--backend nw``: NW log2-odds alignment score against the winning
      germline profile. Runs 15-24 bits higher than HMMER bit-scores for
      on-target hits, more on longer queries, so ``--score-threshold`` uses a
      different default per backend (80 for hmmer; for nw 98 on a V domain,
      scaled with the query's length). There is no null model, so ``evalue``
      is NaN.
    - ``--backend igblastp`` / ``--backend igblastn``: BLAST bitscore / e-value of
      the V-gene hit (igblastn: IgBLAST's AIRR ``v_score`` / ``v_support``).
    """

    numbering: NumberingList | _CompactNumbering
    start: int | None  # 0-based start index in query sequence (inclusive)
    end: int | None  # 0-based end index in query sequence (inclusive)
    chain_type: str  # H, K, L, A, B, G, D
    species: str  # e.g. Homo sapiens
    scheme: str  # imgt, chothia, kabat, etc.
    evalue: float
    bitscore: float
    top_score: float
    germlines: GermlinesDict = field(default_factory=GermlinesDict)
    # The CDR definition the regions follow when it is not the scheme's own
    # (``cdr_definition`` on the entry points); None means the scheme's own.
    cdr_definition: str | None = None
    # Regions under ``cdr_definition``, read from the domain's numbering under
    # that definition's native scheme; {} when that scheme could not number it.
    _definition_regions: dict[str, str] | None = field(default=None, repr=False, compare=False)
    _cached_regions: dict[str, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # A stop codon in the residues the read has past this domain's end, up to
    # the next domain or the end of the read. stop_codon counts it only when
    # the domain ends before FWR4 does, where those residues are what should
    # have been the rest of the V(D)J (a frameshifted read's J, say).
    _stop_after: bool = field(default=False, repr=False)
    # The IMGT position most of this domain's species' J alleles end on, for
    # truncation_cterm when there is no J call (None: the locus's usual end).
    _usual_j_end: int | None = field(default=None, repr=False)
    _cached_real_pos: npt.NDArray[np.int64] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def sequence_index(self, label: str | tuple[int, str]) -> int | None:
        """The 0-based index in the input sequence of the residue at scheme
        position ``label`` (``"64"``, ``"111B"`` or ``(111, "B")``), for
        editing the sequence by its numbering; None when the numbering lists
        the position as a gap. Raises KeyError when it does not list it."""
        key = _label_key(label)
        i = self.start
        if i is not None:
            for pc, aa in self.numbering:
                if pc == key:
                    return None if aa == "-" else i
                i += aa != "-"
        raise KeyError(label)

    def _real_positions(self) -> npt.NDArray[np.int64]:
        """Positions that carry a residue (gaps excluded), in numbering order,
        as an int64 numpy array (empty when nothing is numbered).

        Read straight from the compact byte buffers — no reify — and cached,
        because six of the per-row output properties (complete_vdj,
        truncation_*, v/j_germline_*) each used to walk the list-of-tuples
        form on every access, which was the largest single cost of building
        an AIRR output row.
        """
        rp = self._cached_real_pos
        if rp is None:
            n = self.numbering
            if isinstance(n, _CompactNumbering):
                aa = np.frombuffer(n.aa, dtype=np.uint8)
                rp = n.pos[aa != GAP_BYTE].astype(np.int64)
            else:
                rp = np.array([pos for (pos, _), aa in n if aa != "-"], dtype=np.int64)
            self._cached_real_pos = rp
        return rp

    def _regions(self) -> dict[str, str]:
        # The definition's regions come first: the scheme's may already be
        # cached by a read made before the definition was attached.
        if self._definition_regions is not None:
            return self._definition_regions
        cached = self._cached_regions
        if cached is not None:
            return cached
        igblast = self.germlines.get("_igblast_regions")
        if igblast is not None:
            regions: dict[str, str] = igblast
            self._cached_regions = regions
            return regions
        r = extract_regions(self.numbering, self.scheme, self.chain_type)
        self._cached_regions = r
        return r

    # ── Germline calls ────────────────────────────────────────────────────
    # Germline assignment is per-domain data, so these read this domain's own
    # `germlines`. SequenceResult carries the same names and delegates them to
    # domains[0]; on a multi-domain construct (scFv, bispecific) go through
    # `.domains[i]` to reach anything but the first.
    v_call = _Germline[str]("v_gene", "call")
    v_call_identity = _Germline[float]("v_gene", "identity")
    v_call_species = _Germline[str]("v_gene", "call_species")
    j_call = _Germline[str]("j_gene", "call")
    j_call_identity = _Germline[float]("j_gene", "identity")
    j_call_species = _Germline[str]("j_gene", "call_species")
    d_call = _Germline[str]("d_gene", "call")
    d_call_identity = _Germline[float]("d_gene", "identity")
    d_call_species = _Germline[str]("d_gene", "call_species")
    d2_call = _Germline[str]("d2_gene", "call")
    d2_call_identity = _Germline[float]("d2_gene", "identity")
    d2_call_species = _Germline[str]("d2_gene", "call_species")
    c_call = _Germline[str]("c_gene", "call")
    c_call_identity = _Germline[float]("c_gene", "identity")
    c_call_species = _Germline[str]("c_gene", "call_species")
    v_aa_mismatch = _Germline[int]("v_aa_mismatch")
    j_aa_mismatch = _Germline[int]("j_aa_mismatch")
    d_aa_mismatch = _Germline[int]("d_aa_mismatch")
    d2_aa_mismatch = _Germline[int]("d2_aa_mismatch")
    c_aa_mismatch = _Germline[int]("c_aa_mismatch")
    d_frame = _Germline[int]("d_frame")
    d2_frame = _Germline[int]("d2_frame")

    # ── FWR1 fill (fill_fwr1) ─────────────────────────────────────────────
    # The FWR1 residues missing from a domain that starts inside FWR1, taken
    # from its V call. They are germline residues, not observed ones, so
    # numbering, regions and identities never include them; combining them
    # with the observed sequence is left to the caller. None when not requested or the domain starts past FWR1;
    # "" / 0 when nothing is missing. ``fwr1_fill_ambiguous`` holds 1-based
    # indices into ``fwr1_fill_aa`` where tied V alleles disagreed;
    # ``fwr1_unfilled`` counts positions no tied V reference reaches.
    fwr1_fill_aa = _Germline[str]("fwr1_fill_aa")
    fwr1_fill_ambiguous = _Germline[str]("fwr1_fill_ambiguous")
    fwr1_unfilled = _Germline[int]("fwr1_unfilled")

    # ── Mutations (mutations) ─────────────────────────────────────────────
    # Where the domain differs from its V / J call: (position, germline
    # residue, query residue), positions labelled in the domain's scheme, in
    # sequence order. ``v_aa_mismatch`` counts the same positions. Left out:
    # an X in the query, positions either side lacks, and the codons next to
    # the recombination junction, where trimming and N/P addition change
    # residues indistinguishably from SHM (germline._junction_columns).
    # ``*_ambiguous`` lists the positions where another allele tied for the
    # call carries the query's residue. None when not requested; [] for a
    # domain identical to its germline.
    v_mutations = _Germline[list[tuple[str, str, str]]]("v_mutations")
    v_mutations_ambiguous = _Germline[list[str]]("v_mutations_ambiguous")
    j_mutations = _Germline[list[tuple[str, str, str]]]("j_mutations")
    j_mutations_ambiguous = _Germline[list[str]]("j_mutations_ambiguous")

    # ── Top germlines (top_germlines) ─────────────────────────────────────
    # The best V / J genes, best first, scored as the call is, each once and
    # named by its best allele: (species, allele, identity). Equal scores
    # go in allele-name order, so a gene whose alleles tie is named by the
    # first of them and each list starts with its call's first allele. J
    # ranks within the V call's species, as j_call does. None when not
    # requested, or when the domain has no germline in its span.
    v_call_top = _Germline[list[tuple[str, str, float]]]("v_call_top")
    j_call_top = _Germline[list[tuple[str, str, float]]]("j_call_top")

    # ── Regions ───────────────────────────────────────────────────────────
    # These, and v_region / j_region built from them, follow
    # ``cdr_definition`` when one is set; junction_aa is the AIRR junction
    # under every definition and scheme. The position-based properties
    # further down (complete_vdj, truncation_*, v/j_numbering_*) report
    # positions in this domain's numbering, so they follow the scheme.
    fwr1_aa = _RegionAA()
    cdr1_aa = _RegionAA()
    fwr2_aa = _RegionAA()
    cdr2_aa = _RegionAA()
    fwr3_aa = _RegionAA()
    cdr3_aa = _RegionAA()
    fwr4_aa = _RegionAA()

    def _vj_split(self) -> tuple[str, int | None, int | None]:
        """The domain's residues (gaps excluded) with the lengths of its V and
        J germline spans, None for a span whose germline was not called or
        when nothing is numbered. The spans are counted in IMGT, so the split
        is the same under any CDR definition."""
        r = self._regions()
        if not r:
            return "", None, None
        aa = "".join(r[k] for k in REGION_LABELS)
        n_v = self.germlines.get("v_region_len")
        n_j = self.germlines.get("j_region_len")
        return aa, n_v if isinstance(n_v, int) else None, n_j if isinstance(n_j, int) else None

    @property
    def v_region(self) -> str | None:
        """Sequence of the V-gene region, gaps excluded: FWR1 to FWR3 plus
        the CDR3 residues the assigned V germline explains (IMGT 105 on).
        None without a V call, since the V share of CDR3 is unknown then."""
        aa, n_v, _ = self._vj_split()
        return None if n_v is None else aa[:n_v]

    @property
    def j_region(self) -> str | None:
        """Sequence of the J-gene region, gaps excluded: the CDR3 residues the
        assigned J germline explains (up to IMGT 117), after V's, plus FWR4.
        None without a J call."""
        aa, _, n_j = self._vj_split()
        return None if n_j is None else aa[len(aa) - n_j :]

    @property
    def d_region(self) -> str | None:
        """The CDR3 residues between v_region and j_region (D gene plus N/P
        additions) on a chain with D genes (IGH, TRB, TRD); "" when the V and
        J shares meet. None on other chains or without both V and J calls.
        The stretch the D call matched is ``germlines["d_region_seq"]``."""
        if self.chain_type not in _D_CHAINS:
            return None
        aa, n_v, n_j = self._vj_split()
        if n_v is None or n_j is None:
            return None
        return aa[n_v : max(n_v, len(aa) - n_j)]

    @property
    def c_region(self) -> str | None:
        """The post-J tail prefix used when scoring the assigned C germline, or None."""
        return self.germlines.get("c_region_seq") or None

    def _junction_span(self) -> tuple[int, int] | None:
        """The junction's first and last residue, 0-based among the domain's
        residues (so ``start + i`` indexes the sequence), or None.

        The last residue at or before the Cys, through the first at or after
        the Trp/Phe, read off the domain's own numbering: the IMGT 104-118
        junction under every scheme and CDR definition. A read that stops
        before the Trp/Phe, or a junction with no CDR3 between its anchors,
        has none, rather than a fragment of one."""
        anchors = junction_anchors(self.scheme, self.chain_type)
        if anchors is None:
            return None
        cys, trp = anchors
        rp = self._real_positions()
        # Positions run in numbering order, so never decrease.
        i = int(rp.searchsorted(cys, "right")) - 1
        j = int(rp.searchsorted(trp, "left"))
        if i < 0 or j >= len(rp) or j - i < 2:
            return None
        return i, j

    @property
    def junction_aa(self) -> str | None:
        if "_igblast_junction_aa" in self.germlines:
            return self.germlines["_igblast_junction_aa"] or None
        span = self._junction_span()
        if span is None:
            return None
        i, j = span
        n = self.numbering
        if isinstance(n, _CompactNumbering):
            return n.aa.replace(b"-", b"")[i : j + 1].decode("latin-1")
        return "".join(a for _, a in n if a != "-")[i : j + 1]

    @property
    def contains_x(self) -> bool:
        """True if an ambiguous amino acid (X) appears anywhere in the numbered domain."""
        if "_igblast_contains_x" in self.germlines:
            return bool(self.germlines["_igblast_contains_x"])
        n = self.numbering
        if isinstance(n, _CompactNumbering):
            return b"X" in n.aa
        return any(aa == "X" for _, aa in n)

    @property
    def stop_codon(self) -> bool:
        """True if the numbered domain contains a stop codon (*), or ends
        before the end of FWR4 and the residues after it do. On igblastn,
        IgBLAST's own call over the V(D)J alignment; on igblastp, a * in the
        domain, or after it when the domain stops before FWR4."""
        if "_igblast_stop_codon" in self.germlines:
            return bool(self.germlines["_igblast_stop_codon"])
        n = self.numbering
        if isinstance(n, _CompactNumbering):
            if b"*" in n.aa:
                return True
        elif any(aa == "*" for _, aa in n):
            return True
        return self._stop_after and self.truncation_cterm not in ("none", None)

    @property
    def productive(self) -> bool | None:
        """False on a stop codon; else True if the domain reaches FWR4, so the
        junction is whole, and None if it does not: an amino-acid read that
        stops in FWR3 or CDR3 cannot show whether V and J are in frame. None
        from igblastp otherwise, since a protein has no reading frame to
        judge it by."""
        if self.stop_codon:
            return False
        if "_igblast_productive" in self.germlines:
            v = self.germlines["_igblast_productive"]
            return None if v is None else bool(v)
        if self.truncation_cterm not in ("none", "fwr4_short"):
            return None
        return True

    def _region_def(self) -> dict[str, tuple[int, int]] | None:
        return region_bounds(self.scheme, self.chain_type)

    @property
    def complete_vdj(self) -> bool | None:
        """True if the domain runs from FWR1's first position to its J
        germline's last residue (AIRR: the V gene's first codon through the
        J's last), i.e. both truncation labels are ``none``."""
        if "_igblast_complete_vdj" in self.germlines:
            v = self.germlines["_igblast_complete_vdj"]
            return None if v is None else bool(v)
        nterm, cterm = self.truncation_nterm, self.truncation_cterm
        if nterm is None or cterm is None:
            return None
        return nterm == "none" and cterm == "none"

    @property
    def truncation_nterm(self) -> str | None:
        """Where the N-terminus of the numbered sequence falls relative to FWR1/CDR1.

        Values:
          - ``none``: starts at or before the FWR1 start position.
          - ``fwr1_short``: starts inside FWR1 past its beginning (backfillable).
          - ``fwr1_missing``: FWR1 entirely absent, CDR1 intact.
          - ``cdr1_partial``: starts inside CDR1 (some CDR1 residues lost).
          - ``cdr1_missing``: CDR1 entirely absent (starts in FWR2 or later).
        Returns None when the scheme has no region definition or the domain is unnumbered.

        Note: numbering aligns available residues to CDR anchor positions from both ends,
        so ``fwr1_missing`` additionally requires ≥4 non-gap residues in CDR1 — sequences
        that map only 1–3 residues into CDR1 are labelled ``cdr1_partial``.
        """
        rd = self._region_def()
        if rd is None:
            return None
        fwr1_start, fwr1_end = rd["fwr1"]
        cdr1_start, cdr1_end = rd["cdr1"]
        rp = self._real_positions()
        if rp.size == 0:
            return None
        first_pos = int(rp[0])
        if first_pos <= fwr1_start:
            return "none"
        if first_pos <= fwr1_end:
            return "fwr1_short"
        if first_pos <= cdr1_end:
            if first_pos <= cdr1_start:
                cdr1_populated = int(((rp >= cdr1_start) & (rp <= cdr1_end)).sum())
                if cdr1_populated >= 4:
                    return "fwr1_missing"
            return "cdr1_partial"
        return "cdr1_missing"

    @property
    def truncation_cterm(self) -> str | None:
        """Where the C-terminus of the numbered sequence falls relative to CDR3/FWR4.

        Values:
          - ``none``: last numbered position at or past the J germline's last
            residue: the called J allele's own end, or with no J call the end
            most of the species' J alleles share (IMGT 127 for IGK, IGL, TRB
            and human TRG, 128 for the others).
          - ``fwr4_short``: last position inside FWR4 but before its end (backfillable).
          - ``fwr4_missing``: FWR4 entirely absent, CDR3 intact.
          - ``cdr3_partial``: last position inside CDR3 (some CDR3 residues lost).
          - ``cdr3_missing``: CDR3 entirely absent (ends in FWR3 or earlier).
        Returns None when the scheme has no region definition or the domain is unnumbered.

        Note: numbering aligns available residues to CDR anchor positions from both ends,
        so ``fwr4_missing`` additionally requires ≥4 non-gap residues in CDR3 — sequences
        that map only 1–3 residues into CDR3 are labelled ``cdr3_partial``.
        """
        rd = self._region_def()
        if rd is None:
            return None
        cdr3_start, cdr3_end = rd["cdr3"]
        fwr4_start = rd["fwr4"][0]
        rp = self._real_positions()
        if rp.size == 0:
            return None
        last_pos = int(rp[-1])
        j_end = self.germlines.get("j_imgt_end", self._usual_j_end)
        if last_pos >= fwr4_last_position(self.scheme, self.chain_type, j_end):
            return "none"
        if last_pos >= fwr4_start:
            return "fwr4_short"
        if last_pos >= cdr3_start:
            if last_pos >= cdr3_end:
                cdr3_populated = int(((rp >= cdr3_start) & (rp <= cdr3_end)).sum())
                if cdr3_populated >= 4:
                    return "fwr4_missing"
            return "cdr3_partial"
        return "cdr3_missing"

    @property
    def vhh_score(self) -> float | None:
        """VHH score from the FR2 hallmark tetrad.

        Returns a score in [0, 1], not a probability, where 1 = perfect VHH
        tetrad (F/E/R at IMGT 42/49/50 and G, L or F at 52) and 0 = perfect
        classical VH tetrad (V/G/L/W).
        Scored with BLOSUM62 against both references and normalized per position,
        so a single unusual residue can't dominate the four-position average.
        Only defined for heavy chains in IMGT/Kabat/Chothia/Martin schemes;
        returns None otherwise or when any hallmark position is missing.
        """
        return compute_vhh_score(self.numbering, self.scheme, self.chain_type)

    def _covered(self, gene: str) -> npt.NDArray[np.int64] | None:
        """Real positions in the V region (up to the end of FWR3) or the J
        region (from the start of FWR4); None without a region definition."""
        rd = self._region_def()
        if rd is None:
            return None
        rp = self._real_positions()
        return rp[rp <= rd["fwr3"][1]] if gene == "v" else rp[rp >= rd["fwr4"][0]]

    # AIRR's v/j_germline_start/end are positions in the germline reference
    # sequence, which only IgBLAST reports. The HMM/NW backends know where the
    # V and J regions sit in the numbering scheme instead, and report that as
    # v/j_numbering_start/end so neither is passed off as the other.

    # IgBLAST only: 1-based start and end of the V and J alignments in the
    # germline reference.
    v_germline_start = _Germline[int]("_igblast_v_germline_start")
    v_germline_end = _Germline[int]("_igblast_v_germline_end")
    j_germline_start = _Germline[int]("_igblast_j_germline_start")
    j_germline_end = _Germline[int]("_igblast_j_germline_end")
    # igblastn only: IgBLAST's amino-acid translation of the read, from the V
    # start in the V frame to the end of the read (feed it to the hmmer/nw
    # backends to number a nucleotide read), and whether IgBLAST
    # reverse-complemented the read.
    translation = _Germline[str]("_igblast_sequence_aa")
    rev_comp = _Germline[bool]("_igblast_rev_comp")

    @property
    def v_numbering_start(self) -> int | None:
        """First scheme position covered in the V region, or None if absent."""
        covered = self._covered("v")
        return int(covered.min()) if covered is not None and covered.size else None

    @property
    def v_numbering_end(self) -> int | None:
        """Last scheme position covered in the V region, or None if absent."""
        covered = self._covered("v")
        return int(covered.max()) if covered is not None and covered.size else None

    @property
    def j_numbering_start(self) -> int | None:
        """First scheme position covered in the J region, or None if absent."""
        covered = self._covered("j")
        return int(covered.min()) if covered is not None and covered.size else None

    @property
    def j_numbering_end(self) -> int | None:
        """Last scheme position covered in the J region, or None if absent."""
        covered = self._covered("j")
        return int(covered.max()) if covered is not None and covered.size else None


@dataclass
class SequenceResult:
    """All numbering results for a single input sequence.

    Every public attribute of :class:`DomainResult` but ``germlines`` and
    ``top_score`` (which this class holds itself) is also readable here and
    reports ``domains[0]`` (None when there are no domains), warning once when
    a multi-domain result makes that ambiguous. Iterate ``domains`` for the
    rest of a multi-domain construct.
    """

    sequence: str
    domains: list[DomainResult]  # empty when the sequence was not numbered
    # Best aligner score seen, even below the threshold (hmmer bits, nw
    # log2-odds); 0.0 on igblast, which then writes no top_score column.
    top_score: float
    # The aligner's hits, which differ per backend: hmmer has every profile
    # hit above the threshold, overlapping ones included; nw one per domain it
    # found, adding species and chain_type (evalue NaN, bias 0); igblast none.
    hit_table: list[dict[str, Any]]
    # Domains the aligner found but the scheme could not number, because a CDR
    # needed more insertion codes than the scheme has. They are not in
    # ``domains``, so a sequence whose only domain was declined is unannotated.
    unnumbered_domains: int = 0
    # The input record's 0-based position in the input.
    sequence_id: int | None = None
    # True when ``sequence`` is nucleotide (the igblastn backend, or
    # ``nucleotide=True`` on hmmer/nw), so the writers put it in AIRR
    # ``sequence`` rather than ``sequence_aa``.
    nucleotide: bool = False
    # ``nucleotide=True`` on hmmer/nw: the frame the read was numbered in, 0-2
    # forward and 3-5 reverse complement (offset frame % 3); None when the read
    # was not translated. The domains' start/end index ``translation``.
    frame: int | None = None

    @property
    def translation(self) -> str | None:
        """The amino-acid sequence the domains were numbered on, for a
        nucleotide read: the read in ``frame`` on hmmer/nw, IgBLAST's
        translation from the V start on igblastn (see
        :attr:`DomainResult.translation`). None for amino-acid input."""
        if self.frame is not None:
            from .nucleotide import translate

            return translate(self.sequence, self.frame)
        d = self._domain0()
        return d.translation if d else None

    @property
    def rev_comp(self) -> bool | None:
        """Whether the read was numbered on its reverse complement (nucleotide
        input only)."""
        if self.frame is not None:
            return self.frame >= 3
        d = self._domain0()
        return d.rev_comp if d else None

    def _domain0(self, stacklevel: int = 4) -> "DomainResult | None":
        if len(self.domains) > 1:
            import warnings

            # Warnings dedupe on (module, lineno) by default, so users see this once
            # per process rather than once per multi-domain SequenceResult.
            warnings.warn(
                "SequenceResult has multiple domains; convenience property returns domains[0]. "
                "Iterate .domains for full coverage.",
                UserWarning,
                stacklevel=stacklevel,  # warn ← _domain0 ← _read ← __get__ ← caller
            )
        return self.domains[0] if self.domains else None

    def mutate(self, mutations: Mapping[str | tuple[int, str], str], domain: int = 0) -> str:
        """``sequence`` with residues substituted by scheme position:
        ``mutate({"64": "A", "111B": "Y"})`` on ``domains[domain]``. Returns
        the variant only; number it to read its numbering.

        Raises KeyError for a position the domain's numbering does not list,
        ValueError for a gap position (filling one is an insertion), for a
        replacement that is not one amino-acid letter, or for a result with
        no such domain or a nucleotide sequence."""
        if self.nucleotide:
            raise ValueError("cannot mutate a nucleotide sequence by its numbering")
        if not 0 <= domain < len(self.domains):
            raise ValueError(f"no numbered domain {domain} (the result has {len(self.domains)})")
        d = self.domains[domain]
        residues = list(self.sequence)
        for label, aa in mutations.items():
            if not isinstance(aa, str) or len(aa) != 1 or unalignable_chars(aa):
                raise ValueError(f"{label}: {aa!r} is not one amino-acid letter")
            i = d.sequence_index(label)
            if i is None:
                raise ValueError(f"{label} is a gap in this domain: filling it is an insertion")
            residues[i] = aa
        return "".join(residues)

    def sequence_index(self, label: str | tuple[int, str]) -> int | None:
        """:meth:`DomainResult.sequence_index` of ``domains[0]``; KeyError
        without a domain."""
        d = self._domain0(stacklevel=3)
        if d is None:
            raise KeyError(label)
        return d.sequence_index(label)

    numbering = _FromDomain0["NumberingList | _CompactNumbering"]()
    chain_type = _FromDomain0[str]()
    species = _FromDomain0[str]()
    scheme = _FromDomain0[str]()
    cdr_definition = _FromDomain0[str]()
    start = _FromDomain0[int]()
    end = _FromDomain0[int]()
    evalue = _FromDomain0[float]()
    bitscore = _FromDomain0[float]()
    v_call = _FromDomain0[str]()
    v_call_identity = _FromDomain0[float]()
    v_call_species = _FromDomain0[str]()
    j_call = _FromDomain0[str]()
    j_call_identity = _FromDomain0[float]()
    j_call_species = _FromDomain0[str]()
    d_call = _FromDomain0[str]()
    d_call_identity = _FromDomain0[float]()
    d_call_species = _FromDomain0[str]()
    d2_call = _FromDomain0[str]()
    d2_call_identity = _FromDomain0[float]()
    d2_call_species = _FromDomain0[str]()
    c_call = _FromDomain0[str]()
    c_call_identity = _FromDomain0[float]()
    c_call_species = _FromDomain0[str]()
    v_aa_mismatch = _FromDomain0[int]()
    j_aa_mismatch = _FromDomain0[int]()
    d_aa_mismatch = _FromDomain0[int]()
    d2_aa_mismatch = _FromDomain0[int]()
    c_aa_mismatch = _FromDomain0[int]()
    d_frame = _FromDomain0[int]()
    d2_frame = _FromDomain0[int]()
    fwr1_fill_aa = _FromDomain0[str]()
    fwr1_fill_ambiguous = _FromDomain0[str]()
    fwr1_unfilled = _FromDomain0[int]()
    v_mutations = _FromDomain0[list[tuple[str, str, str]]]()
    v_mutations_ambiguous = _FromDomain0[list[str]]()
    j_mutations = _FromDomain0[list[tuple[str, str, str]]]()
    j_mutations_ambiguous = _FromDomain0[list[str]]()
    v_call_top = _FromDomain0[list[tuple[str, str, float]]]()
    j_call_top = _FromDomain0[list[tuple[str, str, float]]]()
    v_region = _FromDomain0[str]()
    j_region = _FromDomain0[str]()
    d_region = _FromDomain0[str]()
    c_region = _FromDomain0[str]()
    fwr1_aa = _FromDomain0[str]()
    cdr1_aa = _FromDomain0[str]()
    fwr2_aa = _FromDomain0[str]()
    cdr2_aa = _FromDomain0[str]()
    fwr3_aa = _FromDomain0[str]()
    cdr3_aa = _FromDomain0[str]()
    fwr4_aa = _FromDomain0[str]()
    junction_aa = _FromDomain0[str]()
    contains_x = _FromDomain0[bool]()
    stop_codon = _FromDomain0[bool]()
    productive = _FromDomain0[bool | None]()
    complete_vdj = _FromDomain0[bool]()
    truncation_nterm = _FromDomain0[str]()
    truncation_cterm = _FromDomain0[str]()
    vhh_score = _FromDomain0[float]()
    v_germline_start = _FromDomain0[int]()
    v_germline_end = _FromDomain0[int]()
    j_germline_start = _FromDomain0[int]()
    j_germline_end = _FromDomain0[int]()
    v_numbering_start = _FromDomain0[int]()
    v_numbering_end = _FromDomain0[int]()
    j_numbering_start = _FromDomain0[int]()
    j_numbering_end = _FromDomain0[int]()


class GracerResults:
    """List-like container of SequenceResult objects returned by :func:`gracer.number`."""

    def __init__(self, results: "list[SequenceResult]") -> None:
        self._results = results

    def __iter__(self) -> "Iterator[SequenceResult]":
        return iter(self._results)

    def __len__(self) -> int:
        return len(self._results)

    @overload
    def __getitem__(self, index: int) -> "SequenceResult": ...
    @overload
    def __getitem__(self, index: slice) -> "list[SequenceResult]": ...
    def __getitem__(self, index: "int | slice") -> "SequenceResult | list[SequenceResult]":
        return self._results[index]

    def __repr__(self) -> str:
        return f"GracerResults({len(self._results)} sequences)"

    def to_pandas(
        self,
        seq_ids: "list[str] | list[int] | None" = None,
        annotate_regions: bool = False,
    ) -> "pd.DataFrame":
        """Convert results to a pandas DataFrame. See :func:`gracer.to_dataframe` for column docs.

        When ``seq_ids`` is omitted, ``sequence_id`` holds each result's
        :attr:`SequenceResult.sequence_id`.

        ``annotate_regions=True`` appends ``junction_aa``, ``junction_aa_length``
        and the per-region ``fwr1_aa`` … ``fwr4_aa`` columns to the output.
        """
        from .output.writers import to_dataframe

        return to_dataframe(self._results, seq_ids=seq_ids, annotate_regions=annotate_regions)
