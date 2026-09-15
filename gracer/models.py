from dataclasses import dataclass, field
from typing import Any, Iterator, TypedDict

import numpy as np

from .annotation.germline import GermlineHit
from .annotation.output import _REGION_DEFS, extract_regions
from .annotation.vhh_score import compute_vhh_prob
from .numbering.compact import _CompactNumbering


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
    v_cdr3_residues: int  # residues of V germline that extend into CDR3 (K/L only)
    j_cdr3_residues: int  # residues of J germline that begin in CDR3 (K/L only)
    d_region_seq: str
    d2_region_seq: str
    c_region_seq: str

    # IgBLAST pipeline — populated when routed through igblastp/igblastn.
    # Underscore-prefixed to signal "internal cache for convenience properties";
    # documented here so type checkers can see the shape.
    _igblast_regions: dict[str, str]
    _igblast_junction_aa: str | None
    _igblast_contains_x: bool
    _igblast_productive: bool
    _igblast_complete_vdj: bool | None
    _igblast_v_germline_start: int | None
    _igblast_v_germline_end: int | None
    _igblast_j_germline_start: int | None
    _igblast_j_germline_end: int | None


@dataclass
class DomainResult:
    """Numbering and metadata for a single antibody variable domain.

    ``bitscore`` and ``evalue`` semantics depend on the numbering backend:

    - ``--backend hmmer`` (default): pyhmmer per-domain bitscore (log2
      likelihood ratio vs the null model) and per-domain independent
      e-value.
    - ``--backend nw``: NW log2-odds alignment score against the winning
      germline profile. Runs ~18 bits higher than HMMER bit-scores for
      on-target hits, so ``--score-threshold`` uses a different default
      per backend (98 for nw, 80 for hmmer). There is no null model, so
      ``evalue`` is NaN.
    - ``--backend igblastp`` / ``--backend igblastn``: BLAST bitscore / e-value from the
      V-gene tabular hit are surfaced upstream; the aggregate values on this
      record are placeholders (0.0), not filter-safe.
    """

    numbering: Any  # list[tuple[tuple[int, str], str]] or _CompactNumbering
    start: int | None  # 0-based start index in query sequence (inclusive)
    end: int | None  # 0-based end index in query sequence (inclusive)
    chain_type: str  # H, K, L, A, B, G, D
    species: str  # e.g. Homo_sapiens
    scheme: str  # imgt, chothia, kabat, etc.
    evalue: float
    bitscore: float
    top_score: float
    germlines: GermlinesDict = field(default_factory=dict)  # type: ignore[assignment]
    _cached_regions: dict[str, str] | None = field(default=None, init=False, repr=False, compare=False)
    _cached_real_pos: Any = field(default=None, init=False, repr=False, compare=False)

    def _real_positions(self) -> Any:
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
                rp = n.pos[aa != 45].astype(np.int64)   # 45 == ord('-')
            else:
                rp = np.array([pos for (pos, _), aa in n if aa != "-"], dtype=np.int64)
            self._cached_real_pos = rp
        return rp

    def _regions(self) -> dict[str, str]:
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

    # ── Germline call accessors ───────────────────────────────────────────
    # Germline assignment is per-domain data, so these read this domain's own
    # `germlines`. SequenceResult carries the same names and delegates them to
    # domains[0]; on a multi-domain construct (scFv, bispecific) go through
    # `.domains[i]` to reach anything but the first.
    def _hit(self, key: str) -> Any:
        """The GermlineHit stored under *key*, or None when unassigned."""
        return self.germlines.get(key)

    @property
    def v_call(self) -> str | None:
        h = self._hit("v_gene")
        return h.call if h else None

    @property
    def v_call_identity(self) -> float | None:
        h = self._hit("v_gene")
        return h.identity if h else None

    @property
    def v_call_species(self) -> str | None:
        h = self._hit("v_gene")
        return h.species if h else None

    @property
    def j_call(self) -> str | None:
        h = self._hit("j_gene")
        return h.call if h else None

    @property
    def j_call_identity(self) -> float | None:
        h = self._hit("j_gene")
        return h.identity if h else None

    @property
    def j_call_species(self) -> str | None:
        h = self._hit("j_gene")
        return h.species if h else None

    @property
    def d_call(self) -> str | None:
        h = self._hit("d_gene")
        return h.call if h else None

    @property
    def d_call_identity(self) -> float | None:
        h = self._hit("d_gene")
        return h.identity if h else None

    @property
    def d_call_species(self) -> str | None:
        h = self._hit("d_gene")
        return h.species if h else None

    @property
    def d2_call(self) -> str | None:
        h = self._hit("d2_gene")
        return h.call if h else None

    @property
    def d2_call_identity(self) -> float | None:
        h = self._hit("d2_gene")
        return h.identity if h else None

    @property
    def d2_call_species(self) -> str | None:
        h = self._hit("d2_gene")
        return h.species if h else None

    @property
    def c_call(self) -> str | None:
        h = self._hit("c_gene")
        return h.call if h else None

    @property
    def c_call_identity(self) -> float | None:
        h = self._hit("c_gene")
        return h.identity if h else None

    @property
    def c_call_species(self) -> str | None:
        h = self._hit("c_gene")
        return h.species if h else None

    @property
    def v_aa_mismatch(self) -> int | None:
        return self.germlines.get("v_aa_mismatch")

    @property
    def j_aa_mismatch(self) -> int | None:
        return self.germlines.get("j_aa_mismatch")

    @property
    def d_aa_mismatch(self) -> int | None:
        return self.germlines.get("d_aa_mismatch")

    @property
    def d2_aa_mismatch(self) -> int | None:
        return self.germlines.get("d2_aa_mismatch")

    @property
    def c_aa_mismatch(self) -> int | None:
        return self.germlines.get("c_aa_mismatch")

    @property
    def d_frame(self) -> int | None:
        return self.germlines.get("d_frame")

    @property
    def d2_frame(self) -> int | None:
        return self.germlines.get("d2_frame")

    @property
    def v_region(self) -> str | None:
        """Sequence of the V-gene region, gaps excluded.

        Heavy chains: FWR1+CDR1+FWR2+CDR2+FWR3.
        Light chains: FWR1+CDR1+FWR2+CDR2+FWR3 + the V-germline CDR3 tail
        (IMGT positions 105-108, derived from the assigned V germline).
        """
        r = self._regions()
        if not r:
            return None
        v = r["fwr1"] + r["cdr1"] + r["fwr2"] + r["cdr2"] + r["fwr3"]
        if self.chain_type in ("K", "L") and self.germlines:
            n = self.germlines.get("v_cdr3_residues", 0)
            if isinstance(n, int) and n:
                v += r["cdr3"][:n]
        return v

    @property
    def j_region(self) -> str | None:
        """Sequence of the J-gene region, gaps excluded.

        Heavy chains: FWR4.
        Light chains: the J-germline CDR3 head (IMGT positions 109-117,
        derived from the assigned J germline) + FWR4.
        """
        r = self._regions()
        if not r:
            return None
        if self.chain_type in ("K", "L") and self.germlines:
            n = self.germlines.get("j_cdr3_residues", 0)
            if isinstance(n, int) and n:
                cdr3 = r["cdr3"]
                return cdr3[max(0, len(cdr3) - n):] + r["fwr4"]
        return r["fwr4"]

    def _region_aa(self, label: str) -> str | None:
        r = self._regions()
        return r[label] if r else None

    @property
    def fwr1_aa(self) -> str | None:
        return self._region_aa("fwr1")

    @property
    def cdr1_aa(self) -> str | None:
        return self._region_aa("cdr1")

    @property
    def fwr2_aa(self) -> str | None:
        return self._region_aa("fwr2")

    @property
    def cdr2_aa(self) -> str | None:
        return self._region_aa("cdr2")

    @property
    def fwr3_aa(self) -> str | None:
        return self._region_aa("fwr3")

    @property
    def cdr3_aa(self) -> str | None:
        return self._region_aa("cdr3")

    @property
    def fwr4_aa(self) -> str | None:
        return self._region_aa("fwr4")

    @property
    def d_region(self) -> str | None:
        """The CDR3 window that best matched the assigned D germline, or None."""
        if not self.germlines:
            return None
        seq = self.germlines.get("d_region_seq")
        return seq if seq else None

    @property
    def c_region(self) -> str | None:
        """The post-J tail prefix used when scoring the assigned C germline, or None."""
        if not self.germlines:
            return None
        seq = self.germlines.get("c_region_seq")
        return seq if seq else None

    @property
    def junction_aa(self) -> str | None:
        if "_igblast_junction_aa" in self.germlines:
            return self.germlines["_igblast_junction_aa"] or None
        r = self._regions()
        if not r:
            return None
        fwr3, cdr3, fwr4 = r["fwr3"], r["cdr3"], r["fwr4"]
        anchor_n = fwr3[-1] if fwr3 else ""
        anchor_c = fwr4[0] if fwr4 else ""
        return anchor_n + cdr3 + anchor_c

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
        """True if the numbered domain contains a stop codon (*)."""
        n = self.numbering
        if isinstance(n, _CompactNumbering):
            return b"*" in n.aa
        return any(aa == "*" for _, aa in n)

    @property
    def productive(self) -> bool:
        """True if the numbered domain contains no stop codon (*)."""
        if "_igblast_productive" in self.germlines:
            return bool(self.germlines["_igblast_productive"])
        n = self.numbering
        if isinstance(n, _CompactNumbering):
            return b"*" not in n.aa
        return not any(aa == "*" for _, aa in n)

    def _region_def(self) -> dict[str, Any] | None:
        key = self.scheme if self.scheme in ("imgt", "aho") else f"{self.scheme}_{'H' if self.chain_type == 'H' else 'L'}"
        return _REGION_DEFS.get(key)

    @property
    def complete_vdj(self) -> bool | None:
        """True if the sequence starts at FWR1 and has at least one FWR4 residue."""
        if "_igblast_complete_vdj" in self.germlines:
            v = self.germlines["_igblast_complete_vdj"]
            return None if v is None else bool(v)
        rd = self._region_def()
        if rd is None:
            return None
        fwr1_start = rd["fwr1"][0]
        fwr4_start, fwr4_end = rd["fwr4"]
        rp = self._real_positions()
        if rp.size == 0:
            return None
        if int(rp[0]) > fwr1_start:
            return False
        return bool(((rp >= fwr4_start) & (rp <= fwr4_end)).any())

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
          - ``none``: last numbered position at or past the FWR4 end position.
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
        fwr4_start, fwr4_end = rd["fwr4"]
        rp = self._real_positions()
        if rp.size == 0:
            return None
        last_pos = int(rp[-1])
        if last_pos >= fwr4_end:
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
    def vhh_prob(self) -> float | None:
        """Calibrated VHH probability from the FR2 hallmark tetrad.

        Returns a value in [0, 1] where 1 = perfect VHH tetrad (F/E/R/G at
        IMGT 42/49/50/52) and 0 = perfect classical VH tetrad (V/G/L/W).
        Scored with BLOSUM62 against both references and normalized per position,
        so a single unusual residue can't dominate the four-position average.
        Only defined for heavy chains in IMGT/Kabat/Chothia/Martin schemes;
        returns None otherwise or when any hallmark position is missing.
        """
        return compute_vhh_prob(self.numbering, self.scheme, self.chain_type)

    @property
    def v_germline_start(self) -> int | None:
        """First position covered in the V region, or None if absent.

        In HMM/NW mode: IMGT position. In igblast mode: 1-based ungapped germline position.
        """
        if "_igblast_v_germline_start" in self.germlines:
            v: int | None = self.germlines["_igblast_v_germline_start"]
            return v
        rd = self._region_def()
        if rd is None:
            return None
        v_end = rd["fwr3"][1]
        rp = self._real_positions()
        covered = rp[rp <= v_end]
        return int(covered.min()) if covered.size else None

    @property
    def v_germline_end(self) -> int | None:
        """Last position covered in the V region, or None if absent."""
        if "_igblast_v_germline_end" in self.germlines:
            v: int | None = self.germlines["_igblast_v_germline_end"]
            return v
        rd = self._region_def()
        if rd is None:
            return None
        v_end = rd["fwr3"][1]
        rp = self._real_positions()
        covered = rp[rp <= v_end]
        return int(covered.max()) if covered.size else None

    @property
    def j_germline_start(self) -> int | None:
        """First position covered in the J region, or None if absent."""
        if "_igblast_j_germline_start" in self.germlines:
            v: int | None = self.germlines["_igblast_j_germline_start"]
            return v
        rd = self._region_def()
        if rd is None:
            return None
        j_start = rd["fwr4"][0]
        rp = self._real_positions()
        covered = rp[rp >= j_start]
        return int(covered.min()) if covered.size else None

    @property
    def j_germline_end(self) -> int | None:
        """Last position covered in the J region, or None if absent."""
        if "_igblast_j_germline_end" in self.germlines:
            v: int | None = self.germlines["_igblast_j_germline_end"]
            return v
        rd = self._region_def()
        if rd is None:
            return None
        j_start = rd["fwr4"][0]
        rp = self._real_positions()
        covered = rp[rp >= j_start]
        return int(covered.max()) if covered.size else None


@dataclass
class SequenceResult:
    """All numbering results for a single input sequence."""

    sequence: str
    domains: list[DomainResult]  # empty when the sequence was not numbered
    top_score: float  # best HMMER bitscore seen (even when below threshold)
    hit_table: list[dict[str, Any]]  # one entry per HMMER hit above threshold

    def _domain0(self) -> "DomainResult | None":
        if len(self.domains) > 1:
            import warnings
            # Warnings dedupe on (module, lineno) by default, so users see this once
            # per process rather than once per multi-domain SequenceResult.
            warnings.warn(
                "SequenceResult has multiple domains; convenience property returns domains[0]. "
                "Iterate .domains for full coverage.",
                UserWarning,
                stacklevel=3,
            )
        return self.domains[0] if self.domains else None

    @property
    def numbering(self) -> list[tuple[tuple[int, str], str]] | None:
        d = self._domain0()
        return d.numbering if d else None

    @property
    def chain_type(self) -> str | None:
        d = self._domain0()
        return d.chain_type if d else None

    @property
    def species(self) -> str | None:
        d = self._domain0()
        return d.species if d else None

    @property
    def scheme(self) -> str | None:
        d = self._domain0()
        return d.scheme if d else None

    @property
    def start(self) -> int | None:
        d = self._domain0()
        return d.start if d else None

    @property
    def end(self) -> int | None:
        d = self._domain0()
        return d.end if d else None

    @property
    def evalue(self) -> float | None:
        d = self._domain0()
        return d.evalue if d else None

    @property
    def bitscore(self) -> float | None:
        d = self._domain0()
        return d.bitscore if d else None

    @property
    def v_call(self) -> str | None:
        d = self._domain0()
        return d.v_call if d else None

    @property
    def v_call_identity(self) -> float | None:
        d = self._domain0()
        return d.v_call_identity if d else None

    @property
    def v_call_species(self) -> str | None:
        d = self._domain0()
        return d.v_call_species if d else None

    @property
    def j_call(self) -> str | None:
        d = self._domain0()
        return d.j_call if d else None

    @property
    def j_call_identity(self) -> float | None:
        d = self._domain0()
        return d.j_call_identity if d else None

    @property
    def j_call_species(self) -> str | None:
        d = self._domain0()
        return d.j_call_species if d else None

    @property
    def d_call(self) -> str | None:
        d = self._domain0()
        return d.d_call if d else None

    @property
    def d_call_identity(self) -> float | None:
        d = self._domain0()
        return d.d_call_identity if d else None

    @property
    def d_call_species(self) -> str | None:
        d = self._domain0()
        return d.d_call_species if d else None

    @property
    def d2_call(self) -> str | None:
        d = self._domain0()
        return d.d2_call if d else None

    @property
    def d2_call_identity(self) -> float | None:
        d = self._domain0()
        return d.d2_call_identity if d else None

    @property
    def d2_call_species(self) -> str | None:
        d = self._domain0()
        return d.d2_call_species if d else None

    @property
    def c_call(self) -> str | None:
        d = self._domain0()
        return d.c_call if d else None

    @property
    def c_call_identity(self) -> float | None:
        d = self._domain0()
        return d.c_call_identity if d else None

    @property
    def c_call_species(self) -> str | None:
        d = self._domain0()
        return d.c_call_species if d else None

    @property
    def v_aa_mismatch(self) -> int | None:
        d = self._domain0()
        return d.v_aa_mismatch if d else None

    @property
    def j_aa_mismatch(self) -> int | None:
        d = self._domain0()
        return d.j_aa_mismatch if d else None

    @property
    def d_aa_mismatch(self) -> int | None:
        d = self._domain0()
        return d.d_aa_mismatch if d else None

    @property
    def d2_aa_mismatch(self) -> int | None:
        d = self._domain0()
        return d.d2_aa_mismatch if d else None

    @property
    def c_aa_mismatch(self) -> int | None:
        d = self._domain0()
        return d.c_aa_mismatch if d else None

    @property
    def d_frame(self) -> int | None:
        d = self._domain0()
        return d.d_frame if d else None

    @property
    def d2_frame(self) -> int | None:
        d = self._domain0()
        return d.d2_frame if d else None

    @property
    def v_region(self) -> str | None:
        d = self._domain0()
        return d.v_region if d else None

    @property
    def j_region(self) -> str | None:
        d = self._domain0()
        return d.j_region if d else None

    @property
    def d_region(self) -> str | None:
        d = self._domain0()
        return d.d_region if d else None

    @property
    def c_region(self) -> str | None:
        d = self._domain0()
        return d.c_region if d else None

    @property
    def fwr1_aa(self) -> str | None:
        d = self._domain0()
        return d.fwr1_aa if d else None

    @property
    def cdr1_aa(self) -> str | None:
        d = self._domain0()
        return d.cdr1_aa if d else None

    @property
    def fwr2_aa(self) -> str | None:
        d = self._domain0()
        return d.fwr2_aa if d else None

    @property
    def cdr2_aa(self) -> str | None:
        d = self._domain0()
        return d.cdr2_aa if d else None

    @property
    def fwr3_aa(self) -> str | None:
        d = self._domain0()
        return d.fwr3_aa if d else None

    @property
    def cdr3_aa(self) -> str | None:
        d = self._domain0()
        return d.cdr3_aa if d else None

    @property
    def fwr4_aa(self) -> str | None:
        d = self._domain0()
        return d.fwr4_aa if d else None

    @property
    def junction_aa(self) -> str | None:
        d = self._domain0()
        return d.junction_aa if d else None

    @property
    def contains_x(self) -> bool | None:
        d = self._domain0()
        return d.contains_x if d else None

    @property
    def productive(self) -> bool | None:
        d = self._domain0()
        return d.productive if d else None

    @property
    def complete_vdj(self) -> bool | None:
        d = self._domain0()
        return d.complete_vdj if d else None

    @property
    def truncation_nterm(self) -> str | None:
        d = self._domain0()
        return d.truncation_nterm if d else None

    @property
    def truncation_cterm(self) -> str | None:
        d = self._domain0()
        return d.truncation_cterm if d else None

    @property
    def vhh_prob(self) -> float | None:
        d = self._domain0()
        return d.vhh_prob if d else None

    @property
    def v_germline_start(self) -> int | None:
        d = self._domain0()
        return d.v_germline_start if d else None

    @property
    def v_germline_end(self) -> int | None:
        d = self._domain0()
        return d.v_germline_end if d else None

    @property
    def j_germline_start(self) -> int | None:
        d = self._domain0()
        return d.j_germline_start if d else None

    @property
    def j_germline_end(self) -> int | None:
        d = self._domain0()
        return d.j_germline_end if d else None


class GracerResults:
    """List-like container of SequenceResult objects returned by :func:`gracer.number`."""

    def __init__(
        self,
        results: "list[SequenceResult]",
        sequence_ids: "list[str] | None" = None,
    ) -> None:
        self._results = results
        self._sequence_ids = sequence_ids

    def __iter__(self) -> "Iterator[SequenceResult]":
        return iter(self._results)

    def __len__(self) -> int:
        return len(self._results)

    def __getitem__(self, index: "int | slice") -> "SequenceResult | list[SequenceResult]":
        return self._results[index]

    def __repr__(self) -> str:
        return f"GracerResults({len(self._results)} sequences)"

    def to_pandas(
        self,
        seq_ids: "list[str] | None" = None,
        annotate_regions: bool = False,
    ) -> object:
        """Convert results to a pandas DataFrame. See :func:`gracer.to_dataframe` for column docs.

        When ``seq_ids`` is omitted, uses IDs captured from the input source
        (FASTA description / tabular ``sequence_id`` column) if
        :func:`gracer.number` was called with a path — otherwise defaults to
        0-based row indices.

        ``annotate_regions=True`` appends per-region ``fwr1_aa`` … ``fwr4_aa``
        columns to the output.
        """
        from .annotation.output import to_dataframe
        ids = seq_ids if seq_ids is not None else self._sequence_ids
        return to_dataframe(self._results, seq_ids=ids, annotate_regions=annotate_regions)
