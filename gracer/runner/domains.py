"""Phase 2: turn backend alignments into numbered, germline-annotated
domains. Consumes state vectors and does not know which backend made them.
"""

import logging
import time
from typing import Any, Iterable

import numpy as np

from ..annotation.germline import (
    _batch_germline_assignment,
    _DomainSpec,
    _ensure_loaded,
    all_species,
    j_cdr3_end_motifs,
    v_layout_alleles,
)
from ..exceptions import SchemeError
from ..loci import ALL_CHAINS, IG_CHAINS, TCR_CHAINS, VNAR_SPECIES_LABELS
from ..models import DomainResult, SequenceResult
from ..numbering import INSERT, MATCH, StateVector
from ..numbering.cdr3_tail import cdr3_from_short_fwr4, extend_cdr3_to_j_motif
from ..numbering.compact import _CompactNumbering
from ..numbering.germline_layout import transfer_layout
from ..numbering.schemes import SCHEMES, Scheme, number, number_batch
from ..output.regions import CDR_DEFINITIONS, SCHEME_CDR_DEFINITION, extract_regions

_Numbering = list[tuple[tuple[int, str], str]]

valid_schemes = frozenset(SCHEMES)

# Shark IgNAR/VNAR heavy-chain-only domains have a non-canonical framework
# (deleted CDR2, extra type-1 CDR1–CDR3 disulfide, shorter FR). The Chothia,
# Kabat, Martin, and AHo schemes all assume a conventional V-Ig CDR1/CDR2/CDR3
# framework and produce meaningless positions when applied to VNAR. IMGT's
# gapped position system tolerates the shorter framework enough to give a
# useful (though still approximate) numbering, so we hard-fail non-IMGT
# schemes for shark-species hits rather than emit misleading output.
_VNAR_SPECIES_LABELS = VNAR_SPECIES_LABELS


def _validate_scheme(scheme: str) -> str:
    """*scheme* lower-cased, or SchemeError if gracer does not implement it."""
    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    return scheme


def _scheme_table(scheme: str, chain_type: str | None) -> Scheme:
    """The table that numbers ``chain_type`` under ``scheme``."""
    table = SCHEMES.get(scheme.lower(), {}).get(chain_type or "")
    if table is None:
        raise SchemeError(f"Unimplemented numbering scheme {scheme!r} for chain {chain_type!r}")
    return table


def _number_sequence_from_alignment(
    state_vector: StateVector,
    sequence: str,
    scheme: str = "imgt",
    chain_type: str | None = None,
) -> tuple[_Numbering, int | None, int | None]:
    """Number one aligned domain under ``scheme``.

    ``state_vector`` is the backend's IMGT state path (CDR3 not yet
    renumbered). ``chain_type`` selects the scheme's table for that chain
    class.

    Returns ``(numbering, start, end)``: the ``((position, insertion), aa)``
    pairs, and the 0-based inclusive start and end of the numbered stretch in
    ``sequence``.
    """
    return number(state_vector, sequence, _scheme_table(scheme, chain_type))


# Every chain type gracer can number. Public entry points default `restrict`
# to None ("unspecified") and resolve it through _resolve_restrict, which picks
# this or the IG subset depending on the scheme.
_DEFAULT_ALLOW = frozenset(ALL_CHAINS)

# Schemes whose position definitions cover TCR as well as immunoglobulin.
_TCR_CAPABLE_SCHEMES = frozenset(s for s, tables in SCHEMES.items() if TCR_CHAINS <= tables.keys())


def available_species() -> list[str]:
    """Species present in the loaded germline database, loading it if needed.

    The CLI validates ``--restrict-species`` against this before starting work;
    exposing it publicly saves callers reaching for the private loader that
    populates ``all_species``.
    """
    _ensure_loaded()
    return list(all_species)


def scheme_supports_species(scheme: str, species: str) -> bool:
    """Whether ``scheme`` can number domains from ``species``.

    Only shark VNAR is restricted, to IMGT: it has a deleted CDR2 and a
    non-canonical framework, so Chothia/Kabat/Martin/AHo positions are
    undefined for it and :func:`number` hard-fails on such a hit. Callers that
    know the species up front (the CLI does, from --restrict-species) can
    check first and give a better error than a mid-run exception.
    """
    return species not in _VNAR_SPECIES_LABELS or scheme.lower() == "imgt"


def _as_chain_set(restrict: Iterable[str] | None) -> frozenset[str] | None:
    """``restrict`` as given by a caller — any array-like of chain letters
    (list, tuple, set, numpy array, pandas Series) — as a frozenset.

    Everything past the public entry points does set algebra on it
    (``restrict & IG_CHAINS``), which a list does not support. A bare string
    is rejected rather than read letter by letter: ``"heavy"`` would silently
    become {h, e, a, v, y} and match nothing.
    """
    if restrict is None:
        return None
    if isinstance(restrict, (str, bytes)):
        raise TypeError(
            f"restrict must be a collection of chain types such as ['H', 'K'], "
            f"not a string ({restrict!r})"
        )
    return frozenset(restrict)


def _resolve_restrict(restrict: Iterable[str] | None, scheme: str) -> frozenset[str]:
    """Pick the chain types to accept when the caller did not say.

    ``None`` means unspecified, and narrows to immunoglobulin under a scheme
    that cannot number TCR chains.

    Chothia, Kabat and Martin define positions for IG only, so a TCR domain has
    nowhere to go under them. Left at the full default, such a domain used to
    reach the scheme dispatch and raise SchemeError, failing the whole run
    because of one off-target hit. Skipping those chains matches what the CLI
    has always done and treats the scheme choice as the statement of intent it
    is. An explicit ``restrict`` is always honoured — asking for a TCR chain
    under Chothia still raises, which is the right answer for a direct request.
    """
    chains = _as_chain_set(restrict)
    if chains is not None:
        return chains
    return _DEFAULT_ALLOW if scheme.lower() in _TCR_CAPABLE_SCHEMES else IG_CHAINS


def _validate_cdr_definition(cdr_definition: str | None, scheme: str) -> str | None:
    """*cdr_definition* lower-cased, or None when it is unset or is the
    scheme's own definition (so the run numbers once, as without it).
    SchemeError if gracer does not implement it."""
    if cdr_definition is None:
        return None
    definition = cdr_definition.lower()
    if definition not in CDR_DEFINITIONS:
        raise SchemeError(
            f"Unrecognised CDR definition: {cdr_definition!r}. "
            f"Choose from: {', '.join(sorted(CDR_DEFINITIONS))}"
        )
    if SCHEME_CDR_DEFINITION.get(scheme.lower()) == definition:
        return None
    return definition


def _restrict_for_definition(
    chains: frozenset[str],
    restrict: Iterable[str] | None,
    cdr_definition: str | None,
) -> frozenset[str]:
    """``chains`` (the scheme's resolved restrict) narrowed to the chains
    ``cdr_definition`` can delimit.

    Only IMGT defines TCR CDRs; the others are antibody definitions, North
    included although it is stated in IMGT numbering. As with an IG-only
    scheme, an unspecified ``restrict`` drops TCR chains and an explicit TCR
    request raises.
    """
    if cdr_definition in (None, "imgt"):
        return chains
    if restrict is not None and chains - IG_CHAINS:
        raise SchemeError(
            f"TCR chains have only IMGT CDRs; the {cdr_definition!r} CDR definition "
            "covers antibody chains only."
        )
    return chains & IG_CHAINS


def _imgt_state_vector(numbering: Any, start: int | None, _end: int | None) -> StateVector | None:
    """A domain's IMGT numbering as a state vector: each numbered residue
    matched to its position's state, insertion codes as insertions. None when
    IMGT could not number the domain.

    Germline scoring compares residues state by state with IMGT-gapped
    germlines. The backend's own state path is not canonical inside the CDRs:
    two species' HMMs can place the same CDR3 residues on different states
    (the alpaca HMM leaving a human V's ``AR`` at 105 and 107, the human HMM at
    105 and 106) and the numbering hides it, since IMGT renumbers each CDR from
    its length. Scoring the raw path made V and J calls depend on which
    species' HMM won the alignment. The numbered residues run contiguously
    from ``start``, so their sequence indices follow from it.
    """
    if not numbering or start is None or not isinstance(numbering, _CompactNumbering):
        return None
    aa = np.frombuffer(numbering.aa, dtype=np.uint8)
    real = aa != 45  # ord("-")
    ins = np.frombuffer(numbering.ins, dtype=np.uint8)
    if len(ins) != len(aa):  # two-byte insertion codes: the first byte decides
        ins = ins[::2]
    pos = numbering.pos[real].astype(np.int32)
    kind = np.where(ins[real] == 32, MATCH, INSERT).astype(np.int32)  # 32 == ord(" ")
    return StateVector(pos, kind, start + np.arange(pos.size, dtype=np.int32))


def _imgt_vj_region_lengths(germlines: Any, sv: StateVector) -> None:
    """Record ``v_region_len`` / ``j_region_len`` for a domain with
    a V / J call: its residues through the V germline's CDR3 share, and from
    the J germline's share on, counted on the IMGT states of ``sv``.
    v_region, d_region and j_region read these, so the split holds under any
    CDR definition."""
    state = sv.state[sv.si >= 0]
    n_cdr3 = int(((state >= 105) & (state <= 117)).sum())
    if germlines.get("v_gene") is not None:
        n_v = germlines.get("v_cdr3_residues", 0)
        germlines["v_region_len"] = int((state <= 104).sum()) + min(n_v, n_cdr3)
    if germlines.get("j_gene") is not None:
        n_j = germlines.get("j_cdr3_residues", 0)
        germlines["j_region_len"] = int((state >= 118).sum()) + min(n_j, n_cdr3)


def _relabel_mutations(germlines: Any, spec: _DomainSpec, domain: DomainResult) -> None:
    """Rewrite the IMGT positions of a domain's ``*_mutations`` lists in its
    own numbering: the germline comparison runs on IMGT states, the output is
    in the domain's scheme. A state maps to a residue through the germline
    input's state vector, the residue to its label through the numbering."""
    state, kind, index = spec.state_vector.data
    # The later residue wins a state matched twice, as in _build_state_matrix.
    residue_at = {int(st): int(i) for st, k, i in zip(state, kind, index) if k == MATCH and i >= 0}
    label_of: dict[int, str] = {}
    i = domain.start or 0
    for (pos, code), aa in domain.numbering:
        if aa != "-":
            label_of[i] = f"{pos}{code.strip()}"
            i += 1

    def label(imgt: str) -> str:
        return label_of[residue_at[int(imgt)]]

    for seg in ("v", "j"):
        muts = germlines.get(f"{seg}_mutations")
        if muts is not None:
            germlines[f"{seg}_mutations"] = [(label(p), g, q) for p, g, q in muts]
            germlines[f"{seg}_mutations_ambiguous"] = [
                label(p) for p in germlines[f"{seg}_mutations_ambiguous"]
            ]


def _apply_germline_layouts(
    todo: list[tuple[int, StateVector, str, str, dict[str, Any], float]],
    numbered: list[tuple[Any, int | None, int | None]],
    tables: list[Scheme],
    species: list[str] | None,
) -> None:
    """Re-lay, in place, the V region of every domain its V allele's IMGT
    gapping numbers better (numbering.germline_layout), and renumber those
    domains. Every domain is V-called, so numbering does not depend on
    ``assign_germline``; most are settled in numpy (v_layout_alleles)."""
    check = [
        k
        for k, (t, (numbering, _, _)) in enumerate(zip(todo, numbered))
        if numbering and t[4]["species"] not in _VNAR_SPECIES_LABELS
    ]
    if not check:
        return

    # The V call scores the IMGT numbering, as germline assignment does.
    imgt_tables = [_scheme_table("imgt", todo[k][3]) for k in check]
    renumber = [i for i, k in enumerate(check) if tables[k] is not imgt_tables[i]]
    imgt = [numbered[k] for k in check]
    if renumber:
        again = number_batch(
            [todo[check[i]][1] for i in renumber],
            [todo[check[i]][2] for i in renumber],
            [imgt_tables[i] for i in renumber],
        )
        for i, r in zip(renumber, again):
            imgt[i] = r
    called: list[tuple[int, StateVector]] = []
    for k, n in zip(check, imgt):
        imgt_sv = _imgt_state_vector(*n)
        if imgt_sv is not None:
            called.append((k, imgt_sv))
    # The state matrix the V call reads has no insertion codes, and no
    # residues the alignment left out, so those domains are checked anyway.
    force = [
        bool(numbered[k][1]) or bool(((sv.kind == INSERT) & (sv.state <= 104)).any())
        for k, sv in called
    ]
    alleles = v_layout_alleles(
        [_DomainSpec(sv, todo[k][2], todo[k][3], "", "") for k, sv in called], force, species
    )

    changed = []
    for (k, imgt_sv), rows in zip(called, alleles):
        if rows is None:
            continue
        r_idx, sv, seq, ct, details, top_score = todo[k]
        # A domain may not claim residues of the domain before it on the read.
        prev_end = numbered[k - 1][2] if k and todo[k - 1][0] == r_idx else None
        first_free = prev_end + 1 if prev_end is not None else 0
        relaid = transfer_layout(imgt_sv, sv, seq, rows, first_free)
        if relaid is not None:
            todo[k] = (r_idx, relaid, seq, ct, details, top_score)
            changed.append(k)
    if changed:
        for k, r in zip(
            changed,
            number_batch(
                [todo[k][1] for k in changed],
                [todo[k][2] for k in changed],
                [tables[k] for k in changed],
            ),
        ):
            numbered[k] = r


def number_sequences_from_alignment(
    sequences: list[tuple[str, str]],
    alignments: list[Any],
    scheme: str = "imgt",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    fill_fwr1: bool = False,
    cdr_definition: str | None = None,
    mutations: bool = False,
) -> list[SequenceResult]:
    """
    Apply a numbering scheme to sequences already aligned by run_hmmer.
    Returns list[SequenceResult].

    ``assign_d_gene``, ``assign_c_gene``, ``fill_fwr1`` and ``mutations``
    imply ``assign_germline``: D and C calls are scored against the species of
    the winning V gene, and the FWR1 fill and the mutation lists are read from
    the V and J calls, so they need V/J assignment to run first.

    ``cdr_definition`` (validated, and None when it is the scheme's own; see
    :func:`_validate_cdr_definition`) numbers each domain a second time under
    the definition's native scheme and reads the regions from that.
    """
    assign_germline = assign_germline or assign_d_gene or assign_c_gene or fill_fwr1 or mutations
    native_scheme, region_prefix = (
        CDR_DEFINITIONS[cdr_definition] if cdr_definition is not None else (scheme, scheme)
    )
    # Every domain to number, in input order, numbered as one batch below:
    # (result index, state vector, sequence, chain type, details, top score).
    todo: list[tuple[int, StateVector, str, str, dict[str, Any], float]] = []
    for r_idx, ((name, seq), (_hits, state_vectors, details_list, top_score)) in enumerate(
        zip(sequences, alignments)
    ):
        for d_idx, (state_vector, details) in enumerate(zip(state_vectors, details_list)):
            details["scheme"] = scheme
            if not len(state_vector) or details["chain_type"] not in restrict:
                continue
            if not scheme_supports_species(scheme, details.get("species")):
                raise SchemeError(
                    f"Shark VNAR domain (top HMM hit: "
                    f"{details['species']!r}) can only be numbered with the "
                    f"IMGT scheme; requested {scheme!r}. VNAR has a deleted "
                    "CDR2 and non-canonical framework, so Chothia/Kabat/"
                    "Martin/AHo positions are undefined for it. Re-run with "
                    "-s imgt, or filter shark sequences out of the input."
                )
            if cdr_definition not in (None, "imgt") and details["species"] in _VNAR_SPECIES_LABELS:
                raise SchemeError(
                    f"Shark VNAR domain (top HMM hit: {details['species']!r}) "
                    f"has only IMGT CDRs; requested the {cdr_definition!r} CDR "
                    "definition. VNAR has a deleted CDR2 and non-canonical "
                    "framework, so the antibody definitions are undefined for "
                    "it. Drop --cdr-definition, or filter shark sequences out "
                    "of the input."
                )
            ct = details["chain_type"]
            # Heavy reads that stop inside CDR3 (no FWR4 to anchor on, or
            # only a CDR3 Trp taken as 118) get their CDR3 tail back up to
            # the J motif; see cdr3_tail. Only the last domain owns the
            # read's tail.
            if (
                ct == "H"
                and d_idx == len(state_vectors) - 1
                and details["species"] not in _VNAR_SPECIES_LABELS
            ):
                motifs = j_cdr3_end_motifs(ct, details["species"])
                extended = extend_cdr3_to_j_motif(state_vector, seq, motifs)
                if extended is None:
                    extended = cdr3_from_short_fwr4(state_vector, seq, motifs)
                if extended is not None:
                    state_vector = extended
            todo.append((r_idx, state_vector, seq, ct, details, top_score))

    tables = [_scheme_table(scheme, t[3]) for t in todo]
    numbered = number_batch([t[1] for t in todo], [t[2] for t in todo], tables)
    _apply_germline_layouts(todo, numbered, tables, species)

    def numbered_under(other: str) -> list[tuple[Any, int | None, int | None]]:
        """Each domain numbered under ``other``: the output numbering itself
        where the tables coincide, else one more batch pass."""
        other_tables = [_scheme_table(other, t[3]) for t in todo]
        out = list(numbered)
        renumber = [i for i, (a, b) in enumerate(zip(tables, other_tables)) if a is not b]
        if renumber:
            renumbered = number_batch(
                [todo[i][1] for i in renumber],
                [todo[i][2] for i in renumber],
                [other_tables[i] for i in renumber],
            )
            for i, r in zip(renumber, renumbered):
                out[i] = r
        return out

    # Under a CDR definition, each domain's numbering in the definition's
    # native scheme (Contact on Chothia, North on IMGT, ...).
    native_numberings = (
        [n for n, _, _ in numbered_under(native_scheme)] if cdr_definition is not None else []
    )
    # Germline scoring reads the IMGT numbering rather than the backend's state
    # path; see _imgt_state_vector.
    imgt_numbered = numbered_under("imgt") if assign_germline else []

    results = [
        SequenceResult(
            sequence=seq,
            domains=[],
            top_score=top_score,
            hit_table=hit_table,
            unnumbered_domains=0,
        )
        for (_name, seq), (hit_table, _svs, _details, top_score) in zip(sequences, alignments)
    ]
    # (result index, domain index, germline input) for each domain to assign.
    pending_germline: list[tuple[int, int, _DomainSpec]] = []
    for k, (
        (r_idx, state_vector, seq, ct, details, top_score),
        (numbering, start, end),
    ) in enumerate(zip(todo, numbered)):
        result = results[r_idx]
        if not numbering:
            # The scheme declined the domain: a CDR needs more insertion
            # codes than it has. Drop it rather than report an empty domain
            # as annotated.
            result.unnumbered_domains += 1
            continue
        result.domains.append(
            DomainResult(
                numbering=numbering,
                start=start,
                end=end,
                chain_type=ct,
                species=details["species"],
                scheme=scheme,
                evalue=details["evalue"],
                bitscore=details["bitscore"],
                top_score=top_score,
                germlines={},
            )
        )
        if assign_germline:
            pending_germline.append(
                (
                    r_idx,
                    len(result.domains) - 1,
                    _DomainSpec(
                        _imgt_state_vector(*imgt_numbered[k]) or state_vector,
                        seq,
                        ct,
                        cdr3_aa=result.domains[-1].cdr3_aa or "",
                        c_tail_aa=seq[end + 1 :] if end is not None else "",
                        sp_hint=details["species"],
                    ),
                )
            )
        # Set after the germline input above, which reads the scheme's CDR3:
        # D calls do not depend on the CDR definition.
        if cdr_definition is not None:
            domain = result.domains[-1]
            domain.cdr_definition = cdr_definition
            native = native_numberings[k]
            domain._definition_regions = (
                extract_regions(native, region_prefix, ct) if native else {}
            )

    # Phase 2: batch germline assignment across all collected domains at once
    if pending_germline:
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(
            [spec for _, _, spec in pending_germline],
            species,
            assign_d_gene,
            assign_c_gene,
            fill_fwr1,
            mutations,
        )
        logging.debug(
            "[timing] Germline assignment (%d domains): %.3fs",
            len(pending_germline),
            time.perf_counter() - _t_germ,
        )
        for (res_idx, dom_idx, spec), germlines in zip(pending_germline, germline_results):
            domain = results[res_idx].domains[dom_idx]
            _imgt_vj_region_lengths(germlines, spec.state_vector)
            if mutations:
                _relabel_mutations(germlines, spec, domain)
            domain.germlines = germlines

    return results
