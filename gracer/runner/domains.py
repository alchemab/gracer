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
    j_locus,
    usual_j_end,
    v_layout_alleles,
)
from ..exceptions import DatabaseError, SchemeError
from ..loci import (
    ALL_CHAINS,
    CHAIN_TYPE_TO_LOCUS,
    IG_CHAINS,
    LOCUS_TO_CHAIN,
    TCR_CHAINS,
    VNAR_SPECIES_LABELS,
)
from ..models import DomainResult, SequenceResult
from ..numbering import INSERT, MATCH, StateVector
from ..numbering.cdr3_tail import cdr3_from_short_fwr4, extend_cdr3_to_j_motif
from ..numbering.compact import _CompactNumbering
from ..numbering.germline_layout import transfer_layout
from ..numbering.schemes import SCHEMES, Scheme, number_batch
from ..output.regions import CDR_DEFINITIONS, SCHEME_CDR_DEFINITION, extract_regions
from ..paths import DB_DIR, INSTALL_MARKER

logger = logging.getLogger(__name__)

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


def scheme_supports_species(scheme: str, species: str, cdr_definition: str | None = None) -> bool:
    """Whether ``scheme`` (and ``cdr_definition``, when given) can number
    domains from ``species``.

    Only shark VNAR is restricted, to IMGT positions and IMGT CDRs: it has a
    deleted CDR2 and a non-canonical framework, so Chothia/Kabat/Martin/AHo
    positions and CDRs are undefined for it, and :func:`number` leaves such a
    hit out (counted in ``unnumbered_domains``). Callers that know the species
    up front (the CLI does, from --restrict-species) can check first rather
    than get an empty result.
    """
    return species not in _VNAR_SPECIES_LABELS or (
        scheme.lower() == "imgt" and (cdr_definition or "imgt").lower() == "imgt"
    )


def _chain_code(item: object) -> str:
    """One ``restrict`` entry as a chain code, matched case-insensitively:
    ``"H"``, ``"h"``, ``"IGH"`` and ``"igh"`` are all ``"H"``. ValueError for
    anything else, so a typo fails the call rather than matching no profile."""
    if isinstance(item, str):
        code = item.strip().upper()
        if code in ALL_CHAINS:
            return code
        if code in LOCUS_TO_CHAIN:
            return LOCUS_TO_CHAIN[code]
    raise ValueError(
        f"Unknown chain type {item!r} in restrict. Use chain codes "
        f"({', '.join(CHAIN_TYPE_TO_LOCUS)}) or AIRR loci ({', '.join(LOCUS_TO_CHAIN)})."
    )


def _as_chain_set(restrict: Iterable[str] | None) -> frozenset[str] | None:
    """``restrict`` as given by a caller — any array-like (list, tuple, set,
    numpy array, pandas Series) of chain codes or AIRR loci, in any case — as
    a frozenset of chain codes.

    Everything past the public entry points does set algebra on it
    (``restrict & IG_CHAINS``), which a list does not support. A bare string
    is rejected rather than read letter by letter: ``"heavy"`` would silently
    become {h, e, a, v, y}.
    """
    if restrict is None:
        return None
    if isinstance(restrict, (str, bytes)):
        raise TypeError(
            f"restrict must be a collection of chain types such as ['H', 'K'], "
            f"not a string ({restrict!r})"
        )
    chains = frozenset(_chain_code(c) for c in restrict)
    if not chains:
        # Every filter treats an empty set as "no filter", so the scan would
        # take every chain and the domain filter would then drop them all.
        raise ValueError("restrict is empty; pass None to accept every chain type")
    return chains


def _species_key(name: str) -> str:
    return " ".join(name.replace("_", " ").split()).lower()


def _canonical_species(species: Iterable[str] | None) -> list[str] | None:
    """``species`` as the database spells it, matched case-insensitively with
    ``_`` read as a space (``"homo_sapiens"`` is ``"Homo sapiens"``). None or
    an empty collection means every species.

    TypeError for a bare string, which the profile filters would read as its
    letters; ValueError for a name the database does not hold, which would
    otherwise remove every profile and number nothing; DatabaseError when no
    database is built.
    """
    if species is None:
        return None
    if isinstance(species, (str, bytes)):
        raise TypeError(
            f"species must be a list of species such as ['Homo sapiens'], "
            f"not a string ({species!r})"
        )
    names = list(species)
    if not names:
        return None
    known = available_species()
    if not known:
        # No species means no database is built: the germline loader
        # returns quietly without database.json. Raise the HMM loader's
        # error (build one, or an install was interrupted) rather than
        # "Unknown species ... The germline database holds: ." over an
        # empty list.
        from ..germline_db.builder.config import (
            interrupted_install_message,
            missing_database_message,
        )

        raise DatabaseError(
            interrupted_install_message(DB_DIR)
            if INSTALL_MARKER.exists()
            else missing_database_message(DB_DIR)
        )
    lookup = {_species_key(s): s for s in known}
    resolved: list[str] = []
    for name in names:
        match = lookup.get(_species_key(name)) if isinstance(name, str) else None
        if match is None:
            raise ValueError(
                f"Unknown species {name!r}. The germline database holds: {', '.join(known)}."
            )
        if match not in resolved:
            resolved.append(match)
    return resolved


def _resolve_restrict(restrict: Iterable[str] | None, scheme: str) -> frozenset[str]:
    """Pick the chain types to accept when the caller did not say.

    ``None`` means unspecified, and narrows to immunoglobulin under a scheme
    that cannot number TCR chains.

    Chothia, Kabat and Martin define positions for IG only, so a TCR domain has
    nowhere to go under them. Left at the full default, such a domain used to
    reach the scheme dispatch and raise SchemeError, failing the whole run
    because of one off-target hit. Skipping those chains matches what the CLI
    has always done and treats the scheme choice as the statement of intent it
    is. An explicit ``restrict`` is honoured, but asking for a TCR chain under
    Chothia raises SchemeError here, as the CLI does, rather than once a TCR
    domain reaches the scheme dispatch after the input has been read.
    """
    chains = _as_chain_set(restrict)
    tcr_capable = scheme.lower() in _TCR_CAPABLE_SCHEMES
    if chains is None:
        return _DEFAULT_ALLOW if tcr_capable else IG_CHAINS
    if chains - IG_CHAINS and not tcr_capable:
        raise SchemeError(
            f"TCR chains can only be numbered with IMGT or AHo schemes, not {scheme!r}."
        )
    return chains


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
    pos = numbering.pos[real]
    data = np.empty((3, pos.size), dtype=np.int32)
    data[0] = pos
    data[1] = np.where(ins[real] == 32, MATCH, INSERT)  # 32 == ord(" ")
    data[2] = np.arange(start, start + pos.size)
    return StateVector.from_data(data)


def _imgt_state_vectors(
    items: list[tuple[Any, int | None, int | None]],
) -> list[StateVector | None]:
    """:func:`_imgt_state_vector` for each ``(numbering, start, end)``, in one
    numpy pass over the concatenated numberings: per domain, the calls cost
    more than the arithmetic. Two-byte insertion codes (never seen in real
    repertoires) take the per-domain path."""
    out: list[StateVector | None] = [None] * len(items)
    batch: list[int] = []
    for k, (numbering, start, _end) in enumerate(items):
        if not numbering or start is None or not isinstance(numbering, _CompactNumbering):
            continue
        if len(numbering.ins) == len(numbering.aa):
            batch.append(k)
        else:
            out[k] = _imgt_state_vector(*items[k])
    if not batch:
        return out
    nums = [items[k][0] for k in batch]
    aa = np.frombuffer(b"".join(n.aa for n in nums), dtype=np.uint8)
    ins = np.frombuffer(b"".join(n.ins for n in nums), dtype=np.uint8)
    real = aa != 45  # ord("-")
    # Each domain's slice of the real residues.
    real_before = np.concatenate([[0], np.cumsum(real)])
    edges = real_before[np.cumsum([0] + [len(n.aa) for n in nums])]
    counts = np.diff(edges)
    starts = np.array([items[k][1] for k in batch], dtype=np.int64)
    data = np.empty((3, int(edges[-1])), dtype=np.int32)
    data[0] = np.concatenate([n.pos for n in nums])[real]
    data[1] = np.where(ins[real] == 32, MATCH, INSERT)  # 32 == ord(" ")
    data[2] = np.arange(data.shape[1]) + np.repeat(starts - edges[:-1], counts)
    for k, a, b in zip(batch, edges[:-1].tolist(), edges[1:].tolist()):
        out[k] = StateVector.from_data(data[:, a:b])
    return out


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


def _bounded_sequences(
    todo: list[tuple[int, StateVector, str, str, dict[str, Any], float]], ks: Iterable[int]
) -> list[str]:
    """The sequence of each domain *ks* names in *todo*, cut at the first
    residue of the next domain on the same read, for number_batch: AHo's
    extra C-terminal position (Scheme.extend_to) takes the residue after a
    domain, which on a tandem with no linker is the next domain's first."""
    out = []
    for k in ks:
        r_idx, sv, seq = todo[k][:3]
        if k + 1 < len(todo) and todo[k + 1][0] == r_idx:
            nxt, own = todo[k + 1][1].si, sv.si
            nxt, own = nxt[nxt >= 0], own[own >= 0]
            if nxt.size:
                # Never short of this domain's own residues.
                seq = seq[: max(int(nxt.min()), int(own.max()) + 1 if own.size else 0)]
        out.append(seq)
    return out


def _resolve_alpha_delta(
    todo: list[tuple[int, StateVector, str, str, dict[str, Any], float]],
    numbered: list[Any],
    tables: list[Scheme],
    scheme: str,
    restrict: frozenset[str] | set[str],
    species: list[str] | None,
) -> None:
    """Re-label, in place, each TRA or TRD domain whose J fits the other
    locus better (germline.j_locus), and renumber it under that locus's table
    where the tables differ. TRAVx/DVy V genes rearrange in both loci, so the
    V-J HMMs cannot tell a shared-V read's locus; its J can. Only when both
    loci are allowed: a caller restricting to one gets that one."""
    if not {"A", "D"} <= restrict:
        return
    check = [k for k, t in enumerate(todo) if t[3] in ("A", "D") and numbered[k][0]]
    if not check:
        return
    imgt_tables = [_scheme_table("imgt", todo[k][3]) for k in check]
    imgt = [numbered[k] for k in check]
    renumber = [i for i, k in enumerate(check) if tables[k] is not imgt_tables[i]]
    if renumber:
        again = number_batch(
            [todo[check[i]][1] for i in renumber],
            _bounded_sequences(todo, [check[i] for i in renumber]),
            [imgt_tables[i] for i in renumber],
        )
        for i, r in zip(renumber, again):
            imgt[i] = r
    called = [(k, sv) for k, sv in zip(check, _imgt_state_vectors(imgt)) if sv is not None]
    loci = j_locus([_DomainSpec(sv, todo[k][2], todo[k][3], "") for k, sv in called], species)
    changed = []
    for (k, _), locus in zip(called, loci):
        if locus is not None and locus != todo[k][3]:
            r_idx, sv, seq, _ct, details, top_score = todo[k]
            todo[k] = (r_idx, sv, seq, locus, details, top_score)
            table = _scheme_table(scheme, locus)
            if table is not tables[k]:
                tables[k] = table
                changed.append(k)
    if changed:
        for k, r in zip(
            changed,
            number_batch(
                [todo[k][1] for k in changed],
                _bounded_sequences(todo, changed),
                [tables[k] for k in changed],
            ),
        ):
            numbered[k] = r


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
            _bounded_sequences(todo, [check[i] for i in renumber]),
            [imgt_tables[i] for i in renumber],
        )
        for i, r in zip(renumber, again):
            imgt[i] = r
    called = [(k, sv) for k, sv in zip(check, _imgt_state_vectors(imgt)) if sv is not None]
    if not called:
        return
    # The state matrix the V call reads has no insertion codes, and no
    # residues the alignment left out, so those domains are checked anyway.
    flat = np.concatenate([sv.data for _, sv in called], axis=1)
    v_ins = np.concatenate([[0], np.cumsum((flat[1] == INSERT) & (flat[0] <= 104))])
    edges = np.cumsum([0] + [len(sv) for _, sv in called])
    has_v_ins = (v_ins[edges[1:]] > v_ins[edges[:-1]]).tolist()
    force = [bool(numbered[k][1]) or h for (k, _), h in zip(called, has_v_ins)]
    alleles = v_layout_alleles(
        [_DomainSpec(sv, todo[k][2], todo[k][3], "") for k, sv in called], force, species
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
                _bounded_sequences(todo, changed),
                [tables[k] for k in changed],
            ),
        ):
            numbered[k] = r


def _following_residues(result: SequenceResult, i: int, end: int | None = None) -> str:
    """The residues after domain *i* of *result* (after *end* when given), up
    to the next domain or the end of the read: where stop_codon looks for a
    stop and the C call for a constant region. An scFv's VH is followed by
    its linker, not VL."""
    domain = result.domains[i]
    end = domain.end if end is None else end
    if end is None:
        return ""
    stop = result.domains[i + 1].start if i + 1 < len(result.domains) else None
    return result.sequence[end + 1 : stop]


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
    top_germlines: int = 0,
) -> list[SequenceResult]:
    """
    Apply a numbering scheme to sequences already aligned by run_hmmer.
    Returns list[SequenceResult].

    ``assign_d_gene``, ``assign_c_gene``, ``fill_fwr1``, ``mutations`` and
    ``top_germlines`` imply ``assign_germline``: D and C calls are scored
    against the species of the winning V gene, and the FWR1 fill, the
    mutation lists and the top-germline lists are read from V/J scoring, so
    they need it to run.

    ``cdr_definition`` (validated, and None when it is the scheme's own; see
    :func:`_validate_cdr_definition`) numbers each domain a second time under
    the definition's native scheme and reads the regions from that.
    """
    assign_germline = (
        assign_germline
        or assign_d_gene
        or assign_c_gene
        or fill_fwr1
        or mutations
        or top_germlines > 0
    )
    native_scheme, region_prefix = (
        CDR_DEFINITIONS[cdr_definition] if cdr_definition is not None else (scheme, scheme)
    )
    # Every domain to number, in input order, numbered as one batch below:
    # (result index, state vector, sequence, chain type, details, top score).
    todo: list[tuple[int, StateVector, str, str, dict[str, Any], float]] = []
    skipped = [0] * len(sequences)  # VNAR domains outside IMGT, per result
    for r_idx, ((name, seq), (_hits, state_vectors, details_list, top_score)) in enumerate(
        zip(sequences, alignments)
    ):
        for d_idx, (state_vector, details) in enumerate(zip(state_vectors, details_list)):
            if not len(state_vector) or details["chain_type"] not in restrict:
                continue
            if not scheme_supports_species(scheme, details.get("species"), cdr_definition):
                # Shark VNAR has a deleted CDR2 and a non-canonical framework,
                # so only IMGT defines its positions and CDRs. Skipped like a
                # domain the scheme declines rather than failing the run: a
                # human read with a large deletion can hit a VNAR profile.
                skipped[r_idx] += 1
                continue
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
    numbered = number_batch(
        [t[1] for t in todo], _bounded_sequences(todo, range(len(todo))), tables
    )
    _resolve_alpha_delta(todo, numbered, tables, scheme, restrict, species)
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
                _bounded_sequences(todo, renumber),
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
    imgt_svs = _imgt_state_vectors(imgt_numbered) if assign_germline else []

    results = [
        SequenceResult(
            sequence=seq,
            domains=[],
            top_score=top_score,
            hit_table=hit_table,
            unnumbered_domains=n_skipped,
        )
        for (_name, seq), (hit_table, _svs, _details, top_score), n_skipped in zip(
            sequences, alignments, skipped
        )
    ]
    # (result index, domain index, germline input) for each domain to assign,
    # and in imgt_ends the last residue its IMGT numbering reaches.
    pending_germline: list[tuple[int, int, _DomainSpec]] = []
    imgt_ends: list[int | None] = []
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
                        imgt_svs[k] or state_vector,
                        seq,
                        ct,
                        # Set below, once the next domain is known.
                        c_tail_aa="",
                        sp_hint=details["species"],
                    ),
                )
            )
            imgt_ends.append(imgt_numbered[k][2])
        if cdr_definition is not None:
            domain = result.domains[-1]
            domain.cdr_definition = cdr_definition
            native = native_numberings[k]
            domain._definition_regions = (
                extract_regions(native, region_prefix, ct) if native else {}
            )

    # Each domain's following residues, up to the next domain or the end of
    # the read, for stop_codon; and where its species' J genes usually end,
    # for truncation_cterm when there is no J call.
    for result in results:
        for i, domain in enumerate(result.domains):
            domain._usual_j_end = usual_j_end(domain.chain_type, domain.species)
            domain._stop_after = "*" in _following_residues(result, i)

    # Phase 2: batch germline assignment across all collected domains at once
    if pending_germline:
        # The C region follows the IMGT domain, which AHo's extend_to
        # position can overrun by a residue.
        pending_germline = [
            (r, d, spec._replace(c_tail_aa=_following_residues(results[r], d, imgt_end)))
            for (r, d, spec), imgt_end in zip(pending_germline, imgt_ends)
        ]
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(
            [spec for _, _, spec in pending_germline],
            species,
            assign_d_gene,
            assign_c_gene,
            fill_fwr1,
            mutations,
            top_germlines,
        )
        logger.debug(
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
