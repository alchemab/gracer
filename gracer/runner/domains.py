"""Phase 2: turn backend alignments into numbered, germline-annotated
domains. Consumes state vectors and does not know which backend made them.
"""

import logging
import time
from typing import Any, Iterable

from ..annotation.germline import (
    _batch_germline_assignment,
    _DomainSpec,
    _ensure_loaded,
    all_species,
    j_cdr3_end_motifs,
)
from ..exceptions import SchemeError
from ..loci import ALL_CHAINS, IG_CHAINS, TCR_CHAINS, VNAR_SPECIES_LABELS
from ..models import DomainResult, SequenceResult
from ..numbering import StateVector
from ..numbering.cdr3_tail import extend_cdr3_to_j_motif
from ..numbering.schemes import SCHEMES, Scheme, number, number_batch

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
) -> list[SequenceResult]:
    """
    Apply a numbering scheme to sequences already aligned by run_hmmer.
    Returns list[SequenceResult].

    ``assign_d_gene``, ``assign_c_gene`` and ``fill_fwr1`` imply
    ``assign_germline``: D and C calls are scored against the species of the
    winning V gene, and the FWR1 fill is read from the V call, so they need
    V/J assignment to run first.
    """
    assign_germline = assign_germline or assign_d_gene or assign_c_gene or fill_fwr1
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
            ct = details["chain_type"]
            # Heavy reads that stop inside CDR3 (no FWR4 to anchor on) get
            # their CDR3 tail back up to the J motif; see cdr3_tail. Only
            # the last domain owns the read's tail.
            if (
                ct == "H"
                and d_idx == len(state_vectors) - 1
                and details["species"] not in _VNAR_SPECIES_LABELS
            ):
                extended = extend_cdr3_to_j_motif(
                    state_vector,
                    seq,
                    j_cdr3_end_motifs(ct, details["species"]),
                )
                if extended is not None:
                    state_vector = extended
            todo.append((r_idx, state_vector, seq, ct, details, top_score))

    numbered = number_batch(
        [t[1] for t in todo],
        [t[2] for t in todo],
        [_scheme_table(scheme, t[3]) for t in todo],
    )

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
    for (r_idx, state_vector, seq, ct, details, top_score), (numbering, start, end) in zip(
        todo,
        numbered,
    ):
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
                        state_vector,
                        seq,
                        ct,
                        cdr3_aa=result.domains[-1].cdr3_aa or "",
                        c_tail_aa=seq[end + 1 :] if end is not None else "",
                        sp_hint=details["species"],
                    ),
                )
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
        )
        logging.debug(
            "[timing] Germline assignment (%d domains): %.3fs",
            len(pending_germline),
            time.perf_counter() - _t_germ,
        )
        for (res_idx, dom_idx, _), germlines in zip(pending_germline, germline_results):
            results[res_idx].domains[dom_idx].germlines = germlines

    return results
