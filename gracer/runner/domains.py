"""Phase 2: turn backend alignments into numbered, germline-annotated
domains. Consumes state vectors and does not know which backend made them.
"""
import logging
import time
from typing import Any, Callable, Iterable

from ..exceptions import SchemeError
from ..annotation.germline import (
    _batch_germline_assignment,
    _DomainSpec,
    _ensure_loaded,
    all_species,
    j_cdr3_end_motifs,
)
from ..loci import ALL_CHAINS, IG_CHAINS, VNAR_SPECIES_LABELS
from ..models import DomainResult, SequenceResult
from ..numbering import StateVector
from ..numbering.cdr3_tail import extend_cdr3_to_j_motif
from ..numbering.compact import _CompactNumbering
from ..numbering.schemes import (
    number_aho,
    number_chothia_heavy,
    number_chothia_light,
    number_imgt,
    number_imgt_compact,
    number_kabat_heavy,
    number_kabat_light,
    number_martin_heavy,
    number_martin_light,
)

_Numbering = list[tuple[tuple[int, str], str]]
_NumberFn = Callable[
    [StateVector, str],
    tuple[_Numbering, int | None, int | None],
]

# `chothia_legacy` numbers identically to `chothia` and differs only in its CDR
# region boundaries (the pre-2021 bioinf.org.uk interpretation), so it shares
# the chothia numbering functions below and diverges only in _REGION_DEFS.
valid_schemes = frozenset(["imgt", "chothia", "chothia_legacy", "kabat", "martin", "aho"])

# Shark IgNAR/VNAR heavy-chain-only domains have a non-canonical framework
# (deleted CDR2, extra type-1 CDR1–CDR3 disulfide, shorter FR). The Chothia,
# Kabat, Martin, and AHo schemes all assume a conventional V-Ig CDR1/CDR2/CDR3
# framework and produce meaningless positions when applied to VNAR. IMGT's
# gapped position system tolerates the shorter framework enough to give a
# useful (though still approximate) numbering, so we hard-fail non-IMGT
# schemes for shark-species hits rather than emit misleading output.
_VNAR_SPECIES_LABELS = VNAR_SPECIES_LABELS

# (heavy, light) numbering functions for the schemes that branch on chain
# class. IMGT and AHo are chain-class-agnostic and are called directly in
# _number_sequence_from_alignment.
_scheme_dispatch: dict[str, tuple[_NumberFn, _NumberFn]] = {
    "chothia": (number_chothia_heavy, number_chothia_light),
    "chothia_legacy": (number_chothia_heavy, number_chothia_light),
    "kabat": (number_kabat_heavy, number_kabat_light),
    "martin": (number_martin_heavy, number_martin_light),
}


def _validate_scheme(scheme: str) -> str:
    """*scheme* lower-cased, or SchemeError if gracer does not implement it."""
    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    return scheme


def _number_sequence_from_alignment(
    state_vector: StateVector,
    sequence: str,
    scheme: str = "imgt",
    chain_type: str | None = None,
) -> tuple[_Numbering, int | None, int | None]:
    """Number one aligned domain under ``scheme``.

    ``state_vector`` is the backend's IMGT state path (CDR3 not yet
    renumbered). ``chain_type`` selects the heavy or light variant for the
    schemes that branch on it; IMGT and AHo ignore it.

    Returns ``(numbering, start, end)``: the ``((position, insertion), aa)``
    pairs, and the 0-based inclusive start and end of the numbered stretch in
    ``sequence``.
    """
    scheme = scheme.lower()
    if scheme == "imgt":
        return number_imgt(state_vector, sequence)
    if scheme == "aho":
        return number_aho(state_vector, sequence, chain_type)
    fns = _scheme_dispatch.get(scheme)
    if fns is None or chain_type not in IG_CHAINS:
        raise SchemeError(
            f"Unimplemented numbering scheme {scheme!r} for chain {chain_type!r}"
        )
    heavy, light = fns
    return (heavy if chain_type == "H" else light)(state_vector, sequence)


# Every chain type gracer can number. Public entry points default `restrict`
# to None ("unspecified") and resolve it through _resolve_restrict, which picks
# this or the IG subset depending on the scheme.
_DEFAULT_ALLOW = frozenset(ALL_CHAINS)

# Schemes whose position definitions cover TCR as well as immunoglobulin.
_TCR_CAPABLE_SCHEMES = frozenset({"imgt", "aho"})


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
    results: list[SequenceResult] = []
    # (result index, domain index, germline input) for each domain to assign.
    pending_germline: list[tuple[int, int, _DomainSpec]] = []
    # IMGT builds the compact store directly from the region lists; the other
    # schemes go through the list-of-tuples form and are packed afterwards.
    imgt_direct = scheme.lower() == "imgt"

    for (name, seq), (hit_table, state_vectors, details_list, top_score) in zip(
        sequences, alignments
    ):
        domains = []
        unnumbered = 0
        for d_idx, (state_vector, details) in enumerate(zip(state_vectors, details_list)):
            details["scheme"] = scheme

            if state_vector and details["chain_type"] in restrict:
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
                if (ct == "H" and d_idx == len(state_vectors) - 1
                        and details["species"] not in _VNAR_SPECIES_LABELS):
                    extended = extend_cdr3_to_j_motif(
                        state_vector, seq, j_cdr3_end_motifs(ct, details["species"]),
                    )
                    if extended is not None:
                        state_vector = extended
                numbering: Any
                if imgt_direct:
                    numbering, start, end = number_imgt_compact(state_vector, seq)
                else:
                    numbering, start, end = _number_sequence_from_alignment(
                        state_vector,
                        seq,
                        scheme=scheme,
                        chain_type=ct,
                    )
                    if numbering:
                        numbering = _CompactNumbering.from_pairs(numbering)
                if not numbering:
                    # The scheme declined the domain: a CDR needs more
                    # insertion codes than it has. Drop it rather than report
                    # an empty domain as annotated.
                    unnumbered += 1
                    continue

                domains.append(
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
                    pending_germline.append((len(results), len(domains) - 1, _DomainSpec(
                        state_vector, seq, ct,
                        cdr3_aa=domains[-1].cdr3_aa or "",
                        c_tail_aa=seq[end + 1:] if end is not None else "",
                        sp_hint=details["species"],
                    )))

        results.append(
            SequenceResult(
                sequence=seq,
                domains=domains,
                top_score=top_score,
                hit_table=hit_table,
                unnumbered_domains=unnumbered,
            )
        )

    # Phase 2: batch germline assignment across all collected domains at once
    if pending_germline:
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(
            [spec for _, _, spec in pending_germline], species, assign_d_gene, assign_c_gene,
            fill_fwr1,
        )
        logging.debug("[timing] Germline assignment (%d domains): %.3fs", len(pending_germline), time.perf_counter() - _t_germ)
        for (res_idx, dom_idx, _), germlines in zip(pending_germline, germline_results):
            results[res_idx].domains[dom_idx].germlines = germlines

    return results
