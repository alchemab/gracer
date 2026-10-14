"""Once-per-process notices printed to stderr.

Each fires at most once per process and is printed by the main process only:
pool workers hand back a message or a flag instead (see workers._RowOutput).
"""

import sys
from collections.abc import Iterable

from ..annotation.germline import has_c_references
from ..models import SequenceResult
from ..numbering import unalignable_chars
from ..numbering.profiles import (
    NW_TRUNCATION_FLANK_RESIDUES,
    _get_profiles,
    get_filtered_profiles,
)

# ── NW truncation warning (one per process) ─────────────────────────────────
# The NW backend is single-domain by design; when a returned domain leaves a
# long unaligned flank, the user is probably feeding a multi-domain construct
# (scFv, bispecific) and should switch to --backend hmmer. Scanned on the
# parent after result aggregation so the module-level flag survives across
# multiple gracer.number()/stream() calls in the same process.
_nw_truncation_notified = False


def _nw_truncation_message(results: list[SequenceResult]) -> str | None:
    """The warning text for the first suspiciously truncated NW domain in
    ``results``, or None. Pure, so pool workers can run it and hand the
    message back for the main process to print once."""
    for r in results:
        if not r.domains:
            continue
        d = r.domains[0]
        seq_len = len(r.sequence)
        if d.start is None or d.end is None:
            continue
        left = d.start
        right = seq_len - (d.end + 1)
        if max(left, right) >= NW_TRUNCATION_FLANK_RESIDUES:
            return (
                f"gracer: NW backend aligned only residues {d.start}-{d.end} of a "
                f"{seq_len}-residue sequence (left flank={left}, right flank={right}). "
                "The NW backend returns a single domain per sequence; if your input "
                "contains scFvs, bispecifics, or other multi-domain constructs, "
                "re-run with --backend hmmer for full multi-domain output."
            )
    return None


def _notify_nw_truncation(message: str | None) -> None:
    """Print *message* to stderr, once per process."""
    global _nw_truncation_notified
    if message is None or _nw_truncation_notified:
        return
    _nw_truncation_notified = True
    print(message, file=sys.stderr, flush=True)


def _maybe_notify_nw_truncation(results: list[SequenceResult]) -> None:
    if not _nw_truncation_notified:  # skip the scan once the notice is out
        _notify_nw_truncation(_nw_truncation_message(results))


# ── Domains the scheme could not number (one per process) ───────────────────
# A domain whose CDR needs more insertion codes than the scheme has is dropped
# (counted in SequenceResult.unnumbered_domains). Like the NW notice, the main
# process prints it: annotate()'s pool workers build the rows and hand back a
# flag instead.
_unnumbered_notified = False

# Longest heavy CDR3 (IMGT definition) each scheme can number. Light chains get
# one residue less under Chothia/Kabat/Martin, whose CDR-L3 has 9 base positions.
_CDR3_LIMIT = {"chothia": 62, "kabat": 62, "martin": 62, "aho": 84, "imgt": 117}


def _notify_unnumbered(found: bool, scheme: str) -> None:
    global _unnumbered_notified
    if not found or _unnumbered_notified:
        return
    _unnumbered_notified = True
    scheme = scheme.lower()
    hint = (
        ""
        if scheme == "imgt"
        else f" Re-run with -s imgt, which numbers CDR3s up to {_CDR3_LIMIT['imgt']} residues."
    )
    print(
        f"gracer: the {scheme} scheme could not number some domains, so they were "
        "left out; a sequence with no other domain is reported as not annotated. "
        f"A CDR needed more insertion codes than {scheme} has (A-Z, then AA-ZZ): "
        f"it numbers a heavy CDR3 of up to {_CDR3_LIMIT.get(scheme, '?')} residues "
        f"(IMGT definition).{hint}",
        file=sys.stderr,
        flush=True,
    )


def _maybe_notify_unnumbered(results: list[SequenceResult], scheme: str) -> None:
    if not _unnumbered_notified:  # skip the scan once the notice is out
        _notify_unnumbered(any(r.unnumbered_domains for r in results), scheme)


# ── Missing C-gene references (one per process) ──────────────────────────────
# IMGT/GENE-DB — the default source — carries V/J/D only, so assign_c_gene on a
# default build returns an empty c_call for every sequence with nothing to say
# why. Fires at most once per process, like the warnings around it.
_no_c_genes_notified = False


def _maybe_warn_no_c_genes(assign_c_gene: bool, species: list[str] | None) -> None:
    global _no_c_genes_notified
    if not assign_c_gene or _no_c_genes_notified or has_c_references(species):
        return
    _no_c_genes_notified = True
    scope = f" for species {sorted(species)!r}" if species else ""
    print(
        f"gracer: C-gene assignment was requested but the germline database has "
        f"no C-gene references{scope}, so c_call will be empty. IMGT/GENE-DB "
        "builds carry V/J/D genes only; add an OGRDB source or a custom FASTA "
        "with C-REGION records to the build config.",
        file=sys.stderr,
        flush=True,
    )


# ── Empty-filter warning (one per process) ───────────────────────────────────
# A ``restrict`` and/or ``species`` combination that intersects nothing in the
# loaded HMM database yields silent zero-domain output. That is intentional
# (better than silently falling back to profiles the user didn't ask for; see
# the docstring on ``get_filtered_profiles``), but with no signal, users blame
# the sequences instead of the filter. Fires at most once per process, matching
# the ``_nw_truncation_notified`` pattern.
_empty_filter_notified = False


def _maybe_warn_empty_filter(
    database: str,
    hmmer_species: list[str] | None,
    restrict: frozenset[str] | set[str],
) -> None:
    global _empty_filter_notified
    if _empty_filter_notified:
        return
    if get_filtered_profiles(database, hmmer_species, restrict):
        return
    all_profiles = _get_profiles(database)
    if not all_profiles:
        return  # empty DB — surfaced by DatabaseError paths, not this warning
    _empty_filter_notified = True
    db_chains = sorted({p.chain_type for p in all_profiles})
    db_species = sorted({p.species for p in all_profiles})
    reasons: list[str] = []
    if hmmer_species and not get_filtered_profiles(database, hmmer_species, None):
        reasons.append(
            f"species={sorted(hmmer_species)!r} matches no profile (DB species: {db_species!r})"
        )
    if restrict and not get_filtered_profiles(database, None, restrict):
        reasons.append(
            f"restrict={sorted(restrict)!r} matches no profile (DB chain_types: {db_chains!r})"
        )
    if not reasons:
        reasons.append(
            f"species={sorted(hmmer_species or [])!r} × "
            f"restrict={sorted(restrict)!r} intersection is empty in DB "
            f"(DB has species={db_species!r}, chain_types={db_chains!r})"
        )
    print(
        "gracer: profile filter eliminated every HMM in the database — every "
        "sequence will return 0 domains. "
        + "; ".join(reasons)
        + ". Rebuild the DB to include the missing profiles, or drop the filter.",
        file=sys.stderr,
        flush=True,
    )


# ── Sequences no backend can align (one per process) ────────────────────────
# A sequence with a character outside the amino-acid alphabet (a digit,
# whitespace, other punctuation, a non-ASCII character) is not aligned and
# comes out unannotated; see numbering.is_alignable. Checked on the main
# process before dispatch, so pool workers need not report it.
_unalignable_notified = False


def _maybe_notify_unalignable(ids: Iterable[str], sequences: Iterable[str]) -> None:
    """Print, once per process, the first sequence in ``sequences`` that has
    characters no backend can align."""
    global _unalignable_notified
    if _unalignable_notified:
        return
    for sid, seq in zip(ids, sequences):
        bad = unalignable_chars(seq)
        if bad:
            _unalignable_notified = True
            shown = "".join(dict.fromkeys(bad))
            print(
                f"gracer: sequence {sid!r} contains {shown!r}, which is not an "
                "amino-acid code; sequences with characters outside the amino-acid "
                "alphabet are left unannotated (annotated=F).",
                file=sys.stderr,
                flush=True,
            )
            return
