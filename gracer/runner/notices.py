"""Run notices, issued as :class:`~gracer.exceptions.GracerWarning`.

They go through :mod:`warnings`, so callers choose how often they show
(Python's default shows each distinct message once per call site), silence
them or turn them into errors with the usual filters; the CLI prints them as
``gracer: <message>`` lines. Only the main process issues them: pool workers
hand back a flag instead (see output.parallel_writer._RowOutput).
"""

import functools
import os
import shlex
import warnings
from collections.abc import Iterable
from pathlib import Path

import yaml

from ..annotation.germline import has_c_references
from ..exceptions import GracerWarning
from ..germline_db import shared_directory_warning
from ..models import SequenceResult
from ..numbering import MAX_NUCLEOTIDES, MAX_RESIDUES, unalignable_chars
from ..numbering.profiles import (
    _get_profiles,
    get_filtered_profiles,
)
from ..paths import DB_DIR

# The gracer package directory. Frames inside it are skipped, so a notice is
# attributed to the caller's line however deep in gracer it is issued; a
# fixed stacklevel always landed on a gracer frame, so the default filter
# showed each notice once per process at an internal line.
_GRACER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def _warn(message: str) -> None:
    warnings.warn(message, GracerWarning, skip_file_prefixes=(_GRACER_DIR,))


# ── Domains the scheme could not number ──────────────────────────────────────
# A domain that needs more insertion codes than the scheme has, or a shark
# VNAR outside IMGT, is dropped (counted in SequenceResult.unnumbered_domains).
# The main process warns: annotate()'s pool workers build the rows and hand
# back a flag instead.

# Each scheme's heavy CDR3 (IMGT definition) without insertions, in positions,
# and its number of insertion sites (IMGT 111 and 112, the others one). Light
# chains get one residue less under Chothia/Kabat/Martin, whose CDR-L3 has 9
# base positions. tests/test_long_cdr3_numbering.py checks every scheme has one.
_CDR3_BASE_AND_SITES = {
    "imgt": (13, 2),
    "aho": (32, 1),
    "chothia": (10, 1),
    "chothia_legacy": (10, 1),
    "kabat": (10, 1),
    "martin": (10, 1),
}


def _cdr3_limit(scheme: str, codes: int = 52) -> int:
    """Longest heavy CDR3 (IMGT definition) ``scheme`` numbers with ``codes``
    insertion codes per site: 52 (A-Z, then AA-ZZ) in gracer's output, 26
    where only one-letter codes fit (PDB and mmCIF)."""
    base, sites = _CDR3_BASE_AND_SITES[scheme]
    return base + codes * sites


def _notify_unnumbered(found: bool, scheme: str) -> bool:
    """Warn when ``found``, and return it, so a streaming run can warn once."""
    if not found:
        return False
    scheme = scheme.lower()
    hint = (
        ""
        if scheme == "imgt"
        else (
            " Re-run with scheme='imgt' (-s imgt on the CLI), which numbers CDR3s "
            f"up to {_cdr3_limit('imgt')} residues."
        )
    )
    _warn(
        f"the {scheme} scheme could not number some domains, so they were "
        "left out; a sequence with no other domain is reported as not annotated. "
        f"Either a region needed more insertion codes than {scheme} has (A-Z, then "
        f"AA-ZZ; it numbers a heavy CDR3 of up to {_cdr3_limit(scheme)} "
        "residues, IMGT definition), or the domain is a shark VNAR, which only "
        f"IMGT numbering and the IMGT CDR definition cover.{hint}"
    )
    return True


def _maybe_notify_unnumbered(results: list[SequenceResult], scheme: str) -> bool:
    return _notify_unnumbered(any(r.unnumbered_domains for r in results), scheme)


# ── Missing C-gene references ────────────────────────────────────────────────
# A database with no C genes for the species (one an older gracer built from
# IMGT/GENE-DB, which then took V/J/D only, or a species no source has C genes
# for) returns an empty c_call for every sequence with nothing to say why.


def _maybe_warn_no_c_genes(assign_c_gene: bool, species: list[str] | None) -> None:
    if not assign_c_gene or has_c_references(species):
        return
    scope = f" for species {sorted(species)!r}" if species else ""
    _warn(
        f"C-gene assignment was requested but the germline database has "
        f"no C-gene references{scope}, so c_call will be empty. C genes come "
        "from IMGT/GENE-DB, OGRDB or a custom FASTA with C-REGION records, when "
        "the source has them for the species. A database an older gracer built "
        "from GENE-DB holds its V/J/D genes only: rebuild it (`gracer db build "
        "--force` with the same request)."
    )


# ── Database built by another major gracer version ───────────────────────────
# The database survives a gracer upgrade, so a run can read one built by an
# older release. A patch or minor release is expected to read it as built; a
# new major version may not, so say so and give the rebuild that keeps the same
# germline releases. Read from build_info.yml, which every build writes, once
# per database directory.


def _major(version: str) -> int | None:
    head = version.strip().split(".", 1)[0]
    return int(head) if head.isdigit() else None


@functools.cache
def _db_version_message(db_dir: Path) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        info = yaml.safe_load((db_dir / "build_info.yml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None  # no database yet, or an unreadable one: other errors cover it
    built_with = str(info.get("gracer_version", ""))
    try:
        running = version("gracer")
    except PackageNotFoundError:
        return None  # a source tree with no installed metadata: nothing to compare

    built_major, running_major = _major(built_with), _major(running)
    if built_major is None or running_major is None or built_major == running_major:
        return None
    return (
        f"the germline database at {db_dir} was built by gracer {built_with} "
        f"and you are running {running}. Rebuild it with this version, from the "
        "same germline releases: gracer db build --build-config "
        f"{shlex.quote(str(db_dir / 'gracer-build.lock.yml'))} --force --allow-mismatch "
        "(a new gracer is not expected to reproduce the old build's hashes)"
    )


def _forget_database() -> None:
    """Forget which databases were checked; see
    germline_db.builder.pipeline._forget_loaded_database."""
    _db_version_message.cache_clear()


def _maybe_warn_db_version(db_dir: Path | None = None) -> None:
    message = _db_version_message(DB_DIR if db_dir is None else db_dir)
    if message is not None:
        _warn(message)


# ── Database directory others can write ──────────────────────────────────────
# A shared GRACER_DB_DIR that a group or everyone can write lets any of them
# change what every run reads. Said once per process and directory: the main
# process issues run notices and pool workers never do, and a run loop would
# otherwise repeat it for every call site. A build says it again (pipeline).


@functools.cache
def _warn_shared_db(db_dir: Path) -> None:
    message = shared_directory_warning(db_dir)
    if message is not None:
        _warn(message)


def _maybe_warn_shared_db(db_dir: Path | None = None) -> None:
    _warn_shared_db(DB_DIR if db_dir is None else db_dir)


# ── Empty-filter warning ─────────────────────────────────────────────────────
# Unknown chain types and species are rejected when the call is validated, but
# a valid ``restrict`` and ``species`` can still intersect nothing in the
# loaded HMM database (alpaca light chains, say), which yields zero-domain
# output. That is intentional (better than silently falling back to profiles
# the user didn't ask for; see the docstring on ``get_filtered_profiles``), but
# with no signal, users blame the sequences instead of the filter.


def _maybe_warn_empty_filter(
    hmmer_species: list[str] | None,
    restrict: frozenset[str] | set[str],
) -> None:
    if get_filtered_profiles(hmmer_species, restrict):
        return
    all_profiles = _get_profiles()
    if not all_profiles:
        return  # empty DB — surfaced by DatabaseError paths, not this warning
    db_chains = sorted({p.chain_type for p in all_profiles})
    db_species = sorted({p.species for p in all_profiles})
    reasons: list[str] = []
    if hmmer_species and not get_filtered_profiles(hmmer_species, None):
        reasons.append(
            f"species={sorted(hmmer_species)!r} matches no profile (DB species: {db_species!r})"
        )
    if restrict and not get_filtered_profiles(None, restrict):
        reasons.append(
            f"restrict={sorted(restrict)!r} matches no profile (DB chain_types: {db_chains!r})"
        )
    if not reasons:
        reasons.append(
            f"species={sorted(hmmer_species or [])!r} × "
            f"restrict={sorted(restrict)!r} intersection is empty in DB "
            f"(DB has species={db_species!r}, chain_types={db_chains!r})"
        )
    _warn(
        "the profile filter eliminated every HMM in the database — every "
        "sequence will return 0 domains. "
        + "; ".join(reasons)
        + ". Rebuild the DB to include the missing profiles, or drop the filter."
    )


# ── Sequences no backend can align ───────────────────────────────────────────
# A sequence with a character outside the amino-acid alphabet (a digit,
# whitespace, an alignment gap, other punctuation, a non-ASCII character) is not aligned and
# comes out unannotated; see numbering.is_alignable. Checked on the main
# process before dispatch, so pool workers need not report it.

# Alignment gap marks. Gapped input usually comes from an MSA or IMGT-gapped
# export, so every row is affected while the notice names only the first:
# say how to fix it.
_GAP_MARKS = frozenset("-._~")


def _maybe_notify_unalignable(ids: Iterable[int], sequences: Iterable[str]) -> bool:
    """Warn about the first sequence in ``sequences`` that has characters no
    backend can align, and say whether there was one, so a streaming run can
    stop looking once it has warned."""
    for sid, seq in zip(ids, sequences):
        bad = unalignable_chars(seq)
        if bad:
            shown = "".join(dict.fromkeys(bad))
            hint = (
                " Remove alignment gaps before numbering, e.g. seq.replace('-', '')."
                if _GAP_MARKS.intersection(bad) - {"_"}
                else ""
            )
            # Some tools (ANARCI-based apps among them) write a stop as '_',
            # which the gap hint misdirected.
            if "_" in bad:
                hint += (
                    " If '_' marks a stop codon, write it as '*', which is numbered;"
                    " if it marks a gap, remove it."
                )
            _warn(
                f"sequence {sid} contains {shown!r}, which is not an "
                "amino-acid code; sequences with characters outside the amino-acid "
                f"alphabet are left unannotated (annotated=F).{hint}"
            )
            return True
    return False


# ── Nucleotide input ─────────────────────────────────────────────────────────
# hmmer and nw number amino-acid sequences. A, C, G and T are amino-acid codes
# too, so a nucleotide read passes the alphabet check above and comes out
# unannotated with nothing to say why. Flag a sequence that is almost all
# nucleotide letters: no real V domain is. The length floor keeps short
# low-complexity peptides out; a 60+ residue run of only A/C/G/T/N (poly-Gly-Ala)
# would still be flagged, wrongly but harmlessly. On 163k OAS heavy-chain
# reads, every nucleotide read scored 1.0 and no amino-acid one above 0.44.
# The check runs on the main process for every protein, so only a sequence
# that opens with 20 nucleotide letters gets the full count; a V domain fails
# that within a residue or two. A read with an ambiguity code (R, Y, ...) in
# its first 20 is passed over, which costs nothing: one read warns for a run.

_NUCLEOTIDE_LETTERS = "ACGTUNacgtun"
_NUCLEOTIDES = str.maketrans("", "", _NUCLEOTIDE_LETTERS)
_NUCLEOTIDE_MIN_LENGTH = 60
_NUCLEOTIDE_MIN_FRACTION = 0.9
_NUCLEOTIDE_HEAD = 20


def _maybe_notify_nucleotide(ids: Iterable[int], sequences: Iterable[str]) -> bool:
    """Warn about the first sequence in ``sequences`` that looks like a
    nucleotide read, and say whether there was one, so a streaming run can
    stop looking once it has warned."""
    for sid, seq in zip(ids, sequences):
        n = len(seq)
        if n < _NUCLEOTIDE_MIN_LENGTH or seq[:_NUCLEOTIDE_HEAD].lstrip(_NUCLEOTIDE_LETTERS):
            continue
        if n - len(seq.translate(_NUCLEOTIDES)) >= _NUCLEOTIDE_MIN_FRACTION * n:
            _warn(
                f"sequence {sid} looks like nucleotides (almost all A/C/G/T/N). "
                "Without nucleotide=True (--nucleotide) the hmmer and nw backends "
                "read amino acids, so a nucleotide read comes out unannotated "
                "(annotated=F). Pass it to translate each read and number its "
                "best frame (docs/nucleotide-input.md)."
            )
            return True
    return False


def _maybe_notify_untranslatable(ids: Iterable[int], sequences: Iterable[str]) -> bool:
    """Under ``nucleotide=True``: warn about the first read with a character
    outside the IUPAC nucleotide codes, which is not translated, and say
    whether there was one."""
    from ..nucleotide import _IUPAC

    for sid, seq in zip(ids, sequences):
        bad = seq.translate(_IUPAC)
        if bad:
            shown = "".join(dict.fromkeys(bad))
            _warn(
                f"sequence {sid} contains {shown!r}, which is not a nucleotide "
                "code; reads with characters outside the IUPAC nucleotide codes "
                "are not translated and come out unannotated (annotated=F)."
            )
            return True
    return False


# ── Sequences over the length cap ────────────────────────────────────────────
# No backend aligns a sequence longer than numbering.MAX_RESIDUES (igblastn, and
# hmmer/nw under nucleotide=True: MAX_NUCLEOTIDES); it comes out unannotated.
# Counted on the main process over every input record, and reported once, at
# the end of the run.


def _length_limit(backend: str, nucleotide: bool = False) -> int:
    return MAX_NUCLEOTIDES if nucleotide or backend == "igblastn" else MAX_RESIDUES


def _count_too_long(sequences: Iterable[str], backend: str, nucleotide: bool = False) -> int:
    limit = _length_limit(backend, nucleotide)
    return sum(len(s) > limit for s in sequences)


def _notify_too_long(count: int, backend: str, nucleotide: bool = False) -> None:
    if not count:
        return
    unit = "nucleotides" if nucleotide or backend == "igblastn" else "residues"
    _warn(
        f"{count:,} sequence(s) longer than {_length_limit(backend, nucleotide):,} {unit} "
        "were not aligned and come out unannotated (annotated=F); no antibody "
        "or TCR construct is that long."
    )
