import gzip
import logging
import math
import os
import sys
import time
from collections import defaultdict
from itertools import chain as _chain
from itertools import islice
import multiprocessing
from multiprocessing import Pool
from pathlib import Path
from typing import IO, Any, Callable, Generator, Iterable, Iterator, TypeVar, Union

_POOL_CTX = multiprocessing.get_context("spawn")

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

from .exceptions import SchemeError, SequenceError
from .annotation.germline import IMGT_N_STATES  # noqa: F401 — re-exported for callers
from .annotation.germline import all_germlines  # noqa: F401 — re-exported; cli imports via runner
from .annotation.germline import _batch_germline_assignment, _DomainSpec, _ensure_loaded
from .annotation.germline import all_species as all_species  # noqa: F401 — re-exported; cli imports via runner
from .build_database import label_to_key
from .numbering import StateVector
from .numbering.compact import _CompactNumbering
from .numbering.hmm import HMM_path, _get_hmms, run_hmmer  # noqa: F401 — re-exported
from .numbering.profile_nw import (
    NW_TRUNCATION_FLANK_RESIDUES,
    Profile,
    _process_sequence,
    get_filtered_profiles,
    predict_chain_types,
    run_profile_nw,
)
from .models import DomainResult, GracerResults, SequenceResult  # noqa: F401 — re-exported
from .annotation.output import airr_csv_output as airr_csv_output  # noqa: F401 — re-exported for cli
from .annotation.output import airr_parquet_output as airr_parquet_output  # noqa: F401 — re-exported for cli
from .annotation.output import airr_tsv_output as airr_tsv_output  # noqa: F401 — re-exported for __init__ and cli
from .annotation.output import to_dataframe as to_dataframe
from .numbering.schemes import (
    number_aho,
    number_chothia_heavy,
    number_chothia_light,
    number_imgt,
    number_kabat_heavy,
    number_kabat_light,
    number_martin_heavy,
    number_martin_light,
)

amino_acids = sorted(list("QWERTYIPASDFGHKLCVNM"))
# IUPAC degenerate codes accepted by HMMER3/pyhmmer: X=any, B=Asp/Asn, Z=Glu/Gln, J=Leu/Ile
set_amino_acids = set(amino_acids) | {"X", "B", "Z", "J", "*"}

# Residues that appear in proteins but never in DNA/RNA. Absence of *all* of
# these from a > 30-char sequence is a very strong nucleotide signal — DNA
# input to an AA backend would otherwise slip past validate_sequence (A, C,
# G, T are all valid AAs) and produce garbage numbering silently.
_aa_only_residues = frozenset("DEFHIKLMPQRSVWY")

_Numbering = list[tuple[tuple[int, str], str]]
_NumberFn = Callable[
    [StateVector, str, str | None],
    tuple[_Numbering, int | None, int | None],
]

valid_schemes = frozenset(["imgt", "chothia", "kabat", "martin", "aho"])
valid_backends = frozenset(["nw", "hmmer", "igblastp", "igblastn"])

# Shark IgNAR/VNAR heavy-chain-only domains have a non-canonical framework
# (deleted CDR2, extra type-1 CDR1–CDR3 disulfide, shorter FR). The Chothia,
# Kabat, Martin, and AHo schemes all assume a conventional V-Ig CDR1/CDR2/CDR3
# framework and produce meaningless positions when applied to VNAR. IMGT's
# gapped position system tolerates the shorter framework enough to give a
# useful (though still approximate) numbering, so we hard-fail non-IMGT
# schemes for shark-species hits rather than emit misleading output.
_VNAR_SPECIES_LABELS = frozenset({
    "Ginglymostoma cirratum",
    "Carcharhinus leucas",
    "Carcharhinus plumbeus",
    "Heterodontus francisci",
    "Hydrolagus colliei",
    "Leucoraja erinacea",
    "Orectolobus maculatus",
    "Raja eglanteria",
})

chain_type_to_class = {
    "H": "H",
    "K": "L",
    "L": "L",
    "A": "A",
    "B": "B",
    "G": "G",
    "D": "D",
}

_scheme_dispatch: dict[tuple[str, str | None], _NumberFn] = {
    ("imgt", None): lambda sv, seq, ct: number_imgt(sv, seq),
    ("chothia", "H"): lambda sv, seq, ct: number_chothia_heavy(sv, seq),
    ("chothia", "K"): lambda sv, seq, ct: number_chothia_light(sv, seq),
    ("chothia", "L"): lambda sv, seq, ct: number_chothia_light(sv, seq),
    ("kabat", "H"): lambda sv, seq, ct: number_kabat_heavy(sv, seq),
    ("kabat", "K"): lambda sv, seq, ct: number_kabat_light(sv, seq),
    ("kabat", "L"): lambda sv, seq, ct: number_kabat_light(sv, seq),
    ("martin", "H"): lambda sv, seq, ct: number_martin_heavy(sv, seq),
    ("martin", "K"): lambda sv, seq, ct: number_martin_light(sv, seq),
    ("martin", "L"): lambda sv, seq, ct: number_martin_light(sv, seq),
    ("aho", None): lambda sv, seq, ct: number_aho(sv, seq, ct),
}


class HMMscanError(Exception):
    def __init__(self, message: str) -> None:
        super(HMMscanError, self).__init__(message)


## Utility functions ##


def read_fasta(filename: str) -> Generator[tuple[str, str], None, None]:
    """
    Read a fasta file (plain or gzipped) and yield (description, sequence) tuples.
    Streams records one at a time to avoid loading millions of sequences into memory.
    """
    opener = (
        gzip.open(filename, "rt") if filename.endswith(".gz") else open(filename, "r")
    )
    with opener as fh:
        for r in SeqIO.parse(fh, "fasta"):
            yield (r.description, str(r.seq))


_FASTA_SUFFIXES = frozenset({".fa", ".fasta", ".faa"})
# Rows read per pandas / pyarrow chunk when streaming tabular inputs. Decoupled
# from stream_gracer's compute batch_size — this is pure I/O and can be larger.
_TABULAR_READ_CHUNK = 10_000


def _classify_suffix(path: Path) -> tuple[str, str, bool]:
    """Return (suffix, base_suffix, is_gz) where base_suffix strips a trailing .gz."""
    suffix = path.suffix.lower()
    is_gz = suffix == ".gz"
    base_suffix = Path(path.stem).suffix.lower() if is_gz else suffix
    return suffix, base_suffix, is_gz


def _stream_sequences_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
    chunk_size: int = _TABULAR_READ_CHUNK,
) -> Iterator[str]:
    """Yield sequences one-by-one from FASTA, CSV/TSV, or Parquet at
    ``filepath``. Peak memory is O(``chunk_size``) rows for tabular inputs
    (pandas ``chunksize`` for CSV/TSV, pyarrow ``iter_batches`` for Parquet);
    FASTA streams record-by-record via ``read_fasta``. Path used by
    ``stream_gracer`` when a path is passed instead of an iterable.

    Raises ``FileNotFoundError`` if the path doesn't exist and ``ValueError``
    if a tabular input lacks ``sequence_column``.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {str(filepath)!r}")

    suffix, base_suffix, _ = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        for _desc, seq in read_fasta(str(path)):
            yield seq
        return

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        if sequence_column not in pf.schema_arrow.names:
            raise ValueError(
                f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
            )
        for batch in pf.iter_batches(batch_size=chunk_size, columns=[sequence_column]):
            yield from batch.column(sequence_column).to_pylist()
        return

    import pandas as pd

    delimiter = "\t" if base_suffix == ".tsv" else ","
    # Cheap header peek so the missing-column error fires before any body read
    # and before pandas' own KeyError (which would surface as an opaque
    # 'usecols' complaint from inside chunksize).
    header = pd.read_csv(path, delimiter=delimiter, nrows=0)
    if sequence_column not in header.columns:
        raise ValueError(
            f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
        )
    reader = pd.read_csv(
        path,
        delimiter=delimiter,
        usecols=[sequence_column],
        chunksize=chunk_size,
    )
    for chunk in reader:
        yield from chunk[sequence_column].tolist()


def _stream_id_seq_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
    chunk_size: int = _TABULAR_READ_CHUNK,
) -> Iterator[tuple[str, str]]:
    """Yield ``(sequence_id, sequence)`` pairs from FASTA / CSV / TSV / Parquet.

    ID sources:
    - FASTA: first whitespace-separated token of the record description.
    - Tabular: ``id_column`` value if that column exists in the file, else a
      stringified 0-based row index.

    Same chunk-size semantics as :func:`_stream_sequences_from_file`.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {str(filepath)!r}")

    suffix, base_suffix, _ = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        for i, (desc, seq) in enumerate(read_fasta(str(path))):
            yield ((desc.split()[0] if desc else str(i)), seq)
        return

    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        if sequence_column not in names:
            raise ValueError(
                f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
            )
        has_id = id_column in names
        columns = [sequence_column, id_column] if has_id else [sequence_column]
        row_idx = 0
        for batch in pf.iter_batches(batch_size=chunk_size, columns=columns):
            seqs = batch.column(sequence_column).to_pylist()
            if has_id:
                ids = batch.column(id_column).to_pylist()
                for id_, seq in zip(ids, seqs):
                    yield ((str(id_) if id_ is not None else str(row_idx)), seq)
                    row_idx += 1
            else:
                for seq in seqs:
                    yield (str(row_idx), seq)
                    row_idx += 1
        return

    import pandas as pd

    delimiter = "\t" if base_suffix == ".tsv" else ","
    header = pd.read_csv(path, delimiter=delimiter, nrows=0)
    if sequence_column not in header.columns:
        raise ValueError(
            f"Tabular input {str(filepath)!r} must have a {sequence_column!r} column."
        )
    has_id = id_column in header.columns
    usecols = [sequence_column, id_column] if has_id else [sequence_column]
    reader = pd.read_csv(
        path,
        delimiter=delimiter,
        usecols=usecols,
        chunksize=chunk_size,
    )
    row_idx = 0
    for chunk in reader:
        seqs = chunk[sequence_column].tolist()
        if has_id:
            ids = chunk[id_column].tolist()
            for id_, seq in zip(ids, seqs):
                yield ((str(id_) if id_ is not None else str(row_idx)), seq)
                row_idx += 1
        else:
            for seq in seqs:
                yield (str(row_idx), seq)
                row_idx += 1


def _read_sequences_from_file(
    filepath: Union[str, "Path"],
    sequence_column: str = "sequence_aa",
) -> tuple[list[str] | None, list[str]]:
    """Read sequences from FASTA, AIRR TSV, CSV, or Parquet at ``filepath``.

    Returns ``(sequence_ids, sequences)``. ``sequence_ids`` is a list of
    per-sequence IDs (first whitespace-separated token of the FASTA description)
    for FASTA inputs, and ``None`` for tabular inputs.

    Materialises the full input into memory — for streaming, use
    ``_stream_sequences_from_file``. Used by the CLI, which needs the id list
    for FASTA inputs.

    Raises ``FileNotFoundError`` if the path doesn't exist and ``ValueError``
    if a tabular input lacks the expected sequence column.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {str(filepath)!r}")

    _, base_suffix, _ = _classify_suffix(path)

    if base_suffix in _FASTA_SUFFIXES:
        ids: list[str] = []
        seqs: list[str] = []
        for desc, seq in read_fasta(str(path)):
            ids.append(desc.split()[0] if desc else "")
            seqs.append(seq)
        return ids, seqs

    return None, list(_stream_sequences_from_file(path, sequence_column=sequence_column))


def write_fasta(sequences: list[tuple[str, str]], f: IO[str]) -> None:
    """
    Write a list of (name, sequence) tuples to an open file handle.
    """
    records = [SeqRecord(Seq(seq), id=name, description="") for name, seq in sequences]
    SeqIO.write(records, f, "fasta")


def validate_sequence(sequence: str) -> bool:
    """
    Check whether a sequence is a protein sequence or if someone has submitted something nasty.
    """
    if len(sequence) >= 10000:
        raise SequenceError("Sequence too long (must be < 10000 residues).")
    upper = sequence.upper()
    unknown = set(upper) - set_amino_acids
    if unknown:
        # 'U' (uracil) is the only pure-RNA letter not in the AA set, so an
        # RNA nucleotide input trips this branch — surface a targeted hint
        # rather than the generic "unknown amino acid" message.
        if unknown <= {"U"}:
            raise SequenceError(
                "Input looks like RNA (contains 'U'). AA backends (nw / hmmer / "
                "igblastp) expect amino-acid input; use --backend igblastn for "
                "nucleotide input, or translate to protein first."
            )
        raise SequenceError(
            f"Unknown amino acid letter found in sequence: {', '.join(sorted(unknown))}"
        )
    # DNA input (A/C/G/T/N only) passes the letter-set check because A, C, G,
    # T, N are all valid AAs. Rule it out by requiring at least one truly
    # protein-only residue in any sequence of meaningful length.
    if len(upper) > 30 and not (set(upper) & _aa_only_residues):
        raise SequenceError(
            "Input looks like DNA (all characters are A/C/G/T/N, no protein-only "
            "residues in a > 30-char sequence). AA backends (nw / hmmer / igblastp) "
            "expect amino-acid input; use --backend igblastn for nucleotide input, "
            "or translate to protein first."
        )
    return True


_T = TypeVar("_T")


# Pool startup + IPC pickling overhead only pays off on very large batches.
# HMMER backend threshold lowered: the pool is now created once outside the batch
# loop (amortising spawn cost), so the per-batch threshold can be much smaller.
_POOL_THRESHOLD_HMMER   = 1_000
_POOL_THRESHOLD_PROFILE = 7_500

_H_RESTRICT  = frozenset({"H"})
_KL_RESTRICT = frozenset({"K", "L"})


# ── NW truncation warning (one per process) ─────────────────────────────────
# The NW backend is single-domain by design; when a returned domain leaves a
# long unaligned flank, the user is probably feeding a multi-domain construct
# (scFv, bispecific) and should switch to --backend hmmer. Scanned on the
# parent after result aggregation so the module-level flag survives across
# multiple gracer.number()/stream() calls in the same process.
_nw_truncation_notified = False


def _maybe_notify_nw_truncation(results: list[SequenceResult]) -> None:
    global _nw_truncation_notified
    if _nw_truncation_notified:
        return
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
            _nw_truncation_notified = True
            print(
                f"gracer: NW backend aligned only residues {d.start}-{d.end} of a "
                f"{seq_len}-residue sequence (left flank={left}, right flank={right}). "
                "The NW backend returns a single domain per sequence; if your input "
                "contains scFvs, bispecifics, or other multi-domain constructs, "
                "re-run with --backend hmmer for full multi-domain output.",
                file=sys.stderr, flush=True,
            )
            return


def _grouper(n: int, iterable: Iterable[_T]) -> Iterator[list[_T]]:
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def _number_worker(
    args: tuple[Any, ...],
) -> list[SequenceResult]:
    sequences, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species = args
    return number_sequences_from_alignment(
        sequences, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species
    )


# ── Combined HMM-scan + numbering worker ─────────────────────────────────────
# The old parallel HMMer path ran the scan on the main thread and shipped
# alignments to workers for numbering. Alignment tuples pickle at ~1.6 KB/seq,
# and main-process pickle/unpickle capped Pool(N) speedup at ~2.3x on 10 cores.
# Mirroring the NW pattern — each worker does both scan and number on its own
# chunk — eliminates that IPC; only the SequenceResult return still crosses.

def _hmm_pool_init(
    database: str,
    user_restrict: frozenset[str],
    species_prefix: tuple[str, ...] | None,
) -> None:
    """Pre-warm the worker-local HMM cache for the three restricts a worker
    can see: user's full restrict, H-narrowed, KL-narrowed. Any run_hmmer call
    inside the worker then hits the module-level cache instead of disk."""
    for r in (user_restrict, user_restrict & _H_RESTRICT, user_restrict & _KL_RESTRICT):
        if r:
            _get_hmms(database, r, species_prefix)


def _effective_hmm_restrict(pred: str | None, user: frozenset[str]) -> frozenset[str]:
    """Narrow user restrict based on pre-classification. Mirrors _hmmer_scan_batch."""
    if pred == "H":
        narrowed = user & _H_RESTRICT
        return narrowed if narrowed else user
    if pred == "KL":
        narrowed = user & _KL_RESTRICT
        return narrowed if narrowed else user
    return user


def _hmm_align_and_number_worker(args: tuple[Any, ...]) -> list[SequenceResult]:
    """Combined worker: HMM scan (grouped by pre-classification prediction, if
    supplied) then numbering on the chunk, all in-process."""
    (
        chunk_seqs, chunk_preds, database, bit_score_threshold, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species, hmmer_species,
    ) = args
    user_frozen = frozenset(restrict)

    if any(p is not None for p in chunk_preds):
        groups: dict[frozenset[str], list[tuple[int, tuple[str, str]]]] = defaultdict(list)
        for i, (pred, named_seq) in enumerate(zip(chunk_preds, chunk_seqs)):
            groups[_effective_hmm_restrict(pred, user_frozen)].append((i, named_seq))
        alignments: list[Any] = [None] * len(chunk_seqs)
        for eff_restrict, members in groups.items():
            group_seqs = [ns for _, ns in members]
            group_alns = run_hmmer(
                group_seqs, hmm_database=database, ncpu=1,
                bit_score_threshold=bit_score_threshold,
                hmmer_species=hmmer_species, restrict=eff_restrict,
            )
            for (orig_idx, _), aln in zip(members, group_alns):
                alignments[orig_idx] = aln
    else:
        alignments = run_hmmer(
            list(chunk_seqs), hmm_database=database, ncpu=1,
            bit_score_threshold=bit_score_threshold,
            hmmer_species=hmmer_species, restrict=user_frozen,
        )

    return number_sequences_from_alignment(
        chunk_seqs, alignments, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    )


def _hmm_pool_batch(
    batch_seqs: list[tuple[str, str]],
    pool: Any,
    ncpu: int,
    pre_profiles: list[Profile] | None,
    needs_preclass: bool,
    database: str,
    bit_score_threshold: float,
    scheme: str,
    restrict: frozenset[str] | set[str],
    assign_germline: bool,
    assign_d_gene: bool,
    assign_c_gene: bool,
    species: list[str] | None,
    hmmer_species: list[str] | None,
) -> list[SequenceResult]:
    """Dispatch one batch through the combined-worker HMMer path. Runs
    pre-classification on the main thread (needed only when user restrict spans
    H+KL), then fans (chunk_seqs, chunk_preds) out to workers."""
    if needs_preclass:
        assert pre_profiles is not None
        preds: list[str | None] = predict_chain_types(
            [s for _, s in batch_seqs], pre_profiles, bit_score_threshold, ncpu,
        )
    else:
        preds = [None] * len(batch_seqs)
    chunksize = max(1, math.ceil(len(batch_seqs) / ncpu))
    chunk_args = [
        (
            batch_seqs[i:i + chunksize],
            preds[i:i + chunksize],
            database, bit_score_threshold, scheme, restrict,
            assign_germline, assign_d_gene, assign_c_gene, species,
            hmmer_species,
        )
        for i in range(0, len(batch_seqs), chunksize)
    ]
    return list(_chain.from_iterable(pool.map(_hmm_align_and_number_worker, chunk_args)))


def _nw_align_and_number_worker(args: tuple[Any, ...]) -> list[SequenceResult]:
    """Combined profile-NW alignment + numbering worker for Pool.map.

    Accepts raw sequences and pre-filtered profiles; returns SequenceResult
    objects.  Combining both phases in one worker eliminates the ~455 MB
    state-vector IPC that would result from splitting alignment and numbering
    across separate Pool calls.
    """
    (
        chunk_seqs, sp_profiles, bit_score_threshold, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    ) = args
    alignments = [
        _process_sequence(seq, sp_profiles, bit_score_threshold)
        for _, seq in chunk_seqs
    ]
    return number_sequences_from_alignment(
        chunk_seqs, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species
    )


# Worker-local sp_profiles cache, set once per worker via Pool initializer so
# it isn't pickled into every pool.map call (see _nw_shared_worker).
_WORKER_SP_PROFILES: list[Profile] | None = None


def _nw_pool_init(sp_profiles: list[Profile]) -> None:
    global _WORKER_SP_PROFILES
    _WORKER_SP_PROFILES = sp_profiles


def _nw_shared_worker(args: tuple[Any, ...]) -> list[SequenceResult]:
    """profile-NW worker that reads sp_profiles from the worker-init global.

    Avoids re-pickling sp_profiles into every pool.map call; the initializer
    broadcasts the profiles once at Pool spawn time.
    """
    (
        chunk_seqs, bit_score_threshold, scheme, restrict,
        assign_germline, assign_d_gene, assign_c_gene, species,
    ) = args
    sp_profiles = _WORKER_SP_PROFILES
    assert sp_profiles is not None, "_nw_pool_init must set _WORKER_SP_PROFILES"
    alignments = [
        _process_sequence(seq, sp_profiles, bit_score_threshold)
        for _, seq in chunk_seqs
    ]
    return number_sequences_from_alignment(
        chunk_seqs, alignments, scheme, restrict, assign_germline, assign_d_gene, assign_c_gene, species
    )


def _hmmer_scan_batch(
    batch_seqs: list[tuple[str, str]],
    pre_profiles: list[Profile],
    ncpu: int,
    database: str,
    bit_score_threshold: float,
    hmmer_species: list[str] | None,
    user_restrict: frozenset[str] | set[str],
) -> list[Any]:
    """HMMER scan with score-only NW pre-classification to restrict profiles.

    Groups sequences by predicted chain-type class ('H', 'KL', or None) and
    runs a separate hmmscan per group with a narrowed profile set, then
    reassembles results in input order.  Sequences whose classification is
    uncertain (non-antibody, low score, or both H and KL above threshold)
    fall back to user_restrict unchanged — identical behaviour to no pre-
    classification.  HMMER multi-domain detection is fully preserved: a
    pre-classified H sequence can still have multiple H-domain hits.
    """
    user_frozen = frozenset(user_restrict)

    # Only pre-classify when the user restrict spans *both* H and KL classes.
    # If it is already narrowed to one class (e.g. restrict={'H'}), the
    # classification step would add NW overhead without reducing the HMMER
    # search space, so we skip it and go straight to a single hmmscan call.
    h_allowed  = bool(user_frozen & _H_RESTRICT)
    kl_allowed = bool(user_frozen & _KL_RESTRICT)
    if not (h_allowed and kl_allowed):
        return run_hmmer(
            batch_seqs,
            hmm_database=database,
            ncpu=ncpu,
            bit_score_threshold=bit_score_threshold,
            hmmer_species=hmmer_species,
            restrict=user_restrict,
        )

    raw_seqs = [seq for _, seq in batch_seqs]
    predictions = predict_chain_types(raw_seqs, pre_profiles, bit_score_threshold, ncpu)

    def _eff_restrict(pred: str | None) -> frozenset[str]:
        if pred == "H":
            narrowed = user_frozen & _H_RESTRICT
            return narrowed if narrowed else user_frozen
        if pred == "KL":
            narrowed = user_frozen & _KL_RESTRICT
            return narrowed if narrowed else user_frozen
        return user_frozen

    groups: dict[frozenset[str], list[tuple[int, tuple[str, str]]]] = defaultdict(list)
    for idx, (pred, named_seq) in enumerate(zip(predictions, batch_seqs)):
        groups[_eff_restrict(pred)].append((idx, named_seq))

    alignments: list[Any] = [None] * len(batch_seqs)
    for eff_restrict, members in groups.items():
        group_seqs = [ns for _, ns in members]
        group_alns = run_hmmer(
            group_seqs,
            hmm_database=database,
            ncpu=ncpu,
            bit_score_threshold=bit_score_threshold,
            hmmer_species=hmmer_species,
            restrict=eff_restrict,
        )
        for (orig_idx, _), aln in zip(members, group_alns):
            alignments[orig_idx] = aln
    return alignments


def number_sequence_from_alignment(
    state_vector: StateVector,
    sequence: str,
    scheme: str = "imgt",
    chain_type: str | None = None,
) -> tuple[_Numbering, int | None, int | None]:
    """
    Given you have an alignment. Give back the numbering

    @param state_vector: List of states from the hmm. Effectively these are imgt columns but CDR3 has not been redone.
    @param sequence: The original sequence string or list.
    @param scheme: The numbering scheme to apply
    @param chain_type: The type of chain to apply numbering for. Some schemes do not require this (IMGT). Others (e.g. Chothia) do.

    @return: A list of numbering identifier / amino acids tuples over the domain that has been numbered. The indices of the start (inclusive) and end point (exclusive) in the sequence for the numbering
    """
    scheme = scheme.lower()

    # Schemes that don't depend on chain_type use a None key
    lookup_key = (scheme, None if scheme in ("imgt", "aho") else chain_type)
    fn = _scheme_dispatch.get(lookup_key)
    if fn is None:
        raise SchemeError(
            f"Unimplemented numbering scheme {scheme!r} for chain {chain_type!r}"
        )
    return fn(state_vector, sequence, chain_type)


_DEFAULT_ALLOW = frozenset(["H", "K", "L", "A", "B", "G", "D"])


def number_sequences_from_alignment(
    sequences: list[tuple[str, str]],
    alignments: list[Any],
    scheme: str = "imgt",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
) -> list[SequenceResult]:
    """
    Apply a numbering scheme to sequences already aligned by run_hmmer.
    Returns list[SequenceResult].
    """
    results: list[SequenceResult] = []
    # (result_idx, domain_idx, state_vector, seq, chain_type, cdr3_aa, c_tail_aa, sp_hint)
    pending_germline: list[tuple[int, int, StateVector, str, str, str, str, str | None]] = []

    for (name, seq), (hit_table, state_vectors, details_list, top_score) in zip(
        sequences, alignments
    ):
        domains = []
        for state_vector, details in zip(state_vectors, details_list):
            details["scheme"] = scheme

            if state_vector and details["chain_type"] in restrict:
                if (
                    scheme != "imgt"
                    and details.get("species") in _VNAR_SPECIES_LABELS
                ):
                    raise SchemeError(
                        f"Shark VNAR domain (top HMM hit: "
                        f"{details['species']!r}) can only be numbered with the "
                        f"IMGT scheme; requested {scheme!r}. VNAR has a deleted "
                        "CDR2 and non-canonical framework, so Chothia/Kabat/"
                        "Martin/AHo positions are undefined for it. Re-run with "
                        "-s imgt, or filter shark sequences out of the input."
                    )
                try:
                    ct = details["chain_type"]
                    numbering, start, end = number_sequence_from_alignment(
                        state_vector,
                        seq,
                        scheme=scheme,
                        chain_type=ct,
                    )

                    domains.append(
                        DomainResult(
                            numbering=_CompactNumbering.from_pairs(numbering) if numbering else numbering,
                            start=start,
                            end=end,
                            chain_type=details["chain_type"],
                            species=details["species"],
                            scheme=scheme,
                            evalue=details["evalue"],
                            bitscore=details["bitscore"],
                            hmm_top_score=top_score,
                            germlines={},
                        )
                    )
                    if assign_germline:
                        domain = domains[-1]
                        cdr3 = domain.cdr3_aa or ""
                        c_tail = seq[end + 1:] if end is not None else ""
                        pending_germline.append(
                            (
                                len(results),
                                len(domains) - 1,
                                state_vector,
                                seq,
                                details["chain_type"],
                                cdr3,
                                c_tail,
                                details["species"],
                            )
                        )
                except Exception:
                    raise

        results.append(
            SequenceResult(
                sequence=seq,
                domains=domains,
                top_score=top_score,
                hit_table=hit_table,
            )
        )

    # Phase 2: batch germline assignment across all collected domains at once
    if pending_germline:
        domain_data = [_DomainSpec(sv, seq, ct, cdr3, c_tail, sp) for _, _, sv, seq, ct, cdr3, c_tail, sp in pending_germline]
        _t_germ = time.perf_counter()
        germline_results = _batch_germline_assignment(domain_data, species, assign_d_gene, assign_c_gene)
        logging.debug("[timing] Germline assignment (%d domains): %.3fs", len(pending_germline), time.perf_counter() - _t_germ)
        for (res_idx, dom_idx, _, _, _, _, _, _), germlines in zip(
            pending_germline, germline_results
        ):
            results[res_idx].domains[dom_idx].germlines = germlines

    return results


def _dedup_batch(batch: list[str]) -> tuple[list[tuple[str, str]], list[int]]:
    """Deduplicate a batch of sequences.

    Returns (unique_pairs, batch_to_unique) where unique_pairs is the list of
    (name, seq) tuples passed to the scanner and batch_to_unique[i] is the
    index in unique_pairs that corresponds to batch[i].
    """
    seen: dict[str, int] = {}
    unique_seqs: list[tuple[str, str]] = []
    batch_to_unique: list[int] = []
    for s in batch:
        idx = seen.get(s)
        if idx is None:
            idx = len(unique_seqs)
            seen[s] = idx
            unique_seqs.append((str(idx), s))
        batch_to_unique.append(idx)
    return unique_seqs, batch_to_unique


def number(
    sequences: "list[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 2_000,
    backend: str = "nw",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> GracerResults:
    """
    Accepts a list of amino-acid sequence strings, or a ``str`` / ``pathlib.Path``
    pointing to a FASTA (.fa/.fasta/.faa[.gz]), AIRR TSV (.tsv), CSV (.csv), or
    Parquet (.parquet) file. Returns GracerResults, one SequenceResult per
    input sequence in the same order.

    When a path is passed, per-sequence IDs are extracted from the FASTA
    description or the tabular ``id_column`` (falling back to row index) and
    threaded into the returned :class:`GracerResults`, so ``result.to_pandas()``
    populates ``sequence_id`` with them.

    backend selects the alignment engine:
      "nw"       – profile Needleman-Wunsch (default, single domain only).
      "hmmer"    – pyhmmer hmmscan (supports multi-domain).
      "igblastp" – NCBI IgBLAST protein pipeline (AA input; scheme is ignored).
      "igblastn" – NCBI IgBLAST nucleotide pipeline (NT input; scheme is ignored).

    ``species=None`` considers every species present in the loaded database
    for both HMM/NW profile scanning and germline scoring. Pass an explicit
    list (e.g. ``["Homo sapiens"]``) to restrict both — the scan runs only
    against the matching profiles, which is faster for multi-species
    databases and prevents off-species classification.

    ``ncpu`` accepts ``None`` or ``0`` to use all available cores.

    ``bit_score_threshold`` is applied to both HMMER bitscores and NW log2-odds
    (same scale within a small offset). Ignored by igblast backends.

    ``batch_size`` controls how many unique sequences are passed to the scanner at once.
    """
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )

    sequence_ids: list[str] | None = None
    if isinstance(sequences, (str, Path)):
        pairs = list(_stream_id_seq_from_file(
            sequences, sequence_column=sequence_column, id_column=id_column,
        ))
        sequence_ids = [i for i, _ in pairs]
        sequences = [s for _, s in pairs]

    if not ncpu:  # None or 0 both mean "use all cores" — align with CLI's ncpu=0 convention.
        ncpu = os.cpu_count() or 1

    if backend == "igblastp":
        from .annotation.igblast import run_igblastp
        for s in sequences:
            validate_sequence(s)
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(
            run_igblastp(named, species=species, restrict=restrict, ncpu=ncpu),
            sequence_ids=sequence_ids,
        )

    if backend == "igblastn":
        from .annotation.igblast import run_igblastn
        named = [(str(i), s) for i, s in enumerate(sequences)]
        return GracerResults(
            run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu),
            sequence_ids=sequence_ids,
        )

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    _ensure_loaded()

    # Global dedup distinguishes number() from stream() (which dedups
    # per batch only). Identical sequences across the full input are scanned once.
    seen: dict[str, int] = {}
    unique_inputs: list[str] = []
    original_to_unique: list[int] = []
    for s in sequences:
        if s not in seen:
            seen[s] = len(unique_inputs)
            unique_inputs.append(s)
        original_to_unique.append(seen[s])

    # Validate after dedup so heavily-duplicated inputs pay the check once per
    # distinct sequence, not once per row. Still fails fast — before any HMM
    # scan or pool spawn.
    for s in unique_inputs:
        validate_sequence(s)

    n_unique = len(unique_inputs)
    logging.info(
        "[1/2] Scanning %d unique sequence(s) with HMM (batch_size=%d)...",
        n_unique,
        batch_size,
    )
    _t_hmm = time.perf_counter()
    unique_results: list[SequenceResult] = []
    # `species` filters both the HMM/NW profile set (scan efficiency + no
    # off-species classification) and germline scoring. Previously it was
    # gated on `assign_germline`, which made the scan filter a no-op for
    # users who wanted to restrict classification without paying for
    # germline assignment.
    _hmmer_species = species

    if backend == "nw" and ncpu > 1:
        # run_gracer accumulates all results anyway, so the per-batch loop only
        # adds serial pool.map overhead here (stream_gracer still batches for
        # bounded memory). Dispatch every unique sequence in a single pool.map;
        # sp_profiles is broadcast once via Pool initializer instead of being
        # re-pickled into each worker call.
        sp_profiles = get_filtered_profiles(database, _hmmer_species, restrict)
        all_named = [(str(i), s) for i, s in enumerate(unique_inputs)]
        # Over-subscribe chunks (4× ncpu) so Pool's dynamic work-stealing masks
        # per-chunk time variance. Single chunk-per-worker leaves the slowest
        # chunk (long CDR3s, harder sequences) on the critical path; finer
        # chunks let idle workers pick up more work while the slow one runs.
        n_chunks = max(ncpu, ncpu * 4)
        chunksize = max(1, math.ceil(len(all_named) / n_chunks))
        worker_args = [
            (
                all_named[i:i + chunksize],
                bit_score_threshold,
                scheme,
                restrict,
                assign_germline,
                assign_d_gene,
                assign_c_gene,
                species,
            )
            for i in range(0, len(all_named), chunksize)
        ]
        with _POOL_CTX.Pool(ncpu, initializer=_nw_pool_init, initargs=(sp_profiles,)) as pool:
            unique_results = list(
                _chain.from_iterable(pool.map(_nw_shared_worker, worker_args))
            )
    elif backend == "hmmer" and ncpu > 1:
        # Dispatch every unique sequence in a single pool.map — number() keeps
        # all results in memory anyway, so the per-batch loop only added serial
        # pool.map coordination overhead. Over-subscribe chunks (4× ncpu) so
        # Pool's dynamic work-stealing masks per-chunk time variance from long
        # CDR3s / harder sequences. stream() still batches for bounded memory.
        user_frozen = frozenset(restrict)
        needs_preclass = bool(user_frozen & _H_RESTRICT) and bool(user_frozen & _KL_RESTRICT)
        all_named = [(str(i), s) for i, s in enumerate(unique_inputs)]
        if len(all_named) < _POOL_THRESHOLD_HMMER:
            # Tiny input: Pool spawn cost dominates; run serially on main.
            pre_profiles = (
                get_filtered_profiles(database, _hmmer_species, restrict=None)
                if needs_preclass else []
            )
            alignments = _hmmer_scan_batch(
                all_named, pre_profiles, ncpu, database,
                bit_score_threshold, _hmmer_species, restrict,
            )
            unique_results = number_sequences_from_alignment(
                all_named, alignments, scheme, restrict,
                assign_germline, assign_d_gene, assign_c_gene, species,
            )
        else:
            pre_profiles = (
                get_filtered_profiles(database, _hmmer_species, restrict=None)
                if needs_preclass else None
            )
            species_prefix = (
                tuple(label_to_key(s) for s in _hmmer_species)
                if _hmmer_species else None
            )
            if needs_preclass:
                preds: list[str | None] = predict_chain_types(
                    unique_inputs, pre_profiles, bit_score_threshold, ncpu,
                )
            else:
                preds = [None] * len(all_named)
            n_chunks = max(ncpu, ncpu * 4)
            chunksize = max(1, math.ceil(len(all_named) / n_chunks))
            chunk_args = [
                (
                    all_named[i:i + chunksize],
                    preds[i:i + chunksize],
                    database, bit_score_threshold, scheme, restrict,
                    assign_germline, assign_d_gene, assign_c_gene, species,
                    _hmmer_species,
                )
                for i in range(0, len(all_named), chunksize)
            ]
            with _POOL_CTX.Pool(
                ncpu, initializer=_hmm_pool_init,
                initargs=(database, user_frozen, species_prefix),
            ) as pool:
                unique_results = list(
                    _chain.from_iterable(pool.map(_hmm_align_and_number_worker, chunk_args))
                )
    else:
        # Serial path: ncpu == 1 (nw or hmmer).
        pre_profiles = (
            get_filtered_profiles(database, _hmmer_species, restrict=None)
            if backend == "hmmer" else []
        )
        for batch in _grouper(batch_size, unique_inputs):
            batch_seqs = [(str(i), s) for i, s in enumerate(batch)]
            if backend == "hmmer":
                alignments = _hmmer_scan_batch(
                    batch_seqs, pre_profiles, 1, database,
                    bit_score_threshold, _hmmer_species, restrict,
                )
            else:
                alignments = run_profile_nw(
                    batch_seqs, ncpu=1, hmm_database=database,
                    bit_score_threshold=bit_score_threshold,
                    hmmer_species=_hmmer_species, restrict=restrict,
                )
            unique_results.extend(number_sequences_from_alignment(
                batch_seqs, alignments, scheme, restrict,
                assign_germline, assign_d_gene, assign_c_gene, species,
            ))

    logging.debug("[timing] Total HMM+numbering: %.3fs", time.perf_counter() - _t_hmm)

    if backend == "nw":
        _maybe_notify_nw_truncation(unique_results)

    return GracerResults([
        SequenceResult(
            sequence=s,
            domains=unique_results[unique_idx].domains,
            top_score=unique_results[unique_idx].top_score,
            hit_table=unique_results[unique_idx].hit_table,
        )
        for s, unique_idx in zip(sequences, original_to_unique)
    ], sequence_ids=sequence_ids)


def stream(
    input: "Iterable[str] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 2_000,
    backend: str = "nw",
    sequence_column: str = "sequence_aa",
) -> Iterator[SequenceResult]:
    """
    Generator variant of :func:`number`. Yields one SequenceResult per input
    sequence in order, processing in batches of ``batch_size``.

    ``input`` may be:
      - an iterable of amino-acid sequence strings (list, generator,
        pandas Series, etc.), or
      - a ``str`` / ``pathlib.Path`` pointing to a FASTA (.fa/.fasta/.faa,
        optionally .gz), AIRR TSV (.tsv), CSV (.csv), or Parquet (.parquet)
        file. Tabular inputs must contain a ``sequence_column`` column
        (default ``sequence_aa``). FASTA is streamed record-by-record;
        tabular formats are loaded via pandas then iterated.

    Peak memory is O(``batch_size``) for FASTA and iterable inputs. Tabular
    inputs are limited by pandas' whole-file read.

    Trade-off vs :func:`number`: deduplication is per-batch only. Identical
    sequences that land in different batches are each scanned independently.
    Sequence IDs are not tracked — use :func:`stream_with_ids` if you need
    ``(id, result)`` pairs (e.g. to preserve FASTA record IDs).

    See :func:`number` for full parameter semantics.
    """
    if backend not in valid_backends:
        raise ValueError(
            f"Unknown backend: {backend!r}. Choose from: {', '.join(sorted(valid_backends))}."
        )
    if isinstance(input, (str, Path)):
        sequences: Iterable[str] = _stream_sequences_from_file(
            input, sequence_column=sequence_column
        )
    else:
        sequences = input
    return _stream_iter(
        sequences,
        ncpu=ncpu,
        scheme=scheme,
        database=database,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        species=species,
        bit_score_threshold=bit_score_threshold,
        batch_size=batch_size,
        backend=backend,
    )


def _stream_iter(
    sequences: Iterable[str],
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 2_000,
    backend: str = "nw",
) -> Iterator[SequenceResult]:
    """Internal streaming implementation. Callers should use :func:`stream`."""
    if not ncpu:  # None or 0 both mean "use all cores" — align with CLI's ncpu=0 convention.
        ncpu = os.cpu_count() or 1

    if backend == "igblastp":
        from .annotation.igblast import run_igblastp
        for batch in _grouper(batch_size, sequences):
            for s in batch:
                validate_sequence(s)
            named = [(str(i), s) for i, s in enumerate(batch)]
            yield from run_igblastp(named, species=species, restrict=restrict, ncpu=ncpu)
        return

    if backend == "igblastn":
        from .annotation.igblast import run_igblastn
        for batch in _grouper(batch_size, sequences):
            named = [(str(i), s) for i, s in enumerate(batch)]
            yield from run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu)
        return

    scheme = scheme.lower()
    if scheme not in valid_schemes:
        raise SchemeError(
            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
        )
    _ensure_loaded()

    # `species` filters both the HMM/NW profile set (scan efficiency + no
    # off-species classification) and germline scoring. Previously it was
    # gated on `assign_germline`, which made the scan filter a no-op for
    # users who wanted to restrict classification without paying for
    # germline assignment.
    _hmmer_species = species

    def _yield_batch(
        unique_results: list[SequenceResult],
        batch: list[str],
        batch_to_unique: list[int],
    ) -> Iterator[SequenceResult]:
        if backend == "nw":
            _maybe_notify_nw_truncation(unique_results)
        for s, unique_idx in zip(batch, batch_to_unique):
            r = unique_results[unique_idx]
            yield SequenceResult(
                sequence=s,
                domains=r.domains,
                top_score=r.top_score,
                hit_table=r.hit_table,
            )

    if backend == "nw" and ncpu > 1:
        sp_profiles = get_filtered_profiles(database, _hmmer_species, restrict)
        with _POOL_CTX.Pool(ncpu) as pool:
            for batch in _grouper(batch_size, sequences):
                unique_seqs, batch_to_unique = _dedup_batch(batch)
                for _, s in unique_seqs:
                    validate_sequence(s)
                chunksize = max(1, math.ceil(len(unique_seqs) / ncpu))
                worker_args = [
                    (
                        unique_seqs[i:i + chunksize],
                        sp_profiles,
                        bit_score_threshold,
                        scheme,
                        restrict,
                        assign_germline,
                        assign_d_gene,
                        assign_c_gene,
                        species,
                    )
                    for i in range(0, len(unique_seqs), chunksize)
                ]
                unique_results = list(
                    _chain.from_iterable(pool.map(_nw_align_and_number_worker, worker_args))
                )
                yield from _yield_batch(unique_results, batch, batch_to_unique)
    elif backend == "hmmer" and ncpu > 1:
        user_frozen = frozenset(restrict)
        needs_preclass = bool(user_frozen & _H_RESTRICT) and bool(user_frozen & _KL_RESTRICT)
        pre_profiles = (
            get_filtered_profiles(database, _hmmer_species, restrict=None)
            if needs_preclass else None
        )
        species_prefix = (
            tuple(label_to_key(s) for s in _hmmer_species)
            if _hmmer_species else None
        )
        with _POOL_CTX.Pool(
            ncpu, initializer=_hmm_pool_init,
            initargs=(database, user_frozen, species_prefix),
        ) as pool:
            for batch in _grouper(batch_size, sequences):
                unique_seqs, batch_to_unique = _dedup_batch(batch)
                for _, s in unique_seqs:
                    validate_sequence(s)
                if len(unique_seqs) >= _POOL_THRESHOLD_HMMER:
                    unique_results = _hmm_pool_batch(
                        unique_seqs, pool, ncpu, pre_profiles, needs_preclass,
                        database, bit_score_threshold, scheme, restrict,
                        assign_germline, assign_d_gene, assign_c_gene, species,
                        _hmmer_species,
                    )
                else:
                    alignments = _hmmer_scan_batch(
                        unique_seqs, pre_profiles or [], ncpu, database,
                        bit_score_threshold, _hmmer_species, restrict,
                    )
                    unique_results = number_sequences_from_alignment(
                        unique_seqs, alignments, scheme, restrict,
                        assign_germline, assign_d_gene, assign_c_gene, species,
                    )
                yield from _yield_batch(unique_results, batch, batch_to_unique)
    else:
        # Serial: ncpu == 1.
        pre_profiles = (
            get_filtered_profiles(database, _hmmer_species, restrict=None)
            if backend == "hmmer" else []
        )
        for batch in _grouper(batch_size, sequences):
            unique_seqs, batch_to_unique = _dedup_batch(batch)
            for _, s in unique_seqs:
                validate_sequence(s)
            if backend == "hmmer":
                alignments = _hmmer_scan_batch(
                    unique_seqs, pre_profiles, 1, database,
                    bit_score_threshold, _hmmer_species, restrict,
                )
            else:
                alignments = run_profile_nw(
                    unique_seqs, ncpu=1, hmm_database=database,
                    bit_score_threshold=bit_score_threshold,
                    hmmer_species=_hmmer_species, restrict=restrict,
                )
            unique_results = number_sequences_from_alignment(
                unique_seqs, alignments, scheme, restrict,
                assign_germline, assign_d_gene, assign_c_gene, species,
            )
            yield from _yield_batch(unique_results, batch, batch_to_unique)


def number_dataframe(
    df: Any,
    sequence_column: str = "sequence_aa",
    annotate_regions: bool = False,
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 2_000,
    backend: str = "nw",
) -> Any:
    """Number a pandas DataFrame and return a new DataFrame with the
    original columns joined to gracer's AIRR-style output columns.

    ``df`` must contain a column named ``sequence_column`` (default
    ``sequence_aa``) with amino-acid sequence strings. Rows are duplicated
    when a sequence yields multiple domains (relevant to the ``hmmer``
    backend); sequences with no domain hits produce one row with
    ``annotated=False``.

    Column name collisions between the input DataFrame and gracer's output
    are resolved by keeping the input value and dropping the duplicate.
    """
    if sequence_column not in df.columns:
        raise ValueError(f"DataFrame must have a {sequence_column!r} column.")

    input_df = df.reset_index(drop=True).copy()
    _row_key = "__gracer_row_idx__"
    input_df[_row_key] = range(len(input_df))

    results = list(
        stream(
            input_df[sequence_column],
            ncpu=ncpu,
            scheme=scheme,
            database=database,
            restrict=restrict,
            assign_germline=assign_germline,
            assign_d_gene=assign_d_gene,
            assign_c_gene=assign_c_gene,
            species=species,
            bit_score_threshold=bit_score_threshold,
            batch_size=batch_size,
            backend=backend,
        )
    )
    annotated = to_dataframe(
        results,
        seq_ids=list(range(len(input_df))),
        annotate_regions=annotate_regions,
    )
    annotated = annotated.rename(columns={"sequence_id": _row_key})

    input_cols = set(input_df.columns)
    dupes = [c for c in annotated.columns if c in input_cols and c != _row_key]
    if dupes:
        annotated = annotated.drop(columns=dupes)

    merged = input_df.merge(annotated, on=_row_key, how="left")
    return merged.drop(columns=[_row_key])


def _iter_id_seq_pairs(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    sequence_column: str,
    id_column: str,
) -> Iterator[tuple[str, str]]:
    """Normalise the four accepted input shapes into a stream of ``(id, seq)``:

    - ``str``/``Path``: dispatch to :func:`_stream_id_seq_from_file`.
    - ``Iterable[tuple[str, str]]``: passed through unchanged.
    - ``Iterable[str]``: paired with a stringified 0-based index.

    Auto-detection of `(str, str)` vs `str` is done on the first element via
    ``next()``; the peeked item is re-emitted so no data is lost.
    """
    if isinstance(input, (str, Path)):
        yield from _stream_id_seq_from_file(input, sequence_column=sequence_column, id_column=id_column)
        return

    it: Iterator[Any] = iter(input)
    try:
        first = next(it)
    except StopIteration:
        return

    if isinstance(first, tuple) and len(first) == 2:
        yield (str(first[0]), str(first[1]))
        for item in it:
            yield (str(item[0]), str(item[1]))
        return

    # Bare string sequences — synthesise row-index ids.
    yield ("0", str(first))
    for i, seq in enumerate(it, start=1):
        yield (str(i), str(seq))


def stream_with_ids(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 2_000,
    backend: str = "nw",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
) -> Iterator[tuple[str, SequenceResult]]:
    """Streaming variant of :func:`stream` that also yields per-sequence
    IDs, so results can be written to AIRR output without buffering an ID list
    up front.

    ``input`` accepts the same shapes as :func:`stream`, plus an iterable of
    ``(id, sequence)`` tuples. IDs come from:

    - FASTA: first whitespace-separated token of the record description.
    - Tabular: ``id_column`` value if present, else a 0-based row index.
    - Iterable of str: 0-based enumeration index.
    - Iterable of ``(id, seq)`` tuples: passed through unchanged.

    Peak memory remains O(``batch_size``) — IDs travel through a bounded
    in-memory queue matched to the streaming batch.
    """
    from collections import deque

    id_seq_iter = _iter_id_seq_pairs(input, sequence_column, id_column)
    id_queue: deque[str] = deque()

    def _seq_gen() -> Iterator[str]:
        for id_, seq in id_seq_iter:
            id_queue.append(id_)
            yield seq

    for result in stream(
        _seq_gen(),
        ncpu=ncpu,
        scheme=scheme,
        database=database,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        species=species,
        bit_score_threshold=bit_score_threshold,
        batch_size=batch_size,
        backend=backend,
    ):
        yield id_queue.popleft(), result


def _infer_output_format(outfile: str) -> str:
    """Return ``'tsv'`` / ``'csv'`` / ``'parquet'`` from the ``outfile`` suffix.

    Accepts ``.gz`` for TSV/CSV; Parquet compression is baked in.
    Returns ``'tsv'`` for ``'-'`` (stdout) and for any unknown suffix.
    """
    if outfile == "-":
        return "tsv"
    suffix = Path(outfile).suffix.lower()
    is_gz = suffix == ".gz"
    base = Path(Path(outfile).stem).suffix.lower() if is_gz else suffix
    if base == ".parquet":
        return "parquet"
    if base == ".csv":
        return "csv"
    return "tsv"


def annotate(
    input: "Iterable[str] | Iterable[tuple[str, str]] | str | Path",
    outfile: str,
    ncpu: int | None = None,
    scheme: str = "imgt",
    database: str = "germline",
    restrict: frozenset[str] | set[str] = _DEFAULT_ALLOW,
    assign_germline: bool = False,
    assign_d_gene: bool = False,
    assign_c_gene: bool = False,
    species: list[str] | None = None,
    bit_score_threshold: float = 80,
    batch_size: int = 2_000,
    backend: str = "nw",
    sequence_column: str = "sequence_aa",
    id_column: str = "sequence_id",
    annotate_regions: bool = False,
) -> None:
    """End-to-end file-in-file-out: reads ``input`` (FASTA/CSV/TSV/Parquet
    path, iterable of sequences, or iterable of ``(id, seq)`` tuples), streams
    through gracer, and writes AIRR-format ``outfile``.

    Output format is inferred from ``outfile``'s suffix:
    ``.tsv[.gz]`` → TSV, ``.csv[.gz]`` → CSV, ``.parquet`` → Parquet.
    Pass ``"-"`` to write TSV to stdout.

    Peak memory is O(``batch_size``) both for input reading and for gracer's
    compute; the intermediate parquet chunks used by the writer add O(50k) rows.
    """
    fmt = _infer_output_format(outfile)
    writer = {
        "tsv": airr_tsv_output,
        "csv": airr_csv_output,
        "parquet": airr_parquet_output,
    }[fmt]

    labelled = stream_with_ids(
        input,
        ncpu=ncpu,
        scheme=scheme,
        database=database,
        restrict=restrict,
        assign_germline=assign_germline,
        assign_d_gene=assign_d_gene,
        assign_c_gene=assign_c_gene,
        species=species,
        bit_score_threshold=bit_score_threshold,
        batch_size=batch_size,
        backend=backend,
        sequence_column=sequence_column,
        id_column=id_column,
    )
    writer(labelled, outfile, annotate_regions=annotate_regions)
