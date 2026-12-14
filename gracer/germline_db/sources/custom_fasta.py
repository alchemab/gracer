"""
Process user-supplied custom FASTA files (nucleotide or amino acid) and
distribute them into the per-species per-chain FASTA files expected by
alignments/formatting.py.

Headers must follow IMGT format:
    ACCESSION|ALLELE|SPECIES|FUNCTIONALITY|REGION|...(10 fields)|partial|...

NT sequences are translated codon-by-codon; IMGT gap characters (.) in
V-REGION sequences are preserved in the AA output. AA sequences are
upper-cased and '-' is read as the IMGT gap '.'. NT V, J and D records
are also written to fasta_nt/, as the remote sources' are, for the igblastn
database and germlines/: V genes with any gaps they carry, J and D ungapped.
"""

import codecs
from pathlib import Path
from typing import Iterator, TextIO

from gracer.exceptions import CustomFastaError

from ...io import parse_fasta
from ...loci import LOCUS_TO_CHAIN
from .. import is_safe_species_key, label_to_key
from .._imgt import (
    GENE_PREFIXES,
    GERMLINE_AA_CHARS,
    IMGT_FIELDS,
    REGION_GENE,
    allele_loci,
    d_stops_excluded,
    excluded_by_filters,
)
from ..builder._common import _examples, _report, _warn
from ..translate import _d_six_frame, _j_frame, _translate, _translate_gapped_nt

# Custom FASTA may also carry C genes, which no remote source supplies
# through this path; the formatter reads them for every chain.
_ALLELE_CHAIN: dict[str, str] = {
    **{prefix: chain for prefix, (chain, _) in GENE_PREFIXES.items()},
    **{f"{locus}C": chain for locus, chain in LOCUS_TO_CHAIN.items()},
}
_REGION_GENE: dict[str, str] = {**REGION_GENE, "C-REGION": "C"}

# Validation thresholds
_HEADER_SKIP_MAX_RATIO = 0.25  # fail if >25% of records have unusable headers
# A V-REGION ungapped: a V with both Cys in the IMGT frame has >= ~85, the
# longest IMGT V-REGIONs ~110; nucleotides read as protein run ~300.
_V_MIN_AA_LEN = 80
_V_MAX_AA_LEN = 130
_J_MIN_AA_LEN = 8
_J_MAX_AA_LEN = 30


def _infer_chain(allele: str) -> str | None:
    return _ALLELE_CHAIN.get(allele[:4].upper())


# Letters no nucleotide code uses (IUPAC's ambiguity codes cover the rest).
_PROTEIN_ONLY = frozenset("EFIJLOPQZ")


def _file_is_nt(sequences: list[str]) -> bool:
    """Whether a file's sequences are nucleotides, judged on the whole file:
    one record misleads both ways (a short protein D such as ``GTG`` is all
    bases; a nucleotide with an IUPAC code such as ``R`` looks like protein).
    Protein when any letter is one no nucleotide code uses, else nucleotide
    when nearly every letter is a plain base."""
    letters = "".join(sequences).upper().replace(".", "").replace("-", "")
    if not letters or _PROTEIN_ONLY & set(letters):
        return False
    bases = sum(letters.count(b) for b in "ACGTUN")
    return bases >= 0.9 * len(letters)


def _record_is_nt(sequence: str, file_nt: bool) -> bool:
    """Whether one record is nucleotide: decided by the record when it is
    clear (a protein-only letter; or 9 or more letters, every one a plain
    base, which a protein almost never is), else by its file (*file_nt*), so
    a file may still mix amino-acid V and J with nucleotide D."""
    letters = set(sequence.upper()) - {".", "-"}
    if letters & _PROTEIN_ONLY:
        return False
    if letters <= set("ACGTUN") and len(sequence.replace(".", "").replace("-", "")) >= 9:
        return True
    return file_nt


# Leading bytes that identify a container the user needs to unpack first.
# A compressed germline FASTA is the most common way this function gets handed
# something it cannot read.
_COMPRESSED_MAGIC: tuple[tuple[bytes, str, str], ...] = (
    (b"\x1f\x8b", "gzip", "gunzip"),
    (b"BZh", "bzip2", "bunzip2"),
    (b"\xfd7zXZ\x00", "xz", "unxz"),
    (b"PK\x03\x04", "zip", "unzip"),
    (b"\x28\xb5\x2f\xfd", "zstandard", "unzstd"),
)

_PREFLIGHT_BYTES = 4096


def _preflight(path: Path) -> None:
    """Fail with an actionable message if *path* is not readable UTF-8 text.

    Without this, a compressed or binary file surfaces as a bare
    UnicodeDecodeError from the codec, and a non-FASTA text file as the
    parser's "must start with a '>' header line" — neither of which tells the
    user what to do. Blank lines before the first header are fine.
    """
    file_name = path.name
    try:
        with open(path, "rb") as fh:
            head = fh.read(_PREFLIGHT_BYTES)
    except PermissionError:
        raise CustomFastaError(
            f"Cannot read {file_name}: permission denied. Check the file's "
            "permissions and try again."
        ) from None
    except OSError as exc:
        raise CustomFastaError(f"Cannot read {file_name}: {exc.strerror}.") from None

    if not head.strip():
        raise CustomFastaError(f"{file_name} is empty.")

    for magic, fmt, tool in _COMPRESSED_MAGIC:
        if head.startswith(magic):
            raise CustomFastaError(
                f"{file_name} is {fmt}-compressed, not plain text. "
                f"Decompress it first (e.g. `{tool} {file_name}`) and pass the "
                "resulting FASTA."
            )

    # UTF-16/32 carry a BOM and decode as garbage under UTF-8. A UTF-8 BOM is
    # fine and is stripped at read time by the utf-8-sig codec.
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise CustomFastaError(f"{file_name} looks UTF-16 encoded. Re-save it as plain UTF-8 text.")

    if b"\x00" in head:
        raise CustomFastaError(f"{file_name} appears to be a binary file, not a text FASTA.")

    # Decode incrementally so a multi-byte character straddling the 4 KB
    # boundary is not mistaken for invalid input.
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        text = decoder.decode(head, False)
    except UnicodeDecodeError:
        raise CustomFastaError(
            f"{file_name} is not valid UTF-8 text. If it is a FASTA exported "
            "from another tool, re-save it as plain UTF-8."
        ) from None

    stripped = text.lstrip("\ufeff \t\r\n")  # \ufeff = UTF-8 BOM
    if stripped and not stripped.startswith(">"):
        first_line = stripped.splitlines()[0][:60]
        raise CustomFastaError(
            f"{file_name} does not look like a FASTA file: the first non-blank "
            f"line is {first_line!r}, expected a header starting with '>'."
        )


def _iter_records(handle: TextIO, file_name: str) -> Iterator[tuple[str, str]]:
    """Yield ``(title, sequence)`` FASTA records (io.parse_fasta), converting
    parser blow-ups into CustomFastaError.

    _preflight only inspects the first few KB, so corruption or a bad encoding
    further into a large file still has to be caught here.
    """
    try:
        yield from parse_fasta(handle)
    except UnicodeDecodeError:
        raise CustomFastaError(
            f"{file_name} is not valid UTF-8 text beyond its first few "
            "kilobytes; it may be binary or truncated."
        ) from None
    except ValueError as exc:
        raise CustomFastaError(f"Could not parse {file_name} as FASTA: {exc}") from None


def _without_strain(label: str) -> str:
    """*label* without an IMGT strain suffix (``Rattus norvegicus_BN/SsNHsdMCW``
    → ``Rattus norvegicus``), so each strain is not a species of its own and a
    ``/`` in a strain name does not make the label unusable as a filename.

    IMGT writes ``Genus species_Strain``; that shape, a space before the
    first ``_``, loses its suffix, so a label spelled ``Homo_sapiens`` stays.
    Immcantation's copies of IMGT spell it ``Mus_musculus_C57BL/6``: an
    underscored label loses what follows its second ``_`` unless that is a
    subspecies (lower-case letters only), so ``Canis_lupus_familiaris`` stays."""
    head, sep, _ = label.partition("_")
    if sep and " " in head.strip():
        return head.strip()
    words = label.split("_")
    rest = "".join(words[2:])
    if " " not in label and len(words) > 2 and not (rest.isalpha() and rest.islower()):
        return "_".join(words[:2])
    return label


def _written_labels(fasta_dir: Path) -> dict[str, str]:
    """Each species already written under *fasta_dir* (remote sources, earlier
    custom files), by its case-folded key → the label its headers spell."""
    labels: dict[str, str] = {}
    for path in sorted(fasta_dir.glob("*.fasta")):
        with open(path, encoding="utf-8") as handle:
            header = handle.readline()
        parts = header[1:].split("|") if header.startswith(">") else []
        if len(parts) > 2 and parts[2].strip():
            labels.setdefault(label_to_key(path.stem[:-3]).casefold(), parts[2].strip())
    return labels


def process_custom_fasta(
    file_path: str | Path,
    output_dir: str | Path,
    is_nt: bool | None = None,
    exclude_pseudogenes: bool = False,
    exclude_partial: str = "none",
) -> set[str]:
    """
    Parse *file_path* (IMGT-formatted FASTA, NT or AA) and append each
    sequence to the correct ``{species_key}_{chain}{gene_type}.fasta`` file
    under *output_dir*/fasta/.

    *is_nt*  None = auto-detect (see :func:`_record_is_nt`), True/False = override.

    *exclude_pseudogenes* and *exclude_partial* are the build's filters
    (see ``_imgt.excluded_by_filters``). Records they remove are
    skipped before the checks below, so a non-functional reference in a file
    downloaded from IMGT does not fail the build it would never have reached.

    A record carrying a character other than the 20 amino acids and the gap
    '.' once translated (an ambiguous codon or residue, 'X', '*'; D genes may
    carry 'X') is skipped with a warning naming it, as one such IMGT allele
    (human IGHV1-2*03) failed the whole file; alignment formatting would
    otherwise drop it without a word.

    Returns the set of species keys (e.g. ``"Homo_sapiens"``) encountered.

    Raises ``CustomFastaError`` if any of these conditions hold for *file_path*:
      * it is unreadable, empty, compressed, binary, or not FASTA at all;
      * no usable records were written;
      * more than 25% of records had unrecognisable headers;
      * any V-REGION has an implausible AA length outside 80-130 residues,
        or any J-REGION outside 8-30;
      * any species field cannot be used as a filename component.
    """
    fasta_dir = Path(output_dir) / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)

    file_name = Path(file_path).name
    custom_species: set[str] = set()
    written = 0
    header_skips: list[str] = []
    bad_v: list[str] = []
    bad_j: list[str] = []
    bad_species: list[str] = []
    bad_chars: list[str] = []
    bad_d: list[str] = []
    short_d: list[str] = []
    filtered = 0
    # One spelling per species: "homo sapiens" or "Homo  sapiens" was a
    # species of its own, and beside "Homo_sapiens" in one file its alleles
    # overwrote each other's without the duplicate warning.
    labels = _written_labels(fasta_dir)
    folded: dict[str, str] = {}

    _preflight(Path(file_path))

    # utf-8-sig transparently strips a UTF-8 BOM, which tools on Windows add and
    # which would otherwise hide the leading '>' from the parser.
    with open(file_path, "r", encoding="utf-8-sig") as handle:
        records = list(_iter_records(handle, file_name))
    file_nt = _file_is_nt([sequence for _, sequence in records]) if is_nt is None else is_nt
    for title, sequence in records:
        # Stripped once and written back stripped: read_alignment matches
        # the fields exactly, so a padded ' V-REGION ' or species written
        # as given failed the build or became a different database key.
        parts = [p.strip() for p in title.split("|")]
        clean_header = "|".join(parts)
        fields = dict(zip(IMGT_FIELDS, parts))

        allele = fields.get("allele", "").strip()
        species_label = " ".join(_without_strain(fields.get("species", "")).split())
        if species_label:
            spelled = labels.setdefault(label_to_key(species_label).casefold(), species_label)
            if spelled != species_label:
                folded[species_label] = spelled
                species_label = spelled
        if len(parts) > 2:
            parts[2] = species_label
            clean_header = "|".join(parts)
        region = fields.get("region", "").strip()

        record_id = (title.split() or ["<unnamed>"])[0]

        if not allele or not species_label or len(parts) < 5:
            header_skips.append(record_id)
            continue

        chain_type = _infer_chain(allele)
        gene_type = _REGION_GENE.get(region)

        if chain_type is None or gene_type is None:
            header_skips.append(allele or record_id)
            continue

        if excluded_by_filters(fields, exclude_pseudogenes, exclude_partial):
            filtered += 1
            continue

        seq_is_nt = _record_is_nt(sequence, file_nt) if is_nt is None else is_nt
        ungapped_nt = (
            sequence.upper().replace(".", "").replace("-", "")
            if seq_is_nt and gene_type in ("V", "J", "D")
            else ""
        )
        # A V keeps its gaps in fasta_nt/ for germlines/; the formatter
        # strips them for database.json.
        fasta_nt_seq = (
            sequence.upper().replace("-", ".") if ungapped_nt and gene_type == "V" else ungapped_nt
        )
        # (allele, sequence) to write: one, except a nucleotide D, which
        # goes in as GENE-DB's do, six frames each named with its frame
        # (_f1.._rf3), since D calls score the forward frames by name.
        frames: list[tuple[str, str]] = []
        if seq_is_nt and gene_type == "D":
            frames = _d_six_frame(allele, sequence.upper().replace("-", "").replace(".", ""))
            if not frames:
                # No frame of 3+ residues: it was written empty, and a
                # D call then failed on it.
                short_d.append(allele)
                continue
            sequence = "".join(aa for _, aa in frames)
        elif seq_is_nt:
            # codon_start, as GENE-DB reads it: the FR4-motif rescue in
            # _j_frame misses J genes with a non-canonical motif (human
            # TRAJ16 FARG, TRAJ35 CGSG), which frame 0 then mistranslates.
            codon_start = fields.get("codon_start", "")
            declared = int(codon_start) - 1 if codon_start in ("1", "2", "3") else 0
            sequence = (
                _translate_gapped_nt(sequence)
                if gene_type == "V"
                else _translate(sequence, _j_frame(sequence, declared) if gene_type == "J" else 0)
            )
        else:
            sequence = sequence.upper()
        sequence = sequence.replace("-", ".")

        allowed = GERMLINE_AA_CHARS | {"X"} if gene_type == "D" else GERMLINE_AA_CHARS
        # A frame read through a stop codon is kept, as GENE-DB's are.
        unexpected = set(sequence) - allowed - ({"*"} if frames else set())
        if unexpected:
            bad_chars.append(f"{allele} ({''.join(sorted(unexpected))})")
            continue

        if gene_type == "D" and not frames and d_stops_excluded(sequence):
            bad_d.append(f"{allele} ({sequence.count('X')} X in {len(sequence)} aa)")
            continue

        # A V outside the IMGT frame is not refused here: the formatter
        # repairs a set gapped in another frame, as it does GENE-DB's own
        # (regap.py), and reports any allele it still cannot use. Its
        # length still catches a sequence read as the wrong type.
        if gene_type == "V":
            ungapped = sequence.replace(".", "")
            # A partial V is short by nature; the formatter drops it if
            # it lacks a conserved Cys.
            floor = 0 if fields.get("partial") else _V_MIN_AA_LEN
            if not (floor <= len(ungapped) <= _V_MAX_AA_LEN):
                bad_v.append(f"{allele} (aa_len={len(ungapped)})")
                continue
        elif gene_type == "J":
            ungapped = sequence.replace(".", "")
            if not (_J_MIN_AA_LEN <= len(ungapped) <= _J_MAX_AA_LEN):
                bad_j.append(f"{allele} (aa_len={len(ungapped)})")
                continue

        species_key = label_to_key(species_label)
        if not is_safe_species_key(species_key):
            # The key is interpolated into the output filename below, so a
            # label carrying a path separator would write outside output_dir.
            bad_species.append(f"{allele} (species={species_label!r})")
            continue
        custom_species.add(species_key)

        # A TRAVx/DVy V gene goes into TRD's references as well as TRA's.
        chains = [chain_type] + [
            c for c, g in allele_loci(allele) if g == gene_type and c != chain_type
        ]
        entries = [("|".join([parts[0], name, *parts[2:]]), aa) for name, aa in frames] or [
            (clean_header, sequence)
        ]
        for chain in chains:
            target = fasta_dir / f"{species_key}_{chain}{gene_type}.fasta"
            with open(target, "a", encoding="utf-8") as out:
                for header, aa in entries:
                    print(f">{header}", file=out)
                    print(aa, file=out)
            if ungapped_nt:
                nt_dir = Path(output_dir) / "fasta_nt"
                nt_dir.mkdir(exist_ok=True)
                nt_target = nt_dir / f"{species_key}_{chain}{gene_type}.fasta"
                with open(nt_target, "a", encoding="utf-8") as out:
                    print(f">{clean_header}", file=out)
                    print(fasta_nt_seq, file=out)

        written += 1

    total_seen = (
        written
        + len(header_skips)
        + len(bad_chars)
        + len(bad_d)
        + len(bad_v)
        + len(bad_j)
        + len(bad_species)
    )
    errors: list[str] = []

    if written == 0:
        if filtered and not (header_skips or bad_chars or bad_d or bad_v or bad_j or bad_species):
            raise CustomFastaError(
                f"\n  - Every record in {file_name} ({filtered}) was removed by the "
                "build filters: exclude_pseudogenes drops records whose functionality "
                "is not 'F' (an empty field is kept), and exclude_partial drops "
                "references IMGT flags partial. "
                "Relax them under filters: in a build config to keep these."
            )
        hint = (
            " Check that FASTA headers follow the IMGT pipe-delimited format "
            "(>ACC|ALLELE|SPECIES|F|V-REGION|...)."
            if header_skips
            else ""
        )
        errors.append(f"No usable sequences found in {file_name}.{hint}")
    elif header_skips and len(header_skips) > _HEADER_SKIP_MAX_RATIO * total_seen:
        errors.append(
            f"{len(header_skips)}/{total_seen} records in {file_name} had unrecognisable "
            "headers or unknown allele/region fields. Expected IMGT pipe-delimited format "
            "(>ACC|ALLELE|SPECIES|F|V-REGION|...). "
            f"Examples: {_examples(header_skips)}"
        )

    bad_chars_note = (
        f"{len(bad_chars)} sequence(s) in {file_name} contain characters other than "
        "the 20 amino acids and the gap '.' (in NT input, a codon with an "
        "ambiguous base such as N translates to X). Examples, with the offending "
        f"characters: {_examples(bad_chars)}"
    )
    if bad_chars and not written:
        errors.append(bad_chars_note)

    if bad_d:
        errors.append(
            f"{len(bad_d)} D-REGION sequence(s) in {file_name} carry two or more stops "
            "('X'), or one in a D shorter than 5 residues; the build drops such a D. "
            f"Examples: {_examples(bad_d)}"
        )

    if bad_v:
        errors.append(
            f"{len(bad_v)} V-REGION sequence(s) in {file_name} have implausible length "
            f"(expected {_V_MIN_AA_LEN}-{_V_MAX_AA_LEN} AA once ungapped); a nucleotide "
            "file read as amino acids, or the reverse, does this: set sequence_type. "
            f"Examples: {_examples(bad_v)}"
        )

    if bad_j:
        errors.append(
            f"{len(bad_j)} J-REGION sequence(s) in {file_name} have implausible length "
            f"(expected {_J_MIN_AA_LEN}-{_J_MAX_AA_LEN} AA). Examples: {_examples(bad_j)}"
        )

    if bad_species:
        errors.append(
            f"{len(bad_species)} record(s) in {file_name} have a species field that "
            "cannot be used as a filename. Species names must contain only letters, "
            "digits, spaces, '.', '-' and '_' — path separators, '..' and leading "
            f"dots are rejected. Examples: {_examples(bad_species)}"
        )

    if errors:
        raise CustomFastaError("\n  - " + "\n  - ".join(errors))

    # Warnings, not progress lines, so a Python caller sees them too: these
    # records are left out of the database.
    if header_skips:
        _warn(
            f"{file_name}: skipped {len(header_skips)} record(s) with an unrecognised "
            f"header or missing chain/region fields: {_examples(header_skips)}"
        )
    if bad_chars:
        _warn(
            f"{file_name}: skipped {len(bad_chars)} record(s) with characters other "
            "than the 20 amino acids and the gap '.' (in NT input, a codon with an "
            f"ambiguous base such as N translates to X): {_examples(bad_chars)}"
        )
    if folded:
        _report(
            f"  {file_name}: read species "
            + ", ".join(f"{given!r} as {spelled!r}" for given, spelled in folded.items())
            + ", the spelling this build already has"
        )
    if short_d:
        _warn(
            f"{file_name}: skipped {len(short_d)} nucleotide D gene(s) too short to "
            f"give a frame of 3 or more residues: {_examples(short_d)}"
        )
    if filtered:
        _report(
            f"  {file_name}: skipped {filtered} non-functional or partial record(s) "
            "(exclude_pseudogenes / exclude_partial)"
        )
    _report(f"  {file_name}: wrote {written} sequences")

    return custom_species
