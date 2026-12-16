"""
Download IMGT reference sequences from the genedb-releases archive instead of
scraping the live IMGT website.

Source: https://github.com/JamieHeather/genedb-releases
Releases are directories named {YYYY-MM-DD}_{source}_{imgt-version} inside
the `releases/` tree.  Each contains a combined FASTA of all species/chains.

Species config format
---------------------
Each item in the *species* list passed to main() must be a dict with at least
a ``label`` key and a ``version`` key (both already resolved by the caller):

    {"label": "Rattus norvegicus", "version": "2026-04-19"}
    {"label": "Bos taurus_Holstein", "version": "2024-01-15"}

The ``label`` is matched against the third pipe-delimited field in IMGT FASTA
headers.  IMGT labels most records with a strain (``"Mus musculus_BALB/c"``), so
a bare species label also matches every ``<label>_<strain>`` record, and a
strain label matches that strain only.  Subspecies are written with a space
(``"Mus musculus castaneus"``), so ``"Mus musculus"`` does not pull them in.
Merging strains needs no conflict rule: IMGT gives each allele a single
reference record, so an allele name never appears under two labels.  All
strains of a species share one normalised species key and one output file.

C genes come as one record per exon. Only the first exon is taken (see
:data:`_C_FIRST_EXON`), and it is translated the way OGRDB's are, by
:func:`..translate._c_translation`.
"""

import bisect
import difflib
import functools
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Container, Iterable, NamedTuple

if TYPE_CHECKING:
    import pandas as pd

from ...exceptions import GracerWarning
from ...io import parse_fasta
from ...loci import CHAIN_TYPE_TO_LOCUS, CHONDRICHTHYES_LABELS, LOCUS_TO_CHAIN
from .. import key_to_label, label_to_key
from .._imgt import REGION_GENE, TRA_CONTEXT_DIR, allele_loci, make_header
from ..builder._common import _examples, _report, _report_once
from ..translate import (
    _c_translation,
    _d_six_frame,
    _j_frame,
    _j_leftover,
    _translate,
    _translate_gapped_nt,
)
from . import _pinned
from ._http import cached_text, fasta_check, fetch_text, list_archive_dirs

# The region label of a C gene's first exon: CH1 for IGH, the single
# C-REGION exon for IGK and IGL, EX1 for the TR loci. Only that exon is
# taken. c_call scores a C tail against each reference from its first residue
# on, so the first exon serves any tail that starts at it; one that runs past
# it (a full-length heavy chain) is scored over the exon alone, where OGRDB's
# whole coding sequences cover more (docs/build-config.md, Germline sources).
# A C gene without a first exon (IMGT holds some alleles only as later exons)
# is left out.
# Labels such as C-LIKE or G-ALPHA1 belong to genes that are not IG or TR C
# genes, and are left out too.
_C_FIRST_EXON = frozenset({"CH1", "C-REGION", "EX1"})


def get_genedb_dataframe(
    species: list[str] | None = None,
    date: str | None = None,
) -> "pd.DataFrame":
    """
    Download an IMGT/GENE-DB release and return the sequences as a pandas DataFrame.

    Parameters
    ----------
    species :
        IMGT FASTA species labels to include, e.g.
        ``["Homo sapiens", "Bos taurus_Holstein"]``.  A bare species label
        includes all of its strains.  Defaults to all species.
    date :
        Release date as ``"YYYY-MM-DD"``, ``"latest"``, or ``None`` for the
        latest release.

    Returns
    -------
    pandas.DataFrame with columns:
        gene_type, chain_type, species, gene_name, sequence, functional, partial
    """
    import pandas as pd

    # Plain strings have no chain restriction; build label_chains with None values.
    lc: "dict[str, frozenset[str] | None] | None" = (
        {s: None for s in species} if species is not None else None
    )

    release_dir = resolve_release(date)
    nt_fasta_text = download_nt_fasta(release_dir)

    aa_buckets: Buckets = {}
    _accumulate_buckets(nt_fasta_text, lc, aa_buckets, None)
    rows: list[dict[str, Any]] = []
    for (species_key, chain, gene_type), records in aa_buckets.items():
        if gene_type == "D":
            continue
        for header, aa_seq in records:
            parts = header.split("|")
            rows.append(
                {
                    "gene_type": gene_type,
                    "chain_type": chain,
                    "species": species_key,
                    "gene_name": parts[1],
                    "sequence": aa_seq,
                    "functional": parts[3],
                    "partial": bool(parts[13].strip()),
                }
            )

    return pd.DataFrame(rows)


GITHUB_API = "https://api.github.com/repos/JamieHeather/genedb-releases/contents/releases"
# Followed by the ref: the pinned commit for a release gracer pins, else main.
RAW_ROOT = "https://raw.githubusercontent.com/JamieHeather/genedb-releases"
NT_FASTA_FILE = "IMGTGENEDB-ReferenceSequences.fasta-nt-WithGaps-F+ORF+inframeP"

# Species whose key is not simply their label with spaces → underscores: IMGT
# misspellings and aliases that must share a key with the correct label. Every
# other species gets its key from normalise_species's generic rule, so a species
# needs no entry here for its strains to merge.
_SPECIES_MAP = {
    "Homo sapiens": "Homo_sapiens",
    "Mus musculus": "Mus_musculus",
    "Mus": "Mus_musculus",
    "Rattus norvegicus": "Rattus_norvegicus",
    "Oryctolagus cuniculus": "Oryctolagus_cuniculus",
    "Macaca mulatta": "Macaca_mulatta",
    "Sus scrofa": "Sus_scrofa",
    "Vicugna pacos": "Vicugna_pacos",
    "Bos taurus": "Bos_taurus",
    # Chondrichthyes (from V-QUEST reference directory). IMGT ships nurse
    # shark under the misspelling "Ginglyomostoma" (missing an 's'), and uses
    # inconsistent Hydrolagus spellings across V/J/D files ("colliei" in V
    # but "collie" in J and D). Both misspellings map to the correctly-spelled
    # species key so all per-locus records land in one bucket.
    "Ginglyomostoma cirratum": "Ginglymostoma_cirratum",
    "Carcharhinus leucas": "Carcharhinus_leucas",
    "Carcharhinus plumbeus": "Carcharhinus_plumbeus",
    "Heterodontus francisci": "Heterodontus_francisci",
    "Hydrolagus colliei": "Hydrolagus_colliei",
    "Hydrolagus collie": "Hydrolagus_colliei",
    "Leucoraja erinacea": "Leucoraja_erinacea",
    "Orectolobus maculatus": "Orectolobus_maculatus",
    "Raja eglanteria": "Raja_eglanteria",
}

# Species/taxa whose curated germlines are heavy-chain only. Camelid VHH and
# shark VNAR/IgNAR loci carry no light-chain counterpart, so any stray K/L
# records (from mislabelling upstream) are dropped rather than trusted.
_NO_LIGHT_CHAIN = frozenset({"Vicugna_pacos", *map(label_to_key, CHONDRICHTHYES_LABELS)})

# (species_key, chain, gene_type) → [(header, seq), ...]
Buckets = dict[tuple[str, str, str], list[tuple[str, str]]]


def normalise_species(raw: str) -> str:
    """Return the underscore key for a GENE-DB species label.

    The strain suffix (everything after the first ``_``) is dropped, so every
    strain of a species shares one key: ``"Mus musculus_BALB/c"`` and
    ``"Gorilla gorilla gorilla_Kamilah"`` → ``"Mus_musculus"`` and
    ``"Gorilla_gorilla_gorilla"``. Subspecies are written with a space and keep
    their own key (``"Mus_musculus_castaneus"``). ``_SPECIES_MAP`` overrides
    the result for IMGT's misspellings. Used for output-filename routing and
    source-overlap checks — *not* for record filtering, which is
    :func:`_requested_chains`.
    """
    raw = raw.strip()
    key = _SPECIES_MAP.get(raw)
    if key:
        return key
    base = raw.split("_", 1)[0].strip()
    return _SPECIES_MAP.get(base) or re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_")


def _label_to_key(label: str) -> str:
    """Map an exact FASTA species label to a filesystem-safe output key."""
    return normalise_species(label)


def list_releases() -> list[tuple[str, str]]:
    """Return sorted list of (date_str, dir_name) tuples from the GitHub repo."""
    return sorted((name.split("_")[0], name) for name in list_archive_dirs(GITHUB_API))


# A release directory's full name, which a lockfile records: a build pinned
# by it needs no GitHub API call to find its release. Releases before
# 2022-11 are named _WBM_ or _JH-GeneDL_ rather than _GENEDB_.
_RELEASE_DIR = re.compile(r"\d{4}-\d{2}-\d{2}_[A-Za-z-]+_[\w.-]+")


def resolve_release(date: str | None = None) -> str:
    """Return the release dir name for *date*: a full release directory name
    (returned as it is, with no API call), a YYYY-MM-DD snapshot date, or the
    latest if None or "latest"."""
    if date and _RELEASE_DIR.fullmatch(date):
        _report_once(f"  Release: {date}")
        return date
    releases = list_releases()
    if not releases:
        raise RuntimeError("No releases found in JamieHeather/genedb-releases.")
    if date is None or date == "latest":
        _, name = releases[-1]
        _report_once(f"  Latest release: {name}")
        return name
    matches = [name for d, name in releases if d == date]
    if not matches:
        available = [d for d, _ in releases]
        raise ValueError(
            f"No IMGT/GENE-DB release dated {date!r}; a version must be the date of "
            f"an archived snapshot. Nearest: {', '.join(nearest_dates(available, date))}. "
            f"Latest: {available[-1]}. All snapshots: "
            "https://github.com/JamieHeather/genedb-releases/tree/main/releases"
        )
    return matches[0]


def nearest_dates(dates: list[str], date: str, n: int = 2) -> list[str]:
    """Up to *n* of the sorted *dates* either side of *date* (all ISO
    strings, so they sort and compare as dates)."""
    i = bisect.bisect_left(dates, date)
    return dates[max(0, i - n) : i + n]


@functools.lru_cache(maxsize=1)
def download_nt_fasta(release_dir: str) -> str:
    """Download the combined NT-with-gaps FASTA for *release_dir*.

    Cached for one release: resolving `species:` requests reads the release
    the fetch then reads again (``cache_clear()`` frees it after a build).

    Newer releases may ship the FASTA gzipped; try ``.gz`` first and fall
    back to the plain file for older releases. Gzip is detected by magic
    bytes so a transparently-decompressed response is handled the same
    as a raw one.
    """
    raw_base = f"{RAW_ROOT}/{_pinned.ref(release_dir)}/releases"
    base_url = f"{raw_base}/{release_dir}/{NT_FASTA_FILE}"

    def fetch() -> str | None:
        for suffix in (".gz", ""):
            url = f"{base_url}{suffix}"
            text = fetch_text(url)
            if text is not None:
                _report(f"  Downloaded {url}")
                return text
        return None

    # A release never changes, so the cached copy is the release.
    text = cached_text(f"genedb/{release_dir}/{NT_FASTA_FILE}", fetch, fasta_check(base_url))
    if text is None:
        raise RuntimeError(
            f"No FASTA (plain or .gz) found for release {release_dir!r} at {raw_base}."
        )
    return text


def matching_labels(species_raw: str) -> list[str]:
    """Every requestable label that selects a record labelled *species_raw*:
    the label itself, then each prefix ending at a ``_`` strain separator.

    ``"Mus musculus_C57BL/6"`` → ``["Mus musculus_C57BL/6", "Mus musculus"]``.
    """
    labels = [species_raw]
    i = species_raw.find("_")
    while i != -1:
        labels.append(species_raw[:i].strip())
        i = species_raw.find("_", i + 1)
    return labels


def _requested_chains(
    species_raw: str,
    label_chains: "dict[str, frozenset[str] | None]",
) -> "tuple[bool, frozenset[str] | None]":
    """Return ``(requested, allowed_chains)`` for a record labelled *species_raw*.

    A requested label matches the record's label exactly or as a prefix ending
    at a ``_`` strain separator, so ``"Mus musculus"`` matches
    ``"Mus musculus_C57BL/6"``.  When several requested labels match (a bare
    species and one of its strains), their chain sets are unioned; ``None``
    (all chains) wins.
    """
    matched = [label_chains[c] for c in matching_labels(species_raw) if c in label_chains]
    if not matched:
        return False, None
    allowed: frozenset[str] = frozenset()
    for chains in matched:
        if chains is None:
            return True, None
        allowed |= chains
    return True, allowed


class _Classified(NamedTuple):
    allele: str
    species_key: str
    species_label: str
    chain: str
    gene_type: str
    functional: str
    j_frame: int  # 0 unless gene_type == "J" with parseable codon_start
    partial: str = ""  # IMGT's partial field, e.g. "partial in 5'"


def _classify_record(
    header: str,
    label_chains: "dict[str, frozenset[str] | None] | None",
    chains: frozenset[str] | None = None,
) -> list[_Classified]:
    """Apply species/chain/gene-type filters to an IMGT FASTA header.

    Returns the resolved record metadata, one entry per chain the record
    goes into (two for a TRAVx/DVy gene, see ``_imgt.allele_loci``), or []
    if it should be dropped (unparseable header, unknown region or allele
    prefix, species not in *label_chains*, chain disallowed for the species,
    etc).

    *label_chains* maps a requested species label (bare species, or with a
    strain suffix; see :func:`_requested_chains`) → frozenset of allowed chain
    letters (or ``None`` = all chains for that label).  Pass ``None`` to include
    all species; *chains*, when given, are then the allowed chains for every
    species, else every chain is allowed.
    """
    parts = header.split("|")
    if len(parts) < 5:
        return []

    allele = parts[1].strip()
    species_raw = parts[2].strip()
    functional = parts[3].strip()
    region = parts[4].strip()

    if region in _C_FIRST_EXON:
        # A C gene's name (IGHG1, TRBC2, ...) carries its locus in its first
        # three letters.
        chain = LOCUS_TO_CHAIN.get(allele[:3].upper())
        gene_type = "C"
        loci = [(chain, gene_type)] if chain else []
    else:
        gene_type = REGION_GENE.get(region, "")
        loci = allele_loci(allele) if gene_type else []
    if not loci:
        return []

    if label_chains is not None:
        requested, allowed_chains = _requested_chains(species_raw, label_chains)
        if not requested:
            return []
    else:
        allowed_chains = chains

    species_key = _label_to_key(species_raw)

    def kept(chain: str) -> bool:
        if allowed_chains is not None:
            if chain not in allowed_chains:
                return False
        return not (chain in ("K", "L") and species_key in _NO_LIGHT_CHAIN)

    kept_chains = [chain for chain, _ in loci if kept(chain)]
    if not kept_chains:
        return []

    j_frame = 0
    if gene_type == "J":
        codon_start = parts[7].strip() if len(parts) > 7 else ""
        if codon_start.isdigit():
            j_frame = int(codon_start) - 1

    return [
        _Classified(
            allele=allele,
            species_key=species_key,
            species_label=key_to_label(species_key),
            chain=chain,
            gene_type=gene_type,
            functional=functional,
            j_frame=j_frame,
            partial=parts[13].strip() if len(parts) > 13 else "",
        )
        for chain in kept_chains
    ]


def _aa_records(
    c: _Classified, nt_seq: str, j_leftover: str | None = None
) -> list[tuple[str, str]]:
    """``(out_header, aa_seq)`` for one classified IMGT NT record.

    D genes yield up to six entries (3 forward + 3 reverse-complement frames);
    V, J and C genes yield at most one. A C gene is translated as OGRDB's
    are, by ``_c_translation`` with its chain's *j_leftover*. Its header names
    the region ``C``, as OGRDB's do, which formatting reads as a whole C gene.
    """
    if c.gene_type == "C":
        # Where the J's last nucleotide varies (TRAC, TRDC), GENE-DB opens
        # the exon with an `n` in its place; the J leftover fills it instead.
        aa_seq = _c_translation(nt_seq.replace(".", "").lstrip("nN"), j_leftover)
        if not aa_seq:
            return []
        return [
            (make_header("GENEDB", c.allele, c.species_label, c.functional, "C", c.partial), aa_seq)
        ]
    region = f"{c.gene_type}-REGION"
    if c.gene_type == "D":
        return [
            (
                make_header("GENEDB", allele_f, c.species_label, c.functional, region, c.partial),
                aa_seq,
            )
            for allele_f, aa_seq in _d_six_frame(c.allele, nt_seq)
        ]
    if c.gene_type == "V":
        aa_seq = _translate_gapped_nt(nt_seq)
    else:
        aa_seq = _translate(nt_seq, _j_frame(nt_seq, c.j_frame))
    if not aa_seq:
        return []
    return [
        (make_header("GENEDB", c.allele, c.species_label, c.functional, region, c.partial), aa_seq)
    ]


def _accumulate_buckets(
    nt_fasta_text: str,
    label_chains: "dict[str, frozenset[str] | None] | None",
    aa_buckets: Buckets,
    nt_buckets: Buckets | None,
    carried: set[str] | None = None,
    chains: frozenset[str] | None = None,
) -> None:
    """Parse *nt_fasta_text* and accumulate matching records into *aa_buckets*
    and, when given, the NT records into *nt_buckets* (V genes IMGT-gapped, J
    and D ungapped, D as one forward record there, not six frames). *carried*, when given, collects
    every label the release could be asked for (see :func:`matching_labels`);
    *chains* are passed on to :func:`_classify_record`.

    C genes are translated once every record is read, as OGRDB's are: the
    codon the J-C splice splits is completed from the chain's J genes (see
    ``_c_translation``). They get no NT record, as OGRDB's do not, since
    nothing reads one."""
    c_records: list[tuple[_Classified, str]] = []
    j_leftovers: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for header, raw_nt in parse_fasta(nt_fasta_text.splitlines()):
        if carried is not None:
            fields = header.split("|", 3)
            if len(fields) > 2:
                carried.update(matching_labels(fields[2].strip()))
        for c in _classify_record(header, label_chains, chains):
            if c.gene_type == "C":
                c_records.append((c, raw_nt))
                continue
            if c.gene_type == "J":
                frame = _j_frame(raw_nt, c.j_frame)
                j_leftovers[(c.species_key, c.chain)][_j_leftover(raw_nt, frame)] += 1
            key = (c.species_key, c.chain, c.gene_type)
            for record in _aa_records(c, raw_nt):
                aa_buckets.setdefault(key, []).append(record)
            if nt_buckets is not None:
                ungapped = raw_nt.replace(".", "").replace("-", "")
                if ungapped:
                    nt_header = make_header(
                        "GENEDB",
                        c.allele,
                        c.species_label,
                        c.functional,
                        f"{c.gene_type}-REGION",
                        c.partial,
                    )
                    # V keeps IMGT's gapping for germlines/ (nt_germlines);
                    # the formatter strips it for database.json.
                    nt = raw_nt if c.gene_type == "V" else ungapped
                    nt_buckets.setdefault(key, []).append((nt_header, nt))

    untranslated: list[str] = []
    for c, raw_nt in c_records:
        leftovers = j_leftovers.get((c.species_key, c.chain))
        leftover = leftovers.most_common(1)[0][0] if leftovers else None
        records = _aa_records(c, raw_nt, leftover)
        if records:
            aa_buckets.setdefault((c.species_key, c.chain, "C"), []).extend(records)
        else:
            untranslated.append(f"{c.allele} ({c.species_label})")
    if untranslated:
        warnings.warn(
            f"IMGT/GENE-DB: left out {len(untranslated)} C allele(s) with no stop-free "
            "translation: " + _examples(untranslated),
            GracerWarning,
            stacklevel=2,
        )


def _write_bucket_dir(buckets: Buckets, output_dir: str | Path, subdir: str) -> set[str]:
    """Append per-species per-chain FASTA records to ``<output_dir>/<subdir>/``.

    Appending merges with what an earlier source wrote into the build's
    fresh directory. Returns the species keys written.
    """
    outpath = Path(output_dir) / subdir
    outpath.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    for (species_key, chain, gene_type), records in buckets.items():
        with open(outpath / f"{species_key}_{chain}{gene_type}.fasta", "a", encoding="utf-8") as f:
            for header, seq in records:
                print(f">{header}", file=f)
                print(seq, file=f)
        written.add(species_key)
    return written


def _write_buckets(
    aa_buckets: Buckets,
    output_dir: str | Path,
    nt_buckets: Buckets | None,
    nt_output_dir: str | Path | None,
) -> set[str]:
    """Write a source's amino-acid and (when asked) nucleotide buckets;
    returns the species keys with amino-acid records."""
    # Part of a locus (no V and J together) for one an earlier source already
    # started is left out: a GENE-DB V-only locus and an OGRDB J-only set
    # combined into one locus from two sources, which name alleles
    # differently. A source bringing V and J replaces the earlier part below.
    started = {(s, c) for s, c, _ in written_genes(output_dir)}
    fills = {(s, c) for s, c, g in aa_buckets if g == "V" and (s, c, "J") in aa_buckets}
    partial = sorted({k[:2] for k in aa_buckets if k[:2] in started and k[:2] not in fills})
    if partial:
        for buckets in (aa_buckets, nt_buckets or {}):
            for key in [k for k in buckets if k[:2] in partial]:
                del buckets[key]
        _report(
            "  Left out part of a locus an earlier source started (a locus comes from "
            "one source): "
            + ", ".join(f"{key_to_label(s)} {CHAIN_TYPE_TO_LOCUS[c]}" for s, c in partial)
        )
    _replace_fragments(aa_buckets, output_dir, nt_output_dir)
    written = _write_bucket_dir(aa_buckets, output_dir, "fasta")
    if nt_buckets and nt_output_dir:
        _write_bucket_dir(nt_buckets, nt_output_dir, "fasta_nt")
    _report(f"  Wrote {len(aa_buckets)} per-species/chain FASTA files.")
    return written


def _tra_context_chains(
    label_chains: "dict[str, frozenset[str] | None]",
) -> "dict[str, frozenset[str] | None]":
    """The labels asked for TRD without TRA, each mapped to TRA alone."""
    return {
        label: frozenset("A")
        for label, chains in label_chains.items()
        if chains is not None and "D" in chains and "A" not in chains
    }


def _write_tra_context(aa_buckets: Buckets, context: Buckets, output_dir: str | Path) -> None:
    """Write the TRA V alleles in *context* of each species this source
    writes TRD V genes for and no source wrote TRA V genes for, under
    ``fasta/<TRA_CONTEXT_DIR>/``. They gap the TRD set's TRAVx/DVy genes as
    the TRA set would, and nothing else reads them."""
    on_disk = written_genes(output_dir)
    keys = {
        (s, "A", "V")
        for s, c, g in aa_buckets
        if (c, g) == ("D", "V")
        and (s, "A", "V") not in aa_buckets
        and (s, "A", "V") not in on_disk
        and (s, "A", "V") in context
    }
    if keys:
        _write_bucket_dir(
            {k: context[k] for k in keys}, Path(output_dir) / "fasta", TRA_CONTEXT_DIR
        )


# Which source supplies each (species key, chain) a later source must leave alone.
Supplied = dict[tuple[str, str], str]


def written_genes(output_dir: str | Path) -> set[tuple[str, str, str]]:
    """The (species key, chain, gene type) amino-acid files under
    ``<output_dir>/fasta/``, from the names :func:`_write_bucket_dir` and
    custom FASTA give them (``Ovis_aries_HV.fasta``)."""
    present: set[tuple[str, str, str]] = set()
    for path in (Path(output_dir) / "fasta").glob("*.fasta"):
        species_key, _, suffix = path.stem.rpartition("_")
        if species_key and len(suffix) == 2:
            present.add((species_key, suffix[0], suffix[1]))
    return present


def buildable_chains(output_dir: str | Path) -> set[tuple[str, str]]:
    """The (species key, chain) pairs with both V and J amino-acid files under
    ``<output_dir>/fasta/``, the ones an HMM is built from."""
    present = written_genes(output_dir)
    return {(s, c) for s, c, g in present if g == "V" and (s, c, "J") in present}


def _replace_fragments(
    aa_buckets: Buckets, output_dir: str | Path, nt_output_dir: str | Path | None
) -> None:
    """Delete what earlier sources wrote for each (species key, chain) these
    buckets bring V and J genes to and nothing on disk has both for yet: the
    chain then comes from this source alone. GENE-DB has sheep IGHD but no
    IGHV or IGHJ; V-QUEST supplies sheep IGH, its own IGHD included."""
    fills = {(s, c) for s, c, g in aa_buckets if g == "V" and (s, c, "J") in aa_buckets}
    dirs = [Path(output_dir) / "fasta"]
    if nt_output_dir is not None:
        dirs.append(Path(nt_output_dir) / "fasta_nt")
    for species_key, chain in sorted(fills - buildable_chains(output_dir)):
        stale = [
            path
            for d in dirs
            for gene_type in "VJDC"
            if (path := d / f"{species_key}_{chain}{gene_type}.fasta").exists()
        ]
        for path in stale:
            path.unlink()
        if stale:
            _report(
                f"  Replaced the {key_to_label(species_key)} {CHAIN_TYPE_TO_LOCUS[chain]} "
                "genes an earlier source wrote without both V and J."
            )


def _report_supplied(source: str, skipped: "Iterable[tuple[str, str]]", supplied: Supplied) -> None:
    """Report each (species key, chain) *source* left out because a
    higher-priority source already supplies it."""
    for species_key, chain in sorted(set(skipped)):
        _report(
            f"  {source}: skipped {key_to_label(species_key)} {CHAIN_TYPE_TO_LOCUS[chain]}, "
            f"which {supplied[(species_key, chain)]} supplies."
        )


def warn_unbuildable(species: list[Any], output_dir: str | Path) -> None:
    """Warn for each GENE-DB label and locus in *species* that no source wrote
    both V and J genes for under *output_dir*. Run once every source has
    written, so a locus a lower-priority source supplies is not warned about."""
    _warn_unbuildable(_label_chains(species), written_genes(output_dir))


def _warn_unbuildable(
    label_chains: "dict[str, frozenset[str] | None]",
    written: "Container[tuple[str, str, str]]",
) -> None:
    """Warn for each requested label and locus without both V and J genes in
    *written* ((species key, chain, gene type) triples), since no HMM can be
    built for it.  Checked per species key, which is what an HMM is built
    from, so strains that only complement each other pass.
    """
    for label, chains in label_chains.items():
        key = _label_to_key(label)
        present = {
            chain: {g for g in "VJ" if (key, chain, g) in written} for chain in CHAIN_TYPE_TO_LOCUS
        }
        if chains is None:
            if not any(gs == {"V", "J"} for gs in present.values()):
                warnings.warn(
                    f"GENE-DB label {label!r} matched no locus with both V and J "
                    f"genes, so it contributes no HMM. Run `gracer db list-species` "
                    f"to see the labels this release carries.",
                    GracerWarning,
                    stacklevel=2,
                )
            continue
        for chain in sorted(chains):
            missing = [g for g in "VJ" if g not in present[chain]]
            if missing:
                warnings.warn(
                    f"GENE-DB label {label!r} produced no {' or '.join(missing)} "
                    f"genes for {CHAIN_TYPE_TO_LOCUS[chain]}, so no "
                    f"{CHAIN_TYPE_TO_LOCUS[chain]} HMM is built for it. Run "
                    f"`gracer db list-species` to see the labels this release "
                    f"carries.",
                    GracerWarning,
                    stacklevel=2,
                )


def unknown_labels(unknown: "Iterable[str]", carried: "Iterable[str]") -> str:
    """One line per *unknown* label, each with the *carried* labels it most
    likely meant: the same label in another case, the label without the
    ``(+N strains)`` note `list-species` prints, or the closest spellings.
    Shared by every source's label check, so a typo reads the same anywhere."""
    carried = sorted(set(carried))
    by_casefold = {label.casefold(): label for label in carried}
    lines = []
    for label in unknown:
        without_note = re.sub(r"\s*\(\+\d+ strains?\)$", "", label)
        if label.casefold() in by_casefold:
            close = [by_casefold[label.casefold()]]
        elif without_note in carried:
            close = [without_note]
        else:
            close = difflib.get_close_matches(label, carried, n=3, cutoff=0.75)
        hint = f" (did you mean {' or '.join(repr(c) for c in close)}?)" if close else ""
        lines.append(f"  {label!r}{hint}")
    return "\n".join(lines)


def _check_labels_carried(requested: "Iterable[str]", carried: set[str]) -> None:
    """Raise ValueError naming each *requested* label no record carries, with
    the closest labels that are (case-insensitive match first). A label that
    matches nothing builds nothing, so in a multi-species config it would
    otherwise drop out of the database with only a warning."""
    unknown = [label for label in requested if label not in carried]
    if not unknown:
        return
    raise ValueError(
        "IMGT/GENE-DB carries no species labelled:\n"
        + unknown_labels(unknown, carried)
        + "\nLabels match exactly, case included. Run `gracer db list-species` "
        "to see the labels this release carries."
    )


def _label_chains(species: list[Any]) -> "dict[str, frozenset[str] | None]":
    """Each requested label → the chains its entries ask for, None for all.

    Duplicate labels (e.g. one entry pinning `Homo sapiens` to IG loci and
    another to TCR loci — what happens when antibody+tcr presets combine)
    UNION their chain sets, not overwrite. An entry with no `loci` means "all
    chains this species has in GENE-DB" and dominates any per-locus siblings.
    """
    label_chains: dict[str, frozenset[str] | None] = {}
    for item in species:
        label = item["label"] if isinstance(item, dict) else item
        loci = item.get("loci") if isinstance(item, dict) else None
        chains = frozenset(LOCUS_TO_CHAIN[l] for l in loci if l in LOCUS_TO_CHAIN) if loci else None
        if label in label_chains:
            prev = label_chains[label]
            # None (any-chain) subsumes any specific set.
            label_chains[label] = None if prev is None or chains is None else prev | chains
        else:
            label_chains[label] = chains
    return label_chains


def _by_version(species: list[Any]) -> dict[str, list[dict[str, Any]]]:
    """*species* entries grouped by requested version, so each release is
    fetched once; a bare label is ``{"label": label}`` at ``"latest"``."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in species:
        entry = item if isinstance(item, dict) else {"label": item}
        grouped[entry.get("version", "latest")].append(entry)
    return grouped


def _check_one_release_per_locus(
    per_release: "dict[str, dict[str, frozenset[str] | None]]",
) -> None:
    """Fail when two releases are asked for the same chain of one label:
    the build would hold both releases' alleles under one locus."""
    seen: dict[str, list[tuple[str, frozenset[str] | None]]] = defaultdict(list)
    for release, label_chains in per_release.items():
        for label, chains in label_chains.items():
            for other, other_chains in seen[label]:
                # None asks for every chain the species has.
                if chains is None or other_chains is None:
                    which = "every locus"
                elif chains & other_chains:
                    which = ", ".join(sorted(CHAIN_TYPE_TO_LOCUS[c] for c in chains & other_chains))
                else:
                    continue
                raise ValueError(
                    f"IMGT/GENE-DB {label!r} is asked for at two releases, {other} and "
                    f"{release}, for {which}; pin each locus to one release."
                )
            seen[label].append((release, chains))


def main(
    species: list[dict[str, Any]] | None = None,
    *,
    output_dir: str | Path,
    nt_output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Download GENE-DB and write per-species/chain FASTA files.

    *species* is a list of dicts, each with ``"label"`` (IMGT FASTA species
    string; a bare species includes all its strains) and ``"version"`` (``"YYYY-MM-DD"`` or ``"latest"``) keys.
    Multiple labels may share the same version; each unique version is downloaded
    once.  If *species* is ``None`` or empty, all species in the latest release
    are included.

    Returns a list of resolved species entries (same shape as input, with
    ``"version"`` replaced by the resolved ``"YYYY-MM-DD"`` date string).
    Optional per-entry fields such as ``loci`` are preserved so the resolved
    lockfile round-trips exactly.
    """
    aa_buckets: Buckets = {}
    nt_buckets: Buckets | None = {} if nt_output_dir is not None else None
    carried: set[str] = set()

    if not species:
        resolved_date = resolve_release(None)
        _accumulate_buckets(download_nt_fasta(resolved_date), None, aa_buckets, nt_buckets, carried)
        _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)
        _report("Done.")
        return [{"label": "*", "version": resolved_date}]

    label_chains = _label_chains(species)
    # requested version → release directory, which pins it with no API call
    resolved: dict[str, str] = {}
    by_release: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for version, entries in _by_version(species).items():
        resolved[version] = resolve_release(None if version == "latest" else version)
        by_release[resolved[version]].extend(entries)
    # Each release supplies only the chains its own entries ask for: chains
    # merged across releases took every locus from each, two releases mixed.
    per_release = {release: _label_chains(entries) for release, entries in by_release.items()}
    _check_one_release_per_locus(per_release)
    context: Buckets = {}
    for release, chains in per_release.items():
        text = download_nt_fasta(release)
        _accumulate_buckets(text, chains, aa_buckets, nt_buckets, carried)
        if tra_chains := _tra_context_chains(chains):
            _accumulate_buckets(text, tra_chains, context, None)

    # A locus without V or J is warned about by the build, once every source
    # has written (warn_unbuildable): a lower-priority one may supply it.
    _check_labels_carried(label_chains, carried)
    _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)
    _write_tra_context(aa_buckets, context, output_dir)
    _report("Done.")

    # Preserve any per-entry fields the caller set (e.g. `loci`) so the resolved
    # lockfile can reproduce the build; only `version` is rewritten to the
    # resolved date. Losing `loci` here breaks the `_is_tcr_only` dedup check on
    # rebuild — a Homo sapiens TCR-only gene_db entry would then be dropped
    # because OGRDB covers Homo sapiens IG.
    entries = [item if isinstance(item, dict) else {"label": item} for item in species]
    return [{**e, "version": resolved[e.get("version", "latest")]} for e in entries]
