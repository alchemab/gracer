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

The ``label`` is matched verbatim against the third pipe-delimited field in
IMGT FASTA headers.  Specifying both ``"Bos taurus"`` and
``"Bos taurus_Holstein"`` writes both to the same output file (they share the
same normalised species key).
"""

import gzip
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import requests

from . import key_to_label
from .translate import _d_six_frame, _translate, _translate_gapped_nt


def get_genedb_dataframe(
    species: list[str] | None = None,
    date: str | None = None,
) -> object:
    """
    Download an IMGT/GENE-DB release and return the sequences as a pandas DataFrame.

    Parameters
    ----------
    species :
        Exact IMGT FASTA species labels to include, e.g.
        ``["Homo sapiens", "Bos taurus_Holstein"]``.  Defaults to all species.
    date :
        Release date as ``"YYYY-MM-DD"``, ``"latest"``, or ``None`` for the
        latest release.

    Returns
    -------
    pandas.DataFrame with columns:
        gene_type, chain_type, species, gene_name, sequence, functional, partial
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required: pip install pandas")

    # Plain strings have no chain restriction; build label_chains with None values.
    lc: "dict[str, frozenset[str] | None] | None" = {s: None for s in species} if species is not None else None

    release_dir   = resolve_release(date)
    nt_fasta_text = download_nt_fasta(release_dir)

    rows: list[dict[str, Any]] = []
    header: str | None = None
    nt_parts: list[str] = []
    for line in nt_fasta_text.splitlines():
        if line.startswith(">"):
            if header is not None:
                hparts = header.split("|")
                partial = bool(hparts[13].strip()) if len(hparts) > 13 else False
                for out_hdr, aa_seq, sp_key, chain, gene_type in _parse_nt_record(header, "".join(nt_parts), lc):
                    if gene_type != "D":
                        rows.append({
                            "gene_type":  gene_type,
                            "chain_type": chain,
                            "species":    sp_key,
                            "gene_name":  out_hdr.split("|")[1],
                            "sequence":   aa_seq,
                            "functional": out_hdr.split("|")[3],
                            "partial":    partial,
                        })
            header   = line[1:]
            nt_parts = []
        else:
            nt_parts.append(line.strip())
    if header is not None:
        hparts = header.split("|")
        partial = bool(hparts[13].strip()) if len(hparts) > 13 else False
        for out_hdr, aa_seq, sp_key, chain, gene_type in _parse_nt_record(header, "".join(nt_parts), lc):
            if gene_type != "D":
                rows.append({
                    "gene_type":  gene_type,
                    "chain_type": chain,
                    "species":    sp_key,
                    "gene_name":  out_hdr.split("|")[1],
                    "sequence":   aa_seq,
                    "functional": out_hdr.split("|")[3],
                    "partial":    partial,
                })

    return pd.DataFrame(rows)


GITHUB_API    = "https://api.github.com/repos/JamieHeather/genedb-releases/contents/releases"
RAW_BASE      = "https://raw.githubusercontent.com/JamieHeather/genedb-releases/main/releases"
NT_FASTA_FILE = "IMGTGENEDB-ReferenceSequences.fasta-nt-WithGaps-F+ORF+inframeP"

# Maps IMGT header species string (or its base before any '_strain' suffix) to the
# underscore-normalised key used in output filenames.
_SPECIES_MAP = {
    "Homo sapiens":          "Homo_sapiens",
    "Mus musculus":          "Mus_musculus",
    "Mus":                   "Mus_musculus",
    "Rattus norvegicus":     "Rattus_norvegicus",
    "Oryctolagus cuniculus": "Oryctolagus_cuniculus",
    "Macaca mulatta":        "Macaca_mulatta",
    "Sus scrofa":            "Sus_scrofa",
    "Vicugna pacos":         "Vicugna_pacos",
    "Bos taurus":            "Bos_taurus",
    # Chondrichthyes (from V-QUEST reference directory). IMGT ships nurse
    # shark under the misspelling "Ginglyomostoma" (missing an 's'), and uses
    # inconsistent Hydrolagus spellings across V/J/D files ("colliei" in V
    # but "collie" in J and D). Both misspellings map to the correctly-spelled
    # species key so all per-locus records land in one bucket.
    "Ginglyomostoma cirratum": "Ginglymostoma_cirratum",
    "Carcharhinus leucas":     "Carcharhinus_leucas",
    "Carcharhinus plumbeus":   "Carcharhinus_plumbeus",
    "Heterodontus francisci":  "Heterodontus_francisci",
    "Hydrolagus colliei":      "Hydrolagus_colliei",
    "Hydrolagus collie":       "Hydrolagus_colliei",
    "Leucoraja erinacea":      "Leucoraja_erinacea",
    "Orectolobus maculatus":   "Orectolobus_maculatus",
    "Raja eglanteria":         "Raja_eglanteria",
}

# IMGT allele prefix → (chain_type, gene_type)
_GENE_MAP = {
    "IGHV": ("H", "V"), "IGHJ": ("H", "J"), "IGHD": ("H", "D"),
    "IGKV": ("K", "V"), "IGKJ": ("K", "J"),
    "IGLV": ("L", "V"), "IGLJ": ("L", "J"),
    "TRAV": ("A", "V"), "TRAJ": ("A", "J"),
    "TRBV": ("B", "V"), "TRBJ": ("B", "J"), "TRBD": ("B", "D"),
    "TRGV": ("G", "V"), "TRGJ": ("G", "J"),
    "TRDV": ("D", "V"), "TRDJ": ("D", "J"), "TRDD": ("D", "D"),
}

_TCR_CHAINS     = frozenset("ABGD")
_TCR_SPECIES    = frozenset({"Homo_sapiens", "Mus_musculus"})
# Species/taxa whose curated germlines are heavy-chain only. Camelid VHH and
# shark VNAR/IgNAR loci carry no light-chain counterpart, so any stray K/L
# records (from mislabelling upstream) are dropped rather than trusted.
_NO_LIGHT_CHAIN = frozenset({
    "Vicugna_pacos",
    "Ginglymostoma_cirratum",
    "Carcharhinus_leucas",
    "Carcharhinus_plumbeus",
    "Heterodontus_francisci",
    "Hydrolagus_colliei",
    "Leucoraja_erinacea",
    "Orectolobus_maculatus",
    "Raja_eglanteria",
})

_REGION_GENE = {"V-REGION": "V", "J-REGION": "J", "D-REGION": "D"}

_LOCUS_TO_CHAIN = {
    "IGH": "H", "IGK": "K", "IGL": "L",
    "TRA": "A", "TRB": "B", "TRG": "G", "TRD": "D",
}

# (species_key, chain, gene_type) → [(header, seq), ...]
Buckets = dict[tuple[str, str, str], list[tuple[str, str]]]


def normalise_species(raw: str) -> str | None:
    """Return the canonical underscore key for a species label, or None if unknown.

    Strips strain suffixes (everything after the last ``_`` when the base name
    is in ``_SPECIES_MAP``) so that ``"Mus musculus_BALB/c"`` → ``"Mus_musculus"``.
    Used only for output-filename routing and OGRDB-exclusion checks — *not* for
    record filtering, which uses exact label matching.
    """
    raw = raw.strip()
    key = _SPECIES_MAP.get(raw)
    if key:
        return key
    base = raw.rsplit("_", 1)[0].strip()
    return _SPECIES_MAP.get(base)


def _label_to_key(label: str) -> str:
    """Map an exact FASTA species label to a filesystem-safe output key.

    Known species (and their strain variants) are mapped to canonical keys via
    ``_SPECIES_MAP``.  Unknown species fall back to a longest-prefix match, then
    to replacing non-alphanumeric characters with underscores.
    """
    key = normalise_species(label)
    if key is not None:
        return key
    for sp in sorted(_SPECIES_MAP, key=len, reverse=True):
        if label.startswith(sp):
            return _SPECIES_MAP[sp]
    return re.sub(r"[^A-Za-z0-9]+", "_", label.strip()).strip("_")


_session = requests.Session()
_session.headers.update({"User-Agent": "gracer-build"})


def list_releases() -> list[tuple[str, str]]:
    """Return sorted list of (date_str, dir_name) tuples from the GitHub repo."""
    resp = _session.get(GITHUB_API, headers={"Accept": "application/vnd.github.v3+json"}, timeout=10)
    resp.raise_for_status()
    entries = resp.json()
    releases = [(e["name"].split("_")[0], e["name"]) for e in entries if e["type"] == "dir"]
    releases.sort()
    return releases


def resolve_release(date: str | None = None) -> str:
    """Return the release dir name for *date* (YYYY-MM-DD), or the latest if None or "latest"."""
    releases = list_releases()
    if not releases:
        raise RuntimeError("No releases found in JamieHeather/genedb-releases.")
    if date is None or date == "latest":
        _, name = releases[-1]
        print(f"  Latest release: {name}")
        return name
    matches = [name for d, name in releases if d == date]
    if not matches:
        available = [d for d, _ in releases]
        raise ValueError(
            f"No release found for {date!r}.\n"
            f"Latest: {available[-1]}\n"
            f"All available dates: {', '.join(available)}"
        )
    return matches[0]


def download_nt_fasta(release_dir: str) -> str:
    """Download the combined NT-with-gaps FASTA for *release_dir*.

    Newer releases may ship the FASTA gzipped; try ``.gz`` first and fall
    back to the plain file for older releases. Gzip is detected by magic
    bytes so a transparently-decompressed response is handled the same
    as a raw one.
    """
    base_url = f"{RAW_BASE}/{release_dir}/{NT_FASTA_FILE}"
    for suffix in (".gz", ""):
        url = f"{base_url}{suffix}"
        resp = _session.get(url, timeout=10)
        if resp.status_code == 404:
            continue
        resp.raise_for_status()
        print(f"  Downloaded {url}")
        data = resp.content
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return data.decode("utf-8")
    raise FileNotFoundError(
        f"No FASTA (plain or .gz) found for release {release_dir!r} at {RAW_BASE}."
    )


class _Classified(NamedTuple):
    allele:        str
    species_key:   str
    species_label: str
    chain:         str
    gene_type:     str
    functional:    str
    j_frame:       int   # 0 unless gene_type == "J" with parseable codon_start


def _classify_record(
    header: str,
    label_chains: "dict[str, frozenset[str] | None] | None",
) -> _Classified | None:
    """Apply species/chain/gene-type filters to an IMGT FASTA header.

    Returns the resolved record metadata, or ``None`` if the record should be
    dropped (unparseable header, unknown region or allele prefix, species not in
    *label_chains*, chain disallowed for the species, etc).

    *label_chains* maps exact FASTA species label → frozenset of allowed chain
    letters (or ``None`` = all chains for that label).  Pass ``None`` to include
    all species/chains (subject to the default ``_TCR_CHAINS`` heuristic).
    """
    parts = header.split("|")
    if len(parts) < 5:
        return None

    allele      = parts[1].strip()
    species_raw = parts[2].strip()
    functional  = parts[3].strip()
    region      = parts[4].strip()

    gene_type = _REGION_GENE.get(region)
    if gene_type is None:
        return None

    chain_gene = None
    for prefix, cg in _GENE_MAP.items():
        if allele.startswith(prefix):
            chain_gene = cg
            break
    if chain_gene is None:
        return None
    chain, _ = chain_gene

    if label_chains is not None:
        if species_raw not in label_chains:
            return None
        allowed_chains = label_chains[species_raw]
    else:
        allowed_chains = None

    species_key = _label_to_key(species_raw)

    if allowed_chains is not None:
        if chain not in allowed_chains:
            return None
    else:
        if chain in _TCR_CHAINS and species_key not in _TCR_SPECIES:
            return None
    if chain in ("K", "L") and species_key in _NO_LIGHT_CHAIN:
        return None

    j_frame = 0
    if gene_type == "J":
        codon_start = parts[7].strip() if len(parts) > 7 else ""
        if codon_start.isdigit():
            j_frame = int(codon_start) - 1

    return _Classified(
        allele        = allele,
        species_key   = species_key,
        species_label = key_to_label(species_key),
        chain         = chain,
        gene_type     = gene_type,
        functional    = functional,
        j_frame       = j_frame,
    )


def _parse_nt_record(
    header: str,
    nt_seq: str,
    label_chains: "dict[str, frozenset[str] | None] | None",
) -> list[tuple[str, str, str, str, str]]:
    """Parse one IMGT NT FASTA record into AA records.

    Returns a list of (out_header, aa_seq, species_key, chain, gene_type) tuples.
    D genes yield up to six entries (3 forward + 3 reverse-complement frames);
    V and J genes yield at most one.
    """
    c = _classify_record(header, label_chains)
    if c is None:
        return []

    if c.gene_type == "V":
        aa_seq = _translate_gapped_nt(nt_seq)
        if not aa_seq:
            return []
        out_header = f"GENEDB|{c.allele}|{c.species_label}|{c.functional}|V-REGION||||||||||| | |"
        return [(out_header, aa_seq, c.species_key, c.chain, "V")]

    if c.gene_type == "J":
        aa_seq = _translate(nt_seq, c.j_frame)
        if not aa_seq:
            return []
        out_header = f"GENEDB|{c.allele}|{c.species_label}|{c.functional}|J-REGION||||||||||| | |"
        return [(out_header, aa_seq, c.species_key, c.chain, "J")]

    # D-REGION: 6-frame translation (forward + reverse complement × 3 frames)
    return [
        (f"GENEDB|{allele_f}|{c.species_label}|{c.functional}|D-REGION||||||||||| | |",
         aa_seq, c.species_key, c.chain, "D")
        for allele_f, aa_seq in _d_six_frame(c.allele, nt_seq)
    ]


def _parse_nt_for_db(
    header: str,
    nt_seq: str,
    label_chains: "dict[str, frozenset[str] | None] | None",
) -> list[tuple[str, str, str, str, str]]:
    """Return (out_header, ungapped_nt, species_key, chain, gene_type) for NT database building.

    Unlike _parse_nt_record, D genes return one entry (forward ungapped NT, no 6-frame expansion).
    """
    c = _classify_record(header, label_chains)
    if c is None:
        return []

    ungapped = nt_seq.replace(".", "").replace("-", "")
    if not ungapped:
        return []

    out_header = f"GENEDB|{c.allele}|{c.species_label}|{c.functional}|{c.gene_type}-REGION||||||||||| | |"
    return [(out_header, ungapped, c.species_key, c.chain, c.gene_type)]


def _accumulate_buckets(
    nt_fasta_text: str,
    label_chains: "dict[str, frozenset[str] | None] | None",
    aa_buckets: Buckets,
    nt_buckets: Buckets | None,
) -> None:
    """Parse *nt_fasta_text* and accumulate matching records into *aa_buckets* / *nt_buckets*."""
    header: str | None = None
    nt_parts: list[str] = []
    for line in nt_fasta_text.splitlines():
        if line.startswith(">"):
            if header is not None:
                raw_nt = "".join(nt_parts)
                for out_hdr, aa_seq, sp_key, chain, gene_type in _parse_nt_record(header, raw_nt, label_chains):
                    aa_buckets.setdefault((sp_key, chain, gene_type), []).append((out_hdr, aa_seq))
                if nt_buckets is not None:
                    for out_hdr, nt_seq, sp_key, chain, gene_type in _parse_nt_for_db(header, raw_nt, label_chains):
                        nt_buckets.setdefault((sp_key, chain, gene_type), []).append((out_hdr, nt_seq))
            header   = line[1:]
            nt_parts = []
        else:
            nt_parts.append(line.strip())
    if header is not None:
        raw_nt = "".join(nt_parts)
        for out_hdr, aa_seq, sp_key, chain, gene_type in _parse_nt_record(header, raw_nt, label_chains):
            aa_buckets.setdefault((sp_key, chain, gene_type), []).append((out_hdr, aa_seq))
        if nt_buckets is not None:
            for out_hdr, nt_seq, sp_key, chain, gene_type in _parse_nt_for_db(header, raw_nt, label_chains):
                nt_buckets.setdefault((sp_key, chain, gene_type), []).append((out_hdr, nt_seq))


def _write_buckets(
    aa_buckets: Buckets,
    output_dir: str | Path | None,
    nt_buckets: Buckets | None,
    nt_output_dir: str | Path | None,
) -> None:
    base    = Path(output_dir) if output_dir else Path(__file__).parent
    outpath = base / "fasta"
    outpath.mkdir(parents=True, exist_ok=True)

    for (species_key, chain, gene_type), records in aa_buckets.items():
        fname = outpath / f"{species_key}_{chain}{gene_type}.fasta"
        with open(fname, "w") as f:
            for h, s in records:
                print(f">{h}", file=f)
                print(s, file=f)

    if nt_buckets and nt_output_dir:
        nt_base = Path(nt_output_dir) / "fasta_nt"
        nt_base.mkdir(parents=True, exist_ok=True)
        for (species_key, chain, gene_type), records in nt_buckets.items():
            fname = nt_base / f"{species_key}_{chain}{gene_type}.fasta"
            with open(fname, "a") as f:
                for h, s in records:
                    print(f">{h}", file=f)
                    print(s, file=f)

    print(f"  Wrote {len(aa_buckets)} per-species/chain FASTA files.")


def split_and_write(
    nt_fasta_text: str,
    label_chains: "dict[str, frozenset[str] | None] | None" = None,
    output_dir: str | Path | None = None,
    nt_output_dir: str | Path | None = None,
) -> None:
    """Parse *nt_fasta_text*, translate, and write per-species/chain FASTA files."""
    aa_buckets: Buckets = {}
    nt_buckets: Buckets = {} if nt_output_dir is not None else None  # type: ignore[assignment]
    _accumulate_buckets(nt_fasta_text, label_chains, aa_buckets, nt_buckets)
    _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)


def main(
    species: list[dict[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    nt_output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Download GENE-DB and write per-species/chain FASTA files.

    *species* is a list of dicts, each with ``"label"`` (exact IMGT FASTA
    species string) and ``"version"`` (``"YYYY-MM-DD"`` or ``"latest"``) keys.
    Multiple labels may share the same version; each unique version is downloaded
    once.  If *species* is ``None`` or empty, all species in the latest release
    are included.

    Returns a list of resolved species entries (same shape as input, with
    ``"version"`` replaced by the resolved ``"YYYY-MM-DD"`` date string).
    Optional per-entry fields such as ``loci`` are preserved so the resolved
    lockfile round-trips exactly.
    """
    if not species:
        release_dir   = resolve_release(None)
        resolved_date = release_dir.split("_")[0]
        nt_fasta_text = download_nt_fasta(release_dir)
        aa_buckets: Buckets = {}
        nt_buckets: Buckets | None = {} if nt_output_dir is not None else None
        _accumulate_buckets(nt_fasta_text, None, aa_buckets, nt_buckets)
        _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)
        print("Done.")
        return [{"label": "*", "version": resolved_date}]

    # Group labels by their requested version to minimise downloads;
    # also build label_chains mapping for the whole call.
    #
    # Duplicate labels (e.g. one entry pinning `Homo sapiens` to IG loci and
    # another to TCR loci — what happens when antibody+tcr presets combine)
    # must UNION their chain sets, not overwrite. An entry with no `loci`
    # means "all chains this species has in GENE-DB" and dominates any
    # per-locus siblings.
    version_labels: dict[str, list[str]] = defaultdict(list)
    label_chains: dict[str, frozenset[str] | None] = {}
    for item in species:
        label   = item["label"] if isinstance(item, dict) else item
        version = item.get("version", "latest") if isinstance(item, dict) else "latest"
        loci    = item.get("loci") if isinstance(item, dict) else None
        if label not in version_labels[version]:
            version_labels[version].append(label)
        chains = frozenset(_LOCUS_TO_CHAIN[l] for l in loci if l in _LOCUS_TO_CHAIN) if loci else None
        if label in label_chains:
            prev = label_chains[label]
            # None (any-chain) subsumes any specific set.
            if prev is None or chains is None:
                label_chains[label] = None
            else:
                label_chains[label] = prev | chains
        else:
            label_chains[label] = chains

    aa_buckets = {}
    nt_buckets = {} if nt_output_dir is not None else None

    resolved: dict[str, str] = {}  # requested_version → resolved_date
    for version, labels in version_labels.items():
        release_dir   = resolve_release(None if version == "latest" else version)
        resolved_date = release_dir.split("_")[0]
        resolved[version] = resolved_date
        nt_fasta_text = download_nt_fasta(release_dir)
        version_label_chains = {l: label_chains[l] for l in labels}
        _accumulate_buckets(nt_fasta_text, version_label_chains, aa_buckets, nt_buckets)

    _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)
    print("Done.")

    # Preserve any per-entry fields the caller set (e.g. `loci`) so the resolved
    # lockfile can reproduce the build; only `version` is rewritten to the
    # resolved date. Losing `loci` here breaks the `_is_tcr_only` dedup check on
    # rebuild — a Homo sapiens TCR-only gene_db entry would then be dropped
    # because OGRDB covers Homo sapiens IG.
    out: list[dict[str, str]] = []
    for item in species:
        if isinstance(item, dict):
            entry = dict(item)
            entry["version"] = resolved[item.get("version", "latest")]
        else:
            entry = {"label": item, "version": resolved["latest"]}
        out.append(entry)
    return out
