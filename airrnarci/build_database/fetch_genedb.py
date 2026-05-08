"""
Download IMGT reference sequences from the genedb-releases archive instead of
scraping the live IMGT website.

Source: https://github.com/JamieHeather/genedb-releases
Releases are directories named {YYYY-MM-DD}_{source}_{imgt-version} inside
the `releases/` tree.  Each contains a combined FASTA of all species/chains.
"""

from pathlib import Path
from typing import Any

import requests

from . import key_to_label
from .fetch_ogrdb import _reverse_complement, _translate


def get_genedb_dataframe(
    species: list[str] | None = None,
    date: str | None = None,
) -> object:
    """
    Download an IMGT/GENE-DB release and return the sequences as a pandas DataFrame.

    Parameters
    ----------
    species :
        List of IMGT species labels to include, e.g.
        ``["Homo sapiens", "Mus musculus"]``.  Defaults to all known species.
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

    allowed_species: set[str] | None = None
    if species is not None:
        unknown = [s for s in species if normalise_species(s) is None]
        if unknown:
            valid = sorted({k for k in _SPECIES_MAP if "_" not in k})
            raise ValueError(
                f"Unknown species in gene_db config: {unknown}.\n"
                f"Valid labels: {valid}"
            )
        allowed_species = {ns for s in species if (ns := normalise_species(s)) is not None}

    release_dir = resolve_release(date)
    fasta_text  = download_fasta(release_dir)

    rows = []
    header: str | None = None
    seq_parts: list[str] = []
    for line in fasta_text.splitlines():
        if line.startswith(">"):
            if header is not None:
                record = _parse_fasta_record(header, "".join(seq_parts), allowed_species)
                if record is not None:
                    rows.append(record)
            header    = line[1:]
            seq_parts = []
        else:
            seq_parts.append(line.strip())
    if header is not None:
        record = _parse_fasta_record(header, "".join(seq_parts), allowed_species)
        if record is not None:
            rows.append(record)

    return pd.DataFrame(rows)


def _parse_fasta_record(
    header: str,
    seq: str,
    allowed_species: set[str] | None,
) -> dict[str, Any] | None:
    """Parse one IMGT FASTA record; return a field dict or None if the record should be skipped."""
    parts = header.split("|")
    if len(parts) < 5:
        return None

    allele      = parts[1].strip()
    species_raw = parts[2].strip()
    functional  = parts[3].strip()
    region      = parts[4].strip()

    if region not in ("V-REGION", "J-REGION"):
        return None

    gene_type = "V" if region == "V-REGION" else "J"

    chain_gene = None
    for prefix, cg in _GENE_MAP.items():
        if allele.startswith(prefix):
            chain_gene = cg
            break
    if chain_gene is None:
        return None
    chain, _ = chain_gene

    species_key = normalise_species(species_raw)
    if species_key is None:
        return None
    if allowed_species is not None and species_key not in allowed_species:
        return None
    if chain in _TCR_CHAINS and species_key not in _TCR_SPECIES:
        return None
    if chain in ("K", "L") and species_key in _NO_LIGHT_CHAIN:
        return None

    partial = bool(parts[13].strip()) if len(parts) > 13 else False

    return {
        "gene_type":  gene_type,
        "chain_type": chain,
        "species":    species_key,
        "gene_name":  allele,
        "sequence":   seq,
        "functional": functional,
        "partial":    partial,
    }

GITHUB_API   = "https://api.github.com/repos/JamieHeather/genedb-releases/contents/releases"
RAW_BASE     = "https://raw.githubusercontent.com/JamieHeather/genedb-releases/main/releases"
FASTA_FILE   = "IMGTGENEDB-ReferenceSequences.fasta-AA-WithGaps-F+ORF+inframeP"
D_FASTA_FILE = "IMGTGENEDB-ReferenceSequences.fasta-nt-WithoutGaps-F+ORF+inframeP"

# Maps IMGT header species string (or its base before any '_breed' suffix) to the
# underscore-normalised key that format_alignments.py uses in filenames.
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
_NO_LIGHT_CHAIN = frozenset({"Vicugna_pacos"})

# (species_key, chain, gene_type) → [(header, seq), ...]
Buckets = dict[tuple[str, str, str], list[tuple[str, str]]]


def normalise_species(raw: str) -> str | None:
    raw = raw.strip()
    key = _SPECIES_MAP.get(raw)
    if key:
        return key
    base = raw.rsplit("_", 1)[0].strip()
    return _SPECIES_MAP.get(base)


_session = requests.Session()
_session.headers.update({"User-Agent": "ANARCI-build"})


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


def download_fasta(release_dir: str) -> str:
    """Download the combined AA-with-gaps FASTA for *release_dir*."""
    url = f"{RAW_BASE}/{release_dir}/{FASTA_FILE}"
    print(f"  Downloading {url} ...")
    resp = _session.get(url, timeout=10)
    resp.raise_for_status()
    return str(resp.text)


def download_d_fasta(release_dir: str) -> str:
    """Download the NT-without-gaps FASTA used for D gene translation."""
    url = f"{RAW_BASE}/{release_dir}/{D_FASTA_FILE}"
    print(f"  Downloading {url} ...")
    resp = _session.get(url, timeout=10)
    resp.raise_for_status()
    return str(resp.text)


def _parse_d_nt_records(
    header: str,
    nt_seq: str,
    allowed_species: set[str] | None,
) -> list[tuple[str, str, str, str]]:
    """Parse one IMGT NT FASTA record for a D gene.

    Returns a list of (out_header, aa_seq, species_key, chain_type) tuples,
    one per reading frame that produces a non-empty translation (≥3 aa).
    The out_header is a synthetic IMGT-format header suitable for write and
    subsequent read_alignment() parsing.
    """
    parts = header.split("|")
    if len(parts) < 5:
        return []

    allele      = parts[1].strip()
    species_raw = parts[2].strip()
    functional  = parts[3].strip()
    region      = parts[4].strip()

    if region != "D-REGION":
        return []

    chain_gene = None
    for prefix, cg in _GENE_MAP.items():
        if allele.startswith(prefix):
            chain_gene = cg
            break
    if chain_gene is None:
        return []
    chain, gene_type = chain_gene
    if gene_type != "D":
        return []

    species_key = normalise_species(species_raw)
    if species_key is None:
        return []
    if allowed_species is not None and species_key not in allowed_species:
        return []
    if chain in _TCR_CHAINS and species_key not in _TCR_SPECIES:
        return []

    species_label = key_to_label(species_key)
    rc_seq = _reverse_complement(nt_seq)
    results: list[tuple[str, str, str, str]] = []
    for strand_seq, suffix in ((nt_seq, "_f"), (rc_seq, "_rf")):
        for frame in range(3):
            aa_seq = _translate(strand_seq, frame)
            if len(aa_seq) < 3:
                continue
            allele_f = f"{allele}{suffix}{frame + 1}"
            out_header = f"GENEDB|{allele_f}|{species_label}|{functional}|D-REGION||||||||||| | |"
            results.append((out_header, aa_seq, species_key, chain))
    return results


def _store(
    header: str,
    seq: str,
    buckets: Buckets,
    allowed_species: set[str] | None = None,
) -> None:
    record = _parse_fasta_record(header, seq, allowed_species or None)
    if record is None:
        return
    key = (record["species"], record["chain_type"], record["gene_type"])
    buckets.setdefault(key, []).append((header, seq))


def split_and_write(
    fasta_text: str,
    allowed_species: set[str] | None = None,
    output_dir: str | Path | None = None,
    d_fasta_text: str | None = None,
) -> None:
    """
    Parse the combined IMGT FASTA and write per-species per-chain files into
    fasta/ relative to *output_dir*.  If *d_fasta_text* is provided it is parsed
    as the NT FASTA for D gene 3-frame translation.
    """
    base    = Path(output_dir) if output_dir else Path(__file__).parent
    outpath = base / "fasta"
    outpath.mkdir(parents=True, exist_ok=True)

    buckets: Buckets = {}

    header2: str | None = None
    seq_parts2: list[str] = []
    for line in fasta_text.splitlines():
        if line.startswith(">"):
            if header2 is not None:
                _store(header2, "".join(seq_parts2), buckets, allowed_species)
            header2 = line[1:]
            seq_parts2 = []
        else:
            seq_parts2.append(line.strip())
    if header2 is not None:
        _store(header2, "".join(seq_parts2), buckets, allowed_species)

    if d_fasta_text:
        hdr: str | None = None
        nt_parts: list[str] = []
        for line in d_fasta_text.splitlines():
            if line.startswith(">"):
                if hdr is not None:
                    for out_hdr, aa_seq, sp_key, chain in _parse_d_nt_records(hdr, "".join(nt_parts), allowed_species):
                        buckets.setdefault((sp_key, chain, "D"), []).append((out_hdr, aa_seq))
                hdr = line[1:]
                nt_parts = []
            else:
                nt_parts.append(line.strip())
        if hdr is not None:
            for out_hdr, aa_seq, sp_key, chain in _parse_d_nt_records(hdr, "".join(nt_parts), allowed_species):
                buckets.setdefault((sp_key, chain, "D"), []).append((out_hdr, aa_seq))

    for (species_key, chain, gene_type), records in buckets.items():
        fname = outpath / f"{species_key}_{chain}{gene_type}.fasta"
        with open(fname, "w") as f:
            for h, s in records:
                print(f">{h}", file=f)
                print(s, file=f)

    print(f"  Wrote {len(buckets)} per-species/chain FASTA files.")


def main(
    date: str | None = None,
    species: list[str] | None = None,
    output_dir: str | Path | None = None,
) -> str:
    """
    *date*       – YYYY-MM-DD release date, "latest", or None for latest.
    *species*    – list of IMGT species labels (e.g. ["Homo sapiens", "Mus musculus"]),
                   or None to include all known species.
    *output_dir* – root directory for fasta/ output;
                   defaults to the directory containing this file.

    Returns the resolved release date string (YYYY-MM-DD).
    """
    allowed_keys: set[str] | None = None
    if species:
        allowed_keys = set()
        unknown = []
        for label in species:
            key = _SPECIES_MAP.get(label) or _SPECIES_MAP.get(label.rsplit("_", 1)[0])
            if key:
                allowed_keys.add(key)
            else:
                unknown.append(label)
        if unknown:
            valid = sorted({k for k in _SPECIES_MAP if "_" not in k})
            raise ValueError(
                f"Unknown species in gene_db config: {unknown}.\n"
                f"Valid labels: {valid}"
            )

    release_dir = resolve_release(date)
    resolved_date = release_dir.split("_")[0]
    fasta_text   = download_fasta(release_dir)
    d_fasta_text = download_d_fasta(release_dir)
    split_and_write(fasta_text, allowed_species=allowed_keys, output_dir=output_dir, d_fasta_text=d_fasta_text)
    print("Done.")
    return resolved_date
