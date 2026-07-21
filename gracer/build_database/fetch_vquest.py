"""
Download IMGT reference sequences from the V-QUEST reference directory.

V-QUEST reference is IMGT's per-locus curated alignment reference used by their
V-QUEST alignment tool.  It covers taxa that IMGT/GENE-DB bulk export does not
(e.g. Chondrichthyes shark IGHV, Teleostei), but exposes only the *current*
release — no historical archive.

URL structure
-------------
    https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/
        {species_or_group}/{IG|TR}/{IGHV,IGHJ,IGHD,IGKV,...}.fasta

Species labels may be species (e.g. ``"Homo sapiens"``) or taxonomic groups
(e.g. ``"Chondrichthyes"``, ``"Nonhuman_primates"``) — the directory naming
mixes both.  Spaces in the config label become underscores in the URL path.

Version handling
----------------
The current release string (e.g. ``"202625-4"``) is scraped from
https://www.imgt.org/vquest/refseqh.html and returned in the resolved config
for lockfile auditing.  A pinned ``version`` that does not match the current
release raises ``ValueError``; use ``version: latest`` to accept whatever is
live.  V-QUEST does not expose historical releases, so pinning is best-effort
audit rather than reproducibility guarantee.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import requests

from .fetch_genedb import (
    Buckets,
    _accumulate_buckets,
    _write_buckets,
)


BASE_URL          = "https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory"
RELEASE_NOTES_URL = "https://www.imgt.org/vquest/refseqh.html"


# AIRR locus → gene-prefix FASTA files V-QUEST publishes for that locus.
_LOCUS_GENES: dict[str, tuple[str, ...]] = {
    "IGH": ("IGHV", "IGHJ", "IGHD"),
    "IGK": ("IGKV", "IGKJ"),
    "IGL": ("IGLV", "IGLJ"),
    "TRA": ("TRAV", "TRAJ"),
    "TRB": ("TRBV", "TRBJ", "TRBD"),
    "TRG": ("TRGV", "TRGJ"),
    "TRD": ("TRDV", "TRDJ", "TRDD"),
}

_ALL_LOCI: tuple[str, ...] = tuple(_LOCUS_GENES)


_session = requests.Session()
_session.headers.update({"User-Agent": "gracer-build"})

_RELEASE_RE = re.compile(r"release\s+([0-9]{6}-[0-9]+)", re.IGNORECASE)


def resolve_release(pinned: str | None = None) -> str:
    """Return the current V-QUEST reference release string.

    If *pinned* is not ``None`` and not ``"latest"``, it must match the current
    release; otherwise ``ValueError`` is raised.
    """
    resp = _session.get(RELEASE_NOTES_URL, timeout=15)
    resp.raise_for_status()
    m = _RELEASE_RE.search(resp.text)
    if not m:
        raise RuntimeError(
            f"Could not parse V-QUEST release string from {RELEASE_NOTES_URL}"
        )
    current = m.group(1)
    if pinned and pinned != "latest" and pinned != current:
        raise ValueError(
            f"V-QUEST current release is {current!r} but build config pins "
            f"v_quest.version={pinned!r}. V-QUEST does not expose historical "
            "releases; set version: latest to accept the current release, or "
            "update the pin."
        )
    print(f"  V-QUEST release: {current}")
    return current


def _dir_from_label(label: str) -> str:
    """Convert a config label to a V-QUEST directory path segment."""
    return label.strip().replace(" ", "_")


def _download_fasta(dir_name: str, ig_or_tr: str, gene_prefix: str) -> str | None:
    """Return the FASTA text at the V-QUEST URL, or ``None`` on 404."""
    url = f"{BASE_URL}/{dir_name}/{ig_or_tr}/{gene_prefix}.fasta"
    resp = _session.get(url, timeout=30)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return str(resp.text)


def main(
    species: list[Any] | None = None,
    output_dir: str | Path | None = None,
    nt_output_dir: str | Path | None = None,
    skip_species_keys: set[str] | None = None,
) -> tuple[list[dict[str, str]], set[str]]:
    """Download V-QUEST reference sequences and write per-species FASTA files.

    Parameters
    ----------
    species :
        List of dicts, each with:
            - ``label``: V-QUEST directory name (species or taxonomic group)
            - optional ``loci``: list of AIRR loci to include (default: all)
            - optional ``version``: pinned release string (default: ``"latest"``)
    output_dir, nt_output_dir :
        Working dirs where per-species FASTAs are appended, mirroring the
        contract used by ``fetch_genedb.main`` / ``fetch_ogrdb.main``.
    skip_species_keys :
        Species keys (as produced by ``fetch_genedb._label_to_key``) already
        written by a higher-priority source; records for these species are
        dropped before writing so V-QUEST does not shadow OGRDB / GENE-DB
        entries for the same species.

    Returns
    -------
    (resolved_entries, species_keys_written) — same shape as
    ``fetch_ogrdb.main``'s return so the CLI can dedupe subsequent sources.
    """
    species = species or []
    if not species:
        return [], set()

    # V-QUEST exposes one release at a time; resolve once and validate all pins
    # against it. Distinct pinned versions in the same build error out — there
    # is no way to fetch mixed historical releases from V-QUEST.
    pinned_versions = {
        (item.get("version", "latest") if isinstance(item, dict) else "latest")
        for item in species
    }
    resolved_release = resolve_release(
        next(iter(pinned_versions)) if len(pinned_versions) == 1 else None
    )
    for pv in pinned_versions:
        if pv != "latest" and pv != resolved_release:
            raise ValueError(
                f"V-QUEST current release is {resolved_release!r} but build "
                f"config pins v_quest.species entry with version={pv!r}."
            )

    aa_buckets: Buckets = {}
    nt_buckets: Buckets | None = {} if nt_output_dir is not None else None

    resolved: list[dict[str, str]] = []
    for item in species:
        label = item["label"] if isinstance(item, dict) else item
        loci = item.get("loci") if isinstance(item, dict) else None
        loci_tuple: tuple[str, ...] = tuple(loci) if loci else _ALL_LOCI

        dir_name = _dir_from_label(label)

        any_hit = False
        for locus in loci_tuple:
            ig_or_tr = "IG" if locus.startswith("IG") else "TR"
            for gene_prefix in _LOCUS_GENES.get(locus, ()):
                url = f"{BASE_URL}/{dir_name}/{ig_or_tr}/{gene_prefix}.fasta"
                print(f"  Downloading {url} ...")
                fasta_text = _download_fasta(dir_name, ig_or_tr, gene_prefix)
                if fasta_text is None:
                    continue
                _accumulate_buckets(fasta_text, None, aa_buckets, nt_buckets)
                any_hit = True

        if not any_hit:
            raise ValueError(
                f"V-QUEST: no FASTA files found for label={label!r} under "
                f"{BASE_URL}/{dir_name}/. Check the label spelling; V-QUEST "
                "directory names include taxonomic groups (e.g. "
                "'Chondrichthyes') as well as species."
            )

        resolved.append({"label": label, "version": resolved_release})

    # Drop records for species already covered by ogrdb/gene_db so higher-
    # priority sources win. Comparison uses the same species-key normalisation
    # that ogrdb and gene_db use, so 'Homo sapiens' in ogrdb correctly masks
    # 'Homo sapiens' records that would otherwise arrive via V-QUEST.
    if skip_species_keys:
        for key in list(aa_buckets):
            if key[0] in skip_species_keys:
                del aa_buckets[key]
        if nt_buckets is not None:
            for key in list(nt_buckets):
                if key[0] in skip_species_keys:
                    del nt_buckets[key]

    species_keys_written = {k[0] for k in aa_buckets}

    _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)
    print("Done.")

    return resolved, species_keys_written
