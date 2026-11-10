"""
Download IMGT reference sequences from the vquest-releases archive.

Source: https://github.com/aretasg/vquest-releases
Sibling of ``JamieHeather/genedb-releases`` for the V-QUEST reference directory,
which covers taxa that IMGT/GENE-DB bulk export does not (Chondrichthyes shark
IGH, Teleostei, Nonhuman_primates group). Releases are directories named
``{YYYY-MM-DD}_VQUEST_{release}`` inside the ``releases/`` tree. Each mirrors
the V-QUEST directory layout verbatim (``{species_or_group}/{IG|TR}/{gene}.fasta.gz``)
with per-file gzip compression.

Species config format
---------------------
Each item in the *species* list passed to main() may be a dict:

    {"label": "Chondrichthyes", "loci": ["IGH"]}
    {"label": "Homo sapiens", "version": "202631-1"}
    {"label": "Homo sapiens", "version": "2026-08-17"}

``label`` is the V-QUEST directory name (species or taxonomic group); spaces in
the label become underscores in the URL path. ``version`` accepts ``"latest"``
(default), an IMGT release string like ``"202631-1"``, or an archive date
``"YYYY-MM-DD"``. The resolved lockfile records the IMGT release string.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ...loci import ALL_LOCI, LOCUS_TO_CHAIN
from .. import label_to_key
from ..builder._common import _report
from ._http import _github_headers, fetch_text, list_archive_dirs, session
from .genedb import (
    Buckets,
    _accumulate_buckets,
    _write_buckets,
)

GITHUB_API = "https://api.github.com/repos/aretasg/vquest-releases/contents/releases"
RAW_BASE = "https://raw.githubusercontent.com/aretasg/vquest-releases/main/releases"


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

# Archive release directory name, e.g. "2026-08-17_VQUEST_202631-1".
_RELEASE_DIR_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_VQUEST_(\d{6}-\d+)$")


def list_releases() -> list[tuple[str, str, str]]:
    """Return sorted list of ``(date, imgt_release, dir_name)`` tuples from the archive.

    Sorted ascending by date so the newest release is last.
    """
    releases: list[tuple[str, str, str]] = []
    for name in list_archive_dirs(GITHUB_API):
        m = _RELEASE_DIR_RE.match(name)
        if m:
            releases.append((m.group(1), m.group(2), name))
    releases.sort()
    return releases


def resolve_release(pinned: str | None = None) -> tuple[str, str]:
    """Return ``(release_dir, imgt_release_string)`` for *pinned*.

    Accepts ``None`` / ``"latest"`` (newest release), an archive date
    ``"YYYY-MM-DD"``, or an IMGT release string like ``"202631-1"``.
    """
    releases = list_releases()
    if not releases:
        raise RuntimeError("No releases found in aretasg/vquest-releases.")
    if pinned is None or pinned == "latest":
        _, imgt, name = releases[-1]
        _report(f"  Latest V-QUEST release: {name}")
        return name, imgt
    for date, imgt, name in releases:
        if pinned == date or pinned == imgt:
            _report(f"  V-QUEST release: {name}")
            return name, imgt
    available_dates = [d for d, _, _ in releases]
    available_imgt = [i for _, i, _ in releases]
    raise ValueError(
        f"No V-QUEST release found matching {pinned!r}.\n"
        f"Available dates: {', '.join(available_dates)}\n"
        f"Available IMGT release strings: {', '.join(available_imgt)}"
    )


def list_release_files(release_dir: str) -> list[str]:
    """Paths of every ``.fasta.gz`` in *release_dir*, relative to it.

    One recursive git-trees call for the whole release (e.g.
    ``"Chondrichthyes/IG/IGHV.fasta.gz"``), rather than a contents-API call
    per directory: unauthenticated GitHub API calls are limited to 60 an hour.
    ``GITHUB_TOKEN``, when set, is sent with it.
    """
    url = (
        "https://api.github.com/repos/aretasg/vquest-releases/git/trees/"
        f"main:releases/{release_dir}"
    )
    resp = session.get(
        url,
        params={"recursive": "1"},
        headers=_github_headers(),
        timeout=10,
    )
    resp.raise_for_status()
    tree = resp.json()
    if tree.get("truncated"):
        raise RuntimeError(f"GitHub truncated the file listing of {release_dir}.")
    return [
        e["path"]
        for e in tree["tree"]
        if e.get("type") == "blob" and e["path"].endswith(".fasta.gz")
    ]


def _fasta_url(release_dir: str, dir_name: str, ig_or_tr: str, gene_prefix: str) -> str:
    return f"{RAW_BASE}/{release_dir}/{dir_name}/{ig_or_tr}/{gene_prefix}.fasta.gz"


def _download_fasta(release_dir: str, dir_name: str, ig_or_tr: str, gene_prefix: str) -> str | None:
    """Return the FASTA text at the archive URL, or ``None`` on 404.

    Files are stored gzipped in the archive; see :func:`._http.fetch_text`.
    """
    return fetch_text(_fasta_url(release_dir, dir_name, ig_or_tr, gene_prefix), timeout=30)


def main(
    species: list[Any] | None = None,
    *,
    output_dir: str | Path,
    nt_output_dir: str | Path | None = None,
    skip_species_keys: set[str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Download V-QUEST reference sequences and write per-species FASTA files.

    Parameters
    ----------
    species :
        List of dicts, each with:
            - ``label``: V-QUEST directory name (species or taxonomic group)
            - optional ``loci``: list of AIRR loci to include (default: all)
            - optional ``version``: ``"latest"``, IMGT release string
              (``"202631-1"``), or archive date (``"YYYY-MM-DD"``)
    output_dir, nt_output_dir :
        Working dirs for the per-species FASTAs, as for ``genedb.main`` /
        ``ogrdb.main``: amino-acid files are rewritten, nucleotide ones
        appended to.
    skip_species_keys :
        Species keys (as produced by ``genedb._label_to_key``) already
        written by a higher-priority source; records for these species are
        dropped before writing so V-QUEST does not shadow OGRDB / GENE-DB
        entries for the same species.

    Returns
    -------
    (resolved_entries, species_keys_written): the keys let the build skip
    species a later source would shadow.
    ``resolved_entries[*].version`` is always rewritten to the canonical IMGT
    release string.
    """
    species = species or []
    if not species:
        return [], set()

    # Group items by pinned version so each unique version is resolved once
    # (mirrors genedb.main). Historical releases mix cleanly in one build.
    version_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in species:
        if isinstance(item, dict):
            version = item.get("version", "latest")
            version_items[version].append(item)
        else:
            version_items["latest"].append({"label": item})

    resolved_by_version: dict[str, tuple[str, str]] = {
        v: resolve_release(None if v == "latest" else v) for v in version_items
    }

    aa_buckets: Buckets = {}
    nt_buckets: Buckets | None = {} if nt_output_dir is not None else None

    resolved: list[dict[str, Any]] = []
    for version, items in version_items.items():
        release_dir, imgt_release = resolved_by_version[version]
        for item in items:
            label = item["label"]
            loci = item.get("loci")
            loci_tuple: tuple[str, ...] = tuple(loci) if loci else ALL_LOCI
            # V-QUEST labels are directories (often taxa), not the species in
            # the FASTA headers, so requested loci pass as chains for every
            # species: naming a TCR locus overrides the human/mouse default.
            chains = (
                frozenset(LOCUS_TO_CHAIN[l] for l in loci if l in LOCUS_TO_CHAIN) if loci else None
            )

            dir_name = label_to_key(label.strip())

            any_hit = False
            for locus in loci_tuple:
                ig_or_tr = "IG" if locus.startswith("IG") else "TR"
                for gene_prefix in _LOCUS_GENES.get(locus, ()):
                    _report(
                        f"  Downloading {_fasta_url(release_dir, dir_name, ig_or_tr, gene_prefix)} ..."
                    )
                    fasta_text = _download_fasta(release_dir, dir_name, ig_or_tr, gene_prefix)
                    if fasta_text is None:
                        continue
                    _accumulate_buckets(fasta_text, None, aa_buckets, nt_buckets, chains=chains)
                    any_hit = True

            if not any_hit:
                raise ValueError(
                    f"V-QUEST: no FASTA files found for label={label!r} under "
                    f"{RAW_BASE}/{release_dir}/{dir_name}/. Check the label spelling; "
                    "V-QUEST directory names include taxonomic groups (e.g. "
                    "'Chondrichthyes') as well as species."
                )

            entry: dict[str, Any] = {"label": label, "version": imgt_release}
            if loci:
                entry["loci"] = list(loci)
            resolved.append(entry)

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
    _report("Done.")

    return resolved, species_keys_written
