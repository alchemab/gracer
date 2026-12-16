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

import functools
import re
from pathlib import Path
from typing import Any

from ...loci import ALL_LOCI, LOCUS_TO_CHAIN
from .. import key_to_label, label_to_key
from ..builder._common import _report, _report_once, _warn
from . import _pinned
from ._http import (
    _github_headers,
    cached_text,
    fasta_check,
    fetch_text,
    list_archive_dirs,
    session,
)
from .genedb import (
    Buckets,
    Supplied,
    _accumulate_buckets,
    _by_version,
    _report_supplied,
    _write_buckets,
    _write_tra_context,
    matching_labels,
    unknown_labels,
)

GITHUB_API = "https://api.github.com/repos/aretasg/vquest-releases/contents/releases"
# Followed by the ref: the pinned commit for a release gracer pins, else main.
RAW_ROOT = "https://raw.githubusercontent.com/aretasg/vquest-releases"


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


_RELEASE_DIR = re.compile(r"\d{4}-\d{2}-\d{2}_VQUEST_(\d{6}-\d+)")


def resolve_release(pinned: str | None = None) -> tuple[str, str]:
    """Return ``(release_dir, imgt_release_string)`` for *pinned*.

    Accepts ``None`` / ``"latest"`` (newest release), an archive date
    ``"YYYY-MM-DD"``, an IMGT release string like ``"202631-1"``, or a full
    release directory name (``"2026-08-17_VQUEST_202631-1"``, what a lockfile
    records), which needs no GitHub API call.
    """
    full = _RELEASE_DIR.fullmatch(pinned or "")
    if full:
        _report_once(f"  V-QUEST release: {pinned}")
        return full.group(0), full.group(1)
    releases = list_releases()
    if not releases:
        raise RuntimeError("No releases found in aretasg/vquest-releases.")
    if pinned is None or pinned == "latest":
        _, imgt, name = releases[-1]
        _report_once(f"  Latest V-QUEST release: {name}")
        return name, imgt
    for date, imgt, name in releases:
        if pinned == date or pinned == imgt:
            _report_once(f"  V-QUEST release: {name}")
            return name, imgt
    available_dates = [d for d, _, _ in releases]
    available_imgt = [i for _, i, _ in releases]
    raise ValueError(
        f"No V-QUEST release found matching {pinned!r}.\n"
        f"Available dates: {', '.join(available_dates)}\n"
        f"Available IMGT release strings: {', '.join(available_imgt)}"
    )


@functools.lru_cache(maxsize=4)
def list_release_files(release_dir: str) -> tuple[str, ...]:
    """Paths of every ``.fasta.gz`` in *release_dir*, relative to it.

    One recursive git-trees call for the whole release (e.g.
    ``"Chondrichthyes/IG/IGHV.fasta.gz"``), rather than a contents-API call
    per directory: unauthenticated GitHub API calls are limited to 60 an hour.
    Cached, as a tuple, for the process, and on disk (a release never
    changes), so a rebuild from the cache makes no API call.
    ``GITHUB_TOKEN``, when set, is sent with it. A release gracer pins is
    listed at its pinned commit (``_pinned``), as its files are fetched.
    """

    def fetch() -> str:
        url = (
            "https://api.github.com/repos/aretasg/vquest-releases/git/trees/"
            f"{_pinned.ref(release_dir)}:releases/{release_dir}"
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
        return "\n".join(
            e["path"]
            for e in tree["tree"]
            if e.get("type") == "blob" and e["path"].endswith(".fasta.gz")
        )

    text = cached_text(f"vquest/{release_dir}/files", fetch) or ""
    return tuple(line for line in text.splitlines() if line)


def _fasta_url(release_dir: str, dir_name: str, ig_or_tr: str, gene_prefix: str) -> str:
    return (
        f"{RAW_ROOT}/{_pinned.ref(release_dir)}/releases/"
        f"{release_dir}/{dir_name}/{ig_or_tr}/{gene_prefix}.fasta.gz"
    )


def _download_fasta(release_dir: str, dir_name: str, ig_or_tr: str, gene_prefix: str) -> str | None:
    """Return the FASTA text at the archive URL, or ``None`` on 404.

    Files are stored gzipped in the archive; see :func:`._http.fetch_text`.
    """
    url = _fasta_url(release_dir, dir_name, ig_or_tr, gene_prefix)
    return cached_text(
        f"vquest/{release_dir}/{dir_name}/{ig_or_tr}/{gene_prefix}.fasta",
        lambda: fetch_text(url, timeout=30),
        fasta_check(url),
    )


def main(
    species: list[Any] | None = None,
    *,
    output_dir: str | Path,
    nt_output_dir: str | Path | None = None,
    supplied: Supplied | None = None,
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
    supplied :
        (species key, chain) → name of the higher-priority source (GENE-DB,
        OGRDB) that already supplies it with V and J genes. Those records are
        dropped before writing, and reported; V-QUEST still supplies the
        species' other chains.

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

    # Each unique version is resolved once. Historical releases mix cleanly
    # in one build.
    version_items = _by_version(species)

    resolved_by_version: dict[str, tuple[str, str]] = {
        v: resolve_release(None if v == "latest" else v) for v in version_items
    }

    aa_buckets: Buckets = {}
    nt_buckets: Buckets | None = {} if nt_output_dir is not None else None
    context: Buckets = {}

    # Every label is checked against its release's file listing (one cached
    # GitHub call) before anything is downloaded, and only listed files are
    # fetched: probing each locus's files used to make ~20 requests that 404ed
    # before a typo was reported.
    listed: dict[str, set[str]] = {
        v: set(list_release_files(release_dir))
        for v, (release_dir, _) in resolved_by_version.items()
    }
    unknown = [
        (item["label"], v)
        for v, items in version_items.items()
        for item in items
        if not any(f.startswith(f"{label_to_key(item['label'].strip())}/") for f in listed[v])
    ]
    if unknown:
        carried = {key_to_label(f.split("/", 1)[0]) for files in listed.values() for f in files}
        raise ValueError(
            "the V-QUEST reference carries no directory labelled:\n"
            + unknown_labels([label for label, _ in unknown], carried)
            + "\nV-QUEST labels are its directory names, some of them groups "
            "('Chondrichthyes'); `gracer db list-species` lists them."
        )

    resolved: list[dict[str, Any]] = []
    for version, items in version_items.items():
        release_dir, imgt_release = resolved_by_version[version]
        for item in items:
            label = item["label"]
            loci = item.get("loci")
            loci_tuple: tuple[str, ...] = tuple(loci) if loci else ALL_LOCI
            # V-QUEST labels are directories (often taxa), not the species in
            # the FASTA headers, so requested loci pass as chains for every
            # species. Without loci, every locus the directory has.
            chains = (
                frozenset(LOCUS_TO_CHAIN[l] for l in loci if l in LOCUS_TO_CHAIN) if loci else None
            )

            dir_name = label_to_key(label.strip())

            any_hit = False
            hit_loci: set[str] = set()
            # A species directory (Mus_musculus) also files records of other
            # species (Mus spretus, subspecies), which a "Mus musculus" entry
            # installed as species of their own. Only its species (and its
            # strains) is kept; a group directory (Chondrichthyes) keeps all.
            own = {label: chains} if " " in label.strip() else None
            others: set[str] = set()
            for locus in loci_tuple:
                ig_or_tr = "IG" if locus.startswith("IG") else "TR"
                for gene_prefix in _LOCUS_GENES.get(locus, ()):
                    if f"{dir_name}/{ig_or_tr}/{gene_prefix}.fasta.gz" not in listed[version]:
                        continue
                    _report(
                        f"  Downloading {_fasta_url(release_dir, dir_name, ig_or_tr, gene_prefix)} ..."
                    )
                    fasta_text = _download_fasta(release_dir, dir_name, ig_or_tr, gene_prefix)
                    if fasta_text is None:
                        continue
                    _accumulate_buckets(fasta_text, own, aa_buckets, nt_buckets, chains=chains)
                    if own is not None:
                        for line in fasta_text.splitlines():
                            fields = line[1:].split("|") if line.startswith(">") else []
                            if len(fields) > 2 and label not in matching_labels(fields[2].strip()):
                                others.add(fields[2].strip())
                    any_hit = True
                    hit_loci.add(locus)

            # TRD without TRA: TRA's V file too, only to gap TRD's
            # TRAVx/DVy genes (genedb._write_tra_context).
            if (
                chains is not None
                and "D" in chains
                and "A" not in chains
                and f"{dir_name}/TR/TRAV.fasta.gz" in listed[version]
                and (text := _download_fasta(release_dir, dir_name, "TR", "TRAV")) is not None
            ):
                context_chains = frozenset("A")
                _accumulate_buckets(
                    text,
                    {label: context_chains} if own is not None else None,
                    context,
                    None,
                    chains=context_chains,
                )

            if not any_hit:
                raise ValueError(
                    f"V-QUEST: {label!r} has no germline files for "
                    f"{', '.join(loci_tuple)} in release {imgt_release}; "
                    "`gracer db list-species` lists the loci each label has."
                )

            if others:
                _report(
                    f"  V-QUEST {label!r}: left out the records it files for other species: "
                    + ", ".join(sorted(others))
                )

            # Loci named but not in the directory were left out without a word.
            missing = [locus for locus in loci or [] if locus not in hit_loci]
            if missing:
                _warn(
                    f"V-QUEST: {label!r} has no germline files for {', '.join(missing)} "
                    f"in release {imgt_release}, so the build has none from it."
                )

            # The directory name, which pins the release with no API call.
            entry: dict[str, Any] = {"label": label, "version": release_dir}
            if loci:
                entry["loci"] = list(loci)
            resolved.append(entry)

    # Drop the chains a higher-priority source already supplies, per species
    # and chain, so V-QUEST can still fill a chain GENE-DB lacks (sheep IGH).
    # Keys come from _classify_record, normalised as gene_db's and ogrdb's are.
    if supplied:
        skipped = [key[:2] for key in aa_buckets if key[:2] in supplied]
        for buckets in (aa_buckets, nt_buckets or {}):
            for key in [k for k in buckets if k[:2] in supplied]:
                del buckets[key]
        _report_supplied("V-QUEST", skipped, supplied)

    species_keys_written = {k[0] for k in aa_buckets}

    _write_buckets(aa_buckets, output_dir, nt_buckets, nt_output_dir)
    _write_tra_context(aa_buckets, context, output_dir)
    _report("Done.")

    return resolved, species_keys_written
