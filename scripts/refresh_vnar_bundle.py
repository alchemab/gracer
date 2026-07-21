#!/usr/bin/env python3
"""
Refresh the bundled shark VNAR corpus from IMGT/V-QUEST reference directory.

The vnar preset reads from ``gracer/build_database/data/vnar/`` rather than
fetching V-QUEST live at build time, so the corpus is pinned to whatever
IMGT release the bundled files were fetched against. IMGT itself exposes
no historical V-QUEST archive, so periodically bumping this bundle to the
current release is the only path to picking up new shark alleles.

Usage
-----
    python scripts/refresh_vnar_bundle.py

Requires network access to www.imgt.org. Overwrites
``gracer/build_database/data/vnar/{IGHV,IGHJ,IGHD}.fasta`` and
``SOURCE.txt`` with the current V-QUEST release; commit the result.

Exit code is 0 on success; non-zero if the fetch failed or if the current
release string could not be parsed.
"""

from __future__ import annotations

import hashlib
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

BASE_URL = (
    "https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/"
    "Chondrichthyes/IG"
)
RELEASE_NOTES_URL = "https://www.imgt.org/vquest/refseqh.html"
GENES = ("IGHV", "IGHJ", "IGHD")

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = REPO_ROOT / "gracer" / "build_database" / "data" / "vnar"


_RELEASE_RE = re.compile(r"release\s+([0-9]{6}-[0-9]+)", re.IGNORECASE)


def _get(url: str, timeout: float = 30.0) -> bytes:
    req = Request(url, headers={"User-Agent": "gracer-refresh-vnar"})
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310 (trusted IMGT URL)
        return resp.read()


def fetch_release() -> str:
    """Scrape the current V-QUEST release string."""
    body = _get(RELEASE_NOTES_URL).decode("utf-8", errors="replace")
    m = _RELEASE_RE.search(body)
    if not m:
        raise RuntimeError(
            f"Could not parse V-QUEST release string from {RELEASE_NOTES_URL}"
        )
    return m.group(1)


def fetch_gene_fasta(gene: str) -> bytes:
    """Download one gene FASTA and return raw bytes."""
    return _get(f"{BASE_URL}/{gene}.fasta")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def refresh(dry_run: bool = False) -> int:
    if not BUNDLE_DIR.exists():
        print(f"error: bundle dir does not exist: {BUNDLE_DIR}", file=sys.stderr)
        return 2

    print(f"Fetching V-QUEST release string from {RELEASE_NOTES_URL} ...")
    release = fetch_release()
    print(f"  current release: {release}")

    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    manifest_lines = [
        "Source: IMGT/V-QUEST reference directory",
        f"URL:    {BASE_URL}/",
        f"Release: {release}",
        f"Fetched: {fetched_at}",
        "",
        "Files:",
    ]

    for gene in GENES:
        print(f"Downloading {gene}.fasta ...")
        data = fetch_gene_fasta(gene)
        if not data or not data.lstrip().startswith(b">"):
            print(f"error: {gene}.fasta looks invalid (empty or no FASTA header)",
                  file=sys.stderr)
            return 3
        digest = sha256(data)
        n_records = data.count(b"\n>") + (1 if data.startswith(b">") else 0)
        print(f"  {gene}.fasta: {len(data)} bytes, {n_records} records, sha256={digest[:12]}...")
        manifest_lines.append(f"  {gene}.fasta  SHA256={digest}")
        if not dry_run:
            (BUNDLE_DIR / f"{gene}.fasta").write_bytes(data)

    manifest_lines.extend([
        "",
        "Refresh:",
        "  Run scripts/refresh_vnar_bundle.py to re-download from V-QUEST and rewrite",
        "  this manifest. V-QUEST does not archive historical releases, so this bundle",
        f"  is the only pinned copy of release {release} once IMGT rotates to a newer one.",
        "",
        "Licence: CC BY-4.0 (see https://www.imgt.org/about/termsofuse.php)",
        "Cite:    https://www.imgt.org/about/CitingIMGT.php",
        "",
    ])
    manifest = "\n".join(manifest_lines)
    if not dry_run:
        (BUNDLE_DIR / "SOURCE.txt").write_text(manifest)
    print("\n--- SOURCE.txt ---")
    print(manifest)
    if dry_run:
        print("(dry run — no files written)")
    return 0


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    sys.exit(refresh(dry_run=dry_run))
