"""HTTP plumbing shared by the germline fetchers (GENE-DB, V-QUEST, OGRDB).

Separate from ``germline_db/__init__.py`` on purpose: that module is
imported by the numbering path (``label_to_key``), which must not pay for
importing ``requests``.
"""

from __future__ import annotations

import functools
import gzip

import requests

session = requests.Session()
session.headers["User-Agent"] = "gracer-build"


@functools.cache
def list_archive_dirs(api_url: str) -> tuple[str, ...]:
    """Names of the directories listed by a GitHub contents-API URL.

    Cached for the process: unauthenticated GitHub API calls are limited to 60
    an hour, and every build resolves its release through this listing, even a
    pinned one. A tuple, so a caller cannot mutate the cached value.
    """
    resp = session.get(
        api_url,
        headers={"Accept": "application/vnd.github.v3+json"},
        timeout=10,
    )
    resp.raise_for_status()
    return tuple(e["name"] for e in resp.json() if e.get("type") == "dir")


def fetch_text(url: str, timeout: float = 10) -> str | None:
    """The text at *url*, or None on 404.

    A gzip body is decompressed, detected by magic bytes so a reply the server
    already decompressed in transit is handled the same as a raw one.
    """
    resp = session.get(url, timeout=timeout)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.content
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return data.decode("utf-8")
