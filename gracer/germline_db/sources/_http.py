"""HTTP plumbing shared by the germline fetchers (GENE-DB, V-QUEST, OGRDB).

Separate from ``germline_db/__init__.py`` on purpose: that module is
imported by the numbering path (``label_to_key``), which must not pay for
importing ``requests``.
"""

from __future__ import annotations

import functools
import gzip
import os
import zlib

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

session = requests.Session()
session.headers["User-Agent"] = "gracer-build"
# A build makes many requests (OGRDB several per species), so one transient
# failure (a dropped connection, a 5xx, a 429) should not abort it. Idempotent
# methods only; the final response is returned for raise_for_status to judge.
_retry = Retry(
    total=3,
    backoff_factor=1.0,
    status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=frozenset({"GET", "HEAD"}),
    raise_on_status=False,
)
session.mount("https://", HTTPAdapter(max_retries=_retry))
session.mount("http://", HTTPAdapter(max_retries=_retry))


def _github_headers() -> dict[str, str]:
    """Headers for a GitHub API call, with ``GITHUB_TOKEN`` when it is set.

    Only API calls carry the token, not the shared session: its downloads go
    to raw.githubusercontent.com and OGRDB, which need none.
    """
    headers = {"Accept": "application/vnd.github.v3+json"}
    # A token lifts the limit to 5,000 an hour (shared CI runners hit 60).
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@functools.cache
def list_archive_dirs(api_url: str) -> tuple[str, ...]:
    """Names of the directories listed by a GitHub contents-API URL.

    Cached for the process: unauthenticated GitHub API calls are limited to 60
    an hour, and every build resolves its release through this listing, even a
    pinned one; ``GITHUB_TOKEN``, when set, is sent with it. A tuple, so a
    caller cannot mutate the cached value.
    """
    resp = session.get(api_url, headers=_github_headers(), timeout=10)
    resp.raise_for_status()
    return tuple(e["name"] for e in resp.json() if e.get("type") == "dir")


def fetch_text(url: str, timeout: float = 10) -> str | None:
    """The text at *url*, or None on 404.

    A gzip body is decompressed, detected by magic bytes so a reply the server
    already decompressed in transit is handled the same as a raw one. One that
    will not decompress raises RuntimeError naming the URL: like an HTTP
    error, it is the source's fault, and the build reports it as a failed
    download rather than as a traceback.
    """
    resp = session.get(url, timeout=timeout)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.content
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except (EOFError, zlib.error, gzip.BadGzipFile) as exc:
            raise RuntimeError(f"{url} is not a valid gzip file ({exc})") from exc
    return data.decode("utf-8")
