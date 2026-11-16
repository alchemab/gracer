"""HTTP plumbing shared by the germline fetchers (GENE-DB, V-QUEST, OGRDB).

Separate from ``germline_db/__init__.py`` on purpose: that module is
imported by the numbering path (``label_to_key``), which must not pay for
importing ``requests``.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import os
import tempfile
import zlib
from pathlib import Path
from typing import Callable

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


def cache_dir() -> Path | None:
    """Where downloads are kept between builds: ``GRACER_CACHE_DIR``, else
    ``$XDG_CACHE_HOME/gracer`` or ``~/.cache/gracer``. ``GRACER_CACHE_DIR=""``
    turns the cache off. Read on each call, so tests can redirect it."""
    configured = os.environ.get("GRACER_CACHE_DIR")
    if configured is not None:
        return Path(configured).expanduser() if configured else None
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "gracer"


def _cache_path(key: str) -> Path | None:
    root = cache_dir()
    return root / f"{key}.gz" if root else None


def _read_cache(path: Path | None) -> str | None:
    """The text cached at *path*; None when absent or unreadable."""
    if path is None or not path.is_file():
        return None
    try:
        return gzip.decompress(path.read_bytes()).decode("utf-8")
    except (OSError, EOFError, zlib.error, UnicodeDecodeError):
        return None


def _write_cache(path: Path | None, text: str) -> None:
    """Keep *text* at *path*, gzipped and atomically, so a killed build leaves
    no half-written entry. Failing to write never fails the build."""
    if path is None:
        return
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        with os.fdopen(fd, "wb") as handle:
            handle.write(gzip.compress(text.encode("utf-8"), compresslevel=6))
        os.replace(tmp, path)
    except OSError:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cached_text(key: str, fetch: Callable[[], str | None], sha256: str | None = None) -> str | None:
    """*fetch*'s text, kept under *key* in :func:`cache_dir` for the next build.

    Only for content that cannot change once published: a germline release
    file, a release's file listing, an OGRDB set at a fixed version. A cached
    copy makes a rebuild work offline and costs no GitHub API call. Nothing is
    kept for a None (a 404); an entry that will not read is fetched again.

    With *sha256* (a pinned release's file, see ``_pinned``), a cached entry
    whose text does not match is fetched again, and a download that does not
    match, or is missing, raises RuntimeError: the build fails rather than use
    a release that changed after gracer pinned it.
    """
    path = _cache_path(key)
    text = _read_cache(path)
    if text is not None and sha256 is not None and _text_sha256(text) != sha256:
        text = None
    if text is None:
        text = fetch()
        if sha256 is not None:
            got = "nothing (not found)" if text is None else _text_sha256(text)
            if got != sha256:
                raise RuntimeError(
                    f"{key} does not match the release gracer pins (sha256 expected "
                    f"{sha256}, got {got}); it was changed upstream after it was "
                    "pinned, so the build will not use it."
                )
        if text is not None:
            _write_cache(path, text)
    return text


def last_good_text(key: str, fetch: Callable[[], str], what: str) -> str:
    """*fetch*'s text, keeping a copy under *key*; when the source cannot be
    reached, the copy kept last time, and the build says it used one.

    For listings that change upstream (OGRDB's species and set lists), which
    :func:`cached_text` must not serve as current. A lockfile rebuild needs
    them only to find the sets its pinned versions name, so an old copy lets
    it run offline. Any other failure, and an unreachable source with no copy,
    raises as before.
    """
    path = _cache_path(key)
    try:
        text = fetch()
    except (requests.ConnectionError, requests.Timeout):
        kept = _read_cache(path)
        if kept is None:
            raise
        from ..builder._common import _report

        _report(f"  [yellow]Offline:[/yellow] using the {what} kept from an earlier build.")
        return kept
    _write_cache(path, text)
    return text
