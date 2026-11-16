"""The archive commit each release gracer pins is fetched at.

A release directory on a branch of someone else's repository can be rewritten
(a force-push, an account takeover, a recreated repo), but a commit cannot:
``raw.githubusercontent.com/<repo>/<commit>/...`` always serves the same
bytes. So the releases gracer pins (``_PINNED_*_VERSION`` in
``builder/config.py``) are fetched at the commit that last touched them, and
any other release from the archive's ``main`` branch, as before.

Updating a pin: add the new release with the archive commit that last touched
its directory (``GET /repos/<repo>/commits?path=releases/<dir>``, newest).
"""

from __future__ import annotations

_COMMITS = {
    "2026-09-14_GENEDB_202637-7": "a5e32f204150c82504e171054582f000ad53fafc",
    "2026-08-17_VQUEST_202631-1": "9c86d4b43387c6c087b7249c6ceee12c887fffff",
}


def ref(release_dir: str) -> str:
    """The archive ref to fetch *release_dir* at: its pinned commit, else main."""
    return _COMMITS.get(release_dir, "main")
