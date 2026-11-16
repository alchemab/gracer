"""The GENE-DB and V-QUEST releases gracer pins, fixed by content, not by name.

A release directory name on a branch of someone else's repository can be
rewritten. So for each release gracer pins (``_PINNED_*_VERSION`` in
``builder/config.py``), ``pinned_releases.json`` records the archive commit to
fetch it from and the sha256 of each of its files' text (decompressed, so a
re-gzip upstream or the gzipped download cache hashes the same). A download
that does not match fails the build. Any other release is fetched from the
archive's ``main`` branch, unchecked, as before.

Updating a pin: add the new release's entry, from the archive commit that last
touched it, hashing each file's decompressed bytes.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import NamedTuple

_MANIFEST = Path(__file__).with_name("pinned_releases.json")


class PinnedRelease(NamedTuple):
    commit: str  # archive commit the release is fetched at
    files: dict[str, str]  # path within the release → sha256 of its text


@functools.cache
def _manifest() -> dict[str, PinnedRelease]:
    data = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    return {name: PinnedRelease(e["commit"], e["files"]) for name, e in data.items()}


def pinned_release(release_dir: str) -> PinnedRelease | None:
    """The commit and file hashes of *release_dir*, if gracer pins it."""
    return _manifest().get(release_dir)


def ref(release_dir: str) -> str:
    """The archive ref to fetch *release_dir* at: its pinned commit, else main."""
    pin = pinned_release(release_dir)
    return pin.commit if pin else "main"
