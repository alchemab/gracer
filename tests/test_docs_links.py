"""Every relative link in the docs and the README reaches its file, and an
anchor into a Markdown file names one of its headings, as GitHub slugs them."""

import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md")])

_FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)
_CODE = re.compile(r"`[^`\n]*`")
_LINK = re.compile(r"\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.M)


def _prose(text: str) -> str:
    """The page without fenced code blocks, whose brackets are not links."""
    return _FENCE.sub("", text)


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation other than
    hyphens and underscores dropped, spaces turned into hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link keeps its text
    text = re.sub(r"[^\w\- ]", "", text.lower())
    return text.replace(" ", "-")


def _anchors(page: Path) -> set[str]:
    seen: Counter[str] = Counter()
    out = set()
    for heading in _HEADING.findall(_prose(page.read_text())):
        slug = _slug(heading)
        out.add(slug if not seen[slug] else f"{slug}-{seen[slug]}")
        seen[slug] += 1
    return out


def _links(page: Path) -> list[str]:
    return [
        target
        for line in _prose(page.read_text()).splitlines()
        for target in _LINK.findall(_CODE.sub("", line))
        if not re.match(r"[a-z][a-z0-9+.-]*:", target)  # http:, mailto:, ...
    ]


def test_slugs_follow_github():
    assert _slug("Writing AIRR output: `annotate`") == "writing-airr-output-annotate"
    assert (
        _slug("Choosing the CDR definition separately (`--cdr-definition`)")
        == "choosing-the-cdr-definition-separately---cdr-definition"
    )
    assert _slug("V, D, J and C calls") == "v-d-j-and-c-calls"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_resolve(page):
    broken = []
    for target in _links(page):
        path, _, anchor = target.partition("#")
        dest = (page.parent / path).resolve() if path else page
        if not dest.exists():
            broken.append(f"{target}: no such file")
        elif anchor and dest.suffix == ".md" and anchor not in _anchors(dest):
            broken.append(f"{target}: no heading with that anchor")
    assert not broken, "\n".join(broken)
