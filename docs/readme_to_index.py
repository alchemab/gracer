"""Write docs/index.md, the docs site's home page, from README.md.

The README is the one source; this rewrites what only works on GitHub:
links into docs/ become site-relative, links to other repo files become GitHub
URLs, the logo uses the site's light/dark switch, and the README's pointers to
the docs site itself are dropped. Run before `zensical build` / `serve`;
docs/index.md is generated and not committed.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOB = "https://github.com/alchemab/gracer/blob/master/"

LOGO = (
    '![GRACER](assets/gracer-logo.svg#only-light){ width="360" }\n'
    '![GRACER](assets/gracer-logo-dark.svg#only-dark){ width="360" }'
)

# Pointers from the README to the docs site, pointless on the site itself.
SELF_LINKS = [
    re.compile(r"^\[!\[Docs\]\([^)]*\)\]\([^)]*\)\n", re.M),
    re.compile(r" \*\*Documentation: <[^>]*>\*\*"),
    re.compile(r"^The documentation is also published as a site: <[^>]*>\.\n\n", re.M),
]


def _link(match: re.Match[str]) -> str:
    target = match.group(1)
    if target.startswith(("http://", "https://", "#", "mailto:")):
        return match.group(0)
    if target.startswith("docs/"):
        return f"]({target.removeprefix('docs/')})"
    return f"]({BLOB}{target})"


def convert(readme: str) -> str:
    text = readme
    for pattern in SELF_LINKS:
        text = pattern.sub("", text)
    text = re.sub(r"\]\(([^)\s]+)\)", _link, text)
    # After the link rewrite, which would otherwise send the logo to GitHub.
    text = re.sub(r'<p align="center">.*?</p>', LOGO, text, count=1, flags=re.S)
    return (
        "<!-- Generated from README.md by docs/readme_to_index.py: edit the README. -->\n\n" + text
    )


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (ROOT / "docs" / "index.md").write_text(convert(readme), encoding="utf-8")


if __name__ == "__main__":
    main()
