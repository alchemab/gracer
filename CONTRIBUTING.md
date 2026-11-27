# Contributing to GRACER

Bug reports, questions and feature ideas go in [GitHub issues](https://github.com/alchemab/gracer/issues). For a bug, include `gracer --version`, the `gracer db info` output, the command and a sequence that shows the problem.

## Development setup

Install from a clone, editable, so that the code you run is the code in the checkout:

```bash
git clone https://github.com/alchemab/gracer.git
cd gracer
uv sync --extra dev                   # or: pip install -e ".[dev]"
git config core.hooksPath .githooks   # pre-commit runs the CI ruff checks on staged files
```

Avoid a plain `pip install .`. It copies the code into `site-packages`, so gracer keeps running the version from the day you installed until you reinstall, and that copy can shadow your edits. Check which copy is imported with `python -c "import gracer; print(gracer.__file__)"`.

An editable install keeps the germline database inside the checkout. Set `GRACER_DB_DIR` to keep it elsewhere:

```bash
export GRACER_DB_DIR=~/.local/share/gracer/db
```

## Checks

CI runs these; run them before opening a pull request:

```bash
pytest                                  # builds its own test database in a temporary directory
mypy gracer                             # strict mode
ruff format . && ruff check --fix .     # ruff is pinned in the dev extra
```

`pytest` never touches your installed database. The first run also pays the numba JIT compilation cost.
