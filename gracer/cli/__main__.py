import sys

from gracer.cli import app

_SUBCOMMANDS = {"annotate", "db", "renumber", "validate"}
_ROOT_EXIT_FLAGS = {"--help", "-h", "--version", "-V"}


def _default_to_annotate(argv: list[str]) -> list[str]:
    """Inject an implicit ``annotate`` subcommand so ``gracer file.fasta`` still works.

    Rules:
    - If the first non-flag positional is a known subcommand, leave argv alone.
    - Otherwise, that positional is treated as an ``annotate`` input file:
      insert ``annotate`` immediately after the program name.
    - If argv contains no positional (options only, or nothing at all) and
      stdin is piped, also route to ``annotate``: ``cat x.fa | gracer``. If a root exit flag is present
      (``--help``/``--version``), don't inject.
    """
    for a in argv[1:]:
        if a.startswith("-"):
            continue
        if a in _SUBCOMMANDS:
            return argv
        return argv[:1] + ["annotate"] + argv[1:]

    if any(f in argv for f in _ROOT_EXIT_FLAGS):
        return argv
    if not sys.stdin.isatty():
        return argv[:1] + ["annotate"] + argv[1:]
    return argv


def main() -> None:
    sys.argv = _default_to_annotate(sys.argv)
    app()


if __name__ == "__main__":
    main()
