import sys

from gracer.cli import app

_SUBCOMMANDS = {"annotate", "db", "renumber", "validate"}
# Every root option: tests/test_cli.py checks the set against the app.
_ROOT_EXIT_FLAGS = {"--help", "-h", "--version", "-V", "--install-completion", "--show-completion"}


def _default_to_annotate(argv: list[str]) -> list[str]:
    """Inject an implicit ``annotate`` subcommand so ``gracer file.fasta`` still works.

    Rules:
    - A root option (``--help``, ``--version``, the completion options)
      before any positional leaves argv alone, so a value after it
      (``--show-completion bash``) is not taken for an input file.
    - If the first non-flag positional is a known subcommand, leave argv alone.
    - Otherwise, that positional is treated as an ``annotate`` input file:
      insert ``annotate`` immediately after the program name.
    - If argv contains no positional (options only, or nothing at all) and
      stdin is piped, also route to ``annotate``: ``cat x.fa | gracer``.
    """
    for a in argv[1:]:
        if a.split("=", 1)[0] in _ROOT_EXIT_FLAGS:
            return argv
        if a.startswith("-"):
            continue
        if a in _SUBCOMMANDS:
            return argv
        return argv[:1] + ["annotate"] + argv[1:]

    if not sys.stdin.isatty():
        return argv[:1] + ["annotate"] + argv[1:]
    return argv


def main() -> None:
    sys.argv = _default_to_annotate(sys.argv)
    app()


if __name__ == "__main__":
    main()
