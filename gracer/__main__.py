"""``python -m gracer``: the gracer command line, as the ``gracer`` script runs it.

The one module outside ``gracer/cli/`` that imports it: this is the command
line's own entry point, not library code that would come to depend on it.
"""

from gracer.cli.__main__ import main

if __name__ == "__main__":
    main()
