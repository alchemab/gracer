# Importing these modules registers their commands on `app`. The order they
# are listed in `gracer --help` is fixed by common._OrderedGroup, not by this.
from gracer.cli import run  # noqa: F401, E402  # registers `annotate`
from gracer.cli.common import app
from gracer.cli.db import db_app

app.add_typer(db_app, name="db")
from gracer.cli import renumber, validate  # noqa: F401, E402  # registers `renumber`, `validate`

__all__ = ["app"]
