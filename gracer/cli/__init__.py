from gracer.cli.common import app
from gracer.cli.db import db_app

# Importing these modules registers their commands on `app`. The order they
# are listed in `gracer --help` is fixed by common._OrderedGroup, not by this.
from gracer.cli import run  # noqa: F401, E402  # registers `annotate`
app.add_typer(db_app, name="db")
from gracer.cli import validate  # noqa: F401, E402  # registers `validate`

__all__ = ["app"]
