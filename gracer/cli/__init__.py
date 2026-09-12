from gracer.build_database.pipeline import save_build_config
from gracer.cli.common import _DB_DIR, _FASTA_SUFFIXES, _gracer_DIR, app
from gracer.cli.db import db_app

# Import order controls the order commands appear in `gracer --help`:
# annotate → db → validate.
from gracer.cli import run  # noqa: F401, E402  # registers `annotate`
app.add_typer(db_app, name="db")
from gracer.cli import validate  # noqa: F401, E402  # registers `validate`

__all__ = ["app", "_gracer_DIR", "_DB_DIR", "_FASTA_SUFFIXES", "save_build_config"]
