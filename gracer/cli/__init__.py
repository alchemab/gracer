from gracer.cli.build import save_build_config
from gracer.cli.common import _DB_DIR, _FASTA_SUFFIXES, _gracer_DIR, app
from gracer.cli.db import db_app

# Importing run registers the `annotate` and `validate` Typer commands on `app`.
from gracer.cli import run  # noqa: F401, E402

app.add_typer(db_app, name="db")

__all__ = ["app", "_gracer_DIR", "_DB_DIR", "_FASTA_SUFFIXES", "save_build_config"]
