"""The public ``gracer`` namespace and the database helpers it exports."""

import pytest
import yaml
from _data import run_python

import gracer


def test_every_name_in_all_resolves_lazily():
    """AGENTS.md: a new public entry goes in both ``__all__`` and the lazy
    ``__getattr__``. A name in only one of them fails here. Run in a fresh
    interpreter so names an earlier test already resolved don't hide a gap."""
    code = (
        "import gracer\n"
        "missing = [n for n in gracer.__all__ if getattr(gracer, n, None) is None]\n"
        "assert not missing, missing\n"
    )
    run_python(code)


def test_lazy_names_are_exported_and_typed():
    """Every lazy name is in ``__all__`` and in the TYPE_CHECKING imports. mypy
    doesn't flag a name missing from those imports while a module
    ``__getattr__`` exists; it just types it as ``object``."""
    import ast
    from pathlib import Path

    exceptions = {"GracerError", "SchemeError", "DatabaseError", "AlignmentError"}
    exceptions |= {"WorkerError", "GracerWarning"}
    assert set(gracer.__all__) == set(gracer._LAZY) | exceptions

    tree = ast.parse(Path(gracer.__file__).read_text())
    (block,) = [
        n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "TYPE_CHECKING"
    ]
    typed = {
        (node.module or "", alias.name)
        for node in block.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert {name for _, name in typed} == set(gracer._LAZY)
    assert all("." + module == gracer._LAZY[name] for module, name in typed)


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="no attribute 'nonexistent'"):
        gracer.nonexistent  # noqa: B018


def test_version_matches_pyproject():
    """__version__ comes from the installed metadata, so comparing the two
    could never fail. pyproject.toml is the source: an editable install made
    before a version bump keeps the old number in its metadata (AGENTS.md),
    and lockfiles and `gracer --version` then report it."""
    import tomllib
    from pathlib import Path

    pyproject = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert gracer.__version__ == pyproject["project"]["version"]


class TestDatabaseHelpers:
    def test_get_database_info_reports_the_test_build(self):
        info = gracer.get_database_info()
        assert info["hmm_sha256"] and info["database_sha256"]
        assert info["sources"]["gene_db"][0]["label"] == "Homo sapiens"
        assert info["filters"]["exclude_partial"] == "5prime"

    def test_export_lockfile_round_trips_the_build(self, tmp_path):
        out = gracer.export_lockfile(tmp_path / "lock.yml")
        lock = yaml.safe_load(out.read_text())
        assert lock["build_info"]["hmm_sha256"] == gracer.get_database_info()["hmm_sha256"]

    def test_init_build_config_writes_the_template_once(self, tmp_path):
        out = gracer.init_build_config(tmp_path / "build_config.yml")
        assert yaml.safe_load(out.read_text())
        with pytest.raises(gracer.DatabaseError, match="already exists"):
            gracer.init_build_config(out)


@pytest.mark.network
class TestUpstreamListings:
    def test_get_genedb_dataframe(self):
        from gracer.germline_db.builder.config import _PINNED_GENEDB_VERSION

        df = gracer.get_genedb_dataframe(["Homo sapiens"], date=_PINNED_GENEDB_VERSION)
        assert {"gene_type", "chain_type", "species", "gene_name", "sequence"} <= set(df.columns)
        assert (df["gene_name"].str.startswith("IGHV")).any()

    def test_get_ogrdb_dataframe(self):
        df = gracer.get_ogrdb_dataframe(["Homo sapiens"])
        assert (df["gene_type"] == "V").any()

    def test_list_ogrdb_available(self):
        # The query fetches only human sets; the full listing took ~25 s locally
        # and ~1 min on CI.
        entries = gracer.list_ogrdb_available("Homo sapiens")
        assert any(e["label"] == "Homo sapiens" for e in entries)
