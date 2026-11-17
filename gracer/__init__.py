__all__ = [
    "GracerError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
    "WorkerError",
    "GracerWarning",
    "DomainResult",
    "SequenceResult",
    "GracerResults",
    "number",
    "stream",
    "annotate",
    "number_dataframe",
    "renumber",
    "to_dataframe",
    "encode_positions",
    "align_embeddings",
    "available_species",
    "scheme_supports_species",
    "CHAIN_TYPE_TO_LOCUS",
    "LOCUS_TO_CHAIN",
    "get_genedb_dataframe",
    "get_ogrdb_dataframe",
    "build_database",
    "export_lockfile",
    "init_build_config",
    "get_database_info",
    "list_ogrdb_available",
    "list_genedb_available",
    "list_vquest_available",
]

from .exceptions import (
    AlignmentError,
    DatabaseError,
    GracerError,
    GracerWarning,
    SchemeError,
    WorkerError,
)

# Typed for mypy and IDEs without importing anything at runtime: `import
# gracer` stays cheap (no pyhmmer, numba or germline JSON) until a name is
# used. A local constant rather than typing.TYPE_CHECKING keeps typing itself
# out of the import. Every name here must also be in _LAZY_MODULES;
# tests/test_public_api.py checks the two agree.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from .germline_db.builder.lockfile import export_lockfile
    from .germline_db.builder.pipeline import build_database, get_database_info, init_build_config
    from .germline_db.sources.genedb import get_genedb_dataframe
    from .germline_db.sources.list_available import (
        list_genedb_available,
        list_ogrdb_available,
        list_vquest_available,
    )
    from .germline_db.sources.ogrdb import get_ogrdb_dataframe
    from .loci import CHAIN_TYPE_TO_LOCUS, LOCUS_TO_CHAIN
    from .models import DomainResult, GracerResults, SequenceResult
    from .output.encoding import align_embeddings, encode_positions
    from .output.writers import to_dataframe
    from .runner.core import number, stream
    from .runner.domains import available_species, scheme_supports_species
    from .runner.tables import annotate, number_dataframe
    from .structure import renumber

# Where each lazily exported name is defined, relative to this package.
_LAZY_MODULES: dict[str, tuple[str, ...]] = {
    ".models": ("DomainResult", "SequenceResult", "GracerResults"),
    ".runner.core": ("number", "stream"),
    ".runner.tables": ("annotate", "number_dataframe"),
    ".output.writers": ("to_dataframe",),
    ".structure": ("renumber",),
    ".output.encoding": ("encode_positions", "align_embeddings"),
    ".runner.domains": ("available_species", "scheme_supports_species"),
    ".loci": ("CHAIN_TYPE_TO_LOCUS", "LOCUS_TO_CHAIN"),
    ".germline_db.sources.genedb": ("get_genedb_dataframe",),
    ".germline_db.sources.ogrdb": ("get_ogrdb_dataframe",),
    ".germline_db.builder.lockfile": ("export_lockfile",),
    ".germline_db.builder.pipeline": ("build_database", "get_database_info", "init_build_config"),
    ".germline_db.sources.list_available": (
        "list_ogrdb_available",
        "list_genedb_available",
        "list_vquest_available",
    ),
}
_LAZY = {name: module for module, names in _LAZY_MODULES.items() for name in names}


def __getattr__(name: str) -> object:
    if name == "__version__":
        from gracer._version import gracer_version

        globals()["__version__"] = gracer_version()
        return globals()["__version__"]
    if name in _LAZY:
        from importlib import import_module

        value = getattr(import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'gracer' has no attribute {name!r}")
