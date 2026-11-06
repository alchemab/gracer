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


def __getattr__(name: str) -> object:
    if name == "__version__":
        from importlib.metadata import version

        globals()["__version__"] = version("gracer")
        return globals()["__version__"]
    if name in ("DomainResult", "SequenceResult", "GracerResults"):
        from .models import DomainResult, GracerResults, SequenceResult

        globals().update(
            DomainResult=DomainResult, SequenceResult=SequenceResult, GracerResults=GracerResults
        )
        return globals()[name]
    if name in (
        "number",
        "stream",
        "annotate",
        "number_dataframe",
        "to_dataframe",
    ):
        from .output.writers import to_dataframe
        from .runner.core import number, stream
        from .runner.tables import annotate, number_dataframe

        globals().update(
            number=number,
            stream=stream,
            annotate=annotate,
            number_dataframe=number_dataframe,
            to_dataframe=to_dataframe,
        )
        return globals()[name]
    if name == "renumber":
        from .structure import renumber

        globals().update(renumber=renumber)
        return renumber
    if name in ("encode_positions", "align_embeddings"):
        from .output.encoding import align_embeddings, encode_positions

        globals().update(encode_positions=encode_positions, align_embeddings=align_embeddings)
        return globals()[name]
    if name in ("available_species", "scheme_supports_species"):
        from .runner.domains import available_species, scheme_supports_species

        globals().update(
            available_species=available_species,
            scheme_supports_species=scheme_supports_species,
        )
        return globals()[name]
    if name in ("CHAIN_TYPE_TO_LOCUS", "LOCUS_TO_CHAIN"):
        from .loci import CHAIN_TYPE_TO_LOCUS, LOCUS_TO_CHAIN

        globals().update(
            CHAIN_TYPE_TO_LOCUS=CHAIN_TYPE_TO_LOCUS,
            LOCUS_TO_CHAIN=LOCUS_TO_CHAIN,
        )
        return globals()[name]
    if name in ("get_genedb_dataframe", "get_ogrdb_dataframe"):
        from .germline_db.sources.genedb import get_genedb_dataframe
        from .germline_db.sources.ogrdb import get_ogrdb_dataframe

        globals().update(
            get_genedb_dataframe=get_genedb_dataframe,
            get_ogrdb_dataframe=get_ogrdb_dataframe,
        )
        return globals()[name]
    if name in ("build_database", "export_lockfile", "init_build_config", "get_database_info"):
        from .germline_db.builder.lockfile import export_lockfile
        from .germline_db.builder.pipeline import (
            build_database,
            get_database_info,
            init_build_config,
        )

        globals().update(
            build_database=build_database,
            export_lockfile=export_lockfile,
            init_build_config=init_build_config,
            get_database_info=get_database_info,
        )
        return globals()[name]
    if name in ("list_ogrdb_available", "list_genedb_available", "list_vquest_available"):
        from .germline_db.sources.list_available import (
            list_genedb_available,
            list_ogrdb_available,
            list_vquest_available,
        )

        globals().update(
            list_ogrdb_available=list_ogrdb_available,
            list_genedb_available=list_genedb_available,
            list_vquest_available=list_vquest_available,
        )
        return globals()[name]
    raise AttributeError(f"module 'gracer' has no attribute {name!r}")
