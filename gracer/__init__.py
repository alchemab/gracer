__all__ = [
    "GracerError",
    "SequenceError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
    "DomainResult",
    "SequenceResult",
    "GracerResults",
    "number",
    "stream",
    "stream_with_ids",
    "annotate",
    "number_dataframe",
    "to_dataframe",
    "get_genedb_dataframe",
    "get_ogrdb_dataframe",
    "build_database",
    "save_build_config",
    "get_database_info",
    "list_ogrdb_available",
    "list_genedb_available",
]

from .exceptions import (
    GracerError,
    AlignmentError,
    DatabaseError,
    SchemeError,
    SequenceError,
)


def __getattr__(name: str) -> object:
    if name in ("DomainResult", "SequenceResult", "GracerResults"):
        from .models import DomainResult, GracerResults, SequenceResult
        globals().update(DomainResult=DomainResult, SequenceResult=SequenceResult, GracerResults=GracerResults)
        return globals()[name]
    if name in (
        "number",
        "stream",
        "stream_with_ids",
        "annotate",
        "number_dataframe",
        "to_dataframe",
    ):
        from .runner import (
            annotate,
            number,
            number_dataframe,
            stream,
            stream_with_ids,
            to_dataframe,
        )
        globals().update(
            number=number,
            stream=stream,
            stream_with_ids=stream_with_ids,
            annotate=annotate,
            number_dataframe=number_dataframe,
            to_dataframe=to_dataframe,
        )
        return globals()[name]
    if name in ("get_genedb_dataframe", "get_ogrdb_dataframe"):
        from .build_database.fetch_genedb import get_genedb_dataframe
        from .build_database.fetch_ogrdb import get_ogrdb_dataframe
        globals().update(
            get_genedb_dataframe=get_genedb_dataframe,
            get_ogrdb_dataframe=get_ogrdb_dataframe,
        )
        return globals()[name]
    if name in ("build_database", "save_build_config", "get_database_info"):
        from .cli.build import build_database, get_database_info, save_build_config
        globals().update(
            build_database=build_database,
            save_build_config=save_build_config,
            get_database_info=get_database_info,
        )
        return globals()[name]
    if name in ("list_ogrdb_available", "list_genedb_available"):
        from .build_database.list_available import (
            list_genedb_available,
            list_ogrdb_available,
        )
        globals().update(
            list_ogrdb_available=list_ogrdb_available,
            list_genedb_available=list_genedb_available,
        )
        return globals()[name]
    raise AttributeError(f"module 'gracer' has no attribute {name!r}")
