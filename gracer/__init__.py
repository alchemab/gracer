__all__ = [
    "GracerError",
    "SequenceError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
    "DomainResult",
    "SequenceResult",
    "GracerResults",
    "run_gracer",
    "stream_gracer",
    "annotate_dataframe",
    "results_to_dataframe",
    "extract_regions",
    "get_genedb_dataframe",
    "get_ogrdb_dataframe",
    "build_database",
    "save_build_config",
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
    if name in ("run_gracer", "stream_gracer", "annotate_dataframe", "results_to_dataframe", "extract_regions"):
        from .runner import (
            annotate_dataframe,
            extract_regions,
            results_to_dataframe,
            run_gracer,
            stream_gracer,
        )
        globals().update(
            run_gracer=run_gracer,
            stream_gracer=stream_gracer,
            annotate_dataframe=annotate_dataframe,
            results_to_dataframe=results_to_dataframe,
            extract_regions=extract_regions,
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
    if name in ("build_database", "save_build_config"):
        from .cli.build import build_database, save_build_config
        globals().update(
            build_database=build_database,
            save_build_config=save_build_config,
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
