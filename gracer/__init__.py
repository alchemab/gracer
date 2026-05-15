__all__ = [
    "GracerError",
    "SequenceError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
    "DomainResult",
    "SequenceResult",
    "run_gracer",
    "stream_gracer",
    "results_to_dataframe",
    "extract_regions",
    "get_genedb_dataframe",
    "get_ogrdb_dataframe",
    "save_build_config",
]

from .exceptions import (
    GracerError,
    AlignmentError,
    DatabaseError,
    SchemeError,
    SequenceError,
)


def __getattr__(name: str) -> object:
    if name in ("DomainResult", "SequenceResult"):
        from .models import DomainResult, SequenceResult
        globals().update(DomainResult=DomainResult, SequenceResult=SequenceResult)
        return globals()[name]
    if name in ("run_gracer", "stream_gracer", "results_to_dataframe", "extract_regions"):
        from .runner import extract_regions, run_gracer, stream_gracer, results_to_dataframe
        globals().update(
            run_gracer=run_gracer,
            stream_gracer=stream_gracer,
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
    if name == "save_build_config":
        from .cli import save_build_config
        globals()["save_build_config"] = save_build_config
        return save_build_config
    raise AttributeError(f"module 'gracer' has no attribute {name!r}")
