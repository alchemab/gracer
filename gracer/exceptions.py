import warnings

__all__ = [
    "GracerError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
    "CustomFastaError",
    "WorkerError",
    "GracerWarning",
]


class GracerError(Exception):
    """Base class for all gracer exceptions."""


class SchemeError(GracerError):
    """Raised when a numbering scheme is unknown or cannot be applied."""


class DatabaseError(GracerError):
    """Raised when the HMM or germline database is missing or not yet built."""


class AlignmentError(GracerError):
    """Raised when an alignment or numbering logic failure occurs."""


class CustomFastaError(GracerError):
    """Raised when a user-supplied custom FASTA fails structural validation."""


class WorkerError(GracerError):
    """Raised when a worker process of a pooled run dies (killed, crashed, or
    its initializer failed) and the work it held is lost."""


class GracerWarning(UserWarning):
    """Issued for a run that completes but may not give what was asked for:
    sequences left unannotated, an empty profile filter, a database built by
    another major version. Filter it with :mod:`warnings` as usual."""


# Every time, not once per message per process (Python's default): a second
# build or run in one notebook that hits the same problem said nothing. gracer
# already issues each at most once per call. Appended, so a filter the caller
# sets (ignore, error) still wins.
warnings.filterwarnings("always", category=GracerWarning, append=True)
