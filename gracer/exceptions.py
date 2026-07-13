__all__ = [
    "GracerError",
    "SequenceError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
    "CustomFastaError",
]


class GracerError(Exception):
    """Base class for all gracer exceptions."""


class SequenceError(GracerError):
    """Raised when an input sequence is invalid or unprocessable."""


class SchemeError(GracerError):
    """Raised when a numbering scheme is unknown or cannot be applied."""


class DatabaseError(GracerError):
    """Raised when the HMM or germline database is missing or not yet built."""


class AlignmentError(GracerError):
    """Raised when an alignment or numbering logic failure occurs."""


class CustomFastaError(GracerError):
    """Raised when a user-supplied custom FASTA fails structural validation."""
