__all__ = [
    "AirrNarciError",
    "SequenceError",
    "SchemeError",
    "DatabaseError",
    "AlignmentError",
]


class AirrNarciError(Exception):
    """Base class for all airrnarci exceptions."""


class SequenceError(AirrNarciError):
    """Raised when an input sequence is invalid or unprocessable."""


class SchemeError(AirrNarciError):
    """Raised when a numbering scheme is unknown or cannot be applied."""


class DatabaseError(AirrNarciError):
    """Raised when the HMM or germline database is missing or not yet built."""


class AlignmentError(AirrNarciError):
    """Raised when an alignment or numbering logic failure occurs."""
