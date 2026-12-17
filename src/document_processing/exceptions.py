class DocumentProcessingError(Exception):
    """Base exception for document-processing failures."""


class PDFDownloadError(DocumentProcessingError):
    """Raised when a PDF cannot be downloaded or validated."""


class PDFValidationError(DocumentProcessingError):
    """Raised when a downloaded file is not a valid PDF."""


class PDFExtractionError(DocumentProcessingError):
    """Raised when text cannot be extracted from a PDF."""
