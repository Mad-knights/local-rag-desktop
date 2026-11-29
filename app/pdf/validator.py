"""PDF file validation: extension, readability, corruption, and size checks.

PyMuPDF (fitz) is used for deep structural validation of the PDF's internal
object graph — this catches truncated / corrupted PDFs that pass the magic-byte
check but cannot be opened by a real PDF parser.  The page count is NOT
extracted here (that happens in :mod:`app.pdf.storage`), keeping each module
focused on a single responsibility.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    import fitz  # PyMuPDF
    _PYMUPDF_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYMUPDF_AVAILABLE = False


# Minimum bytes a valid PDF must have (the smallest meaningful PDF is ~67 bytes)
_MIN_PDF_BYTES = 100
# Maximum file size accepted (500 MB) — avoids accidental massive uploads
_MAX_PDF_BYTES = 500 * 1024 * 1024

# Every valid PDF starts with this magic byte sequence
_PDF_MAGIC = b"%PDF-"


class PdfValidationError(ValueError):
    """Raised when a file fails PDF validation with a human-readable message."""


class PdfValidator:
    """Stateless validator for PDF files before they are added to the library.

    Validation order:
    1. Extension check (.pdf, case-insensitive)
    2. File existence and OS readability
    3. File size (100 B minimum, 500 MB maximum)
    4. Magic bytes (%PDF-)
    5. Structural integrity via PyMuPDF (catches truncated / corrupted files)

    All methods are static so the class never needs to be instantiated.
    """

    @staticmethod
    def validate(path: Path) -> None:
        """Run all validation checks on *path*.

        Raises :class:`PdfValidationError` with a descriptive message on the
        first failed check.  Callers may display the message directly in the GUI.
        """
        PdfValidator._check_extension(path)
        PdfValidator._check_readable(path)
        PdfValidator._check_size(path)
        PdfValidator._check_magic_bytes(path)
        PdfValidator._check_structural_integrity(path)

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    @staticmethod
    def _check_extension(path: Path) -> None:
        if path.suffix.lower() != ".pdf":
            raise PdfValidationError(
                f"'{path.name}' does not have a .pdf extension."
            )

    @staticmethod
    def _check_readable(path: Path) -> None:
        if not path.exists():
            raise PdfValidationError(
                f"File not found: '{path}'"
            )
        if not path.is_file():
            raise PdfValidationError(
                f"'{path}' is not a regular file."
            )
        if not os.access(path, os.R_OK):
            raise PdfValidationError(
                f"'{path.name}' cannot be read (permission denied)."
            )

    @staticmethod
    def _check_size(path: Path) -> None:
        size = path.stat().st_size
        if size < _MIN_PDF_BYTES:
            raise PdfValidationError(
                f"'{path.name}' is too small to be a valid PDF ({size} bytes)."
            )
        if size > _MAX_PDF_BYTES:
            mb = size / (1024 * 1024)
            raise PdfValidationError(
                f"'{path.name}' exceeds the 500 MB size limit ({mb:.1f} MB)."
            )

    @staticmethod
    def _check_magic_bytes(path: Path) -> None:
        """Verify the PDF magic number (%PDF-) at the start of the file."""
        try:
            with path.open("rb") as fh:
                header = fh.read(len(_PDF_MAGIC))
        except OSError as exc:
            raise PdfValidationError(
                f"Could not read '{path.name}': {exc}"
            ) from exc

        if header != _PDF_MAGIC:
            raise PdfValidationError(
                f"'{path.name}' does not appear to be a valid PDF "
                "(missing %PDF- header)."
            )

    @staticmethod
    def _check_structural_integrity(path: Path) -> None:
        """Attempt to open the file with PyMuPDF to detect corrupted PDFs.

        A file may have correct magic bytes but a broken internal structure
        (truncated xref, damaged object tree, etc.).  PyMuPDF raises an
        exception when it cannot parse the PDF — we catch it and re-raise
        as :class:`PdfValidationError`.

        If PyMuPDF is not installed (import failed at module load time),
        this check is silently skipped.
        """
        if not _PYMUPDF_AVAILABLE:
            return  # pragma: no cover

        try:
            doc = fitz.open(str(path))
            doc.close()
        except Exception as exc:
            raise PdfValidationError(
                f"'{path.name}' could not be opened and may be corrupted: {exc}"
            ) from exc
