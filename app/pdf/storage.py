"""Utilities for copying validated PDFs into the application data directory.

Page count is obtained here (after the file is safely copied) using PyMuPDF,
which does not extract any text — it only reads the page-tree structure.
This satisfies the Phase 2 requirement of storing page count "if it can be
obtained reliably without extracting document text".
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from app.database.models import BookRecord
from app.pdf.validator import PdfValidationError

try:
    import fitz  # PyMuPDF
    _PYMUPDF_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYMUPDF_AVAILABLE = False


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


def _get_page_count(path: Path) -> int:
    """Return the number of pages in the PDF at *path*.

    Returns 0 if PyMuPDF is unavailable or the page count cannot be read.
    Does NOT extract any text content.
    """
    if not _PYMUPDF_AVAILABLE:
        return 0  # pragma: no cover
    try:
        doc = fitz.open(str(path))
        count = doc.page_count
        doc.close()
        return count
    except Exception:
        return 0


class PdfStorage:
    """Manages the books/ subdirectory inside the application data directory.

    Responsibilities:
    - Ensure the destination directory exists.
    - Copy a validated PDF into the library with collision-safe naming.
    - Determine page count from the copied file (read-only; no text extraction).
    - Delete a stored PDF when a book is removed from the library.
    """

    def __init__(self, data_dir: Path) -> None:
        self._books_dir = data_dir / "books"
        self._books_dir.mkdir(parents=True, exist_ok=True)

    @property
    def books_dir(self) -> Path:
        return self._books_dir

    def import_pdf(self, source: Path) -> BookRecord:
        """Copy *source* into the books directory and return a new BookRecord.

        - The original filename is preserved in :attr:`BookRecord.original_filename`.
        - If a file with the same name already exists, a numeric suffix is
          appended (e.g. ``my_book_2.pdf``) and recorded in
          :attr:`BookRecord.stored_filename`.
        - Page count is read from the copied file without text extraction.

        Raises :class:`~app.pdf.validator.PdfValidationError` if the
        destination file cannot be written.
        """
        dest_name = self._unique_filename(source.name)
        dest_path = self._books_dir / dest_name

        try:
            shutil.copy2(source, dest_path)
        except OSError as exc:
            raise PdfValidationError(
                f"Could not copy '{source.name}' to the library: {exc}"
            ) from exc

        file_size = dest_path.stat().st_size
        page_count = _get_page_count(dest_path)
        now = _now_utc()

        return BookRecord(
            id=None,
            title=source.stem,
            original_filename=source.name,
            stored_filename=dest_name,
            stored_file_path=str(dest_path),
            file_size_bytes=file_size,
            page_count=page_count,
            added_at=now,
            last_accessed=now,
        )

    def delete_pdf(self, stored_filename: str) -> bool:
        """Remove *stored_filename* from the books directory.

        Returns True if the file was removed, False if it was not present.
        """
        path = self._books_dir / stored_filename
        if path.exists():
            path.unlink()
            return True
        return False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _unique_filename(self, name: str) -> str:
        """Return a filename that does not clash with an existing file."""
        candidate = Path(name)
        stem, suffix = candidate.stem, candidate.suffix
        dest = self._books_dir / name
        counter = 2
        while dest.exists():
            new_name = f"{stem}_{counter}{suffix}"
            dest = self._books_dir / new_name
            counter += 1
        return dest.name
