"""Background Qt worker thread for non-blocking PDF text extraction."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Signal

from app.pdf.extractor import (
    ExtractedPage,
    PdfExtractionCancelled,
    PdfExtractionError,
    PdfTextExtractor,
)


class PdfExtractionWorker(QThread):
    """Runs :class:`PdfTextExtractor` on a background thread for one book."""

    progress = Signal(int, int, int)       # (book_id, current_page, total_pages)
    finished_book = Signal(int, list)      # (book_id, list[ExtractedPage])
    failed_book = Signal(int, str)         # (book_id, error_message)

    def __init__(
        self,
        book_id: int,
        pdf_path: Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._book_id = book_id
        self._pdf_path = pdf_path
        self._cancelled = False

    @property
    def book_id(self) -> int:
        return self._book_id

    def request_cancel(self) -> None:
        """Signal the worker to stop cleanly after the current page."""
        self._cancelled = True

    def run(self) -> None:
        try:
            pages: list[ExtractedPage] = PdfTextExtractor.extract_pages(
                self._pdf_path,
                progress_callback=self._on_progress,
                cancel_check=lambda: self._cancelled,
            )
            if not self._cancelled:
                self.finished_book.emit(self._book_id, pages)
        except PdfExtractionCancelled:
            return
        except PdfExtractionError as exc:
            self.failed_book.emit(self._book_id, str(exc))
        except Exception as exc:
            self.failed_book.emit(
                self._book_id,
                f"Unexpected error during PDF extraction: {exc}",
            )

    def _on_progress(self, current_page: int, total_pages: int) -> None:
        self.progress.emit(self._book_id, current_page, total_pages)
