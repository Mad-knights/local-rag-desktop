"""Background Qt worker thread for non-blocking document text chunking."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QThread, Signal

from app.database.models import BookChunk, BookPage
from app.pdf.chunker import ChunkConfig, TextChunker


class ChunkingWorker(QThread):
    """Runs :class:`TextChunker` on a background thread for one book."""

    progress = Signal(int, int, int)       # (book_id, current_step, total_steps)
    finished_book = Signal(int, list)      # (book_id, list[BookChunk])
    failed_book = Signal(int, str)         # (book_id, error_message)

    def __init__(
        self,
        book_id: int,
        pages: Sequence[BookPage],
        config: ChunkConfig | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._book_id = book_id
        self._pages = list(pages)
        self._config = config or ChunkConfig()
        self._cancelled = False

    @property
    def book_id(self) -> int:
        return self._book_id

    def request_cancel(self) -> None:
        """Signal the worker to stop cleanly."""
        self._cancelled = True

    def run(self) -> None:
        try:
            chunker = TextChunker(config=self._config)
            chunks: list[BookChunk] = chunker.chunk_pages(
                book_id=self._book_id,
                pages=self._pages,
                progress_callback=self._on_progress,
            )
            if not self._cancelled:
                self.finished_book.emit(self._book_id, chunks)
        except Exception as exc:
            self.failed_book.emit(
                self._book_id,
                f"Unexpected error during text chunking: {exc}",
            )

    def _on_progress(self, current_step: int, total_steps: int) -> None:
        if not self._cancelled:
            self.progress.emit(self._book_id, current_step, total_steps)
