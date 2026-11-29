"""Background Qt worker thread for non-blocking local embedding generation."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QThread, Signal

from app.database.models import BookChunk, ChunkEmbedding
from app.pdf.embedding_manager import EmbeddingModelConfig, LocalEmbeddingManager


class EmbeddingWorker(QThread):
    """Runs :class:`LocalEmbeddingManager` in a background thread for one book's chunks."""

    progress = Signal(int, int, int)       # (book_id, processed_count, total_count)
    finished_book = Signal(int, list)      # (book_id, list[ChunkEmbedding])
    failed_book = Signal(int, str)         # (book_id, error_message)

    def __init__(
        self,
        book_id: int,
        chunks: Sequence[BookChunk],
        embedding_manager: LocalEmbeddingManager,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._book_id = book_id
        self._chunks = list(chunks)
        self._manager = embedding_manager
        self._cancelled = False

    @property
    def book_id(self) -> int:
        return self._book_id

    def request_cancel(self) -> None:
        """Signal the worker to halt gracefully after the current batch."""
        self._cancelled = True

    def run(self) -> None:
        try:
            embeddings: list[ChunkEmbedding] = self._manager.embed_chunks(
                chunks=self._chunks,
                progress_callback=self._on_progress,
                cancel_check=lambda: self._cancelled,
            )
            if not self._cancelled:
                self.finished_book.emit(self._book_id, embeddings)
        except Exception as exc:
            self.failed_book.emit(
                self._book_id,
                f"Unexpected error during embedding generation: {exc}",
            )

    def _on_progress(self, processed: int, total: int) -> None:
        if not self._cancelled:
            self.progress.emit(self._book_id, processed, total)
