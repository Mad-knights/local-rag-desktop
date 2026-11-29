"""Background Qt worker thread for non-blocking vector indexing."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from app.vectorstore.index_manager import VectorIndexManager


class IndexingWorker(QThread):
    """Runs vector indexing or rebuilding in a background thread."""

    progress = Signal(int, int)        # (current_step, total_steps)
    finished_indexing = Signal(int)    # (total_vectors_indexed)
    failed_indexing = Signal(str)      # (error_message)

    def __init__(
        self,
        manager: VectorIndexManager,
        book_id: int | None = None,  # None means index/rebuild all
        rebuild: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager
        self._book_id = book_id
        self._rebuild = rebuild
        self._cancelled = False

    def request_cancel(self) -> None:
        """Signal the worker to halt gracefully."""
        self._cancelled = True

    def run(self) -> None:
        try:
            if self._rebuild:
                count = self._manager.rebuild_index(
                    progress_callback=self._on_progress,
                    cancel_check=lambda: self._cancelled,
                )
            elif self._book_id is not None:
                count = self._manager.index_book(
                    book_id=self._book_id,
                    progress_callback=self._on_progress,
                    cancel_check=lambda: self._cancelled,
                )
            else:
                count = self._manager.index_all_books(
                    progress_callback=self._on_progress,
                    cancel_check=lambda: self._cancelled,
                )

            if not self._cancelled:
                self.finished_indexing.emit(count)
        except Exception as exc:
            self.failed_indexing.emit(
                f"Unexpected error during vector indexing: {exc}"
            )

    def _on_progress(self, current: int, total: int) -> None:
        if not self._cancelled:
            self.progress.emit(current, total)
