"""Integrated PDF page viewer, extracted-text inspector, and chunk inspector widget."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.database.models import BookChunk, BookPage

_MIN_ZOOM = 0.5
_MAX_ZOOM = 3.0
_ZOOM_STEP = 0.2


class PdfViewerWidget(QWidget):
    """Renders PDF pages visually via PyMuPDF, displays extracted text, and previews chunks."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._doc: fitz.Document | None = None
        self._pdf_path: Path | None = None
        self._current_page: int = 1
        self._total_pages: int = 0
        self._zoom: float = 1.0
        self._extracted_pages: dict[int, BookPage] = {}
        self._chunks: list[BookChunk] = []

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("ViewerToolbar")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(8, 6, 8, 6)
        tb_layout.setSpacing(8)

        self.prev_button = QPushButton("◀ Prev", toolbar)
        self.prev_button.clicked.connect(self.previous_page)
        tb_layout.addWidget(self.prev_button)

        self.page_spinbox = QSpinBox(toolbar)
        self.page_spinbox.setMinimum(1)
        self.page_spinbox.setMaximum(1)
        self.page_spinbox.valueChanged.connect(self._on_spinbox_changed)
        tb_layout.addWidget(self.page_spinbox)

        self.page_total_label = QLabel("/ 0", toolbar)
        tb_layout.addWidget(self.page_total_label)

        self.next_button = QPushButton("Next ▶", toolbar)
        self.next_button.clicked.connect(self.next_page)
        tb_layout.addWidget(self.next_button)

        tb_layout.addStretch(1)

        self.zoom_out_button = QPushButton("−", toolbar)
        self.zoom_out_button.setFixedWidth(30)
        self.zoom_out_button.setToolTip("Zoom out")
        self.zoom_out_button.clicked.connect(self.zoom_out)
        tb_layout.addWidget(self.zoom_out_button)

        self.zoom_label = QLabel("100%", toolbar)
        self.zoom_label.setMinimumWidth(46)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tb_layout.addWidget(self.zoom_label)

        self.zoom_in_button = QPushButton("+", toolbar)
        self.zoom_in_button.setFixedWidth(30)
        self.zoom_in_button.setToolTip("Zoom in")
        self.zoom_in_button.clicked.connect(self.zoom_in)
        tb_layout.addWidget(self.zoom_in_button)

        self.reset_zoom_button = QPushButton("100%", toolbar)
        self.reset_zoom_button.setToolTip("Reset zoom to 100%")
        self.reset_zoom_button.clicked.connect(self.reset_zoom)
        tb_layout.addWidget(self.reset_zoom_button)

        layout.addWidget(toolbar)

        # Tabs: Visual PDF Reader + Extracted Text + Text Chunks
        self.tabs = QTabWidget(self)

        self.scroll_area = QScrollArea(self.tabs)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.page_image_label = QLabel(self.scroll_area)
        self.page_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setWidget(self.page_image_label)
        self.tabs.addTab(self.scroll_area, "PDF Reader")

        self.extracted_text_view = QPlainTextEdit(self.tabs)
        self.extracted_text_view.setReadOnly(True)
        self.extracted_text_view.setPlaceholderText(
            "Extracted text for the current page will appear here."
        )
        self.tabs.addTab(self.extracted_text_view, "Extracted Text")

        self.chunks_view = QPlainTextEdit(self.tabs)
        self.chunks_view.setReadOnly(True)
        self.chunks_view.setPlaceholderText(
            "Text chunks will appear here after chunking is run."
        )
        self.tabs.addTab(self.chunks_view, "Text Chunks")

        layout.addWidget(self.tabs, stretch=1)
        self._update_controls()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_page(self) -> int:
        return self._current_page

    @property
    def total_pages(self) -> int:
        return self._total_pages

    @property
    def zoom(self) -> float:
        return self._zoom

    def load_book(
        self,
        pdf_path: Path,
        extracted_pages: list[BookPage] | None = None,
        chunks: list[BookChunk] | None = None,
    ) -> None:
        """Open *pdf_path* for viewing and display page 1."""
        self.clear()
        self._pdf_path = pdf_path
        self._doc = fitz.open(str(pdf_path))
        self._total_pages = self._doc.page_count
        self._current_page = 1 if self._total_pages > 0 else 0
        self._zoom = 1.0
        self.set_extracted_pages(extracted_pages or [])
        self.set_chunks(chunks or [])

        self.page_spinbox.blockSignals(True)
        self.page_spinbox.setMinimum(1 if self._total_pages > 0 else 0)
        self.page_spinbox.setMaximum(max(1, self._total_pages))
        self.page_spinbox.setValue(self._current_page)
        self.page_spinbox.blockSignals(False)

        self._render_current_page()
        self._update_controls()

    def set_extracted_pages(self, pages: list[BookPage]) -> None:
        """Update cached extracted text pages and refresh the text tab."""
        self._extracted_pages = {page.page_number: page for page in pages}
        self._refresh_extracted_text()

    def set_chunks(self, chunks: list[BookChunk]) -> None:
        """Update cached text chunks and refresh the chunks tab."""
        self._chunks = list(chunks)
        self._refresh_chunks_view()

    def go_to_page(self, page_number: int) -> None:
        """Jump to a 1-based *page_number* (clamped to valid range)."""
        if self._doc is None or self._total_pages <= 0:
            return
        clamped = max(1, min(page_number, self._total_pages))
        self._current_page = clamped
        self.page_spinbox.blockSignals(True)
        self.page_spinbox.setValue(clamped)
        self.page_spinbox.blockSignals(False)
        self._render_current_page()
        self._update_controls()

    def next_page(self) -> None:
        if self._current_page < self._total_pages:
            self.go_to_page(self._current_page + 1)

    def previous_page(self) -> None:
        if self._current_page > 1:
            self.go_to_page(self._current_page - 1)

    def zoom_in(self) -> None:
        self._set_zoom(self._zoom + _ZOOM_STEP)

    def zoom_out(self) -> None:
        self._set_zoom(self._zoom - _ZOOM_STEP)

    def reset_zoom(self) -> None:
        self._set_zoom(1.0)

    def clear(self) -> None:
        """Close any open document and reset the viewer state."""
        if self._doc is not None:
            self._doc.close()
            self._doc = None
        self._pdf_path = None
        self._current_page = 1
        self._total_pages = 0
        self._extracted_pages.clear()
        self._chunks.clear()
        self.page_image_label.clear()
        self.extracted_text_view.clear()
        self.chunks_view.clear()
        self._update_controls()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_zoom(self, new_zoom: float) -> None:
        clamped = round(max(_MIN_ZOOM, min(new_zoom, _MAX_ZOOM)), 2)
        if clamped == self._zoom:
            return
        self._zoom = clamped
        self._render_current_page()
        self._update_controls()

    def _on_spinbox_changed(self, value: int) -> None:
        self.go_to_page(value)

    def _render_current_page(self) -> None:
        if self._doc is None or self._total_pages <= 0 or self._current_page <= 0:
            self.page_image_label.setText("No pages to display.")
            self._refresh_extracted_text()
            return

        page = self._doc.load_page(self._current_page - 1)
        dpr = max(1.0, self.devicePixelRatioF())
        scale = self._zoom * dpr
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)

        image = QImage(
            pix.samples,
            pix.width,
            pix.height,
            pix.stride,
            QImage.Format.Format_RGB888,
        ).copy()
        qpixmap = QPixmap.fromImage(image)
        qpixmap.setDevicePixelRatio(dpr)
        self.page_image_label.setPixmap(qpixmap)
        self._refresh_extracted_text()

    def _refresh_extracted_text(self) -> None:
        if self._total_pages <= 0 or self._current_page <= 0:
            self.extracted_text_view.clear()
            return

        page_record = self._extracted_pages.get(self._current_page)
        if page_record is None:
            self.extracted_text_view.setPlainText(
                "[Text extraction not yet completed for this book.]"
            )
        elif not page_record.text_content:
            self.extracted_text_view.setPlainText(
                f"[Page {self._current_page} contains no extractable text.]"
            )
        else:
            self.extracted_text_view.setPlainText(page_record.text_content)

    def _refresh_chunks_view(self) -> None:
        if not self._chunks:
            self.chunks_view.setPlainText("[No text chunks generated yet for this book.]")
            return

        lines: list[str] = [f"=== Total Chunks: {len(self._chunks)} ===\n"]
        for c in self._chunks:
            page_info = (
                f"Page {c.start_page}"
                if c.start_page == c.end_page
                else f"Pages {c.start_page}–{c.end_page}"
            )
            lines.append(f"--- Chunk #{c.chunk_index} ({page_info} | {c.token_count} tokens) ---")
            lines.append(c.chunk_text)
            lines.append("")

        self.chunks_view.setPlainText("\n".join(lines))

    def _update_controls(self) -> None:
        has_doc = self._doc is not None and self._total_pages > 0
        self.prev_button.setEnabled(has_doc and self._current_page > 1)
        self.next_button.setEnabled(has_doc and self._current_page < self._total_pages)
        self.page_spinbox.setEnabled(has_doc)
        self.zoom_out_button.setEnabled(has_doc and self._zoom > _MIN_ZOOM)
        self.zoom_in_button.setEnabled(has_doc and self._zoom < _MAX_ZOOM)
        self.reset_zoom_button.setEnabled(has_doc and self._zoom != 1.0)
        self.page_total_label.setText(f"/ {self._total_pages}")
        self.zoom_label.setText(f"{int(round(self._zoom * 100))}%")
