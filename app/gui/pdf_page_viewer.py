"""Dedicated PySide6 PDF Source Page Viewer dialog for visual reference verification."""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.rag.source_reference import to_display_page_number, to_internal_page_index

_MIN_ZOOM = 0.4
_MAX_ZOOM = 3.0
_ZOOM_STEP = 0.2


class PdfPageViewerDialog(QDialog):
    """Modal or standalone viewer displaying exact original PDF source pages for RAG answers."""

    page_changed = Signal(int)  # emits (1-based display page number)

    def __init__(
        self,
        pdf_path: str | Path | None = None,
        page_number: int = 1,
        book_title: str = "",
        chunk_text: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.pdf_path: Path | None = Path(pdf_path) if pdf_path else None
        self.book_title = book_title or (self.pdf_path.stem if self.pdf_path else "PDF Document")
        self.chunk_text = chunk_text.strip() if chunk_text else ""

        self._doc: fitz.Document | None = None
        self._total_pages: int = 0
        self._current_page: int = max(1, page_number)  # 1-based display number
        self._zoom: float = 1.0
        self._page_cache: dict[int, QPixmap] = {}
        self._error_message: str | None = None

        self._setup_ui()
        self._load_document()

    def _setup_ui(self) -> None:
        self.setWindowTitle(f"{self.book_title} — Page {self._current_page}")
        self.resize(960, 840)
        self.setMinimumSize(640, 500)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #0d1117;
                color: #c9d1d9;
            }
            QFrame#ViewerToolbar {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 6px;
            }
            QPushButton {
                background-color: #21262d;
                color: #c9d1d9;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 4px 10px;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #30363d;
                color: #58a6ff;
            }
            QPushButton:disabled {
                background-color: #161b22;
                color: #484f58;
                border-color: #21262d;
            }
            QSpinBox {
                background-color: #0d1117;
                color: #c9d1d9;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 3px 6px;
                font-size: 12px;
            }
            QScrollArea {
                background-color: #0d1117;
                border: 1px solid #21262d;
                border-radius: 6px;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        # 1. Top Title & Source Excerpt Banner
        if self.chunk_text:
            excerpt_frame = QFrame(self)
            excerpt_frame.setStyleSheet(
                "background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 6px;"
            )
            excerpt_layout = QVBoxLayout(excerpt_frame)
            excerpt_layout.setContentsMargins(8, 4, 8, 4)
            excerpt_layout.setSpacing(2)

            header_label = QLabel(f"📖 <b>Source Reference Context:</b> {self.book_title}", excerpt_frame)
            header_label.setStyleSheet("color: #58a6ff; font-size: 11px;")
            excerpt_layout.addWidget(header_label)

            snippet_text = self.chunk_text if len(self.chunk_text) <= 280 else self.chunk_text[:280] + "..."
            snippet_label = QLabel(f'"{snippet_text}"', excerpt_frame)
            snippet_label.setWordWrap(True)
            snippet_label.setStyleSheet("color: #8b949e; font-size: 11px; font-style: italic;")
            excerpt_layout.addWidget(snippet_label)

            layout.addWidget(excerpt_frame)

        # 2. Main Navigation & Zoom Toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("ViewerToolbar")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(10, 6, 10, 6)
        tb_layout.setSpacing(8)

        # Navigation
        self.prev_btn = QPushButton("◀ Previous", toolbar)
        self.prev_btn.setToolTip("Go to previous page (Left Arrow)")
        self.prev_btn.clicked.connect(self.previous_page)
        tb_layout.addWidget(self.prev_btn)

        self.page_spin = QSpinBox(toolbar)
        self.page_spin.setRange(1, 1)
        self.page_spin.setValue(self._current_page)
        self.page_spin.valueChanged.connect(self._on_spin_changed)
        tb_layout.addWidget(self.page_spin)

        self.page_count_label = QLabel("/ 0", toolbar)
        self.page_count_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        tb_layout.addWidget(self.page_count_label)

        self.next_btn = QPushButton("Next ▶", toolbar)
        self.next_btn.setToolTip("Go to next page (Right Arrow)")
        self.next_btn.clicked.connect(self.next_page)
        tb_layout.addWidget(self.next_btn)

        tb_layout.addSpacing(12)

        # Zoom Controls
        self.zoom_out_btn = QPushButton("−", toolbar)
        self.zoom_out_btn.setToolTip("Zoom Out")
        self.zoom_out_btn.setFixedWidth(30)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        tb_layout.addWidget(self.zoom_out_btn)

        self.zoom_label = QLabel("100%", toolbar)
        self.zoom_label.setMinimumWidth(44)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setStyleSheet("color: #c9d1d9; font-size: 11px; font-family: monospace;")
        tb_layout.addWidget(self.zoom_label)

        self.zoom_in_btn = QPushButton("+", toolbar)
        self.zoom_in_btn.setToolTip("Zoom In")
        self.zoom_in_btn.setFixedWidth(30)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        tb_layout.addWidget(self.zoom_in_btn)

        self.fit_width_btn = QPushButton("Fit Width", toolbar)
        self.fit_width_btn.clicked.connect(self.fit_width)
        tb_layout.addWidget(self.fit_width_btn)

        self.fit_page_btn = QPushButton("Fit Page", toolbar)
        self.fit_page_btn.clicked.connect(self.fit_page)
        tb_layout.addWidget(self.fit_page_btn)

        self.reset_zoom_btn = QPushButton("100%", toolbar)
        self.reset_zoom_btn.clicked.connect(self.reset_zoom)
        tb_layout.addWidget(self.reset_zoom_btn)

        tb_layout.addStretch(1)

        self.close_btn = QPushButton("Close", toolbar)
        self.close_btn.clicked.connect(self.accept)
        tb_layout.addWidget(self.close_btn)

        layout.addWidget(toolbar)

        # 3. Scrollable Page Display Area
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.page_image_label = QLabel(self.scroll_area)
        self.page_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_image_label.setText("Loading PDF page...")
        self.scroll_area.setWidget(self.page_image_label)

        layout.addWidget(self.scroll_area, stretch=1)

    def _load_document(self) -> None:
        """Open the PDF document safely using PyMuPDF and navigate to target page."""
        if not self.pdf_path:
            self._show_error("No PDF path provided for this source reference.")
            return

        if not self.pdf_path.is_file():
            self._show_error(
                f"Unable to open this PDF page.\n\n"
                f"The original PDF file is unavailable, moved, or deleted:\n{self.pdf_path}"
            )
            return

        try:
            self._doc = fitz.open(str(self.pdf_path))
            self._total_pages = len(self._doc)

            if self._total_pages <= 0:
                self._show_error(f"The PDF file '{self.pdf_path.name}' contains no pages.")
                return

            self.page_spin.blockSignals(True)
            self.page_spin.setRange(1, self._total_pages)
            # Clamp requested page within valid page range
            self._current_page = max(1, min(self._current_page, self._total_pages))
            self.page_spin.setValue(self._current_page)
            self.page_spin.blockSignals(False)

            self.page_count_label.setText(f"/ {self._total_pages}")
            self.setWindowTitle(f"{self.book_title} — Page {self._current_page} of {self._total_pages}")

            self._render_current_page()
            self._update_navigation_controls()

        except Exception as exc:
            self._show_error(
                f"Unable to open this PDF page.\n\n"
                f"Failed to parse PDF document '{self.pdf_path.name}':\n{exc}"
            )

    def _show_error(self, message: str) -> None:
        """Display a safe in-dialog error message without crashing."""
        self._error_message = message
        self.page_image_label.setPixmap(QPixmap())
        self.page_image_label.setText(f"<div style='color: #f85149; text-align: center; padding: 20px;'>{message.replace(chr(10), '<br>')}</div>")
        self.prev_btn.setEnabled(False)
        self.next_btn.setEnabled(False)
        self.page_spin.setEnabled(False)
        self.zoom_in_btn.setEnabled(False)
        self.zoom_out_btn.setEnabled(False)
        self.fit_width_btn.setEnabled(False)
        self.fit_page_btn.setEnabled(False)
        self.reset_zoom_btn.setEnabled(False)

    def _render_current_page(self) -> None:
        """Render the 1-based display page number using its 0-based internal index."""
        if self._doc is None or self._total_pages <= 0:
            return

        # Check in-memory pixmap cache for current page and zoom
        cache_key = (self._current_page, round(self._zoom, 2))
        if cache_key in self._page_cache:
            self.page_image_label.setPixmap(self._page_cache[cache_key])
            return

        try:
            # 0-based internal index conversion
            internal_index = to_internal_page_index(self._current_page)
            page = self._doc.load_page(internal_index)

            dpr = max(1.0, self.devicePixelRatioF())
            scale = self._zoom * dpr
            matrix = fitz.Matrix(scale, scale)

            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image = QImage(
                pix.samples,
                pix.width,
                pix.height,
                pix.stride,
                QImage.Format.Format_RGB888,
            ).copy()

            qpixmap = QPixmap.fromImage(image)
            qpixmap.setDevicePixelRatio(dpr)

            # Limit cache size to 4 pages (LRU eviction) to conserve memory
            if len(self._page_cache) >= 4:
                self._page_cache.pop(next(iter(self._page_cache)))

            self._page_cache[cache_key] = qpixmap
            self.page_image_label.setPixmap(qpixmap)

        except Exception as exc:
            self.page_image_label.setText(f"Error rendering page {self._current_page}: {exc}")

    def go_to_page(self, page_number: int) -> None:
        """Navigate to a 1-based display page number."""
        if self._total_pages <= 0:
            return
        clamped = max(1, min(page_number, self._total_pages))
        if clamped == self._current_page:
            return

        self._current_page = clamped
        self.page_spin.blockSignals(True)
        self.page_spin.setValue(self._current_page)
        self.page_spin.blockSignals(False)

        self.setWindowTitle(f"{self.book_title} — Page {self._current_page} of {self._total_pages}")
        self._render_current_page()
        self._update_navigation_controls()
        self.page_changed.emit(self._current_page)

    def previous_page(self) -> None:
        """Go to previous page."""
        if self._current_page > 1:
            self.go_to_page(self._current_page - 1)

    def next_page(self) -> None:
        """Go to next page."""
        if self._current_page < self._total_pages:
            self.go_to_page(self._current_page + 1)

    def _on_spin_changed(self, val: int) -> None:
        self.go_to_page(val)

    def set_zoom(self, zoom_factor: float) -> None:
        """Set zoom scale level and re-render."""
        clamped = max(_MIN_ZOOM, min(zoom_factor, _MAX_ZOOM))
        if abs(clamped - self._zoom) < 0.01:
            return
        self._zoom = clamped
        self.zoom_label.setText(f"{int(self._zoom * 100)}%")
        self._page_cache.clear()
        self._render_current_page()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom + _ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom - _ZOOM_STEP)

    def reset_zoom(self) -> None:
        self.set_zoom(1.0)

    def fit_width(self) -> None:
        """Adjust zoom so page width fits within scroll area viewport."""
        if self._doc is None or self._total_pages <= 0:
            return
        try:
            page = self._doc.load_page(to_internal_page_index(self._current_page))
            viewport_w = self.scroll_area.viewport().width() - 24
            if page.rect.width > 0 and viewport_w > 50:
                target_zoom = viewport_w / page.rect.width
                self.set_zoom(target_zoom)
        except Exception:
            pass

    def fit_page(self) -> None:
        """Adjust zoom so entire page fits inside the viewport."""
        if self._doc is None or self._total_pages <= 0:
            return
        try:
            page = self._doc.load_page(to_internal_page_index(self._current_page))
            viewport_w = self.scroll_area.viewport().width() - 24
            viewport_h = self.scroll_area.viewport().height() - 24
            if page.rect.width > 0 and page.rect.height > 0:
                zoom_w = viewport_w / page.rect.width
                zoom_h = viewport_h / page.rect.height
                self.set_zoom(min(zoom_w, zoom_h))
        except Exception:
            pass

    def _update_navigation_controls(self) -> None:
        """Enable or disable previous/next buttons according to current position."""
        has_doc = self._doc is not None and self._total_pages > 0
        self.prev_btn.setEnabled(has_doc and self._current_page > 1)
        self.next_btn.setEnabled(has_doc and self._current_page < self._total_pages)

    def keyPressEvent(self, event) -> None:
        """Support keyboard navigation (Left/Right arrow keys)."""
        key = event.key()
        if key == Qt.Key.Key_Left:
            self.previous_page()
            event.accept()
        elif key == Qt.Key.Key_Right:
            self.next_page()
            event.accept()
        elif key == Qt.Key.Key_Escape:
            self.accept()
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        """Safely release PyMuPDF document handle on close."""
        if self._doc is not None:
            try:
                self._doc.close()
            except Exception:
                pass
            self._doc = None
        super().closeEvent(event)

    @property
    def current_page(self) -> int:
        """Current 1-based display page number."""
        return self._current_page

    @property
    def total_pages(self) -> int:
        """Total page count of the opened PDF."""
        return self._total_pages
