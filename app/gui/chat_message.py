"""Chat message widget displaying user queries, assistant responses, citations, and expandable source excerpts."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.rag.citation_manager import Citation
from app.vectorstore.vector_config import SearchResult


class CitationPillButton(QPushButton):
    """Clickable pill button representing a verified page citation."""

    citation_clicked = Signal(int, int)  # (book_id, page_number)

    def __init__(self, citation: Citation, parent=None) -> None:
        super().__init__(citation.label, parent)
        self.citation = citation
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            f"Open '{citation.book_title}' and navigate to page {citation.start_page} (Similarity: {citation.similarity_score:.2f})"
        )
        self.setStyleSheet(
            """
            QPushButton {
                background-color: #2b3a4a;
                color: #58a6ff;
                border: 1px solid #388bfd;
                border-radius: 12px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #388bfd;
                color: #ffffff;
            }
            """
        )
        self.clicked.connect(self._on_clicked)

    def _on_clicked(self) -> None:
        self.citation_clicked.emit(self.citation.book_id, self.citation.start_page)


class ExcerptCardWidget(QFrame):
    """Card displaying a single retrieved context chunk with metadata, View Page, and jump buttons."""

    jump_requested = Signal(int, int)  # (book_id, page_number)
    view_page_requested = Signal(int, int, str, str, str)  # (book_id, page_number, pdf_path, book_title, chunk_text)

    def __init__(self, result: SearchResult, index: int, parent=None) -> None:
        super().__init__(parent)
        self.result = result
        self.index = index
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setStyleSheet(
            """
            ExcerptCardWidget {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 6px;
                margin-top: 4px;
            }
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        header_layout = QHBoxLayout()
        page_str = (
            f"Page {self.result.start_page}"
            if self.result.start_page == self.result.end_page
            else f"Pages {self.result.start_page}–{self.result.end_page}"
        )
        title_label = QLabel(
            f"<b>[S{self.index}] {self.result.book_title}</b> ({page_str})",
            self,
        )
        title_label.setStyleSheet("color: #58a6ff; font-size: 11px;")
        header_layout.addWidget(title_label)

        method = getattr(self.result, "retrieval_method", "dense").upper()
        badge = QLabel(f"[{method}] {self.result.similarity_score:.3f}", self)
        badge.setStyleSheet("color: #8b949e; font-size: 10px; font-family: monospace;")
        header_layout.addWidget(badge)
        header_layout.addStretch(1)

        # Primary View Page button (opens PDF Source Page Viewer)
        self.view_page_btn = QPushButton("View Page", self)
        self.view_page_btn.setFixedHeight(22)
        self.view_page_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #1f6feb;
                color: #ffffff;
                border: 1px solid #388bfd;
                border-radius: 4px;
                padding: 1px 10px;
                font-size: 10px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #388bfd;
            }
            """
        )
        self.view_page_btn.clicked.connect(self._on_view_page_clicked)
        header_layout.addWidget(self.view_page_btn)

        # Jump in main workspace viewer
        self.jump_btn = QPushButton("Jump in App", self)
        self.jump_btn.setFixedHeight(22)
        self.jump_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #21262d;
                color: #c9d1d9;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 1px 8px;
                font-size: 10px;
            }
            QPushButton:hover {
                background-color: #30363d;
                color: #ffffff;
            }
            """
        )
        self.jump_btn.clicked.connect(lambda: self.jump_requested.emit(self.result.book_id, self.result.start_page))
        header_layout.addWidget(self.jump_btn)
        layout.addLayout(header_layout)

        # Snippet text
        snippet = QLabel(self.result.original_chunk_text.strip(), self)
        snippet.setWordWrap(True)
        snippet.setStyleSheet("color: #8b949e; font-size: 11px; line-height: 1.3;")
        layout.addWidget(snippet)

    def _on_view_page_clicked(self) -> None:
        self.view_page_requested.emit(
            self.result.book_id,
            self.result.start_page,
            getattr(self.result, "pdf_path", ""),
            self.result.book_title,
            self.result.original_chunk_text,
        )


class ChatMessageWidget(QFrame):
    """Visual bubble representing a single user or assistant chat message."""

    citation_activated = Signal(int, int)  # (book_id, page_number)
    view_page_requested = Signal(int, int, str, str, str)  # (book_id, page_number, pdf_path, book_title, chunk_text)

    def __init__(
        self,
        role: str,
        content: str = "",
        citations: Sequence[Citation] | None = None,
        excerpts: Sequence[SearchResult] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self._content = content
        self._citations: list[Citation] = list(citations) if citations else []
        self._excerpts: list[SearchResult] = list(excerpts) if excerpts else []

        self.setObjectName("UserMessage" if role == "user" else "AssistantMessage")
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        # Header with role title
        header_layout = QHBoxLayout()
        role_label = QLabel("You" if self.role == "user" else "AI Assistant", self)
        role_label.setStyleSheet(
            "font-weight: 600; font-size: 12px; color: "
            + ("#58a6ff;" if self.role == "user" else "#3fb950;")
        )
        header_layout.addWidget(role_label)
        header_layout.addStretch(1)
        layout.addLayout(header_layout)

        # Message body display
        self.content_display = QTextEdit(self)
        self.content_display.setReadOnly(True)
        self.content_display.setFrameShape(QFrame.Shape.NoFrame)
        self.content_display.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content_display.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content_display.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.content_display.setStyleSheet("background: transparent; color: #c9d1d9; font-size: 13px; line-height: 1.4;")
        self.content_display.setMarkdown(self._content)
        self._adjust_height()
        layout.addWidget(self.content_display)

        # Citations row (for assistant responses)
        self.citations_container = QWidget(self)
        self.citations_layout = QHBoxLayout(self.citations_container)
        self.citations_layout.setContentsMargins(0, 4, 0, 0)
        self.citations_layout.setSpacing(6)
        layout.addWidget(self.citations_container)

        self._render_citations()

        # Expandable source excerpts section
        self.excerpts_toggle_btn = QPushButton("▶ Show Source Excerpts", self)
        self.excerpts_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.excerpts_toggle_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #8b949e; font-size: 11px; text-align: left; padding: 2px 0; } "
            "QPushButton:hover { color: #58a6ff; }"
        )
        self.excerpts_toggle_btn.setVisible(False)
        self.excerpts_toggle_btn.clicked.connect(self._toggle_excerpts)
        layout.addWidget(self.excerpts_toggle_btn)

        self.excerpts_container = QWidget(self)
        self.excerpts_layout = QVBoxLayout(self.excerpts_container)
        self.excerpts_layout.setContentsMargins(0, 4, 0, 4)
        self.excerpts_layout.setSpacing(6)
        self.excerpts_container.setVisible(False)
        layout.addWidget(self.excerpts_container)

        if self._excerpts:
            self.set_excerpts(self._excerpts)

        # Bubble border and background
        bg_color = "#161b22" if self.role == "user" else "#1f242c"
        border_color = "#30363d"
        self.setStyleSheet(
            f"""
            ChatMessageWidget {{
                background-color: {bg_color};
                border: 1px solid {border_color};
                border-radius: 8px;
                margin-bottom: 8px;
            }}
            """
        )

    def _adjust_height(self) -> None:
        doc = self.content_display.document()
        # Force document text layout calculation based on current viewport width
        doc.setTextWidth(max(100.0, float(self.content_display.viewport().width() or 400.0)))
        height = int(doc.size().height()) + 16
        self.content_display.setFixedHeight(max(height, 32))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._adjust_height()

    def update_text(self, text: str) -> None:
        """Progressively update the displayed message during streaming."""
        self._content = text
        self.content_display.setMarkdown(text)
        self._adjust_height()

    def set_citations(self, citations: Sequence[Citation]) -> None:
        """Update and display the list of clickable citation pills."""
        self._citations = list(citations)
        self._render_citations()

    def set_excerpts(self, excerpts: Sequence[SearchResult]) -> None:
        """Update and display the list of expandable source excerpts."""
        self._excerpts = list(excerpts)
        while self.excerpts_layout.count() > 0:
            item = self.excerpts_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self._excerpts or self.role != "assistant":
            self.excerpts_toggle_btn.setVisible(False)
            self.excerpts_container.setVisible(False)
            return

        self.excerpts_toggle_btn.setText(f"▶ Show Source Excerpts ({len(self._excerpts)})")
        self.excerpts_toggle_btn.setVisible(True)

        for idx, res in enumerate(self._excerpts, start=1):
            card = ExcerptCardWidget(res, index=idx, parent=self.excerpts_container)
            card.jump_requested.connect(self.citation_activated)
            card.view_page_requested.connect(self.view_page_requested)
            self.excerpts_layout.addWidget(card)

    def _toggle_excerpts(self) -> None:
        is_visible = self.excerpts_container.isVisible()
        self.excerpts_container.setVisible(not is_visible)
        count = len(self._excerpts)
        if not is_visible:
            self.excerpts_toggle_btn.setText(f"▼ Hide Source Excerpts ({count})")
        else:
            self.excerpts_toggle_btn.setText(f"▶ Show Source Excerpts ({count})")

    def _render_citations(self) -> None:
        # Clear existing
        while self.citations_layout.count() > 0:
            item = self.citations_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        if not self._citations:
            self.citations_container.setVisible(False)
            return

        self.citations_container.setVisible(True)
        sources_label = QLabel("Sources:", self.citations_container)
        sources_label.setStyleSheet("color: #8b949e; font-size: 11px; font-weight: 500;")
        self.citations_layout.addWidget(sources_label)

        for cit in self._citations:
            pill = CitationPillButton(cit, self.citations_container)
            pill.citation_clicked.connect(self.citation_activated)
            self.citations_layout.addWidget(pill)

        self.citations_layout.addStretch(1)
