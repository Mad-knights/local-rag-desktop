"""Dialog for generating and viewing AI-powered, document-grounded summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.ai.learning_models import SummaryResult
from app.ai.learning_service import LearningFeatureService
from app.gui.pdf_page_viewer import PdfPageViewerDialog
from app.rag.source_reference import SourceReference


class _SummaryWorker(QThread):
    finished_summary = Signal(SummaryResult)
    failed_summary = Signal(str)

    def __init__(
        self,
        service: LearningFeatureService,
        query: str,
        book_ids: list[int] | None,
        summary_type: str,
        summary_length: str,
        conversation_id: int | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.query = query
        self.book_ids = book_ids
        self.summary_type = summary_type
        self.summary_length = summary_length
        self.conversation_id = conversation_id

    def run(self) -> None:
        try:
            res = self.service.generate_summary(
                query=self.query,
                book_ids=self.book_ids,
                summary_type=self.summary_type,
                summary_length=self.summary_length,
                conversation_id=self.conversation_id,
            )
            self.finished_summary.emit(res)
        except Exception as exc:
            self.failed_summary.emit(str(exc))


class SummaryDialog(QDialog):
    """Modal dialog allowing users to generate and review grounded summaries."""

    def __init__(
        self,
        learning_service: LearningFeatureService,
        default_topic: str = "",
        book_ids: list[int] | None = None,
        conversation_id: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.learning_service = learning_service
        self.default_topic = default_topic
        self.book_ids = book_ids
        self.conversation_id = conversation_id
        self._worker: _SummaryWorker | None = None
        self._current_result: SummaryResult | None = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle("AI Book Summaries — Grounded Knowledge")
        self.resize(760, 620)
        self.setMinimumSize(540, 440)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #0d1117;
                color: #c9d1d9;
            }
            QFrame#ControlPanel, QFrame#ResultCard {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 8px;
                padding: 10px;
            }
            QLineEdit, QComboBox {
                background-color: #0d1117;
                color: #c9d1d9;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 5px 8px;
                font-size: 12px;
            }
            QPushButton#PrimaryBtn {
                background-color: #238636;
                color: #ffffff;
                border: 1px solid #2ea043;
                border-radius: 4px;
                padding: 6px 14px;
                font-weight: 600;
                font-size: 12px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #2ea043;
            }
            QPushButton#PrimaryBtn:disabled {
                background-color: #21262d;
                color: #484f58;
                border-color: #30363d;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        # 1. Configuration Controls Frame
        ctrl_frame = QFrame(self)
        ctrl_frame.setObjectName("ControlPanel")
        ctrl_layout = QVBoxLayout(ctrl_frame)
        ctrl_layout.setContentsMargins(8, 8, 8, 8)
        ctrl_layout.setSpacing(8)

        # Topic row
        topic_layout = QHBoxLayout()
        topic_lbl = QLabel("Topic / Subject:", ctrl_frame)
        topic_lbl.setStyleSheet("font-weight: 500; font-size: 12px;")
        topic_layout.addWidget(topic_lbl)

        self.topic_edit = QLineEdit(self.default_topic, ctrl_frame)
        self.topic_edit.setPlaceholderText("e.g. Convolutional Neural Networks, Pages 42–50, Chapter 3...")
        self.topic_input = self.topic_edit
        topic_layout.addWidget(self.topic_edit, stretch=1)
        ctrl_layout.addLayout(topic_layout)

        # Type and Length controls
        options_layout = QHBoxLayout()

        type_lbl = QLabel("Summary Type:", ctrl_frame)
        options_layout.addWidget(type_lbl)
        self.type_combo = QComboBox(ctrl_frame)
        self.type_combo.addItem("Topic Summary", "topic")
        self.type_combo.addItem("Page Range Summary", "page_range")
        self.type_combo.addItem("Chapter Summary", "chapter")
        self.type_combo.addItem("Conversation Summary", "conversation")
        options_layout.addWidget(self.type_combo)

        options_layout.addSpacing(16)

        len_lbl = QLabel("Summary Length:", ctrl_frame)
        options_layout.addWidget(len_lbl)
        self.length_combo = QComboBox(ctrl_frame)
        self.length_combo.addItem("Medium (5–8 key points)", "medium")
        self.length_combo.addItem("Short (3–5 key points)", "short")
        self.length_combo.addItem("Detailed (8–15 key points)", "detailed")
        options_layout.addWidget(self.length_combo)

        options_layout.addStretch(1)

        self.generate_btn = QPushButton("Generate Summary", ctrl_frame)
        self.generate_btn.setObjectName("PrimaryBtn")
        self.generate_btn.clicked.connect(self._on_generate_clicked)
        options_layout.addWidget(self.generate_btn)

        ctrl_layout.addLayout(options_layout)
        layout.addWidget(ctrl_frame)

        # 2. Progress Indicator
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_lbl = QLabel("", self)
        self.status_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        layout.addWidget(self.status_lbl)

        # 3. Scrollable Result Container
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet("background-color: #0d1117; border: none;")

        self.result_container = QWidget(self.scroll_area)
        self.result_layout = QVBoxLayout(self.result_container)
        self.result_layout.setContentsMargins(0, 4, 0, 4)
        self.result_layout.setSpacing(10)
        self.scroll_area.setWidget(self.result_container)

        layout.addWidget(self.scroll_area, stretch=1)

        # 4. Bottom Close Action
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

    def _on_generate_clicked(self) -> None:
        query = self.topic_edit.text().strip()
        if not query:
            self.status_lbl.setText("Please enter a topic, page range, or question to summarize.")
            return

        self.generate_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_lbl.setText(f"Searching book knowledge and synthesizing summary for '{query}'...")

        # Clear previous result
        while self.result_layout.count() > 0:
            item = self.result_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        summary_type = self.type_combo.currentData()
        summary_length = self.length_combo.currentData()

        self._worker = _SummaryWorker(
            service=self.learning_service,
            query=query,
            book_ids=self.book_ids,
            summary_type=summary_type,
            summary_length=summary_length,
            conversation_id=self.conversation_id,
            parent=self,
        )
        self._worker.finished_summary.connect(self._on_summary_ready)
        self._worker.failed_summary.connect(self._on_summary_failed)
        self._worker.start()

    def _on_summary_ready(self, result: SummaryResult) -> None:
        self.generate_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText(f"Summary generated ({len(result.key_points)} key points, {len(result.sources)} verified sources).")
        self._current_result = result
        self._display_summary(result)

    def _on_summary_failed(self, err_msg: str) -> None:
        self.generate_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText(f"Error: {err_msg}")

    def _display_summary(self, result: SummaryResult) -> None:
        card = QFrame(self.result_container)
        card.setObjectName("ResultCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(12, 10, 12, 10)
        c_layout.setSpacing(8)

        # Title and Type Badges
        header_row = QHBoxLayout()
        title_label = QLabel(f"<b>{result.title}</b>", card)
        title_label.setStyleSheet("color: #58a6ff; font-size: 14px;")
        header_row.addWidget(title_label)

        badge_txt = f"{result.length.upper()} • {result.summary_type.replace('_', ' ').upper()}"
        badge = QLabel(badge_txt, card)
        badge.setStyleSheet("color: #8b949e; font-size: 10px; font-family: monospace; background: #21262d; border-radius: 4px; padding: 2px 6px;")
        header_row.addWidget(badge)
        header_row.addStretch(1)
        c_layout.addLayout(header_row)

        # Overview
        if result.overview:
            overview_lbl = QLabel(result.overview, card)
            overview_lbl.setWordWrap(True)
            overview_lbl.setStyleSheet("color: #c9d1d9; font-size: 12px; line-height: 1.4;")
            c_layout.addWidget(overview_lbl)

        # Key points list
        if result.key_points:
            c_layout.addSpacing(4)
            points_hdr = QLabel("<b>Key Points:</b>", card)
            points_hdr.setStyleSheet("color: #3fb950; font-size: 12px;")
            c_layout.addWidget(points_hdr)

            for pt in result.key_points:
                pt_row = QHBoxLayout()
                bullet = QLabel("•", card)
                bullet.setStyleSheet("color: #58a6ff; font-weight: bold;")
                pt_row.addWidget(bullet)

                pt_lbl = QLabel(pt, card)
                pt_lbl.setWordWrap(True)
                pt_lbl.setStyleSheet("color: #c9d1d9; font-size: 12px;")
                pt_row.addWidget(pt_lbl, stretch=1)
                c_layout.addLayout(pt_row)

        # Grounded Sources Section
        if result.sources:
            c_layout.addSpacing(8)
            src_hdr = QLabel("<b>Authoritative PDF Sources:</b>", card)
            src_hdr.setStyleSheet("color: #8b949e; font-size: 11px;")
            c_layout.addWidget(src_hdr)

            for src in result.sources:
                src_row = QHBoxLayout()
                label = QLabel(f"📖 <b>{src.book_title}</b> — {src.page_label}", card)
                label.setStyleSheet("color: #58a6ff; font-size: 11px;")
                src_row.addWidget(label)
                src_row.addStretch(1)

                view_btn = QPushButton("View Page", card)
                view_btn.setFixedHeight(22)
                view_btn.setStyleSheet(
                    "background-color: #1f6feb; color: white; border: 1px solid #388bfd; border-radius: 4px; font-size: 10px; padding: 1px 8px; font-weight: bold;"
                )
                view_btn.clicked.connect(lambda _, s=src: self._open_source_page(s))
                src_row.addWidget(view_btn)
                c_layout.addLayout(src_row)

        self.result_layout.addWidget(card)

    def _open_source_page(self, src: SourceReference) -> None:
        """Open the dedicated PDF source page viewer directly for this citation."""
        viewer = PdfPageViewerDialog(
            pdf_path=src.pdf_path,
            page_number=src.page_number,
            book_title=src.book_title,
            chunk_text=src.chunk_text,
            parent=self,
        )
        viewer.exec()

    def _open_pdf_viewer(self, src: SourceReference) -> None:
        self._open_source_page(src)

    def _create_source_card(self, src: SourceReference) -> QWidget:
        card = QFrame()
        card.setStyleSheet(
            "background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 6px;"
        )
        c_layout = QHBoxLayout(card)
        label = QLabel(f"📖 <b>{src.book_title}</b> — {src.page_label}", card)
        label.setStyleSheet("color: #58a6ff; font-size: 11px;")
        c_layout.addWidget(label)
        c_layout.addStretch(1)

        view_btn = QPushButton("View Page", card)
        view_btn.clicked.connect(lambda _, s=src: self._open_source_page(s))
        c_layout.addWidget(view_btn)
        return card

    def _on_summary_finished(self, result: SummaryResult) -> None:
        self._on_summary_ready(result)
