"""Dialog for generating and viewing AI-powered, grounded book explanations."""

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

from app.ai.learning_models import ExplanationResult
from app.ai.learning_service import LearningFeatureService
from app.gui.pdf_page_viewer import PdfPageViewerDialog
from app.rag.source_reference import SourceReference


class _ExplanationWorker(QThread):
    finished_explanation = Signal(ExplanationResult)
    failed_explanation = Signal(str)

    def __init__(
        self,
        service: LearningFeatureService,
        topic: str,
        style: str,
        book_ids: list[int] | None,
        conversation_id: int | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.topic = topic
        self.style = style
        self.book_ids = book_ids
        self.conversation_id = conversation_id

    def run(self) -> None:
        try:
            res = self.service.generate_explanation(
                topic=self.topic,
                style=self.style,
                book_ids=self.book_ids,
                conversation_id=self.conversation_id,
            )
            self.finished_explanation.emit(res)
        except Exception as exc:
            self.failed_explanation.emit(str(exc))


class ExplanationDialog(QDialog):
    """Modal dialog allowing users to generate and review structured explanations."""

    STYLE_OPTIONS = [
        ("Simple", "simple"),
        ("Detailed", "detailed"),
        ("Step-by-step", "step-by-step"),
        ("Example-based", "example-based"),
        ("Exam-oriented", "exam-oriented"),
    ]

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
        self._worker: _ExplanationWorker | None = None
        self._current_result: ExplanationResult | None = None

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle("AI Topic Explanation — Grounded Learning")
        self.resize(780, 640)
        self.setMinimumSize(560, 460)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #0d1117;
                color: #c9d1d9;
            }
            QFrame#ControlPanel, QFrame#ResultCard, QFrame#SectionCard {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 8px;
                padding: 10px;
            }
            QLabel {
                color: #c9d1d9;
            }
            QLineEdit, QComboBox {
                background-color: #21262d;
                border: 1px solid #30363d;
                border-radius: 6px;
                color: #f0f6fc;
                padding: 6px 10px;
                font-size: 13px;
            }
            QLineEdit:focus, QComboBox:focus {
                border-color: #58a6ff;
            }
            QPushButton#PrimaryBtn {
                background-color: #1f6feb;
                color: #ffffff;
                font-weight: 600;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #388bfd;
            }
            QPushButton#PrimaryBtn:disabled {
                background-color: #21262d;
                color: #8b949e;
            }
            QProgressBar {
                border: 1px solid #30363d;
                border-radius: 4px;
                text-align: center;
                background-color: #161b22;
                color: #8b949e;
                height: 12px;
            }
            QProgressBar::chunk {
                background-color: #238636;
                border-radius: 3px;
            }
            QScrollArea {
                border: none;
                background: transparent;
            }
            """
        )

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # Header
        header_label = QLabel("Explain Concept / Topic from Book", self)
        header_label.setStyleSheet("font-size: 16px; font-weight: 700; color: #58a6ff;")
        main_layout.addWidget(header_label)

        sub_label = QLabel(
            "Produces structured, pedagogy-focused explanations grounded in retrieved passages.",
            self,
        )
        sub_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        main_layout.addWidget(sub_label)

        # Control Panel
        control_panel = QFrame(self)
        control_panel.setObjectName("ControlPanel")
        ctrl_layout = QVBoxLayout(control_panel)
        ctrl_layout.setSpacing(10)

        # Topic row
        topic_row = QHBoxLayout()
        topic_label = QLabel("Topic / Question:", control_panel)
        topic_label.setStyleSheet("font-weight: 600; min-width: 110px;")
        self.topic_input = QLineEdit(control_panel)
        self.topic_input.setPlaceholderText("e.g. Backpropagation algorithm, Memory Hierarchy...")
        if self.default_topic:
            self.topic_input.setText(self.default_topic)
        topic_row.addWidget(topic_label)
        topic_row.addWidget(self.topic_input, 1)
        ctrl_layout.addLayout(topic_row)

        # Style options row
        opts_row = QHBoxLayout()
        opts_row.setSpacing(14)

        style_label = QLabel("Explanation Style:", control_panel)
        style_label.setStyleSheet("font-weight: 600; min-width: 110px;")
        self.style_combo = QComboBox(control_panel)
        for label, val in self.STYLE_OPTIONS:
            self.style_combo.addItem(label, val)
        opts_row.addWidget(style_label)
        opts_row.addWidget(self.style_combo, 1)

        self.generate_btn = QPushButton("Generate Explanation", control_panel)
        self.generate_btn.setObjectName("PrimaryBtn")
        self.generate_btn.clicked.connect(self._on_generate_clicked)
        opts_row.addWidget(self.generate_btn)

        ctrl_layout.addLayout(opts_row)
        main_layout.addWidget(control_panel)

        # Progress / Status
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)  # indeterminate
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        main_layout.addWidget(self.status_label)

        # Results Scroll Area
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.result_container = QWidget()
        self.result_layout = QVBoxLayout(self.result_container)
        self.result_layout.setContentsMargins(4, 4, 4, 4)
        self.result_layout.setSpacing(12)
        self.scroll_area.setWidget(self.result_container)
        main_layout.addWidget(self.scroll_area, 1)

        # Close button row
        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        self.close_btn = QPushButton("Close", self)
        self.close_btn.setStyleSheet(
            "background-color: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 14px; border-radius: 6px;"
        )
        self.close_btn.clicked.connect(self.accept)
        bottom_row.addWidget(self.close_btn)
        main_layout.addLayout(bottom_row)

    def _on_generate_clicked(self) -> None:
        topic = self.topic_input.text().strip()
        if not topic:
            self.status_label.setText("Please enter a topic or concept to explain.")
            self.status_label.setStyleSheet("color: #f85149;")
            return

        style = self.style_combo.currentData()

        self.generate_btn.setEnabled(False)
        self.progress_bar.show()
        self.status_label.setText(f"Retrieving book context and generating {style} explanation...")
        self.status_label.setStyleSheet("color: #58a6ff;")

        self._clear_result_view()

        self._worker = _ExplanationWorker(
            service=self.learning_service,
            topic=topic,
            style=style,
            book_ids=self.book_ids,
            conversation_id=self.conversation_id,
            parent=self,
        )
        self._worker.finished_explanation.connect(self._on_explanation_finished)
        self._worker.failed_explanation.connect(self._on_explanation_failed)
        self._worker.start()

    def _on_explanation_finished(self, result: ExplanationResult) -> None:
        self.progress_bar.hide()
        self.generate_btn.setEnabled(True)
        self._current_result = result

        if not result.is_grounded or not result.sources:
            self.status_label.setText("No relevant content found in selected book(s) for this topic.")
            self.status_label.setStyleSheet("color: #d29922;")
        else:
            self.status_label.setText(
                f"Generated {result.style.title()} explanation grounded in {len(result.sources)} book passage(s)."
            )
            self.status_label.setStyleSheet("color: #3fb950;")

        self._render_result(result)

    def _on_explanation_failed(self, error_msg: str) -> None:
        self.progress_bar.hide()
        self.generate_btn.setEnabled(True)
        self.status_label.setText(f"Error: {error_msg}")
        self.status_label.setStyleSheet("color: #f85149;")

    def _clear_result_view(self) -> None:
        while self.result_layout.count():
            item = self.result_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _render_result(self, result: ExplanationResult) -> None:
        self._clear_result_view()

        # Title Card
        title_card = QFrame()
        title_card.setObjectName("ResultCard")
        tc_layout = QVBoxLayout(title_card)

        head_row = QHBoxLayout()
        topic_title = QLabel(f"Topic: {result.topic}")
        topic_title.setStyleSheet("font-size: 15px; font-weight: 700; color: #58a6ff;")
        head_row.addWidget(topic_title, 1)

        style_badge = QLabel(result.style.upper())
        style_badge.setStyleSheet(
            "background-color: #1f6feb; color: #ffffff; font-size: 10px; font-weight: 700; "
            "padding: 3px 8px; border-radius: 10px;"
        )
        head_row.addWidget(style_badge)
        tc_layout.addLayout(head_row)
        self.result_layout.addWidget(title_card)

        # Overview Card
        overview_card = QFrame()
        overview_card.setObjectName("SectionCard")
        ov_layout = QVBoxLayout(overview_card)
        ov_title = QLabel("Overview")
        ov_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #79c0ff;")
        ov_layout.addWidget(ov_title)

        ov_text = QLabel(result.overview or "No overview provided.")
        ov_text.setWordWrap(True)
        ov_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        ov_text.setStyleSheet("font-size: 13px; line-height: 1.4; color: #e6edf3;")
        ov_layout.addWidget(ov_text)
        self.result_layout.addWidget(overview_card)

        # Steps / Key Points Card
        if result.steps:
            steps_card = QFrame()
            steps_card.setObjectName("SectionCard")
            steps_layout = QVBoxLayout(steps_card)
            steps_title = QLabel("Structured Explanation / Key Steps")
            steps_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #79c0ff;")
            steps_layout.addWidget(steps_title)

            for idx, step in enumerate(result.steps, 1):
                step_box = QFrame()
                step_box.setStyleSheet(
                    "background-color: #21262d; border-radius: 6px; padding: 8px; border: 1px solid #30363d;"
                )
                sb_layout = QHBoxLayout(step_box)
                sb_layout.setContentsMargins(8, 4, 8, 4)

                num_badge = QLabel(f"{idx}")
                num_badge.setFixedSize(22, 22)
                num_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
                num_badge.setStyleSheet(
                    "background-color: #388bfd; color: #ffffff; border-radius: 11px; font-weight: 700; font-size: 11px;"
                )
                sb_layout.addWidget(num_badge)

                step_lbl = QLabel(step)
                step_lbl.setWordWrap(True)
                step_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                step_lbl.setStyleSheet("font-size: 13px; color: #f0f6fc;")
                sb_layout.addWidget(step_lbl, 1)

                steps_layout.addWidget(step_box)

            self.result_layout.addWidget(steps_card)

        # Key Takeaway Card
        if result.key_takeaway:
            takeaway_card = QFrame()
            takeaway_card.setStyleSheet(
                "background-color: #121d2f; border: 1px solid #1f6feb; border-radius: 8px; padding: 10px;"
            )
            tk_layout = QVBoxLayout(takeaway_card)
            tk_title = QLabel("Key Takeaway")
            tk_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #58a6ff;")
            tk_layout.addWidget(tk_title)

            tk_text = QLabel(result.key_takeaway)
            tk_text.setWordWrap(True)
            tk_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            tk_text.setStyleSheet("font-size: 13px; color: #e6edf3; font-style: italic;")
            tk_layout.addWidget(tk_text)
            self.result_layout.addWidget(takeaway_card)

        # Sources Section
        if result.sources:
            src_header = QLabel(f"Source References ({len(result.sources)})")
            src_header.setStyleSheet("font-size: 13px; font-weight: 700; color: #8b949e; margin-top: 8px;")
            self.result_layout.addWidget(src_header)

            for src in result.sources:
                self.result_layout.addWidget(self._create_source_card(src))

        self.result_layout.addStretch(1)

    def _create_source_card(self, src: SourceReference) -> QWidget:
        card = QFrame()
        card.setStyleSheet(
            "background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 8px;"
        )
        c_layout = QVBoxLayout(card)
        c_layout.setSpacing(4)
        c_layout.setContentsMargins(8, 8, 8, 8)

        top_row = QHBoxLayout()
        title_lbl = QLabel(f"📖 {src.book_title} — Page {src.display_page_number}")
        title_lbl.setStyleSheet("font-weight: 600; color: #58a6ff; font-size: 12px;")
        top_row.addWidget(title_lbl, 1)

        view_btn = QPushButton("View Page", card)
        view_btn.setStyleSheet(
            "background-color: #238636; color: #ffffff; border: none; border-radius: 4px; padding: 3px 8px; font-size: 11px;"
        )
        view_btn.clicked.connect(lambda _, s=src: self._open_pdf_viewer(s))
        top_row.addWidget(view_btn)
        c_layout.addLayout(top_row)

        snippet = src.content_snippet(160)
        snip_lbl = QLabel(f'"{snippet}"')
        snip_lbl.setWordWrap(True)
        snip_lbl.setStyleSheet("color: #8b949e; font-size: 11px; font-style: italic;")
        c_layout.addWidget(snip_lbl)

        return card

    def _open_pdf_viewer(self, src: SourceReference) -> None:
        viewer = PdfPageViewerDialog(
            pdf_path=src.pdf_path,
            page_number=src.display_page_number,
            book_title=src.book_title,
            chunk_text=src.content_snippet(200),
            parent=self,
        )
        viewer.exec()
