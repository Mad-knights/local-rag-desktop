"""Interactive MCQ Quiz and Practice Dialog grounded in book content."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.ai.learning_models import MCQ, MCQSet
from app.ai.learning_service import LearningFeatureService
from app.gui.pdf_page_viewer import PdfPageViewerDialog
from app.rag.source_reference import SourceReference


class _MCQWorker(QThread):
    finished_mcqs = Signal(MCQSet)
    failed_mcqs = Signal(str)

    def __init__(
        self,
        service: LearningFeatureService,
        topic: str,
        count: int,
        difficulty: str,
        book_ids: list[int] | None,
        conversation_id: int | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.topic = topic
        self.count = count
        self.difficulty = difficulty
        self.book_ids = book_ids
        self.conversation_id = conversation_id

    def run(self) -> None:
        try:
            res = self.service.generate_mcqs(
                topic=self.topic,
                count=self.count,
                difficulty=self.difficulty,
                book_ids=self.book_ids,
                conversation_id=self.conversation_id,
            )
            self.finished_mcqs.emit(res)
        except Exception as exc:
            self.failed_mcqs.emit(str(exc))


class MCQDialog(QDialog):
    """Interactive Multiple Choice Questions (MCQ) Practice and Assessment Dialog."""

    COUNT_OPTIONS = [5, 10, 15, 20]
    DIFFICULTY_OPTIONS = ["Easy", "Medium", "Hard"]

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

        self._worker: _MCQWorker | None = None
        self._mcq_set: MCQSet | None = None
        self._current_index: int = 0

        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWindowTitle("AI Practice MCQs & Knowledge Quiz — Grounded Learning")
        self.resize(800, 650)
        self.setMinimumSize(580, 480)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #0d1117;
                color: #c9d1d9;
            }
            QFrame#ControlPanel, QFrame#QuizCard, QFrame#ResultSummaryCard {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 8px;
                padding: 12px;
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
            QRadioButton {
                color: #f0f6fc;
                font-size: 13px;
                padding: 6px;
            }
            QRadioButton:hover {
                background-color: #21262d;
                border-radius: 6px;
            }
            """
        )

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # Header
        top_header = QHBoxLayout()
        header_title = QLabel("Interactive MCQs & Book Practice Quiz", self)
        header_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #58a6ff;")
        top_header.addWidget(header_title, 1)

        self.phase_badge = QLabel("Phase 11 Learning", self)
        self.phase_badge.setStyleSheet(
            "background-color: #21262d; color: #79c0ff; border: 1px solid #30363d; "
            "padding: 3px 8px; border-radius: 10px; font-size: 11px;"
        )
        top_header.addWidget(self.phase_badge)
        main_layout.addLayout(top_header)

        # Stacked Views: 0 = Setup, 1 = Quiz, 2 = Results
        self.stack = QStackedWidget(self)
        self.stack.setObjectName("MCQStack")

        # View 0: Setup
        self.setup_view = self._create_setup_view()
        self.stack.addWidget(self.setup_view)

        # View 1: Active Quiz
        self.quiz_view = self._create_quiz_view()
        self.stack.addWidget(self.quiz_view)

        # View 2: Results & Review
        self.results_view = self._create_results_view()
        self.stack.addWidget(self.results_view)

        main_layout.addWidget(self.stack, 1)

        # Bottom row
        bottom_row = QHBoxLayout()
        self.status_label = QLabel("", self)
        self.status_label.setStyleSheet("color: #8b949e; font-size: 12px;")
        bottom_row.addWidget(self.status_label, 1)

        self.close_btn = QPushButton("Close", self)
        self.close_btn.setStyleSheet(
            "background-color: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 14px; border-radius: 6px;"
        )
        self.close_btn.clicked.connect(self.accept)
        bottom_row.addWidget(self.close_btn)
        main_layout.addLayout(bottom_row)

    # -------------------------------------------------------------------------
    # View 0: Setup
    # -------------------------------------------------------------------------

    def _create_setup_view(self) -> QWidget:
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setSpacing(14)
        layout.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setObjectName("ControlPanel")
        c_layout = QVBoxLayout(card)
        c_layout.setSpacing(12)

        prompt_lbl = QLabel("Enter a topic or chapter to test your comprehension:")
        prompt_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #f0f6fc;")
        c_layout.addWidget(prompt_lbl)

        self.topic_input = QLineEdit()
        self.topic_input.setPlaceholderText("e.g. Convolutional Neural Networks, Operating Systems Deadlocks...")
        if self.default_topic:
            self.topic_input.setText(self.default_topic)
        c_layout.addWidget(self.topic_input)

        row_params = QHBoxLayout()
        cnt_lbl = QLabel("Question Count:")
        cnt_lbl.setStyleSheet("font-weight: 500;")
        self.count_combo = QComboBox()
        for c in self.COUNT_OPTIONS:
            self.count_combo.addItem(f"{c} Questions", c)
        row_params.addWidget(cnt_lbl)
        row_params.addWidget(self.count_combo)

        row_params.addSpacing(20)

        diff_lbl = QLabel("Difficulty:")
        diff_lbl.setStyleSheet("font-weight: 500;")
        self.diff_combo = QComboBox()
        for d in self.DIFFICULTY_OPTIONS:
            self.diff_combo.addItem(d, d.lower())
        row_params.addWidget(diff_lbl)
        row_params.addWidget(self.diff_combo)

        row_params.addStretch(1)
        c_layout.addLayout(row_params)

        self.generate_btn = QPushButton("Generate Quiz Questions")
        self.generate_btn.setObjectName("PrimaryBtn")
        self.generate_btn.clicked.connect(self._on_generate_mcqs_clicked)
        c_layout.addWidget(self.generate_btn)

        layout.addWidget(card)

        self.setup_progress = QProgressBar()
        self.setup_progress.setRange(0, 0)
        self.setup_progress.hide()
        layout.addWidget(self.setup_progress)

        hint = QLabel(
            "All generated questions are strictly grounded in retrieved book content and validated "
            "for 4 distinct choices (A, B, C, D) with exactly one correct option."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8b949e; font-size: 12px; font-style: italic;")
        layout.addWidget(hint)

        layout.addStretch(1)
        return view

    def _on_generate_mcqs_clicked(self) -> None:
        topic = self.topic_input.text().strip()
        if not topic:
            self.status_label.setText("Please enter a topic to generate MCQs.")
            self.status_label.setStyleSheet("color: #f85149;")
            return

        count = self.count_combo.currentData()
        difficulty = self.diff_combo.currentData()

        self.generate_btn.setEnabled(False)
        self.setup_progress.show()
        self.status_label.setText(f"Retrieving passages and generating {count} {difficulty} questions...")
        self.status_label.setStyleSheet("color: #58a6ff;")

        self._worker = _MCQWorker(
            service=self.learning_service,
            topic=topic,
            count=count,
            difficulty=difficulty,
            book_ids=self.book_ids,
            conversation_id=self.conversation_id,
            parent=self,
        )
        self._worker.finished_mcqs.connect(self._on_mcqs_finished)
        self._worker.failed_mcqs.connect(self._on_mcqs_failed)
        self._worker.start()

    def _on_mcqs_finished(self, mcq_set: MCQSet) -> None:
        self.setup_progress.hide()
        self.generate_btn.setEnabled(True)
        self._mcq_set = mcq_set
        self._current_index = 0

        if not mcq_set.questions:
            self.status_label.setText("Could not generate valid MCQs for this topic from the selected book.")
            self.status_label.setStyleSheet("color: #f85149;")
            return

        self.status_label.setText(f"Ready: {len(mcq_set.questions)} question(s) generated.")
        self.status_label.setStyleSheet("color: #3fb950;")

        self._show_question(0)
        self.stack.setCurrentIndex(1)

    def _on_mcqs_failed(self, err_msg: str) -> None:
        self.setup_progress.hide()
        self.generate_btn.setEnabled(True)
        self.status_label.setText(f"Error generating MCQs: {err_msg}")
        self.status_label.setStyleSheet("color: #f85149;")

    # -------------------------------------------------------------------------
    # View 1: Quiz Question
    # -------------------------------------------------------------------------

    def _create_quiz_view(self) -> QWidget:
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 0, 0)

        # Header: Progress & Difficulty
        prog_row = QHBoxLayout()
        self.q_progress_lbl = QLabel("Question 1 of 5")
        self.q_progress_lbl.setStyleSheet("font-weight: 700; color: #58a6ff; font-size: 13px;")
        prog_row.addWidget(self.q_progress_lbl)

        prog_row.addStretch(1)

        self.q_diff_badge = QLabel("MEDIUM")
        self.q_diff_badge.setStyleSheet(
            "background-color: #30363d; color: #f0f6fc; padding: 2px 8px; border-radius: 8px; font-size: 10px; font-weight: 600;"
        )
        prog_row.addWidget(self.q_diff_badge)
        layout.addLayout(prog_row)

        # Question Card
        card = QFrame()
        card.setObjectName("QuizCard")
        c_layout = QVBoxLayout(card)
        c_layout.setSpacing(14)

        self.question_text_lbl = QLabel("")
        self.question_text_lbl.setWordWrap(True)
        self.question_text_lbl.setStyleSheet("font-size: 14px; font-weight: 600; color: #ffffff; line-height: 1.4;")
        c_layout.addWidget(self.question_text_lbl)

        # Options radio group
        self.option_group = QButtonGroup(self)
        self.option_radios: dict[str, QRadioButton] = {}
        for key in ["A", "B", "C", "D"]:
            rb = QRadioButton(f"{key}. ")
            rb.setStyleSheet("font-size: 13px;")
            self.option_group.addButton(rb)
            self.option_radios[key] = rb
            c_layout.addWidget(rb)

        layout.addWidget(card)

        # Feedback & Explanation Box (hidden initially)
        self.feedback_box = QFrame()
        self.feedback_box.setStyleSheet(
            "background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px;"
        )
        fb_layout = QVBoxLayout(self.feedback_box)
        fb_layout.setSpacing(6)

        self.feedback_title = QLabel("")
        self.feedback_title.setStyleSheet("font-weight: 700; font-size: 13px;")
        fb_layout.addWidget(self.feedback_title)

        self.explanation_lbl = QLabel("")
        self.explanation_lbl.setWordWrap(True)
        self.explanation_lbl.setStyleSheet("font-size: 12px; color: #e6edf3;")
        fb_layout.addWidget(self.explanation_lbl)

        self.source_view_btn = QPushButton("📖 View Source Page in Book")
        self.source_view_btn.setStyleSheet(
            "background-color: #238636; color: #ffffff; border: none; border-radius: 4px; padding: 4px 10px; font-size: 11px; max-width: 220px;"
        )
        self.source_view_btn.clicked.connect(self._on_view_question_source)
        fb_layout.addWidget(self.source_view_btn)

        self.feedback_box.hide()
        layout.addWidget(self.feedback_box)

        # Action Buttons
        btn_row = QHBoxLayout()
        self.check_btn = QPushButton("Check Answer")
        self.check_btn.setObjectName("PrimaryBtn")
        self.check_btn.clicked.connect(self._on_check_answer_clicked)
        btn_row.addWidget(self.check_btn)

        self.next_q_btn = QPushButton("Next Question →")
        self.next_q_btn.setStyleSheet(
            "background-color: #238636; color: #ffffff; font-weight: 600; border: none; border-radius: 6px; padding: 8px 16px;"
        )
        self.next_q_btn.clicked.connect(self._on_next_question_clicked)
        self.next_q_btn.hide()
        btn_row.addWidget(self.next_q_btn)

        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        layout.addStretch(1)
        return view

    def _show_question(self, index: int) -> None:
        if not self._mcq_set or not self._mcq_set.questions:
            return

        self._current_index = index
        mcq = self._mcq_set.questions[index]
        total = len(self._mcq_set.questions)

        self.q_progress_lbl.setText(f"Question {index + 1} of {total}")
        self.q_diff_badge.setText(mcq.difficulty.upper())

        self.question_text_lbl.setText(mcq.question)

        # Clear selection and reset radio styles
        self.option_group.setExclusive(False)
        for key, rb in self.option_radios.items():
            rb.setChecked(False)
            rb.setEnabled(True)
            text = mcq.options.get(key, "")
            rb.setText(f"{key}.  {text}")
            rb.setStyleSheet("color: #f0f6fc; font-size: 13px; padding: 6px;")
        self.option_group.setExclusive(True)

        # If already answered previously
        if mcq.user_selected_option:
            rb_user = self.option_radios.get(mcq.user_selected_option)
            if rb_user:
                rb_user.setChecked(True)
            self._apply_answer_styles(mcq)
            self.check_btn.hide()
            self.next_q_btn.show()
            self.feedback_box.show()
        else:
            self.check_btn.show()
            self.next_q_btn.hide()
            self.feedback_box.hide()

        if index == total - 1:
            self.next_q_btn.setText("Finish Quiz & See Results")
        else:
            self.next_q_btn.setText("Next Question →")

    def _on_check_answer_clicked(self) -> None:
        if not self._mcq_set or self._current_index >= len(self._mcq_set.questions):
            return

        selected_key: str | None = None
        for key, rb in self.option_radios.items():
            if rb.isChecked():
                selected_key = key
                break

        if not selected_key:
            self.status_label.setText("Please select an option before checking.")
            self.status_label.setStyleSheet("color: #f85149;")
            return

        mcq = self._mcq_set.questions[self._current_index]
        mcq.answer(selected_key)

        self._apply_answer_styles(mcq)
        self.check_btn.hide()
        self.next_q_btn.show()
        self.feedback_box.show()

    def _apply_answer_styles(self, mcq: MCQ) -> None:
        correct_key = mcq.correct_option
        user_key = mcq.user_selected_option

        # Disable all radios
        for key, rb in self.option_radios.items():
            rb.setEnabled(False)
            if key == correct_key:
                rb.setStyleSheet(
                    "background-color: #1a472a; color: #3fb950; font-weight: 700; "
                    "border: 1px solid #238636; border-radius: 6px; padding: 6px;"
                )
            elif key == user_key and not mcq.is_correct:
                rb.setStyleSheet(
                    "background-color: #441c24; color: #f85149; font-weight: 600; "
                    "border: 1px solid #da3633; border-radius: 6px; padding: 6px;"
                )
            else:
                rb.setStyleSheet("color: #8b949e; padding: 6px;")

        if mcq.is_correct:
            self.feedback_title.setText("✓ Correct!")
            self.feedback_title.setStyleSheet("color: #3fb950; font-weight: 700; font-size: 14px;")
        else:
            self.feedback_title.setText(f"✗ Incorrect. The correct answer is {correct_key}.")
            self.feedback_title.setStyleSheet("color: #f85149; font-weight: 700; font-size: 14px;")

        self.explanation_lbl.setText(mcq.explanation)

        # Source button visibility
        if mcq.source_reference:
            self.source_view_btn.show()
            src = mcq.source_reference
            self.source_view_btn.setText(f"📖 View Page {src.display_page_number} ({src.book_title})")
        else:
            self.source_view_btn.hide()

    def _on_next_question_clicked(self) -> None:
        if not self._mcq_set:
            return

        next_idx = self._current_index + 1
        if next_idx < len(self._mcq_set.questions):
            self._show_question(next_idx)
        else:
            self._render_results()
            self.stack.setCurrentIndex(2)

    def _on_view_question_source(self) -> None:
        if not self._mcq_set or self._current_index >= len(self._mcq_set.questions):
            return
        mcq = self._mcq_set.questions[self._current_index]
        if mcq.source_reference:
            self._open_pdf_viewer(mcq.source_reference)

    # -------------------------------------------------------------------------
    # View 2: Results & Review
    # -------------------------------------------------------------------------

    def _create_results_view(self) -> QWidget:
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setSpacing(12)
        layout.setContentsMargins(0, 0, 0, 0)

        # Score Summary Card
        self.summary_card = QFrame()
        self.summary_card.setObjectName("ResultSummaryCard")
        sc_layout = QVBoxLayout(self.summary_card)

        self.score_header = QLabel("Quiz Completed!")
        self.score_header.setStyleSheet("font-size: 16px; font-weight: 700; color: #58a6ff;")
        sc_layout.addWidget(self.score_header)

        self.score_details = QLabel("")
        self.score_details.setStyleSheet("font-size: 14px; font-weight: 600; color: #f0f6fc;")
        sc_layout.addWidget(self.score_details)

        self.score_assessment = QLabel("")
        self.score_assessment.setStyleSheet("font-size: 12px; color: #8b949e;")
        sc_layout.addWidget(self.score_assessment)

        layout.addWidget(self.summary_card)

        # Question Review Scroll Area
        review_lbl = QLabel("Question by Question Review")
        review_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #8b949e;")
        layout.addWidget(review_lbl)

        self.review_scroll = QScrollArea()
        self.review_scroll.setWidgetResizable(True)
        self.review_container = QWidget()
        self.review_layout = QVBoxLayout(self.review_container)
        self.review_layout.setContentsMargins(4, 4, 4, 4)
        self.review_layout.setSpacing(10)
        self.review_scroll.setWidget(self.review_container)
        layout.addWidget(self.review_scroll, 1)

        # Actions row
        btn_row = QHBoxLayout()
        self.retry_btn = QPushButton("Restart Quiz")
        self.retry_btn.setStyleSheet(
            "background-color: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 6px 14px; border-radius: 6px;"
        )
        self.retry_btn.clicked.connect(self._on_retry_clicked)
        btn_row.addWidget(self.retry_btn)

        self.new_quiz_btn = QPushButton("Create New Quiz")
        self.new_quiz_btn.setObjectName("PrimaryBtn")
        self.new_quiz_btn.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        btn_row.addWidget(self.new_quiz_btn)

        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        return view

    def _render_results(self) -> None:
        if not self._mcq_set:
            return

        total = self._mcq_set.total_questions
        correct = self._mcq_set.score
        pct = self._mcq_set.accuracy_percent

        self.score_details.setText(f"Score: {correct} / {total} ({pct:.1f}%)")

        if pct >= 80.0:
            self.score_assessment.setText("🌟 Outstanding mastery of the material!")
            self.score_assessment.setStyleSheet("color: #3fb950; font-size: 13px;")
        elif pct >= 60.0:
            self.score_assessment.setText("👍 Good effort! Review the questions below to solidify your understanding.")
            self.score_assessment.setStyleSheet("color: #d29922; font-size: 13px;")
        else:
            self.score_assessment.setText("⚠️ Review recommended. Check the explanations and source pages below.")
            self.score_assessment.setStyleSheet("color: #f85149; font-size: 13px;")

        # Clear old review widgets
        while self.review_layout.count():
            item = self.review_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        # Build review items
        for idx, q in enumerate(self._mcq_set.questions, 1):
            q_card = QFrame()
            q_card.setStyleSheet(
                "background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 8px;"
            )
            qc_layout = QVBoxLayout(q_card)
            qc_layout.setSpacing(4)

            # Header row
            h_row = QHBoxLayout()
            status_icon = "✓ Correct" if q.is_correct else "✗ Incorrect"
            status_color = "#3fb950" if q.is_correct else "#f85149"
            stat_lbl = QLabel(f"Q{idx}. [{status_icon}]")
            stat_lbl.setStyleSheet(f"font-weight: 700; color: {status_color}; font-size: 12px;")
            h_row.addWidget(stat_lbl)

            h_row.addStretch(1)

            if q.source_reference:
                v_btn = QPushButton("View Page", q_card)
                v_btn.setStyleSheet(
                    "background-color: #238636; color: #ffffff; border: none; border-radius: 4px; padding: 2px 8px; font-size: 11px;"
                )
                v_btn.clicked.connect(lambda _, s=q.source_reference: self._open_pdf_viewer(s))
                h_row.addWidget(v_btn)

            qc_layout.addLayout(h_row)

            # Question text
            q_txt = QLabel(q.question)
            q_txt.setWordWrap(True)
            q_txt.setStyleSheet("color: #f0f6fc; font-weight: 600; font-size: 12px;")
            qc_layout.addWidget(q_txt)

            # User answer vs correct answer
            ans_info = QLabel(
                f"Your Answer: <b>{q.user_selected_option or 'None'}</b> | Correct: <b>{q.correct_option}</b>"
            )
            ans_info.setStyleSheet("color: #c9d1d9; font-size: 11px;")
            qc_layout.addWidget(ans_info)

            # Explanation
            exp_lbl = QLabel(f"Explanation: {q.explanation}")
            exp_lbl.setWordWrap(True)
            exp_lbl.setStyleSheet("color: #8b949e; font-size: 11px; font-style: italic;")
            qc_layout.addWidget(exp_lbl)

            self.review_layout.addWidget(q_card)

        self.review_layout.addStretch(1)

    def _on_retry_clicked(self) -> None:
        if not self._mcq_set:
            return
        # Reset all answers in the current set
        for q in self._mcq_set.questions:
            q.user_selected_option = None
            q.is_correct = False
        self._show_question(0)
        self.stack.setCurrentIndex(1)

    def _open_pdf_viewer(self, src: SourceReference) -> None:
        viewer = PdfPageViewerDialog(
            pdf_path=src.pdf_path,
            page_number=src.display_page_number,
            book_title=src.book_title,
            chunk_text=src.content_snippet(200),
            parent=self,
        )
        viewer.exec()
