"""Full-featured PySide6 AI chat interface with document filtering and citation navigation."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.ai.ollama_manager import OllamaManager
from app.database.book_repository import BookRepository
from app.database.conversation_repository import (
    ConversationRecord,
    ConversationRepository,
)
from app.database.models import BookRecord
from app.gui.chat_message import ChatMessageWidget
from app.gui.model_settings_dialog import ModelSettingsDialog
from app.gui.rag_diagnostics_dialog import RagDiagnosticsDialog
from app.rag.citation_manager import Citation
from app.rag.rag_pipeline import RAGPipeline
from app.workers.chat_worker import ChatWorker


class ChatInputEdit(QPlainTextEdit):
    """Text edit that submits on Return/Enter and creates newlines on Shift+Return."""

    return_pressed = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
            else:
                event.accept()
                self.return_pressed.emit()
            return
        super().keyPressEvent(event)


class ChatWidget(QWidget):
    """Interactive RAG chat interface supporting streaming, citations, and conversation history."""

    citation_navigated = Signal(int, int)  # (book_id, page_number)
    conversation_changed = Signal(int)     # (conversation_id)

    def __init__(
        self,
        rag_pipeline: RAGPipeline,
        ollama_manager: OllamaManager,
        conversation_repo: ConversationRepository,
        book_repo: BookRepository,
        default_model: str = "qwen3.5:4b",
        context_manager: ConversationContextManager | None = None,
        learning_service: Any = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.rag_pipeline = rag_pipeline
        self.ollama_manager = ollama_manager
        self.conversation_repo = conversation_repo
        self.book_repo = book_repo
        self.learning_service = learning_service
        from app.memory.context_manager import ConversationContextManager
        self.context_manager = context_manager or getattr(rag_pipeline, "context_manager", None) or ConversationContextManager(conversation_repo)

        # AI Runtime configuration state
        self.current_model = default_model
        self.temperature = 0.2
        self.context_window = 3072
        self.max_tokens = 512
        self.top_k = 5
        self.min_similarity = 0.0

        self.current_conversation: ConversationRecord | None = None
        self._current_worker: ChatWorker | None = None
        self._streaming_message_widget: ChatMessageWidget | None = None
        self._streaming_text_accum = ""

        self._setup_ui()
        self.refresh_books_filter()
        self.update_connection_status()

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 12, 16, 12)
        main_layout.setSpacing(10)

        # 1. Top Control Bar
        top_bar = QFrame(self)
        top_bar.setObjectName("ChatTopBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 6, 10, 6)
        top_layout.setSpacing(10)

        # Document Filter Dropdown
        filter_label = QLabel("Knowledge Scope:", top_bar)
        filter_label.setStyleSheet("font-weight: 500; font-size: 12px;")
        top_layout.addWidget(filter_label)

        self.book_combo = QComboBox(top_bar)
        self.book_combo.setMinimumWidth(220)
        top_layout.addWidget(self.book_combo)

        top_layout.addStretch(1)

        # Ollama connection indicator badge
        self.status_badge = QLabel("Checking Ollama...", top_bar)
        self.status_badge.setStyleSheet(
            "background-color: #2b3a4a; color: #58a6ff; border-radius: 10px; padding: 2px 8px; font-size: 11px;"
        )
        top_layout.addWidget(self.status_badge)

        # Settings Button
        self.settings_btn = QPushButton("AI Settings", top_bar)
        self.settings_btn.clicked.connect(self._open_settings_dialog)
        top_layout.addWidget(self.settings_btn)

        # New Chat Button
        self.new_chat_btn = QPushButton("New Chat", top_bar)
        self.new_chat_btn.clicked.connect(self.start_new_conversation)
        top_layout.addWidget(self.new_chat_btn)

        main_layout.addWidget(top_bar)

        # RAG Controls Bar (Phase 8)
        rag_bar = QFrame(self)
        rag_bar.setObjectName("ChatRagBar")
        rag_layout = QHBoxLayout(rag_bar)
        rag_layout.setContentsMargins(10, 4, 10, 4)
        rag_layout.setSpacing(10)

        mode_label = QLabel("Retrieval:", rag_bar)
        mode_label.setStyleSheet("font-weight: 500; font-size: 11px;")
        rag_layout.addWidget(mode_label)

        self.mode_combo = QComboBox(rag_bar)
        self.mode_combo.addItem("Hybrid (Dense + Lexical)", "hybrid")
        self.mode_combo.addItem("Dense Only (FAISS)", "dense")
        self.mode_combo.addItem("Lexical Only (FTS5)", "lexical")
        rag_layout.addWidget(self.mode_combo)

        style_label = QLabel("Style:", rag_bar)
        style_label.setStyleSheet("font-weight: 500; font-size: 11px;")
        rag_layout.addWidget(style_label)

        self.style_combo = QComboBox(rag_bar)
        self.style_combo.addItem("Detailed", "detailed")
        self.style_combo.addItem("Concise", "concise")
        self.style_combo.addItem("Beginner Friendly", "beginner")
        self.style_combo.addItem("Academic", "academic")
        rag_layout.addWidget(self.style_combo)

        self.rerank_check = QCheckBox("Reranker (CPU)", rag_bar)
        self.rerank_check.setToolTip("Cross-Encoder rescoring on CPU (ms-marco-MiniLM-L-6-v2)")
        rag_layout.addWidget(self.rerank_check)

        rag_layout.addStretch(1)

        self.summary_btn = QPushButton("Summary", rag_bar)
        self.summary_btn.setToolTip("Generate bulleted summaries grounded in book content")
        self.summary_btn.clicked.connect(self._open_summary_dialog)
        rag_layout.addWidget(self.summary_btn)

        self.explain_btn = QPushButton("Explain", rag_bar)
        self.explain_btn.setToolTip("Generate structured pedagogical explanations")
        self.explain_btn.clicked.connect(self._open_explanation_dialog)
        rag_layout.addWidget(self.explain_btn)

        self.mcq_btn = QPushButton("Quiz / MCQs", rag_bar)
        self.mcq_btn.setToolTip("Generate interactive grounded MCQs & knowledge quiz")
        self.mcq_btn.clicked.connect(self._open_mcq_dialog)
        rag_layout.addWidget(self.mcq_btn)

        self.memory_btn = QPushButton("Memory & Summary", rag_bar)
        self.memory_btn.setToolTip("Inspect conversation memory, tracked concepts, and rolling summary")
        self.memory_btn.clicked.connect(self._open_memory_dialog)
        rag_layout.addWidget(self.memory_btn)

        self.diagnostics_btn = QPushButton("RAG Trace", rag_bar)
        self.diagnostics_btn.setToolTip("Inspect query understanding, RRF scores, and grounding")
        self.diagnostics_btn.clicked.connect(self._open_diagnostics_dialog)
        rag_layout.addWidget(self.diagnostics_btn)

        main_layout.addWidget(rag_bar)

        # 2. Scrollable Message History Area
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.messages_container = QWidget()
        self.messages_layout = QVBoxLayout(self.messages_container)
        self.messages_layout.setContentsMargins(0, 0, 0, 0)
        self.messages_layout.setSpacing(10)
        self.messages_layout.addStretch(1)

        self.scroll_area.setWidget(self.messages_container)
        main_layout.addWidget(self.scroll_area, stretch=1)

        # 3. Status/Thinking Label
        self.thinking_label = QLabel("", self)
        self.thinking_label.setStyleSheet("color: #8b949e; font-style: italic; font-size: 11px;")
        self.thinking_label.setVisible(False)
        main_layout.addWidget(self.thinking_label)

        # 4. Bottom Input Bar
        input_bar = QFrame(self)
        input_bar.setObjectName("ChatInputBar")
        input_layout = QHBoxLayout(input_bar)
        input_layout.setContentsMargins(0, 6, 0, 0)
        input_layout.setSpacing(8)

        self.input_edit = ChatInputEdit(input_bar)
        self.input_edit.setPlaceholderText("Ask a question about your books... (Press Enter to send, Shift+Enter for new line)")
        self.input_edit.setFixedHeight(72)
        self.input_edit.return_pressed.connect(self.send_message)
        input_layout.addWidget(self.input_edit, stretch=1)

        # Action Buttons
        btn_layout = QVBoxLayout()
        btn_layout.setSpacing(4)

        self.send_btn = QPushButton("Send", input_bar)
        self.send_btn.setFixedHeight(30)
        self.send_btn.setStyleSheet("background-color: #238636; color: white; font-weight: bold; border-radius: 4px;")
        self.send_btn.clicked.connect(self.send_message)
        btn_layout.addWidget(self.send_btn)

        self.stop_btn = QPushButton("Stop", input_bar)
        self.stop_btn.setFixedHeight(28)
        self.stop_btn.setStyleSheet("background-color: #da3633; color: white; border-radius: 4px;")
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self.stop_generation)
        btn_layout.addWidget(self.stop_btn)

        input_layout.addLayout(btn_layout)
        main_layout.addWidget(input_bar)

    def refresh_books_filter(self) -> None:
        """Populate the knowledge scope combo box with available books."""
        current_data = self.book_combo.currentData()
        self.book_combo.clear()
        self.book_combo.addItem("📚 All Indexed Books (Entire Library)", None)

        books = self.book_repo.all_books()
        for b in books:
            if b.id is not None:
                self.book_combo.addItem(f"📖 {b.title}", b.id)

        # Restore selection if still valid
        if current_data is not None:
            idx = self.book_combo.findData(current_data)
            if idx >= 0:
                self.book_combo.setCurrentIndex(idx)

    def select_book_filter(self, book_id: int) -> None:
        """Filter chat context to a specific book ID."""
        idx = self.book_combo.findData(book_id)
        if idx >= 0:
            self.book_combo.setCurrentIndex(idx)

    def update_connection_status(self) -> None:
        """Probe Ollama and update the status badge."""
        if not self.ollama_manager.is_installed():
            self.status_badge.setText("Ollama Not Installed")
            self.status_badge.setStyleSheet("background-color: #490202; color: #ff7b72; border-radius: 10px; padding: 2px 8px; font-size: 11px;")
            return

        if self.ollama_manager.is_server_running():
            model_ok = self.ollama_manager.is_model_available(self.current_model)
            if model_ok:
                self.status_badge.setText(f"Ollama: {self.current_model} (Online)")
                self.status_badge.setStyleSheet("background-color: #17381e; color: #3fb950; border-radius: 10px; padding: 2px 8px; font-size: 11px;")
            else:
                self.status_badge.setText(f"Model '{self.current_model}' Missing")
                self.status_badge.setStyleSheet("background-color: #4d2d00; color: #d29922; border-radius: 10px; padding: 2px 8px; font-size: 11px;")
        else:
            self.status_badge.setText("Ollama Server Offline")
            self.status_badge.setStyleSheet("background-color: #490202; color: #ff7b72; border-radius: 10px; padding: 2px 8px; font-size: 11px;")

    def _open_settings_dialog(self) -> None:
        dialog = ModelSettingsDialog(
            ollama_manager=self.ollama_manager,
            current_model=self.current_model,
            temperature=self.temperature,
            context_window=self.context_window,
            max_tokens=self.max_tokens,
            top_k=self.top_k,
            min_similarity=self.min_similarity,
            parent=self,
        )
        if dialog.exec():
            settings = dialog.get_settings()
            self.current_model = str(settings["model"])
            self.temperature = float(settings["temperature"])
            self.context_window = int(settings["context_window"])
            self.max_tokens = int(settings["max_tokens"])
            self.top_k = int(settings["top_k"])
            self.min_similarity = float(settings["min_similarity"])
            self.update_connection_status()

    def start_new_conversation(self) -> None:
        """Reset message widgets and create a fresh conversation in SQLite."""
        self.stop_generation()
        self._clear_message_widgets()
        self.current_conversation = self.conversation_repo.create_conversation(
            title="New Conversation",
            model_name=self.current_model,
        )
        if self.current_conversation.id:
            self.conversation_changed.emit(self.current_conversation.id)

    def load_conversation(self, conversation_id: int) -> None:
        """Load an existing conversation thread and render its messages."""
        self.stop_generation()
        self._clear_message_widgets()

        conv = self.conversation_repo.get_conversation(conversation_id)
        if not conv:
            return

        self.current_conversation = conv
        self.current_model = conv.selected_model
        messages = self.conversation_repo.get_messages(conversation_id)
        for msg in messages:
            self._append_message_widget(msg.role, msg.content, msg.citations)

        self._scroll_to_bottom()
        self.update_connection_status()

    def _clear_message_widgets(self) -> None:
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _append_message_widget(
        self,
        role: str,
        content: str = "",
        citations: Sequence[Citation] | None = None,
    ) -> ChatMessageWidget:
        widget = ChatMessageWidget(role=role, content=content, citations=citations, parent=self.messages_container)
        widget.citation_activated.connect(self.citation_navigated)
        widget.view_page_requested.connect(self._on_view_page_requested)
        # Insert before bottom stretch
        self.messages_layout.insertWidget(self.messages_layout.count() - 1, widget)
        self._scroll_to_bottom()
        return widget

    def _scroll_to_bottom(self) -> None:
        from PySide6.QtCore import QTimer
        # Use single-shot timer to allow layout recalculation to take effect before scrolling
        QTimer.singleShot(10, lambda: self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        ))

    def send_message(self) -> None:
        """Trigger question processing and start asynchronous ChatWorker."""
        text = self.input_edit.toPlainText().strip()
        if not text:
            return

        # Check Ollama server availability
        if not self.ollama_manager.is_server_running():
            # Try to start server once
            started = False
            try:
                started = self.ollama_manager.start_server()
            except Exception:
                pass

            if not started:
                QMessageBox.warning(
                    self,
                    "Ollama Not Running",
                    "The local Ollama server is not running.\n\n"
                    "Please start Ollama from your Start Menu or command prompt:\n"
                    "  ollama serve\n\n"
                    f"Model storage: {self.ollama_manager.models_dir}",
                )
                self.update_connection_status()
                return

        # Ensure active conversation exists
        if not self.current_conversation or self.current_conversation.id is None:
            title = text[:36] + ("..." if len(text) > 36 else "")
            self.current_conversation = self.conversation_repo.create_conversation(
                title=title,
                model_name=self.current_model,
            )
            if self.current_conversation.id:
                self.conversation_changed.emit(self.current_conversation.id)
        elif self.current_conversation.message_count == 0:
            # Set descriptive title from first prompt
            new_title = text[:36] + ("..." if len(text) > 36 else "")
            self.conversation_repo.update_conversation_title(self.current_conversation.id, new_title)
            self.conversation_changed.emit(self.current_conversation.id)

        # Persist and display user message
        assert self.current_conversation.id is not None
        self.conversation_repo.add_message(
            conversation_id=self.current_conversation.id,
            role="user",
            content=text,
        )
        self._append_message_widget("user", text)
        self.input_edit.clear()

        # Build conversation history turns
        history_msgs = self.conversation_repo.get_messages(self.current_conversation.id)
        history_dicts = [
            {"role": m.role, "content": m.content}
            for m in history_msgs[:-1]  # Exclude current question which is passed explicitly
        ]

        # Determine book scope
        selected_book = self.book_combo.currentData()
        book_ids = [int(selected_book)] if selected_book is not None else None

        # Prepare streaming response widget
        self._streaming_text_accum = ""
        self._streaming_message_widget = self._append_message_widget("assistant", "")

        # Toggle UI controls for generating state
        self.send_btn.setVisible(False)
        self.stop_btn.setVisible(True)
        self.input_edit.setEnabled(False)
        self.thinking_label.setText("Searching library for relevant excerpts...")
        self.thinking_label.setVisible(True)

        # Determine RAG execution parameters
        retrieval_mode = self.mode_combo.currentData() if hasattr(self, "mode_combo") else "hybrid"
        answer_style = self.style_combo.currentData() if hasattr(self, "style_combo") else "detailed"
        use_reranker = self.rerank_check.isChecked() if hasattr(self, "rerank_check") else False

        # Launch background worker
        self._current_worker = ChatWorker(
            rag_pipeline=self.rag_pipeline,
            question=text,
            book_ids=book_ids,
            top_k=self.top_k,
            min_similarity=self.min_similarity,
            conversation_history=history_dicts,
            model=self.current_model,
            temperature=self.temperature,
            retrieval_mode=retrieval_mode or "hybrid",
            use_reranker=use_reranker,
            answer_style=answer_style or "detailed",
            expand_neighbors=True,
            conversation_id=self.current_conversation.id,
            parent=self,
        )
        self._current_worker.status_changed.connect(self._on_status_changed)
        self._current_worker.token_received.connect(self._on_token_received)
        self._current_worker.retrieval_completed.connect(self._on_retrieval_completed)
        self._current_worker.excerpts_ready.connect(self._on_excerpts_ready)
        self._current_worker.generation_finished.connect(self._on_generation_finished)
        self._current_worker.generation_failed.connect(self._on_generation_failed)
        self._current_worker.generation_cancelled.connect(self._on_generation_cancelled)
        self._current_worker.start()

    def _open_diagnostics_dialog(self) -> None:
        """Display the modal RAG diagnostics trace for inspection."""
        diag = getattr(self.rag_pipeline, "last_diagnostics", {})
        dlg = RagDiagnosticsDialog(diag, self)
        dlg.exec()

    def _open_memory_dialog(self) -> None:
        """Open the modal dialog displaying active conversation memory and rolling summary."""
        if not self.current_conversation or self.current_conversation.id is None:
            QMessageBox.information(
                self,
                "No Active Conversation",
                "Please start a conversation to view and manage its memory.",
            )
            return

        from app.gui.conversation_memory_dialog import ConversationMemoryDialog

        dlg = ConversationMemoryDialog(
            conversation_id=self.current_conversation.id,
            context_manager=self.context_manager,
            parent=self,
        )
        dlg.exec()

    def _get_or_create_learning_service(self):
        """Retrieve or lazily instantiate the LearningFeatureService."""
        if self.learning_service is not None:
            return self.learning_service

        from app.ai.learning_service import LearningFeatureService

        self.learning_service = LearningFeatureService(
            hybrid_retriever=self.rag_pipeline.retriever,
            llm_client=self.rag_pipeline.llm_client,
            context_builder=self.rag_pipeline.context_builder,
            reranker=getattr(self.rag_pipeline, "reranker", None),
            context_manager=self.context_manager,
            book_repo=self.book_repo,
        )
        return self.learning_service

    def _open_summary_dialog(self) -> None:
        """Open the grounded summary generation dialog."""
        service = self._get_or_create_learning_service()
        selected_book = self.book_combo.currentData()
        book_ids = [int(selected_book)] if selected_book is not None else None
        conv_id = self.current_conversation.id if self.current_conversation else None

        from app.gui.summary_dialog import SummaryDialog

        dlg = SummaryDialog(
            learning_service=service,
            book_ids=book_ids,
            conversation_id=conv_id,
            parent=self,
        )
        dlg.exec()

    def _open_explanation_dialog(self) -> None:
        """Open the structured pedagogical explanation dialog."""
        service = self._get_or_create_learning_service()
        selected_book = self.book_combo.currentData()
        book_ids = [int(selected_book)] if selected_book is not None else None
        conv_id = self.current_conversation.id if self.current_conversation else None

        from app.gui.explanation_dialog import ExplanationDialog

        dlg = ExplanationDialog(
            learning_service=service,
            book_ids=book_ids,
            conversation_id=conv_id,
            parent=self,
        )
        dlg.exec()

    def _open_mcq_dialog(self) -> None:
        """Open the interactive Multiple Choice Questions (MCQ) quiz dialog."""
        service = self._get_or_create_learning_service()
        selected_book = self.book_combo.currentData()
        book_ids = [int(selected_book)] if selected_book is not None else None
        conv_id = self.current_conversation.id if self.current_conversation else None

        from app.gui.mcq_dialog import MCQDialog

        dlg = MCQDialog(
            learning_service=service,
            book_ids=book_ids,
            conversation_id=conv_id,
            parent=self,
        )
        dlg.exec()

    def stop_generation(self) -> None:
        """Halt streaming generation worker safely."""
        worker = self._current_worker
        if worker and worker.isRunning():
            worker.request_cancel()
            # Do not block GUI with immediate wait; wait briefly then let finished signal clean up
            worker.wait(1000)
            if worker.isRunning():
                worker.terminate()
                worker.wait(500)
        self._current_worker = None
        self._reset_input_ui()

    def _reset_input_ui(self) -> None:
        self.send_btn.setVisible(True)
        self.stop_btn.setVisible(False)
        self.input_edit.setEnabled(True)
        self.input_edit.setFocus()
        self.thinking_label.setVisible(False)

    def _on_status_changed(self, msg: str) -> None:
        self.thinking_label.setText(msg)

    def _on_token_received(self, token: str) -> None:
        self._streaming_text_accum += token
        if self._streaming_message_widget:
            self._streaming_message_widget.update_text(self._streaming_text_accum)
            self._scroll_to_bottom()

    def _on_retrieval_completed(self, citations: list) -> None:
        if self._streaming_message_widget:
            self._streaming_message_widget.set_citations(citations)

    def _on_excerpts_ready(self, excerpts: list) -> None:
        if self._streaming_message_widget:
            self._streaming_message_widget.set_excerpts(excerpts)

    def _on_view_page_requested(
        self,
        book_id: int,
        page_number: int,
        pdf_path: str = "",
        book_title: str = "",
        chunk_text: str = "",
    ) -> None:
        """Launch the dedicated PDF page viewer dialog for the source reference."""
        resolved_path = pdf_path
        if not resolved_path and self.book_repo is not None:
            try:
                book = self.book_repo.find_by_id(book_id)
                if book:
                    resolved_path = str(book.file_path)
                    if not book_title:
                        book_title = book.title
            except Exception:
                pass

        from app.gui.pdf_page_viewer import PdfPageViewerDialog

        dlg = PdfPageViewerDialog(
            pdf_path=resolved_path,
            page_number=page_number,
            book_title=book_title,
            chunk_text=chunk_text,
            parent=self,
        )
        dlg.exec()

    def _on_generation_finished(self, full_text: str) -> None:
        if not full_text.strip():
            self._on_generation_failed("The assistant returned an empty response.")
            return

        if self.current_conversation and self.current_conversation.id:
            citations = self._streaming_message_widget._citations if self._streaming_message_widget else []
            self.conversation_repo.add_message(
                conversation_id=self.current_conversation.id,
                role="assistant",
                content=full_text,
                citations=citations,
            )
        self._reset_input_ui()
        self._current_worker = None

    def _on_generation_failed(self, error_msg: str) -> None:
        err_text = f"⚠️ **Error generating response:**\n{error_msg}"
        if self._streaming_message_widget:
            self._streaming_message_widget.update_text(err_text)
        self._reset_input_ui()
        self._current_worker = None

    def _on_generation_cancelled(self) -> None:
        if self._streaming_message_widget:
            # Only add cancellation indicator if we actually stopped during active streaming
            base = self._streaming_text_accum.strip()
            if base:
                self._streaming_message_widget.update_text(
                    base + "\n\n*(Generation stopped by user)*"
                )
            else:
                self._streaming_message_widget.update_text("*(Generation stopped by user)*")
        self._reset_input_ui()
        self._current_worker = None
