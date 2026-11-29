"""Main desktop window for the Personal Local AI Book Assistant — Phase 7."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app.ai.llm_client import LLMClient
from app.ai.ollama_manager import OllamaManager
from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.conversation_repository import (
    ConversationRecord,
    ConversationRepository,
)
from app.database.models import BookChunk, BookPage, BookRecord, ChunkEmbedding
from app.gui.chat_widget import ChatWidget
from app.gui.model_settings_dialog import ModelSettingsDialog
from app.gui.pdf_viewer import PdfViewerWidget
from app.pdf.chunker import ChunkConfig
from app.pdf.chunking_worker import ChunkingWorker
from app.pdf.embedding_manager import EmbeddingModelConfig, LocalEmbeddingManager
from app.pdf.embedding_worker import EmbeddingWorker
from app.pdf.extractor import ExtractedPage
from app.memory.context_manager import ConversationContextManager
from app.memory.token_manager import MemoryTokenManager
from app.pdf.storage import PdfStorage
from app.pdf.validator import PdfValidationError, PdfValidator
from app.pdf.worker import PdfExtractionWorker
from app.rag.context_builder import ContextBuilder
from app.rag.fts_indexer import FTSIndexer
from app.rag.hybrid_retriever import HybridRetriever
from app.rag.rag_pipeline import RAGPipeline
from app.rag.reranker import LocalReranker
from app.rag.retriever import DocumentRetriever
from app.vectorstore.index_manager import VectorIndexManager
from app.vectorstore.indexing_worker import IndexingWorker
from app.vectorstore.vector_config import VectorIndexConfig


class MainWindow(QMainWindow):
    """Primary application window — Phase 7: Local LLM Integration & RAG Chat Interface."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config

        config.data_dir.mkdir(parents=True, exist_ok=True)
        config.models_dir.mkdir(parents=True, exist_ok=True)
        config.vectorstore_dir.mkdir(parents=True, exist_ok=True)

        self._repo = BookRepository(config.db_path)
        self._storage = PdfStorage(config.data_dir)
        self._embedding_manager = LocalEmbeddingManager(
            models_dir=config.models_dir,
            config=EmbeddingModelConfig(
                model_name=config.default_embedding_model,
                device=config.default_embedding_device,
                batch_size=config.default_embedding_batch_size,
                dimensions=config.default_embedding_dimensions,
            ),
        )

        self._vector_manager = VectorIndexManager(
            repository=self._repo,
            vectorstore_dir=config.vectorstore_dir,
            config=VectorIndexConfig(
                model_name=config.default_embedding_model,
                dimensions=config.default_embedding_dimensions,
            ),
        )

        # Phase 7 AI & RAG Subsystem
        self._ollama_manager = OllamaManager(
            api_url=config.ollama_api_url,
            install_dir=config.ollama_install_dir,
            models_dir=config.ollama_models_dir,
        )
        self._llm_client = LLMClient(
            api_url=config.ollama_api_url,
            default_model=config.default_llm_model,
            default_temperature=config.default_temperature,
            default_context_window=config.default_context_window,
            default_max_tokens=config.default_max_generation_tokens,
        )
        self._retriever = DocumentRetriever(
            embedding_manager=self._embedding_manager,
            vector_manager=self._vector_manager,
            default_top_k=config.default_search_top_k,
            default_min_similarity=config.default_similarity_threshold,
        )
        # Phase 8 Hybrid Retrieval and RAG Subsystem
        self._fts_indexer = FTSIndexer(self._repo)
        self._hybrid_retriever = HybridRetriever(
            doc_retriever=self._retriever,
            fts_indexer=self._fts_indexer,
            book_repo=self._repo,
            default_top_k=config.default_search_top_k,
        )
        self._reranker = LocalReranker(
            model_name=getattr(config, "default_reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            cache_dir=config.models_dir,
            enabled=True,
        )
        self._context_builder = ContextBuilder(
            max_context_tokens=1500,
            book_repo=self._repo,
        )
        self._conversation_repo = ConversationRepository(config.db_path)
        self._conversation_context_manager = ConversationContextManager(self._conversation_repo)
        self._memory_token_manager = MemoryTokenManager()
        self._rag_pipeline = RAGPipeline(
            retriever=self._hybrid_retriever,
            llm_client=self._llm_client,
            context_builder=self._context_builder,
            reranker=self._reranker,
            context_manager=self._conversation_context_manager,
            token_manager=self._memory_token_manager,
        )
        # Phase 11 Learning Features Subsystem
        from app.ai.learning_service import LearningFeatureService
        self._learning_service = LearningFeatureService(
            hybrid_retriever=self._hybrid_retriever,
            llm_client=self._llm_client,
            context_builder=self._context_builder,
            reranker=self._reranker,
            context_manager=self._conversation_context_manager,
            book_repo=self._repo,
        )

        self._selected_book_id: int | None = None

        # Queues and active workers
        self._extraction_queue: list[int] = []
        self._active_extraction_worker: PdfExtractionWorker | None = None

        self._chunking_queue: list[int] = []
        self._active_chunking_worker: ChunkingWorker | None = None

        self._embedding_queue: list[int] = []
        self._active_embedding_worker: EmbeddingWorker | None = None

        self._indexing_queue: list[int] = []
        self._active_indexing_worker: IndexingWorker | None = None

        self._setup_window()
        self._create_menu_bar()
        self._create_central_layout()
        self._create_status_bar()
        self._apply_styles()

        self._refresh_book_list()
        self._refresh_conversation_list()

    @property
    def config(self) -> AppConfig:
        """Return the immutable application configuration."""
        return self._config

    @property
    def repository(self) -> BookRepository:
        """Return the shared book repository."""
        return self._repo

    @property
    def vector_manager(self) -> VectorIndexManager:
        """Return the vector index manager."""
        return self._vector_manager

    @property
    def ollama_manager(self) -> OllamaManager:
        """Return the Ollama manager."""
        return self._ollama_manager

    @property
    def rag_pipeline(self) -> RAGPipeline:
        """Return the RAG pipeline."""
        return self._rag_pipeline

    @property
    def learning_service(self) -> LearningFeatureService:
        """Return the Phase 11 learning features service."""
        return self._learning_service

    @property
    def conversation_repository(self) -> ConversationRepository:
        """Return the conversation repository."""
        return self._conversation_repo

    @property
    def selected_book_id(self) -> int | None:
        """Return the currently selected book ID, if any."""
        return self._selected_book_id

    # ------------------------------------------------------------------
    # Window setup & menu bar
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        self.setWindowTitle(self._config.app_name)
        self.resize(self._config.window_width, self._config.window_height)
        self.setMinimumSize(
            self._config.min_window_width,
            self._config.min_window_height,
        )

    def _create_menu_bar(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")

        self.add_book_action = QAction("Add PDF Book...", self)
        self.add_book_action.setShortcut("Ctrl+O")
        self.add_book_action.setStatusTip(
            "Select one or more PDF files to add to your library"
        )
        self.add_book_action.triggered.connect(self._on_add_book)
        file_menu.addAction(self.add_book_action)

        self.remove_book_action = QAction("Remove Selected Book", self)
        self.remove_book_action.setShortcut("Del")
        self.remove_book_action.setStatusTip(
            "Remove the selected book from the library"
        )
        self.remove_book_action.setEnabled(False)
        self.remove_book_action.triggered.connect(self._on_remove_book)
        file_menu.addAction(self.remove_book_action)

        file_menu.addSeparator()

        self.exit_action = QAction("E&xit", self)
        self.exit_action.setShortcut("Ctrl+Q")
        self.exit_action.setStatusTip("Close the application")
        self.exit_action.triggered.connect(self.close)
        file_menu.addAction(self.exit_action)

        view_menu = menu_bar.addMenu("&View")
        self.toggle_sidebar_action = QAction("Show &Sidebar", self)
        self.toggle_sidebar_action.setCheckable(True)
        self.toggle_sidebar_action.setChecked(True)
        self.toggle_sidebar_action.setShortcut("Ctrl+B")
        self.toggle_sidebar_action.setStatusTip(
            "Show or hide the navigation sidebar"
        )
        self.toggle_sidebar_action.toggled.connect(self._toggle_sidebar)
        view_menu.addAction(self.toggle_sidebar_action)

        tools_menu = menu_bar.addMenu("&Tools")
        self.rebuild_index_action = QAction("Rebuild Vector Index", self)
        self.rebuild_index_action.setStatusTip(
            "Rebuild the FAISS vector index from all SQLite embeddings"
        )
        self.rebuild_index_action.triggered.connect(self._on_rebuild_index)
        tools_menu.addAction(self.rebuild_index_action)

        self.rebuild_fts_action = QAction("Rebuild Full-Text (FTS5) Index", self)
        self.rebuild_fts_action.setStatusTip(
            "Rebuild the SQLite FTS5 lexical full-text search index"
        )
        self.rebuild_fts_action.triggered.connect(self._on_rebuild_fts_index)
        tools_menu.addAction(self.rebuild_fts_action)

        self.index_stats_action = QAction("Vector Index &Statistics", self)
        self.index_stats_action.setStatusTip("View vector index diagnostic statistics")
        self.index_stats_action.triggered.connect(self._on_show_index_stats)
        tools_menu.addAction(self.index_stats_action)

        self.rag_diagnostics_action = QAction("&RAG Diagnostics Trace...", self)
        self.rag_diagnostics_action.setStatusTip(
            "Inspect query understanding, RRF scores, and grounding trace"
        )
        self.rag_diagnostics_action.triggered.connect(self._show_rag_diagnostics)
        tools_menu.addAction(self.rag_diagnostics_action)

        self.conversation_memory_action = QAction("&Conversation Memory Summary...", self)
        self.conversation_memory_action.setStatusTip(
            "Inspect active conversation memory, tracked concepts, and rolling summary"
        )
        self.conversation_memory_action.triggered.connect(self._show_conversation_memory)
        tools_menu.addAction(self.conversation_memory_action)

        tools_menu.addSeparator()

        self.summary_action = QAction("Generate &Summary...", self)
        self.summary_action.setStatusTip("Generate grounded bulleted summaries from book content")
        self.summary_action.triggered.connect(self._show_summary_dialog)
        tools_menu.addAction(self.summary_action)

        self.explanation_action = QAction("&Explain Topic / Concept...", self)
        self.explanation_action.setStatusTip("Generate structured explanations grounded in book content")
        self.explanation_action.triggered.connect(self._show_explanation_dialog)
        tools_menu.addAction(self.explanation_action)

        self.mcq_action = QAction("Practice &MCQs / Quiz...", self)
        self.mcq_action.setStatusTip("Generate interactive multiple choice questions and quizzes")
        self.mcq_action.triggered.connect(self._show_mcq_dialog)
        tools_menu.addAction(self.mcq_action)

        tools_menu.addSeparator()

        self.ai_settings_action = QAction("AI & Model &Settings...", self)
        self.ai_settings_action.setStatusTip("Configure Ollama model, temperature, and retrieval parameters")
        self.ai_settings_action.triggered.connect(self._show_ai_settings)
        tools_menu.addAction(self.ai_settings_action)

        help_menu = menu_bar.addMenu("&Help")
        self.about_action = QAction("&About", self)
        self.about_action.setStatusTip("About this application")
        self.about_action.triggered.connect(self._show_about_dialog)
        help_menu.addAction(self.about_action)

    # ------------------------------------------------------------------
    # Central layout
    # ------------------------------------------------------------------

    def _create_central_layout(self) -> None:
        central_widget = QWidget(self)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.header_bar = self._create_header()
        root_layout.addWidget(self.header_bar)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central_widget)
        self.main_splitter.setHandleWidth(1)

        self.sidebar = self._create_sidebar()
        self.workspace_area = self._create_workspace_area()

        self.main_splitter.addWidget(self.sidebar)
        self.main_splitter.addWidget(self.workspace_area)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([270, 930])

        root_layout.addWidget(self.main_splitter, stretch=1)
        self.setCentralWidget(central_widget)

    def _create_header(self) -> QFrame:
        header = QFrame(self)
        header.setObjectName("HeaderBar")
        header.setFixedHeight(56)

        layout = QHBoxLayout(header)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(12)

        title_label = QLabel(self._config.app_name, header)
        title_label.setObjectName("HeaderTitle")
        layout.addWidget(title_label)

        layout.addStretch(1)

        phase_badge = QLabel(self._config.phase_label, header)
        phase_badge.setObjectName("PhaseBadge")
        layout.addWidget(phase_badge)

        return header

    def _create_sidebar(self) -> QFrame:
        sidebar = QFrame(self)
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(220)
        sidebar.setMaximumWidth(360)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 14, 12, 14)
        layout.setSpacing(10)

        library_label = QLabel("Book Library", sidebar)
        library_label.setObjectName("SectionTitle")
        layout.addWidget(library_label)

        self.add_book_button = QPushButton("+ Add PDF Book", sidebar)
        self.add_book_button.setObjectName("AddBookButton")
        self.add_book_button.setToolTip(
            "Select PDF files to add to your library (Ctrl+O)"
        )
        self.add_book_button.clicked.connect(self._on_add_book)
        layout.addWidget(self.add_book_button)

        self.book_list = QListWidget(sidebar)
        self.book_list.setObjectName("BookList")
        self.book_list.currentItemChanged.connect(self._on_book_selection_changed)
        layout.addWidget(self.book_list, stretch=1)

        self.remove_book_button = QPushButton("Remove Selected Book", sidebar)
        self.remove_book_button.setObjectName("RemoveBookButton")
        self.remove_book_button.setEnabled(False)
        self.remove_book_button.setToolTip(
            "Remove the selected book from the library"
        )
        self.remove_book_button.clicked.connect(self._on_remove_book)
        layout.addWidget(self.remove_book_button)

        conversations_label = QLabel("Recent Conversations", sidebar)
        conversations_label.setObjectName("SectionTitle")
        layout.addWidget(conversations_label)

        self.conversation_list = QListWidget(sidebar)
        self.conversation_list.setObjectName("ConversationList")
        self.conversation_list.itemClicked.connect(self._on_conversation_selected)
        layout.addWidget(self.conversation_list, stretch=1)
        self.conversation_list_placeholder = self.conversation_list

        self.settings_button = QPushButton("AI & Model Settings", sidebar)
        self.settings_button.setEnabled(True)
        self.settings_button.setToolTip("Configure local Ollama LLM and RAG parameters")
        self.settings_button.clicked.connect(self._show_ai_settings)
        layout.addWidget(self.settings_button)

        return sidebar

    def _create_workspace_area(self) -> QFrame:
        workspace = QFrame(self)
        workspace.setObjectName("WorkspaceArea")

        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)

        # Workspace header row with view switcher & pipeline action buttons
        heading_row = QHBoxLayout()
        self.workspace_heading = QLabel("Document Workspace", workspace)
        self.workspace_heading.setObjectName("WorkspaceHeading")
        heading_row.addWidget(self.workspace_heading)

        # View mode buttons
        self.doc_view_button = QPushButton("📖 Document Viewer", workspace)
        self.doc_view_button.setObjectName("DocViewButton")
        self.doc_view_button.setCheckable(True)
        self.doc_view_button.setChecked(True)
        self.doc_view_button.clicked.connect(self._switch_to_doc_view)
        heading_row.addWidget(self.doc_view_button)

        self.chat_view_button = QPushButton("💬 AI Assistant Chat", workspace)
        self.chat_view_button.setObjectName("ChatViewButton")
        self.chat_view_button.setCheckable(True)
        self.chat_view_button.clicked.connect(self._switch_to_chat_view)
        heading_row.addWidget(self.chat_view_button)

        heading_row.addStretch(1)

        self.book_status_label = QLabel("", workspace)
        self.book_status_label.setObjectName("BookStatusLabel")
        self.book_status_label.setVisible(False)
        heading_row.addWidget(self.book_status_label)

        self.extract_button = QPushButton("Extract Text", workspace)
        self.extract_button.setObjectName("ExtractButton")
        self.extract_button.setVisible(False)
        self.extract_button.clicked.connect(self._on_extract_selected_book)
        heading_row.addWidget(self.extract_button)

        self.chunk_button = QPushButton("Chunk Text", workspace)
        self.chunk_button.setObjectName("ChunkButton")
        self.chunk_button.setVisible(False)
        self.chunk_button.clicked.connect(self._on_chunk_selected_book)
        heading_row.addWidget(self.chunk_button)

        self.embed_button = QPushButton("Generate Embeddings", workspace)
        self.embed_button.setObjectName("EmbedButton")
        self.embed_button.setVisible(False)
        self.embed_button.clicked.connect(self._on_embed_selected_book)
        heading_row.addWidget(self.embed_button)

        self.index_button = QPushButton("Index Vectors", workspace)
        self.index_button.setObjectName("IndexButton")
        self.index_button.setVisible(False)
        self.index_button.clicked.connect(self._on_index_selected_book)
        heading_row.addWidget(self.index_button)

        layout.addLayout(heading_row)

        # Stacked widget: 0 = welcome card, 1 = PDF viewer, 2 = AI Chat widget
        self.workspace_stack = QStackedWidget(workspace)

        self.detail_card = QFrame(self.workspace_stack)
        self.detail_card.setObjectName("PlaceholderCard")
        detail_layout = QVBoxLayout(self.detail_card)
        detail_layout.setContentsMargins(28, 28, 28, 28)
        detail_layout.setSpacing(12)
        detail_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.detail_title_label = QLabel(
            "Personal Local AI Book Assistant",
            self.detail_card,
        )
        self.detail_title_label.setObjectName("CardTitle")
        self.detail_title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail_layout.addWidget(self.detail_title_label)

        self.detail_body_label = QLabel("", self.detail_card)
        self.detail_body_label.setObjectName("CardBody")
        self.detail_body_label.setWordWrap(True)
        self.detail_body_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        detail_layout.addWidget(self.detail_body_label)
        self._show_welcome_card()

        self.workspace_stack.addWidget(self.detail_card)

        self.pdf_viewer = PdfViewerWidget(self.workspace_stack)
        self.workspace_stack.addWidget(self.pdf_viewer)

        # AI Chat Interface (Index 2)
        self.chat_widget = ChatWidget(
            rag_pipeline=self._rag_pipeline,
            ollama_manager=self._ollama_manager,
            conversation_repo=self._conversation_repo,
            book_repo=self._repo,
            default_model=self._config.default_llm_model,
            learning_service=self._learning_service,
            parent=self.workspace_stack,
        )
        self.chat_widget.citation_navigated.connect(self._on_citation_navigated)
        self.chat_widget.conversation_changed.connect(lambda _: self._refresh_conversation_list())
        self.workspace_stack.addWidget(self.chat_widget)

        layout.addWidget(self.workspace_stack, stretch=1)

        # Composer bar — interactive quick input to jump into AI chat
        composer_frame = QFrame(workspace)
        composer_frame.setObjectName("ComposerBar")
        composer_layout = QHBoxLayout(composer_frame)
        composer_layout.setContentsMargins(10, 8, 10, 8)
        composer_layout.setSpacing(8)

        self.composer_input = QLineEdit(composer_frame)
        self.composer_input.setPlaceholderText(
            "Ask a question about the active book or entire library... (Press Enter to send)"
        )
        self.composer_input.setEnabled(True)
        self.composer_input.returnPressed.connect(self._on_composer_submit)
        composer_layout.addWidget(self.composer_input, stretch=1)

        self.send_button = QPushButton("Ask Assistant", composer_frame)
        self.send_button.setEnabled(True)
        self.send_button.clicked.connect(self._on_composer_submit)
        composer_layout.addWidget(self.send_button)

        layout.addWidget(composer_frame)
        self.composer_frame = composer_frame
        return workspace

    def _create_status_bar(self) -> None:
        status_bar = QStatusBar(self)
        self.extraction_progress_bar = QProgressBar(status_bar)
        self.extraction_progress_bar.setMaximumWidth(180)
        self.extraction_progress_bar.setFixedHeight(14)
        self.extraction_progress_bar.setVisible(False)
        status_bar.addPermanentWidget(self.extraction_progress_bar)
        status_bar.showMessage(f"Ready — {self._config.phase_label}")
        self.setStatusBar(status_bar)

    # ------------------------------------------------------------------
    # Book upload & removal
    # ------------------------------------------------------------------

    def _on_add_book(self) -> None:
        """Open a file dialog, validate, copy, register, and queue extraction."""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select PDF Book(s)",
            str(Path.home()),
            "PDF Files (*.pdf);;All Files (*)",
        )
        if not paths:
            return

        added_ids: list[int] = []
        errors: list[str] = []

        for raw_path in paths:
            source = Path(raw_path)
            try:
                PdfValidator.validate(source)
                self._check_duplicate(source)
                record = self._storage.import_pdf(source)
                saved = self._repo.add_book(record)
                if saved.id is not None:
                    added_ids.append(saved.id)
            except PdfValidationError as exc:
                errors.append(str(exc))

        self._refresh_book_list()
        for book_id in added_ids:
            self._enqueue_extraction(book_id)

        parts: list[str] = []
        if added_ids:
            noun = "book" if len(added_ids) == 1 else "books"
            parts.append(f"{len(added_ids)} {noun} added to the library.")
        if errors:
            parts.append(f"{len(errors)} file(s) skipped.")

        if parts:
            self.statusBar().showMessage("  ".join(parts), 6000)

        if errors:
            QMessageBox.warning(
                self,
                "Some Files Were Not Added",
                "\n\n".join(errors),
            )

    def _check_duplicate(self, source: Path) -> None:
        """Raise PdfValidationError if a book with the same original filename exists."""
        existing = self._repo.find_by_original_filename(source.name)
        if existing is not None:
            raise PdfValidationError(
                f"'{source.name}' is already in your library."
            )

    def _on_remove_book(self) -> None:
        """Ask for confirmation then delete the selected book, file, and FAISS vectors."""
        item = self.book_list.currentItem()
        if item is None:
            return

        book_id: int | None = item.data(Qt.ItemDataRole.UserRole)
        if book_id is None:
            return

        record = self._repo.find_by_id(book_id)
        if record is None:
            self._refresh_book_list()
            return

        answer = QMessageBox.question(
            self,
            "Remove Book",
            f"Remove '{record.title}' from the library?\n\n"
            "The PDF file, extracted text, chunks, embeddings, and vector index will be updated.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        # Cancel active workers if processing this book
        if book_id in self._extraction_queue:
            self._extraction_queue.remove(book_id)
        if self._active_extraction_worker is not None and self._active_extraction_worker.book_id == book_id:
            self._active_extraction_worker.request_cancel()
            self._active_extraction_worker.wait(3000)
            self._active_extraction_worker = None

        if book_id in self._chunking_queue:
            self._chunking_queue.remove(book_id)
        if self._active_chunking_worker is not None and self._active_chunking_worker.book_id == book_id:
            self._active_chunking_worker.request_cancel()
            self._active_chunking_worker.wait(3000)
            self._active_chunking_worker = None

        if book_id in self._embedding_queue:
            self._embedding_queue.remove(book_id)
        if self._active_embedding_worker is not None and self._active_embedding_worker.book_id == book_id:
            self._active_embedding_worker.request_cancel()
            self._active_embedding_worker.wait(3000)
            self._active_embedding_worker = None

        if book_id in self._indexing_queue:
            self._indexing_queue.remove(book_id)

        if self._selected_book_id == book_id:
            self.pdf_viewer.clear()
            self._selected_book_id = None

        # Synchronize vector store deletion before deleting SQLite records
        self._vector_manager.synchronize_book_deletion(book_id)

        self._storage.delete_pdf(record.stored_filename)
        self._repo.delete_book(book_id)
        self._refresh_book_list()
        self._show_welcome_card()
        self.statusBar().showMessage(
            f"'{record.title}' removed from library and vector index.", 5000
        )

    # ------------------------------------------------------------------
    # Book selection & PDF viewer
    # ------------------------------------------------------------------

    def _on_book_selection_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        """Open the selected book in the integrated PDF viewer."""
        book_id: int | None = (
            current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        )
        has_selection = book_id is not None
        self.remove_book_button.setEnabled(has_selection)
        self.remove_book_action.setEnabled(has_selection)
        self._selected_book_id = book_id

        if not has_selection or book_id is None:
            self.pdf_viewer.clear()
            self._show_welcome_card()
            return

        record = self._repo.find_by_id(book_id)
        if record is None:
            self.pdf_viewer.clear()
            self._show_welcome_card()
            return

        self._repo.touch_last_accessed(book_id)
        self._display_selected_book(record)

    def _display_selected_book(self, record: BookRecord) -> None:
        pdf_path = record.file_path
        if not pdf_path.exists():
            self.pdf_viewer.clear()
            self._show_missing_file_card(record)
            return

        pages = self._repo.get_pages(record.id) if record.id is not None else []
        chunks = self._repo.get_chunks(record.id) if record.id is not None else []
        self.pdf_viewer.load_book(pdf_path, extracted_pages=pages, chunks=chunks)
        self.workspace_heading.setText(record.title)
        self._update_book_status_header(record)
        self.workspace_stack.setCurrentWidget(self.pdf_viewer)

        # Automatically extract if pending and not yet processed
        if (
            record.id is not None
            and record.processing_status == "pending"
            and not self._repo.has_extracted_pages(record.id)
        ):
            self._enqueue_extraction(record.id)

    def _update_book_status_header(self, record: BookRecord) -> None:
        extract_map = {
            "completed": "Extracted ✓",
            "processing": "Extracting...",
            "pending": "Extraction Pending",
            "failed": "Extraction Failed",
        }
        chunk_map = {
            "completed": f"{record.chunk_count} Chunks ✓",
            "processing": "Chunking...",
            "pending": "Not Chunked",
            "failed": "Chunking Failed",
        }
        embed_map = {
            "completed": f"{record.embedding_count} Embeddings ✓",
            "processing": "Embedding...",
            "pending": "Not Embedded",
            "failed": "Embedding Failed",
        }

        extract_text = extract_map.get(record.processing_status, record.processing_status)
        chunk_text = chunk_map.get(record.chunking_status, record.chunking_status)
        embed_text = embed_map.get(record.embedding_status, record.embedding_status)

        self.book_status_label.setText(
            f"{record.human_size()}  ·  {record.page_count}p  ·  {extract_text}  ·  {chunk_text}  ·  {embed_text}"
        )
        self.book_status_label.setVisible(True)

        # Extraction controls
        self.extract_button.setVisible(True)
        self.extract_button.setEnabled(record.processing_status != "processing")
        self.extract_button.setText(
            "Re-extract Text" if record.processing_status == "completed" else "Extract Text"
        )

        # Chunking controls
        self.chunk_button.setVisible(True)
        can_chunk = (
            record.processing_status == "completed"
            and record.chunking_status != "processing"
        )
        self.chunk_button.setEnabled(can_chunk)
        self.chunk_button.setText(
            "Re-chunk Text" if record.chunking_status == "completed" else "Chunk Text"
        )

        # Embedding controls
        self.embed_button.setVisible(True)
        can_embed = (
            record.chunking_status == "completed"
            and record.chunk_count > 0
            and record.embedding_status != "processing"
        )
        self.embed_button.setEnabled(can_embed)
        self.embed_button.setText(
            "Re-generate Embeddings"
            if record.embedding_status == "completed"
            else "Generate Embeddings"
        )

        # Vector indexing controls
        self.index_button.setVisible(True)
        can_index = (
            record.embedding_status == "completed"
            and record.embedding_count > 0
            and self._active_indexing_worker is None
        )
        self.index_button.setEnabled(can_index)

    def _show_missing_file_card(self, record: BookRecord) -> None:
        self.workspace_heading.setText("Document Workspace")
        self.book_status_label.setVisible(False)
        self.extract_button.setVisible(False)
        self.chunk_button.setVisible(False)
        self.embed_button.setVisible(False)
        self.index_button.setVisible(False)
        self.detail_title_label.setText(f"{record.title} — File Missing")
        self.detail_body_label.setText(
            f"The stored PDF file '{record.stored_filename}' could not be found on disk.\n"
            f"Expected path: {record.stored_file_path}\n\n"
            "You can remove this entry from the library using 'Remove Selected Book'."
        )
        self.workspace_stack.setCurrentWidget(self.detail_card)

    def _show_welcome_card(self) -> None:
        self.workspace_heading.setText("Document Workspace")
        self.book_status_label.setVisible(False)
        self.extract_button.setVisible(False)
        self.chunk_button.setVisible(False)
        self.embed_button.setVisible(False)
        self.index_button.setVisible(False)
        self.detail_title_label.setText("Personal Local AI Book Assistant")
        self.detail_body_label.setText(
            "Add or select a PDF book from the sidebar to read it, extract text, and build vector indexes.\n\n"
            "Planned for upcoming phases:\n"
            "• Local Ollama LLM chat with page citations and conversational memory\n"
            "• Book summaries and practice question generation"
        )
        self.workspace_stack.setCurrentWidget(self.detail_card)

    # ------------------------------------------------------------------
    # Background text extraction queue
    # ------------------------------------------------------------------

    def _on_extract_selected_book(self) -> None:
        if self._selected_book_id is None:
            return
        self._enqueue_extraction(self._selected_book_id, force=True)

    def _enqueue_extraction(self, book_id: int, force: bool = False) -> None:
        if not force and self._repo.has_extracted_pages(book_id):
            return
        if self._active_extraction_worker is not None and self._active_extraction_worker.book_id == book_id:
            return
        if book_id not in self._extraction_queue:
            self._extraction_queue.append(book_id)
        self._start_next_extraction()

    def _start_next_extraction(self) -> None:
        if self._active_extraction_worker is not None or not self._extraction_queue:
            return

        book_id = self._extraction_queue.pop(0)
        record = self._repo.find_by_id(book_id)
        if record is None or not record.file_path.exists():
            self._start_next_extraction()
            return

        self._repo.update_processing_status(book_id, "processing", error=None)
        self._refresh_book_list(preserve_selection=True)
        if self._selected_book_id == book_id:
            updated = self._repo.find_by_id(book_id)
            if updated is not None:
                self._update_book_status_header(updated)

        self.extraction_progress_bar.setRange(0, max(1, record.page_count))
        self.extraction_progress_bar.setValue(0)
        self.extraction_progress_bar.setVisible(True)
        self.statusBar().showMessage(f"Extracting text from '{record.title}'...")

        worker = PdfExtractionWorker(book_id=book_id, pdf_path=record.file_path, parent=self)
        worker.progress.connect(self._on_extraction_progress)
        worker.finished_book.connect(self._on_extraction_finished)
        worker.failed_book.connect(self._on_extraction_failed)
        worker.finished.connect(self._on_extraction_worker_finished)
        self._active_extraction_worker = worker
        worker.start()

    def _on_extraction_progress(
        self, book_id: int, current_page: int, total_pages: int
    ) -> None:
        self.extraction_progress_bar.setRange(0, max(1, total_pages))
        self.extraction_progress_bar.setValue(current_page)
        self.statusBar().showMessage(
            f"Extracting text (page {current_page}/{total_pages})..."
        )

    def _on_extraction_finished(
        self, book_id: int, extracted: list[ExtractedPage]
    ) -> None:
        pages = [
            BookPage(
                id=None,
                book_id=book_id,
                page_number=p.page_number,
                text_content=p.text_content,
                char_count=p.char_count,
            )
            for p in extracted
        ]
        self._repo.save_pages(book_id, pages)
        self._refresh_book_list(preserve_selection=True)

        record = self._repo.find_by_id(book_id)
        if self._selected_book_id == book_id and record is not None:
            self.pdf_viewer.set_extracted_pages(self._repo.get_pages(book_id))
            self._update_book_status_header(record)

        title = record.title if record else f"Book #{book_id}"
        self.statusBar().showMessage(
            f"Text extraction completed for '{title}' ({len(pages)} pages).",
            5000,
        )

        # Automatically enqueue chunking after successful extraction
        self._enqueue_chunking(book_id)

    def _on_extraction_failed(self, book_id: int, error_message: str) -> None:
        self._repo.update_processing_status(book_id, "failed", error=error_message)
        self._refresh_book_list(preserve_selection=True)

        record = self._repo.find_by_id(book_id)
        if self._selected_book_id == book_id and record is not None:
            self._update_book_status_header(record)

        self.statusBar().showMessage(f"Text extraction failed: {error_message}", 6000)

    def _on_extraction_worker_finished(self) -> None:
        self._active_extraction_worker = None
        if not self._has_active_pipeline():
            self.extraction_progress_bar.setVisible(False)
        else:
            self._start_next_extraction()

    # ------------------------------------------------------------------
    # Background text chunking queue
    # ------------------------------------------------------------------

    def _on_chunk_selected_book(self) -> None:
        if self._selected_book_id is None:
            return
        self._enqueue_chunking(self._selected_book_id, force=True)

    def _enqueue_chunking(self, book_id: int, force: bool = False) -> None:
        if not force and self._repo.has_chunks(book_id):
            return
        if self._active_chunking_worker is not None and self._active_chunking_worker.book_id == book_id:
            return
        if book_id not in self._chunking_queue:
            self._chunking_queue.append(book_id)
        self._start_next_chunking()

    def _start_next_chunking(self) -> None:
        if self._active_chunking_worker is not None or not self._chunking_queue:
            return

        book_id = self._chunking_queue.pop(0)
        record = self._repo.find_by_id(book_id)
        if record is None or record.processing_status != "completed":
            self._start_next_chunking()
            return

        pages = self._repo.get_pages(book_id)
        self._repo.update_chunking_status(book_id, "processing")
        self._refresh_book_list(preserve_selection=True)
        if self._selected_book_id == book_id:
            updated = self._repo.find_by_id(book_id)
            if updated is not None:
                self._update_book_status_header(updated)

        self.extraction_progress_bar.setRange(0, max(1, len(pages)))
        self.extraction_progress_bar.setValue(0)
        self.extraction_progress_bar.setVisible(True)
        self.statusBar().showMessage(f"Chunking text for '{record.title}'...")

        chunk_config = ChunkConfig(
            chunk_size=self._config.default_chunk_size,
            chunk_overlap=self._config.default_chunk_overlap,
        )
        worker = ChunkingWorker(
            book_id=book_id,
            pages=pages,
            config=chunk_config,
            parent=self,
        )
        worker.progress.connect(self._on_chunking_progress)
        worker.finished_book.connect(self._on_chunking_finished)
        worker.failed_book.connect(self._on_chunking_failed)
        worker.finished.connect(self._on_chunking_worker_finished)
        self._active_chunking_worker = worker
        worker.start()

    def _on_chunking_progress(
        self, book_id: int, current_step: int, total_steps: int
    ) -> None:
        self.extraction_progress_bar.setRange(0, max(1, total_steps))
        self.extraction_progress_bar.setValue(current_step)
        self.statusBar().showMessage(
            f"Chunking text (page {current_step}/{total_steps})..."
        )

    def _on_chunking_finished(
        self, book_id: int, chunks: list[BookChunk]
    ) -> None:
        self._repo.save_chunks(book_id, chunks)
        self._refresh_book_list(preserve_selection=True)

        record = self._repo.find_by_id(book_id)
        if self._selected_book_id == book_id and record is not None:
            self.pdf_viewer.set_chunks(self._repo.get_chunks(book_id))
            self._update_book_status_header(record)

        title = record.title if record else f"Book #{book_id}"
        self.statusBar().showMessage(
            f"Text chunking completed for '{title}' ({len(chunks)} chunks).",
            5000,
        )

        # Automatically enqueue embedding generation after successful chunking
        self._enqueue_embedding(book_id)

    def _on_chunking_failed(self, book_id: int, error_message: str) -> None:
        self._repo.update_chunking_status(book_id, "failed")
        self._refresh_book_list(preserve_selection=True)

        record = self._repo.find_by_id(book_id)
        if self._selected_book_id == book_id and record is not None:
            self._update_book_status_header(record)

        self.statusBar().showMessage(f"Text chunking failed: {error_message}", 6000)

    def _on_chunking_worker_finished(self) -> None:
        self._active_chunking_worker = None
        if not self._has_active_pipeline():
            self.extraction_progress_bar.setVisible(False)
        else:
            self._start_next_chunking()

    # ------------------------------------------------------------------
    # Background embedding generation queue (Phase 5)
    # ------------------------------------------------------------------

    def _on_embed_selected_book(self) -> None:
        if self._selected_book_id is None:
            return
        self._enqueue_embedding(self._selected_book_id, force=True)

    def _enqueue_embedding(self, book_id: int, force: bool = False) -> None:
        if not force and self._repo.has_embeddings(book_id, self._config.default_embedding_model):
            return
        if self._active_embedding_worker is not None and self._active_embedding_worker.book_id == book_id:
            return
        if book_id not in self._embedding_queue:
            self._embedding_queue.append(book_id)
        self._start_next_embedding()

    def _start_next_embedding(self) -> None:
        if self._active_embedding_worker is not None or not self._embedding_queue:
            return

        book_id = self._embedding_queue.pop(0)
        record = self._repo.find_by_id(book_id)
        if record is None or record.chunking_status != "completed":
            self._start_next_embedding()
            return

        chunks = self._repo.get_chunks(book_id)
        if not chunks:
            self._start_next_embedding()
            return

        self._repo.update_embedding_status(book_id, "processing")
        self._refresh_book_list(preserve_selection=True)
        if self._selected_book_id == book_id:
            updated = self._repo.find_by_id(book_id)
            if updated is not None:
                self._update_book_status_header(updated)

        self.extraction_progress_bar.setRange(0, max(1, len(chunks)))
        self.extraction_progress_bar.setValue(0)
        self.extraction_progress_bar.setVisible(True)
        self.statusBar().showMessage(f"Generating embeddings for '{record.title}'...")

        worker = EmbeddingWorker(
            book_id=book_id,
            chunks=chunks,
            embedding_manager=self._embedding_manager,
            parent=self,
        )
        worker.progress.connect(self._on_embedding_progress)
        worker.finished_book.connect(self._on_embedding_finished)
        worker.failed_book.connect(self._on_embedding_failed)
        worker.finished.connect(self._on_embedding_worker_finished)
        self._active_embedding_worker = worker
        worker.start()

    def _on_embedding_progress(
        self, book_id: int, processed: int, total: int
    ) -> None:
        self.extraction_progress_bar.setRange(0, max(1, total))
        self.extraction_progress_bar.setValue(processed)
        remaining = max(0, total - processed)
        self.statusBar().showMessage(
            f"Generating embeddings: {processed}/{total} chunks ({remaining} remaining)..."
        )

    def _on_embedding_finished(
        self, book_id: int, embeddings: list[ChunkEmbedding]
    ) -> None:
        self._repo.save_embeddings_batch(book_id, embeddings)
        self._repo.update_embedding_status(book_id, "completed", embedding_count=len(embeddings))
        self._refresh_book_list(preserve_selection=True)

        record = self._repo.find_by_id(book_id)
        if self._selected_book_id == book_id and record is not None:
            self._update_book_status_header(record)

        title = record.title if record else f"Book #{book_id}"
        self.statusBar().showMessage(
            f"Embedding generation completed for '{title}' ({len(embeddings)} vectors).",
            5000,
        )

        # Automatically enqueue vector indexing
        self._enqueue_indexing(book_id)

    def _on_embedding_failed(self, book_id: int, error_message: str) -> None:
        self._repo.update_embedding_status(book_id, "failed")
        self._refresh_book_list(preserve_selection=True)

        record = self._repo.find_by_id(book_id)
        if self._selected_book_id == book_id and record is not None:
            self._update_book_status_header(record)

        self.statusBar().showMessage(f"Embedding generation failed: {error_message}", 6000)

    def _on_embedding_worker_finished(self) -> None:
        self._active_embedding_worker = None
        if not self._has_active_pipeline():
            self.extraction_progress_bar.setVisible(False)
        else:
            self._start_next_embedding()

    # ------------------------------------------------------------------
    # Background vector indexing queue (Phase 6)
    # ------------------------------------------------------------------

    def _on_index_selected_book(self) -> None:
        if self._selected_book_id is None:
            return
        self._enqueue_indexing(self._selected_book_id)

    def _enqueue_indexing(self, book_id: int) -> None:
        if book_id not in self._indexing_queue:
            self._indexing_queue.append(book_id)
        self._start_next_indexing()

    def _start_next_indexing(self) -> None:
        if self._active_indexing_worker is not None or not self._indexing_queue:
            return

        book_id = self._indexing_queue.pop(0)
        record = self._repo.find_by_id(book_id)
        if record is None:
            self._start_next_indexing()
            return

        self.extraction_progress_bar.setRange(0, max(1, record.embedding_count))
        self.extraction_progress_bar.setValue(0)
        self.extraction_progress_bar.setVisible(True)
        self.statusBar().showMessage(f"Indexing vectors for '{record.title}'...")

        worker = IndexingWorker(
            manager=self._vector_manager,
            book_id=book_id,
            rebuild=False,
            parent=self,
        )
        worker.progress.connect(self._on_indexing_progress)
        worker.finished_indexing.connect(self._on_indexing_finished)
        worker.failed_indexing.connect(self._on_indexing_failed)
        worker.finished.connect(self._on_indexing_worker_finished)
        self._active_indexing_worker = worker
        worker.start()

    def _on_rebuild_index(self) -> None:
        """Trigger a complete rebuild of the vector index across all library embeddings."""
        if self._active_indexing_worker is not None:
            QMessageBox.information(
                self,
                "Indexing in Progress",
                "An indexing operation is currently running. Please wait for it to finish.",
            )
            return

        confirm = QMessageBox.question(
            self,
            "Rebuild Vector Index",
            "This will rebuild the FAISS vector index from all embeddings in the database.\n\nProceed?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        self.extraction_progress_bar.setRange(0, 100)
        self.extraction_progress_bar.setValue(0)
        self.extraction_progress_bar.setVisible(True)
        self.statusBar().showMessage("Rebuilding vector index...")

        worker = IndexingWorker(
            manager=self._vector_manager,
            rebuild=True,
            parent=self,
        )
        worker.progress.connect(self._on_indexing_progress)
        worker.finished_indexing.connect(self._on_indexing_finished)
        worker.failed_indexing.connect(self._on_indexing_failed)
        worker.finished.connect(self._on_indexing_worker_finished)
        self._active_indexing_worker = worker
        worker.start()

    def _on_indexing_progress(self, current: int, total: int) -> None:
        self.extraction_progress_bar.setRange(0, max(1, total))
        self.extraction_progress_bar.setValue(current)
        self.statusBar().showMessage(f"Indexing vectors: {current}/{total}...")

    def _on_indexing_finished(self, count: int) -> None:
        self.statusBar().showMessage(
            f"Vector indexing completed ({count} vectors added/rebuilt).",
            5000,
        )

    def _on_indexing_failed(self, error_message: str) -> None:
        self.statusBar().showMessage(f"Vector indexing failed: {error_message}", 6000)

    def _on_indexing_worker_finished(self) -> None:
        self._active_indexing_worker = None
        if not self._has_active_pipeline():
            self.extraction_progress_bar.setVisible(False)
        else:
            self._start_next_indexing()

    def _on_show_index_stats(self) -> None:
        stats = self._vector_manager.get_index_statistics()
        msg = (
            f"<b>Embedding Model:</b> {stats['model_name']}<br>"
            f"<b>Vector Dimensions:</b> {stats['dimensions']}<br>"
            f"<b>Indexed Vectors:</b> {stats['indexed_vectors']}<br>"
            f"<b>Database Embeddings:</b> {stats['database_embeddings']}<br>"
            f"<b>Synchronized:</b> {'Yes ✓' if stats['is_synchronized'] else 'No ⚠'}<br>"
            f"<b>Persisted on Disk:</b> {'Yes ✓' if stats['persisted_on_disk'] else 'No'}<br>"
            f"<b>Location:</b> {stats['index_path']}"
        )
        QMessageBox.information(self, "Vector Index Statistics", msg)

    def _on_rebuild_fts_index(self) -> None:
        """Rebuild the SQLite FTS5 lexical index from all chunk texts."""
        self._fts_indexer.rebuild_index()
        QMessageBox.information(
            self,
            "FTS5 Index Rebuilt",
            "The full-text lexical search index has been rebuilt successfully from SQLite chunks.",
        )

    def _show_rag_diagnostics(self) -> None:
        """Display the modal RAG diagnostics trace dialog."""
        from app.gui.rag_diagnostics_dialog import RagDiagnosticsDialog

        diag = getattr(self._rag_pipeline, "last_diagnostics", {})
        dlg = RagDiagnosticsDialog(diag, self)
        dlg.exec()

    def _show_conversation_memory(self) -> None:
        """Display the modal conversation memory dialog for the active thread."""
        conv_id = None
        if hasattr(self, "chat_widget") and self.chat_widget.current_conversation:
            conv_id = self.chat_widget.current_conversation.id

        if conv_id is None:
            # Check if there are any conversations
            convs = self._conversation_repo.list_conversations()
            if convs:
                conv_id = convs[0].id

        if conv_id is None:
            QMessageBox.information(
                self,
                "No Conversation Selected",
                "Please select or start a conversation thread first.",
            )
            return

        from app.gui.conversation_memory_dialog import ConversationMemoryDialog

        dlg = ConversationMemoryDialog(
            conversation_id=conv_id,
            context_manager=self._conversation_context_manager,
            parent=self,
        )
        dlg.exec()

    def _show_summary_dialog(self) -> None:
        """Display the modal AI Book Summary dialog."""
        from app.gui.summary_dialog import SummaryDialog

        book_ids = [self._selected_book_id] if self._selected_book_id is not None else None
        conv_id = None
        if hasattr(self, "chat_widget") and self.chat_widget.current_conversation:
            conv_id = self.chat_widget.current_conversation.id

        dlg = SummaryDialog(
            learning_service=self._learning_service,
            book_ids=book_ids,
            conversation_id=conv_id,
            parent=self,
        )
        dlg.exec()

    def _show_explanation_dialog(self) -> None:
        """Display the modal AI Explanation dialog."""
        from app.gui.explanation_dialog import ExplanationDialog

        book_ids = [self._selected_book_id] if self._selected_book_id is not None else None
        conv_id = None
        if hasattr(self, "chat_widget") and self.chat_widget.current_conversation:
            conv_id = self.chat_widget.current_conversation.id

        dlg = ExplanationDialog(
            learning_service=self._learning_service,
            book_ids=book_ids,
            conversation_id=conv_id,
            parent=self,
        )
        dlg.exec()

    def _show_mcq_dialog(self) -> None:
        """Display the modal AI Practice MCQs / Quiz dialog."""
        from app.gui.mcq_dialog import MCQDialog

        book_ids = [self._selected_book_id] if self._selected_book_id is not None else None
        conv_id = None
        if hasattr(self, "chat_widget") and self.chat_widget.current_conversation:
            conv_id = self.chat_widget.current_conversation.id

        dlg = MCQDialog(
            learning_service=self._learning_service,
            book_ids=book_ids,
            conversation_id=conv_id,
            parent=self,
        )
        dlg.exec()

    def _has_active_pipeline(self) -> bool:
        return bool(
            self._extraction_queue
            or self._chunking_queue
            or self._embedding_queue
            or self._indexing_queue
            or self._active_extraction_worker
            or self._active_chunking_worker
            or self._active_embedding_worker
            or self._active_indexing_worker
        )

    # ------------------------------------------------------------------
    # Book list refresh
    # ------------------------------------------------------------------

    def _refresh_book_list(self, preserve_selection: bool = False) -> None:
        """Re-populate the sidebar list from the database."""
        target_id = self._selected_book_id if preserve_selection else None
        self.book_list.blockSignals(True)
        self.book_list.clear()

        books = self._repo.all_books()
        selected_row: int | None = None
        if not books:
            placeholder = QListWidgetItem("No PDF books added yet")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            placeholder.setForeground(Qt.GlobalColor.gray)
            self.book_list.addItem(placeholder)
        else:
            status_badge = {
                "completed": "✓",
                "processing": "⟳",
                "pending": "⏳",
                "failed": "!",
            }
            for idx, book in enumerate(books):
                pages_str = f"{book.page_count}p" if book.page_count > 0 else "—"
                ext_badge = status_badge.get(book.processing_status, "")
                chunk_badge = (
                    f"c:{book.chunk_count}"
                    if book.chunking_status == "completed"
                    else status_badge.get(book.chunking_status, "")
                )
                embed_badge = (
                    f"e:{book.embedding_count}"
                    if book.embedding_status == "completed"
                    else status_badge.get(book.embedding_status, "")
                )
                label = f"📄  {book.title}  ({pages_str} · {ext_badge} | {chunk_badge} | {embed_badge})"
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, book.id)
                item.setToolTip(
                    f"{book.original_filename}  ·  {book.human_size()}  ·  "
                    f"{book.page_count} pages  ·  Extracted: {book.processing_status}  ·  "
                    f"Chunks: {book.chunk_count}  ·  Embeddings: {book.embedding_count}"
                )
                self.book_list.addItem(item)
                if target_id is not None and book.id == target_id:
                    selected_row = idx

        if selected_row is not None:
            self.book_list.setCurrentRow(selected_row)

        self.book_list.blockSignals(False)
        has_sel = selected_row is not None
        self.remove_book_button.setEnabled(has_sel)
        self.remove_book_action.setEnabled(has_sel)

        if hasattr(self, "chat_widget"):
            self.chat_widget.refresh_books_filter()

    # ------------------------------------------------------------------
    # View switching (Document vs AI Chat)
    # ------------------------------------------------------------------

    def _switch_to_doc_view(self) -> None:
        self.doc_view_button.setChecked(True)
        self.chat_view_button.setChecked(False)
        if hasattr(self, "composer_frame"):
            self.composer_frame.setVisible(True)
        if self._selected_book_id is not None:
            self.workspace_stack.setCurrentWidget(self.pdf_viewer)
        else:
            self.workspace_stack.setCurrentWidget(self.detail_card)

    def _switch_to_chat_view(self) -> None:
        self.chat_view_button.setChecked(True)
        self.doc_view_button.setChecked(False)
        if hasattr(self, "composer_frame"):
            self.composer_frame.setVisible(False)
        self.workspace_stack.setCurrentWidget(self.chat_widget)
        self.chat_widget.input_edit.setFocus()

    def _on_citation_navigated(self, book_id: int, page_number: int) -> None:
        """When a user clicks a citation badge in chat, open that book and jump to page."""
        self._select_book_by_id(book_id)
        self._switch_to_doc_view()
        self.pdf_viewer.go_to_page(page_number)
        self.statusBar().showMessage(f"Navigated to cited Page {page_number}", 4000)

    def _select_book_by_id(self, book_id: int) -> None:
        """Select a book in the sidebar list by its ID."""
        for row in range(self.book_list.count()):
            item = self.book_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == book_id:
                self.book_list.setCurrentRow(row)
                break

    def _on_composer_submit(self) -> None:
        """Forward text from the bottom composer input into the AI chat."""
        text = self.composer_input.text().strip()
        if not text:
            return
        self.composer_input.clear()
        self._switch_to_chat_view()
        self.chat_widget.input_edit.setPlainText(text)
        self.chat_widget.send_message()

    def _refresh_conversation_list(self) -> None:
        """Re-populate recent conversations in the sidebar."""
        self.conversation_list.blockSignals(True)
        self.conversation_list.clear()

        convs = self._conversation_repo.list_conversations()
        if not convs:
            placeholder = QListWidgetItem("No saved conversations yet")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            placeholder.setForeground(Qt.GlobalColor.gray)
            self.conversation_list.addItem(placeholder)
        else:
            for conv in convs:
                item = QListWidgetItem(f"💬  {conv.title}")
                item.setData(Qt.ItemDataRole.UserRole, conv.id)
                item.setToolTip(f"{conv.title}\nModel: {conv.selected_model}\nMessages: {conv.message_count}")
                self.conversation_list.addItem(item)

        self.conversation_list.blockSignals(False)

    def _on_conversation_selected(self, item: QListWidgetItem) -> None:
        conv_id: int | None = item.data(Qt.ItemDataRole.UserRole)
        if conv_id is not None:
            self.chat_widget.load_conversation(conv_id)
            self._switch_to_chat_view()

    def _show_ai_settings(self) -> None:
        dialog = ModelSettingsDialog(
            ollama_manager=self._ollama_manager,
            current_model=self.chat_widget.current_model,
            temperature=self.chat_widget.temperature,
            context_window=self.chat_widget.context_window,
            max_tokens=self.chat_widget.max_tokens,
            top_k=self.chat_widget.top_k,
            min_similarity=self.chat_widget.min_similarity,
            parent=self,
        )
        if dialog.exec():
            settings = dialog.get_settings()
            self.chat_widget.current_model = str(settings["model"])
            self.chat_widget.temperature = float(settings["temperature"])
            self.chat_widget.context_window = int(settings["context_window"])
            self.chat_widget.max_tokens = int(settings["max_tokens"])
            self.chat_widget.top_k = int(settings["top_k"])
            self.chat_widget.min_similarity = float(settings["min_similarity"])
            self.chat_widget.update_connection_status()

    # ------------------------------------------------------------------
    # Sidebar, About & Styles
    # ------------------------------------------------------------------

    def _toggle_sidebar(self, visible: bool) -> None:
        self.sidebar.setVisible(visible)

    def _show_about_dialog(self) -> None:
        QMessageBox.about(
            self,
            f"About {self._config.app_name}",
            (
                f"<h3>{self._config.app_name}</h3>"
                f"<p>Version {self._config.app_version}</p>"
                f"<p>Current Stage: {self._config.phase_label}</p>"
                "<p>A local, offline-first desktop assistant for reading and "
                "learning from PDF books with FAISS vector search.</p>"
            ),
        )

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QFrame#HeaderBar {
                background-color: #f4f6f9;
                border-bottom: 1px solid #dce1e8;
            }
            QLabel#HeaderTitle {
                font-size: 15px;
                font-weight: 600;
                color: #1f2937;
            }
            QLabel#PhaseBadge {
                background-color: #e5edff;
                color: #1d4ed8;
                border: 1px solid #bfdbfe;
                border-radius: 10px;
                padding: 3px 10px;
                font-size: 12px;
                font-weight: 500;
            }
            QFrame#Sidebar {
                background-color: #f9fafb;
                border-right: 1px solid #dce1e8;
            }
            QLabel#SectionTitle {
                font-size: 12px;
                font-weight: 600;
                color: #4b5563;
                text-transform: uppercase;
            }
            QPushButton#AddBookButton {
                background-color: #2563eb;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 7px 10px;
                font-size: 13px;
                font-weight: 500;
            }
            QPushButton#AddBookButton:hover {
                background-color: #1d4ed8;
            }
            QPushButton#AddBookButton:pressed {
                background-color: #1e40af;
            }
            QPushButton#RemoveBookButton {
                background-color: transparent;
                color: #dc2626;
                border: 1px solid #fca5a5;
                border-radius: 6px;
                padding: 5px 10px;
                font-size: 12px;
            }
            QPushButton#RemoveBookButton:hover {
                background-color: #fef2f2;
            }
            QPushButton#RemoveBookButton:disabled {
                color: #9ca3af;
                border-color: #e5e7eb;
            }
            QListWidget#BookList {
                background-color: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                padding: 4px;
                color: #111827;
                font-size: 13px;
            }
            QListWidget#BookList::item {
                padding: 6px 4px;
                border-radius: 4px;
            }
            QListWidget#BookList::item:selected {
                background-color: #eff6ff;
                color: #1d4ed8;
            }
            QListWidget#BookList::item:hover:!selected {
                background-color: #f3f4f6;
            }
            QListWidget#PlaceholderList {
                background-color: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                padding: 4px;
                color: #6b7280;
            }
            QFrame#WorkspaceArea {
                background-color: #ffffff;
            }
            QLabel#WorkspaceHeading {
                font-size: 14px;
                font-weight: 600;
                color: #374151;
            }
            QLabel#BookStatusLabel {
                font-size: 12px;
                color: #4b5563;
            }
            QPushButton#DocViewButton, QPushButton#ChatViewButton {
                background-color: #f1f5f9;
                color: #334155;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 500;
            }
            QPushButton#DocViewButton:checked, QPushButton#ChatViewButton:checked {
                background-color: #0284c7;
                color: #ffffff;
                border-color: #0369a1;
                font-weight: 600;
            }
            QPushButton#DocViewButton:hover:!checked, QPushButton#ChatViewButton:hover:!checked {
                background-color: #e2e8f0;
                color: #0f172a;
            }
            QPushButton#ExtractButton, QPushButton#ChunkButton, QPushButton#EmbedButton, QPushButton#IndexButton {
                background-color: #f3f4f6;
                color: #1f2937;
                border: 1px solid #d1d5db;
                border-radius: 5px;
                padding: 4px 10px;
                font-size: 12px;
            }
            QPushButton#ExtractButton:hover, QPushButton#ChunkButton:hover, QPushButton#EmbedButton:hover, QPushButton#IndexButton:hover {
                background-color: #e5e7eb;
            }
            QPushButton#ExtractButton:disabled, QPushButton#ChunkButton:disabled, QPushButton#EmbedButton:disabled, QPushButton#IndexButton:disabled {
                color: #9ca3af;
                border-color: #e5e7eb;
            }
            QFrame#ViewerToolbar {
                background-color: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
            }
            QFrame#PlaceholderCard {
                background-color: #f8fafc;
                border: 1px dashed #cbd5e1;
                border-radius: 10px;
            }
            QLabel#CardTitle {
                font-size: 16px;
                font-weight: 600;
                color: #1e293b;
            }
            QLabel#CardBody {
                font-size: 13px;
                color: #475569;
                line-height: 1.5;
            }
            QFrame#ComposerBar {
                background-color: #f8fafc;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
            """
        )

    # ------------------------------------------------------------------
    # Clean shutdown
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop any running background workers, close viewer & DB, and accept."""
        self._extraction_queue.clear()
        self._chunking_queue.clear()
        self._embedding_queue.clear()
        self._indexing_queue.clear()

        if self._active_extraction_worker is not None and self._active_extraction_worker.isRunning():
            self._active_extraction_worker.request_cancel()
            self._active_extraction_worker.wait(3000)
            self._active_extraction_worker = None

        if self._active_chunking_worker is not None and self._active_chunking_worker.isRunning():
            self._active_chunking_worker.request_cancel()
            self._active_chunking_worker.wait(3000)
            self._active_chunking_worker = None

        if self._active_embedding_worker is not None and self._active_embedding_worker.isRunning():
            self._active_embedding_worker.request_cancel()
            self._active_embedding_worker.wait(3000)
            self._active_embedding_worker = None

        if self._active_indexing_worker is not None and self._active_indexing_worker.isRunning():
            self._active_indexing_worker.request_cancel()
            self._active_indexing_worker.wait(3000)
            self._active_indexing_worker = None

        if hasattr(self, "chat_widget"):
            self.chat_widget.stop_generation()

        if hasattr(self, "_conversation_repo"):
            self._conversation_repo.close()

        self.pdf_viewer.clear()
        self._repo.close()
        event.accept()
