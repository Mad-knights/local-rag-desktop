"""Application configuration for the Personal Local AI Book Assistant."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Immutable configuration values for the desktop application."""

    app_name: str = "Personal Local AI Book Assistant"
    app_version: str = "0.13.0"
    organization_name: str = "LocalBookAssistant"
    phase_label: str = "Phase 13 — Application Stabilization & UI/UX Bug Resolution"
    window_width: int = 1200
    window_height: int = 760
    min_window_width: int = 900
    min_window_height: int = 600
    project_root: Path = field(default_factory=_default_project_root)

    # Configurable chunking parameters (Phase 4)
    default_chunk_size: int = 800
    default_chunk_overlap: int = 150

    # Configurable embedding parameters (Phase 5)
    default_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    default_embedding_batch_size: int = 16
    default_embedding_device: str = "cpu"  # cpu or cuda
    default_embedding_dimensions: int = 384

    # Configurable vector store parameters (Phase 6)
    default_search_top_k: int = 5
    default_similarity_threshold: float = 0.0

    # Configurable local LLM and RAG parameters (Phase 7 & 8)
    default_llm_model: str = "qwen3.5:4b"
    ollama_api_url: str = "http://localhost:11434"
    ollama_install_dir: Path = Path(r"C:\Users\ASUS\AppData\Local\Programs\Ollama")
    ollama_models_dir: Path = Path(r"D:\OllamaModels")
    default_temperature: float = 0.2
    default_context_window: int = 3072
    default_max_generation_tokens: int = 512
    max_history_messages: int = 6
    default_streaming: bool = True

    # Phase 8 Advanced RAG parameters
    default_retrieval_mode: str = "hybrid"
    default_answer_style: str = "detailed"
    default_rrf_k: int = 60
    default_reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = False

    # Phase 9 Conversation Memory parameters
    default_max_memory_tokens: int = 600
    default_max_memory_turns: int = 4

    # Phase 10 PDF Source Page Viewer parameters
    pdf_viewer_default_zoom: float = 1.0
    pdf_viewer_width: int = 900
    pdf_viewer_height: int = 800
    pdf_page_cache_size: int = 16

    # Phase 11 Additional AI Learning parameters
    default_summary_length: str = "medium"  # short, medium, detailed
    default_explanation_style: str = "simple"  # simple, detailed, step_by_step, example_based, exam_oriented
    default_mcq_count: int = 5
    default_mcq_difficulty: str = "medium"  # easy, medium, hard

    @property
    def data_dir(self) -> Path:
        """Root directory for local books, indexes, and conversations."""
        return self.project_root / "data"

    @property
    def books_dir(self) -> Path:
        """Directory where imported PDF files are stored."""
        return self.data_dir / "books"

    @property
    def models_dir(self) -> Path:
        """Directory where downloaded embedding models are stored locally."""
        return self.data_dir / "models"

    @property
    def vectorstore_dir(self) -> Path:
        """Directory where local FAISS vector indices and metadata are stored."""
        return self.data_dir / "vectorstore"

    @property
    def db_path(self) -> Path:
        """Path to the local SQLite database file."""
        return self.data_dir / "library.db"
