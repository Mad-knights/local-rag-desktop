"""Background Qt worker thread for non-blocking RAG retrieval and streaming LLM generation."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QThread, Signal

from app.ai.ai_errors import GenerationCancelledError
from app.rag.citation_manager import Citation
from app.rag.rag_pipeline import RAGPipeline


class ChatWorker(QThread):
    """Executes document retrieval and streams tokens from local Ollama outside the GUI thread."""

    status_changed = Signal(str)          # Status description ("Searching relevant chunks...", "Thinking...")
    token_received = Signal(str)          # Emitted for each progressive token
    retrieval_completed = Signal(list)    # Emitted with list[Citation] when search finishes
    excerpts_ready = Signal(list)         # Emitted with list[SearchResult] for UI excerpt cards
    diagnostic_ready = Signal(dict)       # Emitted with diagnostic trace dictionary
    generation_finished = Signal(str)     # Emitted with the full completed response text
    generation_failed = Signal(str)       # Emitted with the error message string
    generation_cancelled = Signal()       # Emitted when aborted by user

    def __init__(
        self,
        rag_pipeline: RAGPipeline,
        question: str,
        book_ids: Sequence[int] | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        retrieval_mode: str = "hybrid",
        use_reranker: bool = False,
        answer_style: str = "detailed",
        expand_neighbors: bool = True,
        conversation_id: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.rag_pipeline = rag_pipeline
        self.question = question
        self.book_ids = list(book_ids) if book_ids is not None else None
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.conversation_history = conversation_history or []
        self.model = model
        self.temperature = temperature
        self.retrieval_mode = retrieval_mode
        self.use_reranker = use_reranker
        self.answer_style = answer_style
        self.expand_neighbors = expand_neighbors
        self.conversation_id = conversation_id
        self._cancelled = False

    def request_cancel(self) -> None:
        """Signal the worker to halt streaming promptly."""
        self._cancelled = True

    def run(self) -> None:
        try:
            self.status_changed.emit("Analyzing question and searching book knowledge...")
            if self._cancelled:
                self.generation_cancelled.emit()
                return

            generator, citations = self.rag_pipeline.stream_answer(
                question=self.question,
                book_ids=self.book_ids,
                top_k=self.top_k,
                min_similarity=self.min_similarity,
                conversation_history=self.conversation_history,
                model=self.model,
                temperature=self.temperature,
                retrieval_mode=self.retrieval_mode,
                use_reranker=self.use_reranker,
                answer_style=self.answer_style,
                expand_neighbors=self.expand_neighbors,
                conversation_id=self.conversation_id,
                cancel_check=lambda: self._cancelled,
            )

            self.retrieval_completed.emit(citations)
            chunks = getattr(self.rag_pipeline, "last_context_chunks", [])
            if chunks:
                self.excerpts_ready.emit(chunks)
            if self.rag_pipeline.last_diagnostics:
                self.diagnostic_ready.emit(self.rag_pipeline.last_diagnostics)

            self.status_changed.emit("Generating response...")

            full_tokens: list[str] = []
            for token in generator:
                if self._cancelled:
                    self.generation_cancelled.emit()
                    return
                full_tokens.append(token)
                self.token_received.emit(token)

            full_response = "".join(full_tokens).strip()

            if not full_response:
                if self._cancelled:
                    self.generation_cancelled.emit()
                    return
                self.generation_failed.emit(
                    "The model produced an empty response. Please verify the model configuration or try rephrasing your question."
                )
                return

            # Update conversation memory with completed turn
            if self.conversation_id is not None:
                try:
                    self.rag_pipeline.update_conversation_memory(
                        conversation_id=self.conversation_id,
                        user_query=self.question,
                        assistant_response=full_response,
                        citations=citations,
                    )
                except Exception:
                    pass

            # Validate citations against grounded context
            if hasattr(self.rag_pipeline, "last_diagnostics"):
                self.diagnostic_ready.emit(self.rag_pipeline.last_diagnostics)

            self.generation_finished.emit(full_response)

        except GenerationCancelledError:
            self.generation_cancelled.emit()
        except Exception as exc:
            self.generation_failed.emit(str(exc))
