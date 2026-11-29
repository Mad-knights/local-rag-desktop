"""Phase 7 unit and integration tests: Ollama detection, LLMClient, PromptBuilder,
retrieval filtering, context budget, citation generation, conversation persistence,
background worker, and chat GUI integration."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from app.ai.ai_errors import (
    GenerationCancelledError,
    InferenceError,
    ModelNotFoundError,
    OllamaNotInstalledError,
    OllamaNotRunningError,
)
from app.ai.llm_client import LLMClient
from app.ai.ollama_manager import OllamaManager, OllamaModelInfo
from app.ai.prompt_builder import DEFAULT_SYSTEM_PROMPT, PromptBuilder
from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.conversation_repository import (
    ConversationRecord,
    ConversationRepository,
    MessageRecord,
)
from app.database.models import BookChunk, BookRecord, ChunkEmbedding
from app.gui.chat_message import ChatMessageWidget, CitationPillButton
from app.gui.chat_widget import ChatWidget
from app.gui.main_window import MainWindow
from app.rag.citation_manager import Citation, CitationManager
from app.rag.context_builder import ContextBuilder, estimate_tokens
from app.rag.rag_pipeline import RAGPipeline
from app.rag.retriever import DocumentRetriever
from app.vectorstore.index_manager import VectorIndexManager
from app.vectorstore.vector_config import SearchResult
from app.workers.chat_worker import ChatWorker


class TestOllamaManager(unittest.TestCase):
    """Test Ollama installation detection, server probing, and model parsing."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.models_dir = self.tmp / "OllamaModels"
        self.manager = OllamaManager(
            api_url="http://localhost:11434",
            install_dir=self.tmp / "OllamaInstall",
            models_dir=self.models_dir,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_models_dir_created(self) -> None:
        self.assertTrue(self.models_dir.exists())

    def test_is_installed_false_when_missing(self) -> None:
        with patch("shutil.which", return_value=None):
            self.assertFalse(self.manager.is_installed())

    def test_is_installed_true_when_exe_present(self) -> None:
        exe_path = self.manager.install_dir / "ollama.exe"
        exe_path.parent.mkdir(parents=True, exist_ok=True)
        exe_path.write_bytes(b"dummy")
        self.assertTrue(self.manager.is_installed())

    @patch("urllib.request.urlopen")
    def test_is_server_running(self, mock_urlopen) -> None:
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        self.assertTrue(self.manager.is_server_running())

    @patch("urllib.request.urlopen")
    def test_list_installed_models(self, mock_urlopen) -> None:
        mock_resp = MagicMock()
        mock_resp.status = 200
        payload = {
            "models": [
                {
                    "name": "qwen3.5:4b",
                    "size": 3543348019,
                    "modified_at": "2026-11-28T12:00:00Z",
                    "digest": "d8b0f5e9760c",
                    "details": {"parameter_size": "4B", "quantization_level": "Q4_K_M"},
                }
            ]
        }
        mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        with patch.object(self.manager, "is_server_running", return_value=True):
            models = self.manager.list_installed_models()
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0].name, "qwen3.5:4b")
            self.assertGreater(models[0].size_gb, 3.0)
            self.assertTrue(self.manager.is_model_available("qwen3.5:4b"))
            self.assertFalse(self.manager.is_model_available("llama3:8b"))


class TestLLMClient(unittest.TestCase):
    """Test streaming chat completions, token generation, and error handling."""

    def setUp(self) -> None:
        self.client = LLMClient(api_url="http://localhost:11434", default_model="qwen3.5:4b")

    @patch("urllib.request.urlopen")
    def test_stream_chat_success(self, mock_urlopen) -> None:
        mock_resp = MagicMock()
        stream_lines = [
            json.dumps({"message": {"content": "Hello"}, "done": False}).encode("utf-8") + b"\n",
            json.dumps({"message": {"content": " world!"}, "done": True}).encode("utf-8") + b"\n",
        ]
        mock_resp.__iter__.return_value = iter(stream_lines)
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        tokens = list(self.client.stream_chat(messages=[{"role": "user", "content": "Hi"}]))
        self.assertEqual(tokens, ["Hello", " world!"])

    @patch("urllib.request.urlopen")
    def test_stream_chat_cancellation(self, mock_urlopen) -> None:
        mock_resp = MagicMock()
        stream_lines = [
            json.dumps({"message": {"content": "Token1"}, "done": False}).encode("utf-8") + b"\n",
            json.dumps({"message": {"content": "Token2"}, "done": False}).encode("utf-8") + b"\n",
        ]
        mock_resp.__iter__.return_value = iter(stream_lines)
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        cancelled = True
        with self.assertRaises(GenerationCancelledError):
            list(
                self.client.stream_chat(
                    messages=[{"role": "user", "content": "Hi"}],
                    cancel_check=lambda: cancelled,
                )
            )


class TestPromptBuilder(unittest.TestCase):
    """Test strict system prompt, document excerpt formatting, and chat message assembly."""

    def setUp(self) -> None:
        self.builder = PromptBuilder()
        self.result1 = SearchResult(
            chunk_id=1,
            book_id=10,
            book_title="AI Engineering",
            original_chunk_text="Transformers utilize multi-head self-attention mechanisms.",
            start_page=15,
            end_page=16,
            chunk_index=0,
            similarity_score=0.88,
            model_name="all-MiniLM-L6-v2",
        )

    def test_format_context_chunk(self) -> None:
        formatted = self.builder.format_context_chunk(self.result1, index=1)
        self.assertIn("Book: AI Engineering", formatted)
        self.assertIn("Location: Pages 15–16", formatted)
        self.assertIn("Transformers utilize multi-head self-attention", formatted)

    def test_build_messages_structure(self) -> None:
        messages = self.builder.build_messages(
            user_question="How does attention work?",
            retrieved_chunks=[self.result1],
            conversation_history=[
                {"role": "user", "content": "Previous question"},
                {"role": "assistant", "content": "Previous answer"},
            ],
            max_history_turns=2,
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[1]["content"], "Previous question")
        self.assertEqual(messages[2]["role"], "assistant")
        self.assertEqual(messages[3]["role"], "user")
        self.assertIn("AI Engineering", messages[3]["content"])
        self.assertIn("How does attention work?", messages[3]["content"])


class TestCitationManagerAndContextBuilder(unittest.TestCase):
    """Test deterministic page citation generation and token budget enforcement."""

    def test_citation_from_search_results_and_deduplication(self) -> None:
        r1 = SearchResult(1, 10, "Title A", "Text 1", 12, 12, 0, 0.9, "m")
        r2 = SearchResult(2, 10, "Title A", "Text 2", 12, 12, 1, 0.85, "m")  # Duplicate page
        r3 = SearchResult(3, 10, "Title A", "Text 3", 14, 15, 2, 0.8, "m")

        citations = CitationManager.from_search_results([r1, r2, r3])
        self.assertEqual(len(citations), 2)
        self.assertEqual(citations[0].label, "[Title A, Page 12]")
        self.assertEqual(citations[1].label, "[Title A, Pages 14–15]")

    def test_context_builder_budget(self) -> None:
        builder = ContextBuilder(max_context_tokens=20)
        r1 = SearchResult(1, 1, "Book", "Short text.", 1, 1, 0, 0.9, "m")
        r2 = SearchResult(2, 1, "Book", "A" * 200, 2, 2, 1, 0.8, "m")  # Large text

        selected = builder.build_context([r1, r2])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].chunk_id, 1)


class TestConversationRepository(unittest.TestCase):
    """Test SQLite conversation persistence, cascade delete, and citations."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "library.db"
        self.repo = ConversationRepository(self.db_path)

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_conversation_lifecycle(self) -> None:
        conv = self.repo.create_conversation("First Chat", "qwen3.5:4b")
        self.assertIsNotNone(conv.id)

        # Add user message
        m1 = self.repo.add_message(conv.id, "user", "What is RAG?")
        self.assertIsNotNone(m1.id)

        # Add assistant message with citations
        cit = Citation(1, "Book Title", 5, 5, 100, 0.92)
        m2 = self.repo.add_message(conv.id, "assistant", "RAG is retrieval augmented generation.", [cit])

        # Retrieve messages
        msgs = self.repo.get_messages(conv.id)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0].role, "user")
        self.assertEqual(msgs[1].role, "assistant")
        self.assertEqual(len(msgs[1].citations), 1)
        self.assertEqual(msgs[1].citations[0].label, "[Book Title, Page 5]")

        # Update title
        self.repo.update_conversation_title(conv.id, "Renamed Chat")
        updated = self.repo.get_conversation(conv.id)
        self.assertEqual(updated.title, "Renamed Chat")
        self.assertEqual(updated.message_count, 2)

        # Cascade delete
        self.assertTrue(self.repo.delete_conversation(conv.id))
        self.assertEqual(len(self.repo.get_messages(conv.id)), 0)


class TestRAGRetrieverAndPipeline(unittest.TestCase):
    """Test document retrieval with book filtering and RAG pipeline integration."""

    def setUp(self) -> None:
        self.mock_embed_mgr = MagicMock()
        self.mock_embed_mgr.generate_embedding.return_value = [0.1] * 384

        self.mock_vector_mgr = MagicMock()
        self.mock_llm_client = MagicMock()

        self.retriever = DocumentRetriever(
            embedding_manager=self.mock_embed_mgr,
            vector_manager=self.mock_vector_mgr,
            default_top_k=3,
        )
        self.pipeline = RAGPipeline(
            retriever=self.retriever,
            llm_client=self.mock_llm_client,
        )

    def test_retrieve_passes_book_filter(self) -> None:
        self.retriever.retrieve("test question", top_k=4, min_similarity=0.5, book_ids=[10, 20])
        self.mock_embed_mgr.generate_embedding.assert_called_with("test question")
        self.mock_vector_mgr.search_similar_chunks.assert_called_with(
            query_vector=[0.1] * 384,
            top_k=4,
            min_similarity=0.5,
            book_ids=[10, 20],
        )

    def test_prepare_rag_request(self) -> None:
        sample_result = SearchResult(
            chunk_id=1,
            book_id=5,
            book_title="Test Book",
            original_chunk_text="Context text",
            start_page=1,
            end_page=1,
            chunk_index=0,
            similarity_score=0.9,
            model_name="all-MiniLM-L6-v2",
        )
        self.mock_vector_mgr.search_similar_chunks.return_value = [sample_result]

        messages, citations, raw = self.pipeline.prepare_rag_request("User query")
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].book_title, "Test Book")
        self.assertIn("User query", messages[-1]["content"])


class TestChatWorker(unittest.TestCase):
    """Test asynchronous ChatWorker QThread signals and token streaming."""

    @classmethod
    def setUpClass(cls) -> None:
        if not QApplication.instance():
            cls.app = QApplication([])
        else:
            cls.app = QApplication.instance()

    def test_worker_streaming_and_signals(self) -> None:
        mock_pipeline = MagicMock()
        mock_citation = Citation(1, "Book", 1, 1, 10, 0.8)

        def mock_stream():
            yield "Hello"
            yield " "
            yield "world"

        mock_pipeline.stream_answer.return_value = (mock_stream(), [mock_citation])

        worker = ChatWorker(
            rag_pipeline=mock_pipeline,
            question="Hi",
        )

        tokens: list[str] = []
        citations_received: list[list] = []
        finished_results: list[str] = []

        worker.token_received.connect(tokens.append)
        worker.retrieval_completed.connect(citations_received.append)
        worker.generation_finished.connect(finished_results.append)

        loop = QEventLoop()
        worker.generation_finished.connect(lambda _: loop.quit())
        worker.generation_failed.connect(lambda _: loop.quit())
        worker.start()
        loop.exec()

        self.assertEqual("".join(tokens), "Hello world")
        self.assertEqual(len(citations_received), 1)
        self.assertEqual(len(finished_results), 1)
        self.assertEqual(finished_results[0], "Hello world")


class TestPhase7GUIIntegration(unittest.TestCase):
    """Test GUI integration: ChatWidget, message bubbles, settings dialog, and MainWindow."""

    @classmethod
    def setUpClass(cls) -> None:
        if not QApplication.instance():
            cls.app = QApplication([])
        else:
            cls.app = QApplication.instance()

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.config = AppConfig(project_root=self.tmp)
        self.window = MainWindow(self.config)

    def tearDown(self) -> None:
        self.window.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_chat_widget_and_elements_exist(self) -> None:
        self.assertTrue(hasattr(self.window, "chat_widget"))
        self.assertIsInstance(self.window.chat_widget, ChatWidget)
        self.assertTrue(hasattr(self.window, "chat_view_button"))
        self.assertTrue(hasattr(self.window, "doc_view_button"))
        self.assertTrue(hasattr(self.window, "ai_settings_action"))
        self.assertTrue(hasattr(self.window, "conversation_list"))

    def test_view_switching(self) -> None:
        # Default starts on document/welcome card
        self.window._switch_to_chat_view()
        self.assertEqual(self.window.workspace_stack.currentWidget(), self.window.chat_widget)

        self.window._switch_to_doc_view()
        self.assertEqual(self.window.workspace_stack.currentWidget(), self.window.detail_card)

    def test_citation_badge_clicked_signal(self) -> None:
        cit = Citation(1, "Test Book", 7, 7, 10, 0.9)
        bubble = ChatMessageWidget(role="assistant", content="Answer", citations=[cit])
        clicked_args = []
        bubble.citation_activated.connect(lambda b_id, p: clicked_args.append((b_id, p)))

        # Find pill button inside bubble
        pill = bubble.findChild(CitationPillButton)
        self.assertIsNotNone(pill)
        pill.click()
        self.assertEqual(clicked_args, [(1, 7)])


if __name__ == "__main__":
    unittest.main()
