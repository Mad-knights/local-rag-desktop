"""Phase 9 unit and integration tests:
- Advanced follow-up resolution, pronoun resolution, ordinal steps, and subject shift detection
- Rolling conversation summary generation, updates, and reconstruction
- Persistent SQLite conversation memory with cascade deletion and isolation
- Memory token budgeting and context window management
- Phase 8 RAG integration with memory-aware prompt construction
- PySide6 GUI memory dialog, controls, and memory diagnostics trace
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from PySide6.QtWidgets import QApplication

from app.ai.prompt_builder import PromptBuilder
from app.database.conversation_repository import ConversationRepository
from app.gui.chat_widget import ChatWidget
from app.gui.conversation_memory_dialog import ConversationMemoryDialog
from app.gui.rag_diagnostics_dialog import RagDiagnosticsDialog
from app.memory.context_manager import ConversationContextManager
from app.memory.follow_up_resolver import AdvancedFollowUpResolver, FollowUpResolution
from app.memory.models import ConversationMemory, EntityRecord, SourceProvenanceRecord
from app.memory.token_manager import MemoryBudgetConfig, MemoryTokenManager
from app.rag.citation_manager import Citation
from app.rag.query_understanding import QueryUnderstanding
from app.rag.rag_pipeline import RAGPipeline
from app.vectorstore.vector_config import SearchResult


class TestFollowUpResolution(unittest.TestCase):
    """Test pronoun resolution, multi-entity comparisons, ordinal steps, and topic shifts."""

    def setUp(self) -> None:
        self.resolver = AdvancedFollowUpResolver()

    def test_simple_pronoun_resolution(self) -> None:
        history = [
            {"role": "user", "content": "Explain Decision Trees."},
            {"role": "assistant", "content": "Decision trees partition feature space using decision rules."},
        ]
        mem = ConversationMemory(conversation_id=1, current_topic="Decision Trees")

        res = self.resolver.resolve("What are their disadvantages?", history, mem)
        self.assertTrue(res.is_follow_up)
        self.assertEqual(res.confidence, "high")
        self.assertIn("Decision Trees", res.resolved_query)

    def test_multi_entity_comparison_resolution(self) -> None:
        history = [
            {"role": "user", "content": "Compare Convolutional Neural Networks and Transformers."},
            {"role": "assistant", "content": "CNNs excel at local spatial features, while Transformers use global self-attention."},
        ]
        mem = ConversationMemory(conversation_id=1, current_topic="Neural Network Architectures")
        mem.add_or_update_entity("CNN", turn=1)
        mem.add_or_update_entity("Transformers", turn=1)

        res = self.resolver.resolve("Which one is better for computer vision?", history, mem)
        self.assertTrue(res.is_follow_up)
        self.assertEqual(res.confidence, "high")
        self.assertIn("CNN", res.resolved_query)
        self.assertIn("Transformers", res.resolved_query)

    def test_ordinal_step_reference(self) -> None:
        history = [
            {"role": "user", "content": "How does backpropagation work?"},
            {"role": "assistant", "content": (
                "Backpropagation consists of three main steps:\n"
                "1. Forward pass computing node activations.\n"
                "2. Error computation at the output layer.\n"
                "3. Backward gradient pass updating layer weights.\n"
            )},
        ]
        mem = ConversationMemory(conversation_id=1, current_topic="Backpropagation")

        res = self.resolver.resolve("Explain the second step in more detail", history, mem)
        self.assertTrue(res.is_follow_up)
        self.assertEqual(res.resolution_method, "ordinal_step")
        self.assertIn("step 2", res.resolved_query.lower())
        self.assertIn("Error computation", res.resolved_query)

    def test_subject_change_detection_explicit(self) -> None:
        history = [
            {"role": "user", "content": "Explain convolutional neural networks."},
            {"role": "assistant", "content": "CNNs apply kernels over spatial image grids."},
        ]
        mem = ConversationMemory(conversation_id=1, current_topic="Convolutional Neural Networks")

        res = self.resolver.resolve("Switch to a different topic: Explain database indexing and B-trees", history, mem)
        self.assertTrue(res.is_topic_change)
        self.assertFalse(res.is_follow_up)
        # Should NOT contaminate query with CNN
        self.assertNotIn("Convolutional Neural Networks", res.effective_query)

    def test_subject_change_detection_implicit(self) -> None:
        history = [
            {"role": "user", "content": "Explain deep neural networks and gradient descent."},
            {"role": "assistant", "content": "Gradient descent minimizes the objective function."},
        ]
        mem = ConversationMemory(conversation_id=1, current_topic="Gradient Descent")
        mem.add_or_update_entity("Neural Networks", turn=1)

        # Totally unrelated technical domain
        res = self.resolver.resolve("What is relational database normalization third normal form?", history, mem)
        self.assertTrue(res.is_topic_change)
        self.assertFalse(res.is_follow_up)
        self.assertNotIn("Gradient Descent", res.effective_query)

    def test_missing_history_handling(self) -> None:
        res = self.resolver.resolve("What is FAISS indexing?", [], None)
        self.assertFalse(res.is_follow_up)
        self.assertFalse(res.is_topic_change)
        self.assertEqual(res.effective_query, "What is FAISS indexing?")


class TestMemorySummarization(unittest.TestCase):
    """Test rolling summary synthesis, entity updates, and memory reconstruction."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = ConversationRepository(self.tmp / "test.db")
        self.manager = ConversationContextManager(self.repo)
        self.conv = self.repo.create_conversation("AI Architecture", "qwen3.5:4b")
        assert self.conv.id is not None
        self.conv_id = self.conv.id

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_initial_summary_and_rolling_updates(self) -> None:
        # Turn 1
        cit = Citation(book_id=1, book_title="Deep Learning", start_page=42, end_page=42, chunk_id=101, similarity_score=0.92)
        mem1 = self.manager.update_after_turn(
            conversation_id=self.conv_id,
            user_query="Explain Convolutional Neural Networks and pooling.",
            assistant_response="CNNs use Convolution and Pooling layers for feature extraction.",
            citations=[cit],
        )
        self.assertEqual(mem1.turn_count, 1)
        self.assertIn("CNN", [e.name for e in mem1.entities])
        self.assertIn("Deep Learning", mem1.rolling_summary)
        self.assertEqual(len(mem1.source_provenance), 1)

        # Turn 2
        mem2 = self.manager.update_after_turn(
            conversation_id=self.conv_id,
            user_query="How do Transformers compare?",
            assistant_response="Transformers use multi-head self-attention mechanisms.",
        )
        self.assertEqual(mem2.turn_count, 2)
        self.assertIn("Transformers", [e.name for e in mem2.entities])
        self.assertIn("Key Concepts", mem2.rolling_summary)

    def test_rebuild_summary_from_messages(self) -> None:
        # Add messages directly to repository
        self.repo.add_message(self.conv_id, "user", "What is PyMuPDF?")
        self.repo.add_message(self.conv_id, "assistant", "PyMuPDF is a fast PDF parsing library.", [
            Citation(1, "PDF Guide", 10, 10, 5, 0.9)
        ])
        self.repo.add_message(self.conv_id, "user", "How does text extraction work?")
        self.repo.add_message(self.conv_id, "assistant", "It extracts text page by page preserving coordinates.")

        # Rebuild
        rebuilt = self.manager.rebuild_summary(self.conv_id)
        self.assertEqual(rebuilt.turn_count, 2)
        self.assertIn("PyMuPDF", [e.name for e in rebuilt.entities])
        self.assertIn("PDF Guide", rebuilt.rolling_summary)


class TestMemoryPersistenceAndIsolation(unittest.TestCase):
    """Test SQLite persistence, cascade deletion, and conversation isolation."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "test.db"
        self.repo = ConversationRepository(self.db_path)
        self.manager = ConversationContextManager(self.repo)

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_memory_persistence_across_reopen(self) -> None:
        conv = self.repo.create_conversation("Thread 1", "qwen3.5:4b")
        assert conv.id is not None

        mem = self.manager.get_or_create_memory(conv.id)
        mem.current_topic = "Vector Databases"
        mem.add_or_update_entity("FAISS", turn=1)
        self.repo.save_conversation_memory(mem)

        # Simulate restart
        self.repo.close()
        new_repo = ConversationRepository(self.db_path)
        loaded = new_repo.get_conversation_memory(conv.id)

        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.current_topic, "Vector Databases")
        self.assertIn("FAISS", [e.name for e in loaded.entities])
        new_repo.close()

    def test_memory_isolation_between_conversations(self) -> None:
        c1 = self.repo.create_conversation("Thread A", "qwen3.5:4b")
        c2 = self.repo.create_conversation("Thread B", "qwen3.5:4b")
        assert c1.id is not None and c2.id is not None

        # Update Thread A
        self.manager.update_after_turn(c1.id, "Explain Quantum Computing", "Quantum computers use qubits.")
        # Update Thread B
        self.manager.update_after_turn(c2.id, "Explain SQLite Transactions", "SQLite uses WAL mode and ACID transactions.")

        mem_a = self.manager.get_or_create_memory(c1.id)
        mem_b = self.manager.get_or_create_memory(c2.id)

        # Strictly isolated
        self.assertIn("Quantum", mem_a.current_topic)
        self.assertNotIn("Quantum", mem_b.current_topic)
        self.assertIn("SQLite", mem_b.current_topic)
        self.assertNotIn("SQLite", mem_a.current_topic)

    def test_clear_memory_preserves_messages(self) -> None:
        c = self.repo.create_conversation("Thread C", "qwen3.5:4b")
        assert c.id is not None

        self.repo.add_message(c.id, "user", "User question")
        self.repo.add_message(c.id, "assistant", "Assistant answer")
        self.manager.update_after_turn(c.id, "User question", "Assistant answer")

        # Clear memory
        cleared = self.manager.clear_memory(c.id)
        self.assertTrue(cleared)

        # Memory is gone
        self.assertIsNone(self.repo.get_conversation_memory(c.id))
        # But raw messages remain fully intact
        msgs = self.repo.get_messages(c.id)
        self.assertEqual(len(msgs), 2)

    def test_cascade_deletion(self) -> None:
        c = self.repo.create_conversation("Thread D", "qwen3.5:4b")
        assert c.id is not None
        self.manager.update_after_turn(c.id, "Question", "Answer")

        # Delete conversation
        self.repo.delete_conversation(c.id)
        # Memory should be cascade deleted
        self.assertIsNone(self.repo.get_conversation_memory(c.id))


class TestMemoryTokenBudgeting(unittest.TestCase):
    """Test token budget allocation and safe history pruning."""

    def test_token_budget_pruning(self) -> None:
        config = MemoryBudgetConfig(
            total_context_window=3072,
            reserved_generation_tokens=512,
            max_memory_tokens=100,  # tight budget
            max_recent_turns=6,
        )
        token_mgr = MemoryTokenManager(config)

        mem = ConversationMemory(
            conversation_id=1,
            current_topic="Machine Learning",
            rolling_summary="Summary: Machine Learning discussed.",
        )
        # 5 message turns
        history = [
            {"role": "user", "content": "Question 1 " * 15},
            {"role": "assistant", "content": "Answer 1 " * 15},
            {"role": "user", "content": "Question 2 " * 15},
            {"role": "assistant", "content": "Answer 2 " * 15},
            {"role": "user", "content": "Question 3 " * 5},
        ]

        selected = token_mgr.select_memory(mem, history, "Current question")
        self.assertLessEqual(selected.total_memory_tokens, 100)
        self.assertGreater(selected.truncated_turns_count, 0)
        # Most recent turn is preserved
        self.assertIn("Question 3", selected.selected_turns[-1]["content"])


class TestRAGIntegrationWithMemory(unittest.TestCase):
    """Test full RAG pipeline integration with conversation memory."""

    def test_prepare_rag_request_with_memory(self) -> None:
        mock_retriever = MagicMock()
        mock_llm = MagicMock()
        mock_repo = MagicMock()
        mock_repo.get_conversation_memory.return_value = ConversationMemory(
            conversation_id=1,
            current_topic="Convolutional Layers",
        )

        # Mock search chunk
        res_chunk = SearchResult(1, 10, "AI Handbook", "Text excerpt", 5, 5, 0, 0.9, "m")
        mock_retriever.retrieve.return_value = [res_chunk]

        context_mgr = ConversationContextManager(mock_repo)
        pipeline = RAGPipeline(
            retriever=mock_retriever,
            llm_client=mock_llm,
            context_manager=context_mgr,
        )

        history = [
            {"role": "user", "content": "Explain convolutional layers."},
            {"role": "assistant", "content": "Convolutional layers apply filter kernels."},
        ]

        messages, citations, chunks = pipeline.prepare_rag_request(
            question="What are their advantages?",
            conversation_history=history,
            conversation_id=1,
        )

        self.assertGreaterEqual(len(messages), 2)
        # Memory diagnostics captured
        self.assertIn("memory", pipeline.last_diagnostics)
        self.assertEqual(pipeline.last_diagnostics["memory"]["conversation_id"], 1)
        # Effective query resolved with topic
        self.assertIn("convolutional", pipeline.last_diagnostics["query"]["effective"].lower())


class TestPhase9GUIIntegration(unittest.TestCase):
    """Test GUI memory dialog, controls, and diagnostics inspector."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def test_chat_widget_memory_controls(self) -> None:
        mock_pipeline = MagicMock()
        mock_ollama = MagicMock()
        mock_conv_repo = MagicMock()
        mock_book_repo = MagicMock()

        chat = ChatWidget(
            rag_pipeline=mock_pipeline,
            ollama_manager=mock_ollama,
            conversation_repo=mock_conv_repo,
            book_repo=mock_book_repo,
        )

        self.assertTrue(hasattr(chat, "memory_btn"))
        self.assertTrue(hasattr(chat, "context_manager"))

    def test_conversation_memory_dialog(self) -> None:
        mock_repo = MagicMock()
        context_mgr = ConversationContextManager(mock_repo)
        mock_mem = ConversationMemory(
            conversation_id=42,
            current_topic="Parallel Computing",
            rolling_summary="Summary: GPU threads and shared memory.",
            entities=[EntityRecord("CUDA", "technology", 1, 1, 3)],
        )
        mock_repo.get_conversation_memory.return_value = mock_mem

        dlg = ConversationMemoryDialog(42, context_mgr)
        self.assertEqual(dlg.entities_table.rowCount(), 1)
        self.assertIn("CUDA", dlg.entities_table.item(0, 0).text())
        self.assertIn("Parallel Computing", dlg.memory.current_topic)

    def test_rag_diagnostics_dialog_with_memory_trace(self) -> None:
        sample_diag = {
            "query": {
                "original": "How does it scale?",
                "effective": "How does it scale? (Context: Parallel Computing)",
                "intent": "conceptual",
                "is_follow_up": True,
            },
            "memory": {
                "conversation_id": 42,
                "current_topic": "Parallel Computing",
                "is_follow_up": True,
                "is_topic_change": False,
                "resolution_confidence": "HIGH",
                "rolling_summary": "Discussed CUDA grids and thread blocks.",
                "memory_tokens": 120,
            },
            "retrieval": {
                "mode": "hybrid",
                "duration_ms": 10.0,
            },
            "chunks": [],
        }
        dlg = RagDiagnosticsDialog(sample_diag)
        self.assertIsNotNone(dlg)


if __name__ == "__main__":
    unittest.main()
