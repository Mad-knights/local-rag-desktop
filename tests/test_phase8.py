"""Phase 8 unit and integration tests:
- SQLite FTS5 lexical indexing, query sanitization, and synchronization triggers
- Reciprocal Rank Fusion (RRF) and Hybrid Retrieval
- Intelligent Query Understanding (intents, page ranges, decomposition, anaphora resolution)
- Conditional boundary neighbor expansion and Local Cross-Encoder Reranker
- Chapter Outline Detection
- Adaptive Prompting with deterministic [S1] source tags and answer styles
- Deterministic Citation Validation and Grounding Verification
- PySide6 GUI RAG controls, expandable excerpt cards, and RAG Diagnostics dialog
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from PySide6.QtWidgets import QApplication

from app.ai.prompt_builder import AnswerStyle, PromptBuilder
from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.conversation_repository import ConversationRepository
from app.database.models import BookChunk, BookRecord
from app.gui.chat_message import ChatMessageWidget, ExcerptCardWidget
from app.gui.chat_widget import ChatWidget
from app.gui.rag_diagnostics_dialog import RagDiagnosticsDialog
from app.rag.chapter_detector import ChapterDetector, ChapterInfo
from app.rag.citation_manager import Citation, CitationManager
from app.rag.context_builder import ContextBuilder
from app.rag.fts_indexer import FTSIndexer, sanitize_fts5_query
from app.rag.hybrid_retriever import HybridRetriever, RetrievalMode, reciprocal_rank_fusion
from app.rag.query_understanding import (
    PageRange,
    QueryAnalysis,
    QueryIntent,
    QueryUnderstanding,
    classify_intent,
    decompose_query,
    extract_page_range,
    resolve_follow_up,
)
from app.rag.rag_pipeline import RAGPipeline
from app.rag.reranker import LocalReranker
from app.rag.retriever import DocumentRetriever
from app.rag.source_validator import SourceValidator
from app.vectorstore.vector_config import SearchResult


class TestFTS5Indexing(unittest.TestCase):
    """Test SQLite FTS5 table creation, backfill, synchronization triggers, and BM25 search."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "library.db"
        self.repo = BookRepository(self.db_path)

        now = datetime.now(tz=timezone.utc)
        self.book = self.repo.add_book(
            BookRecord(
                id=None,
                title="Systems Architecture",
                original_filename="systems.pdf",
                stored_filename="systems_1.pdf",
                stored_file_path=str(self.tmp / "systems.pdf"),
                file_size_bytes=1000,
                page_count=20,
                added_at=now,
                last_accessed=now,
            )
        )
        assert self.book.id is not None
        self.book_id = self.book.id

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fts5_virtual_table_and_triggers_exist(self) -> None:
        """Verify book_chunks_fts and synchronization triggers are created."""
        cursor = self.repo._conn.cursor()
        tables = [
            row["name"]
            for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        ]
        self.assertIn("book_chunks_fts", tables)

        triggers = [
            row["name"]
            for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
        ]
        self.assertIn("book_chunks_ai", triggers)
        self.assertIn("book_chunks_ad", triggers)
        self.assertIn("book_chunks_au", triggers)

    def test_fts5_synchronization_and_bm25_search(self) -> None:
        """Verify inserting chunks populates FTS5 and BM25 returns ranked matches."""
        now = datetime.now(tz=timezone.utc)
        chunks = [
            BookChunk(None, self.book_id, 1, 1, 0, "Python garbage collection and memory reference counting.", 8, now),
            BookChunk(None, self.book_id, 2, 2, 1, "Concurrency and GIL in CPython multiprocessing.", 8, now),
            BookChunk(None, self.book_id, 3, 3, 2, "Relational database index optimization and B-tree storage.", 8, now),
        ]
        self.repo.save_chunks(self.book_id, chunks)

        # Search keyword "garbage collection"
        indexer = FTSIndexer(self.repo)
        hits = indexer.search("garbage collection", limit=5)
        self.assertGreaterEqual(len(hits), 1)
        # Verify chunk 1 is top ranked
        top_chunk_id, bm25_score = hits[0]
        self.assertEqual(top_chunk_id, 1)
        self.assertLess(bm25_score, 0.0)  # SQLite BM25 returns negative score

        # Verify integrity and rebuild
        self.assertTrue(indexer.check_integrity())
        indexer.rebuild_index()
        self.assertTrue(indexer.check_integrity())

    def test_query_sanitizer(self) -> None:
        """Verify query sanitizer handles special characters, stopwords, and quoted phrases."""
        # Clean plain query
        sanitized = sanitize_fts5_query("What is Python memory management?")
        self.assertIn('"Python"', sanitized)
        self.assertIn('"memory"', sanitized)
        self.assertIn(" OR ", sanitized)

        # Dirty query with special operators (+, *, :, quotes)
        dirty = 'How does "garbage collection" work in C++ & Python: (AND / OR)?'
        sanitized_dirty = sanitize_fts5_query(dirty)
        self.assertIn('"garbage collection"', sanitized_dirty)
        self.assertIn('"Python"', sanitized_dirty)
        # Should not crash FTS5
        hits = self.repo.search_chunks_fts(sanitized_dirty)
        self.assertIsInstance(hits, list)

        # Empty or whitespace only
        self.assertEqual(sanitize_fts5_query("   "), "")


class TestHybridRetrieverAndRRF(unittest.TestCase):
    """Test Reciprocal Rank Fusion (RRF) math and hybrid retrieval fallbacks."""

    def test_reciprocal_rank_fusion_math(self) -> None:
        """Verify RRF formula: sum(weight / (k + rank))."""
        # Dense list: [10, 20, 30]
        # Lexical list: [20, 40, 10]
        dense_list = [10, 20, 30]
        lexical_list = [20, 40, 10]

        # For item 10:
        # rank in dense = 1 -> 1 / (60 + 1) = 1/61 ~ 0.016393
        # rank in lexical = 3 -> 1 / (60 + 3) = 1/63 ~ 0.015873
        # total = 1/61 + 1/63 ~ 0.032266
        # For item 20:
        # rank in dense = 2 -> 1/62 ~ 0.016129
        # rank in lexical = 1 -> 1/61 ~ 0.016393
        # total = 1/62 + 1/61 ~ 0.032522 (higher than item 10!)

        fused = reciprocal_rank_fusion([dense_list, lexical_list], k=60)
        self.assertEqual(len(fused), 4)
        top_id, top_score = fused[0]
        self.assertEqual(top_id, 20)
        self.assertAlmostEqual(top_score, (1.0 / 62) + (1.0 / 61), places=5)

    def test_hybrid_retriever_modes_and_fallbacks(self) -> None:
        """Verify hybrid retriever properly handles hybrid, dense-only, and lexical-only modes."""
        mock_dense_retriever = MagicMock()
        mock_fts_indexer = MagicMock()
        mock_repo = MagicMock()

        retriever = HybridRetriever(
            doc_retriever=mock_dense_retriever,
            fts_indexer=mock_fts_indexer,
            book_repo=mock_repo,
            default_top_k=3,
            rrf_k=60,
        )

        r_dense1 = SearchResult(1, 10, "Book A", "Text 1", 1, 1, 0, 0.95, "m")
        r_dense2 = SearchResult(2, 10, "Book A", "Text 2", 2, 2, 1, 0.85, "m")

        # 1. Dense Only Mode
        mock_dense_retriever.retrieve.return_value = [r_dense1, r_dense2]
        results_dense = retriever.retrieve("query", mode=RetrievalMode.DENSE)
        self.assertEqual(len(results_dense), 2)
        self.assertEqual(results_dense[0].retrieval_method, "dense")

        # 2. Lexical Only Mode
        mock_fts_indexer.search.return_value = [(1, -2.5), (3, -1.2)]
        mock_repo.get_chunks_with_metadata.return_value = {
            1: {"book_id": 10, "book_title": "Book A", "chunk_text": "Text 1", "start_page": 1, "end_page": 1, "chunk_index": 0},
            3: {"book_id": 10, "book_title": "Book A", "chunk_text": "Text 3", "start_page": 3, "end_page": 3, "chunk_index": 2},
        }
        results_lex = retriever.retrieve("query", mode=RetrievalMode.LEXICAL)
        self.assertEqual(len(results_lex), 2)
        self.assertEqual(results_lex[0].retrieval_method, "lexical")

        # 3. Hybrid Mode
        results_hybrid = retriever.retrieve("query", mode=RetrievalMode.HYBRID)
        self.assertGreaterEqual(len(results_hybrid), 1)
        self.assertEqual(results_hybrid[0].retrieval_method, "hybrid")

        # 4. Multi-query Hybrid Fusion
        multi_results = retriever.retrieve_multi_query(["sub query 1", "sub query 2"], top_k=2)
        self.assertIsInstance(multi_results, list)


class TestQueryUnderstanding(unittest.TestCase):
    """Test question intent classification, page range extraction, decomposition, and follow-up resolution."""

    def test_intent_classification(self) -> None:
        self.assertEqual(classify_intent("Compare FAISS with ChromaDB"), QueryIntent.COMPARISON)
        self.assertEqual(classify_intent("What is the difference between threads and processes?"), QueryIntent.COMPARISON)
        self.assertEqual(classify_intent("Summarize chapter 3"), QueryIntent.PAGE_OR_CHAPTER_SPECIFIC)
        self.assertEqual(classify_intent("Give me an overview of deep learning"), QueryIntent.SUMMARY)
        self.assertEqual(classify_intent("Show me sample code for PySide6 button"), QueryIntent.EXAMPLE_REQUEST)
        self.assertEqual(classify_intent("How does backpropagation work in neural nets?"), QueryIntent.CONCEPTUAL)
        self.assertEqual(classify_intent("Who invented Python?"), QueryIntent.FACTUAL)

    def test_page_range_extraction(self) -> None:
        p1 = extract_page_range("What is discussed on pages 15-20?")
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertEqual(p1.start_page, 15)
        self.assertEqual(p1.end_page, 20)
        self.assertTrue(p1.matches_chunk(18, 19))
        self.assertFalse(p1.matches_chunk(22, 25))

        p2 = extract_page_range("Explain page 42 in detail")
        self.assertIsNotNone(p2)
        assert p2 is not None
        self.assertEqual(p2.start_page, 42)
        self.assertEqual(p2.end_page, 42)

        p3 = extract_page_range("Summarize chapter 4")
        self.assertIsNotNone(p3)
        assert p3 is not None
        self.assertEqual(p3.chapter_number, 4)

    def test_query_decomposition(self) -> None:
        subs = decompose_query("Compare Vector Databases and Inverted Indexes", QueryIntent.COMPARISON)
        self.assertGreaterEqual(len(subs), 2)
        self.assertIn("Vector Databases", subs)
        self.assertIn("Inverted Indexes", subs)

    def test_follow_up_resolution(self) -> None:
        history = [
            {"role": "user", "content": "What is SQLite FTS5?"},
            {"role": "assistant", "content": "SQLite FTS5 is a full-text search engine module."},
        ]
        is_follow_up, resolved = resolve_follow_up("How does it work?", history)
        self.assertTrue(is_follow_up)
        self.assertIn("Context:", resolved)


class TestContextBuilderAndReranker(unittest.TestCase):
    """Test boundary expansion, page filtering, cross-encoder reranking, and chapter outline detection."""

    def test_boundary_neighbor_expansion(self) -> None:
        mock_repo = MagicMock()
        # Incomplete chunk ending without punctuation
        r = SearchResult(1, 10, "Book A", "The primary limitation of this algorithm is that it requires", 1, 1, 0, 0.9, "m")
        # Neighbor chunk providing completion
        neighbor = BookChunk(2, 10, 1, 1, 1, "substantial GPU memory. After initialization, memory stabilizes.", 8, None)
        mock_repo.get_chunk_neighbor.return_value = neighbor

        builder = ContextBuilder(max_context_tokens=1500, book_repo=mock_repo)
        results = builder.build_context([r], expand_neighbors=True)

        self.assertEqual(len(results), 1)
        expanded_text = results[0].original_chunk_text
        self.assertIn("substantial GPU memory.", expanded_text)

    def test_page_range_prioritization(self) -> None:
        r1 = SearchResult(1, 10, "Book A", "Irrelevant page 5.", 5, 5, 0, 0.95, "m")
        r2 = SearchResult(2, 10, "Book A", "Target page 12.", 12, 12, 1, 0.70, "m")

        builder = ContextBuilder(max_context_tokens=1500)
        page_range = PageRange(start_page=10, end_page=15)
        selected = builder.build_context([r1, r2], page_range=page_range)

        # r2 overlaps page_range, so it should be prioritized first
        self.assertEqual(selected[0].chunk_id, 2)

    def test_reranker_fallback_and_scoring(self) -> None:
        # Mock cross-encoder model
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.15, 0.92]  # scores for chunk 1, chunk 2

        reranker = LocalReranker(enabled=True, model_instance=mock_model)
        r1 = SearchResult(1, 10, "Book A", "Text A", 1, 1, 0, 0.9, "m")
        r2 = SearchResult(2, 10, "Book A", "Text B", 2, 2, 1, 0.8, "m")

        reranked = reranker.rerank("user question", [r1, r2])
        self.assertEqual(len(reranked), 2)
        # r2 received score 0.92, so it should be ranked first
        self.assertEqual(reranked[0].chunk_id, 2)
        self.assertEqual(reranked[0].retrieval_method, "reranked")

    def test_chapter_detector(self) -> None:
        detector = ChapterDetector()
        # Test nonexistent file returns empty list gracefully
        self.assertEqual(detector.detect_chapters(Path("nonexistent.pdf")), [])


class TestPromptBuilderAndSourceValidation(unittest.TestCase):
    """Test deterministic source tags [S1], answer styles, and citation validation."""

    def test_deterministic_source_tags_and_styles(self) -> None:
        builder = PromptBuilder()
        res = SearchResult(1, 10, "Book A", "Transformers use self-attention.", 12, 12, 0, 0.9, "m")

        # Format chunk contains [S1]
        formatted = builder.format_context_chunk(res, index=1)
        self.assertIn("[S1]", formatted)
        self.assertIn("Book: Book A", formatted)

        # Answer styles
        messages_concise = builder.build_messages("query", [res], style=AnswerStyle.CONCISE)
        self.assertIn("concise response", messages_concise[0]["content"])

        messages_academic = builder.build_messages("query", [res], style=AnswerStyle.ACADEMIC)
        self.assertIn("formal academic tone", messages_academic[0]["content"])

    def test_source_validator_grounding(self) -> None:
        validator = SourceValidator()
        chunk1 = SearchResult(1, 10, "Book A", "Text on page 12.", 12, 12, 0, 0.9, "m")
        chunk2 = SearchResult(2, 10, "Book A", "Text on page 20.", 20, 20, 1, 0.8, "m")

        # Answer with valid citations
        valid_answer = "Transformers rely on attention [S1] and also see [Book A, Page 20]."
        res1 = validator.validate_citations(valid_answer, [chunk1, chunk2])
        self.assertEqual(res1.grounding_score, 1.0)
        self.assertEqual(len(res1.valid_citations), 2)
        self.assertEqual(len(res1.invalid_citations), 0)

        # Answer with hallucinated / ungrounded citations
        hallucinated_answer = "This fact is from [S9] and page 99 [Book A, Page 99]."
        res2 = validator.validate_citations(hallucinated_answer, [chunk1, chunk2])
        self.assertEqual(len(res2.invalid_citations), 2)
        self.assertIn("[S9]", res2.invalid_citations)
        self.assertIn("[Book A, Page 99]", res2.invalid_citations)
        self.assertLess(res2.grounding_score, 1.0)


class TestPhase8GUIIntegration(unittest.TestCase):
    """Test GUI widgets: ChatWidget controls, expandable excerpt cards, and RAG diagnostics modal."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def test_chat_widget_controls_exist(self) -> None:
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

        # Phase 8 controls
        self.assertTrue(hasattr(chat, "mode_combo"))
        self.assertTrue(hasattr(chat, "style_combo"))
        self.assertTrue(hasattr(chat, "rerank_check"))
        self.assertTrue(hasattr(chat, "diagnostics_btn"))
        self.assertEqual(chat.mode_combo.count(), 3)
        self.assertEqual(chat.style_combo.count(), 4)

    def test_expandable_excerpt_card(self) -> None:
        res = SearchResult(1, 10, "Title A", "Sample excerpt text.", 5, 5, 0, 0.88, "m")
        msg = ChatMessageWidget(role="assistant", content="Answer with excerpts", excerpts=[res])
        self.assertFalse(msg.excerpts_toggle_btn.isHidden())
        self.assertIn("1", msg.excerpts_toggle_btn.text())

    def test_rag_diagnostics_dialog(self) -> None:
        sample_diag = {
            "query": {
                "original": "Compare A and B",
                "effective": "Compare A and B",
                "intent": "comparison",
                "sub_queries": ["A", "B"],
            },
            "retrieval": {
                "mode": "hybrid",
                "reranker_used": False,
                "duration_ms": 12.5,
                "total_candidates": 4,
            },
            "chunks": [
                {
                    "chunk_id": 1,
                    "book": "Book A",
                    "pages": "10-10",
                    "method": "hybrid",
                    "similarity_score": 0.032,
                    "snippet": "Test snippet...",
                }
            ],
            "validation": {
                "total_citations": 1,
                "valid_citations": 1,
                "invalid_citations": [],
                "grounding_score": 1.0,
            },
            "total_prep_ms": 15.0,
        }
        dlg = RagDiagnosticsDialog(sample_diag)
        self.assertEqual(dlg.table.rowCount(), 1)


if __name__ == "__main__":
    unittest.main()
