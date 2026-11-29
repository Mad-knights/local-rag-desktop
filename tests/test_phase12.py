"""Unit and integration tests for Phase 12 — Performance & Memory Optimization."""

from __future__ import annotations

import gc
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.connection import open_connection
from app.database.models import BookChunk, BookPage, BookRecord, ChunkEmbedding
from app.gui.pdf_page_viewer import PdfPageViewerDialog
from app.rag.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from app.rag.source_reference import SourceReference, build_source_references
from app.vectorstore.vector_config import SearchResult
from app.vectorstore.index_manager import VectorIndexConfig, VectorIndexManager
import unittest


class TestPhase12Performance(unittest.TestCase):
    """Test suite verifying performance enhancements, bounded caches, and zero regressions."""

    @classmethod
    def setUpClass(cls) -> None:
        if not QApplication.instance():
            cls.app = QApplication([])
        else:
            cls.app = QApplication.instance()

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_p12.db"
        self.repo = BookRepository(self.db_path)

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_sqlite_pragmas_applied(self) -> None:
        """Verify SQLite connection applies WAL, NORMAL synchronous, and memory cache tuning."""
        conn = open_connection(self.db_path)
        try:
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            sync_mode = conn.execute("PRAGMA synchronous;").fetchone()[0]
            cache_size = conn.execute("PRAGMA cache_size;").fetchone()[0]
            temp_store = conn.execute("PRAGMA temp_store;").fetchone()[0]

            self.assertEqual(journal_mode.lower(), "wal")
            # 1 = NORMAL
            self.assertEqual(sync_mode, 1)
            # -8000 = 8MB cache
            self.assertEqual(cache_size, -8000)
            # 2 = MEMORY
            self.assertEqual(temp_store, 2)
        finally:
            conn.close()

    def test_composite_indexes_exist(self) -> None:
        """Verify composite indexes on book_pages and book_chunks are created."""
        cursor = self.repo._conn.execute("SELECT name FROM sqlite_master WHERE type='index';")
        indexes = {row["name"] for row in cursor.fetchall()}

        self.assertIn("idx_book_pages_composite", indexes)
        self.assertIn("idx_book_chunks_composite", indexes)

    def test_batch_chunk_metadata_lookup(self) -> None:
        """Verify get_chunks_with_metadata eliminates N+1 queries by returning batch mappings."""
        rec = BookRecord(
            id=None,
            title="Optimized Book",
            original_filename="opt.pdf",
            stored_filename="opt.pdf",
            stored_file_path=str(self.temp_dir),
            file_size_bytes=1024,
            page_count=5,
            added_at=datetime.now(timezone.utc),
            last_accessed=datetime.now(timezone.utc),
        )
        saved = self.repo.add_book(rec)
        chunks = [
            BookChunk(
                id=None,
                book_id=saved.id,
                start_page=i,
                end_page=i,
                chunk_index=i,
                chunk_text=f"Batch chunk text content {i}",
                token_count=10,
                created_at=datetime.now(timezone.utc),
            )
            for i in range(1, 6)
        ]
        self.repo.save_chunks(saved.id, chunks)
        saved_chunks = self.repo.get_chunks(saved.id)
        chunk_ids = [c.id for c in saved_chunks]

        # Call batch lookup
        metadata_map = self.repo.get_chunks_with_metadata(chunk_ids)
        self.assertEqual(len(metadata_map), 5)
        for cid in chunk_ids:
            self.assertIn(cid, metadata_map)
            self.assertEqual(metadata_map[cid]["book_title"], "Optimized Book")

    def test_fts5_optimized_query_no_join_when_unfiltered(self) -> None:
        """Verify search_chunks_fts executes efficiently without join when book_ids is None."""
        rec = BookRecord(
            id=None,
            title="FTS Book",
            original_filename="fts.pdf",
            stored_filename="fts.pdf",
            stored_file_path=str(self.temp_dir),
            file_size_bytes=1024,
            page_count=1,
            added_at=datetime.now(timezone.utc),
            last_accessed=datetime.now(timezone.utc),
        )
        saved = self.repo.add_book(rec)
        chunks = [
            BookChunk(
                id=None,
                book_id=saved.id,
                start_page=1,
                end_page=1,
                chunk_index=1,
                chunk_text="Quantum teleportation and quantum state entanglement",
                token_count=8,
                created_at=datetime.now(timezone.utc),
            )
        ]
        self.repo.save_chunks(saved.id, chunks)

        results = self.repo.search_chunks_fts("quantum", limit=5)
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0][0], int)
        self.assertIsInstance(results[0][1], float)

    def test_source_reference_cached_stat_calls(self) -> None:
        """Verify build_source_references caches path and file existence lookups."""
        dummy_file = Path(self.temp_dir) / "test_book.pdf"
        dummy_file.write_text("dummy")

        results = [
            SearchResult(
                chunk_id=1,
                book_id=1,
                book_title="Test",
                original_chunk_text="Text 1",
                start_page=1,
                end_page=1,
                chunk_index=0,
                similarity_score=0.9,
                model_name="mock",
                pdf_path=str(dummy_file),
            ),
            SearchResult(
                chunk_id=2,
                book_id=1,
                book_title="Test",
                original_chunk_text="Text 2",
                start_page=2,
                end_page=2,
                chunk_index=1,
                similarity_score=0.8,
                model_name="mock",
                pdf_path=str(dummy_file),
            ),
        ]

        with patch("pathlib.Path.is_file", wraps=dummy_file.is_file) as mock_is_file:
            sources = build_source_references(results, book_repo=self.repo, validate_files=True)
            self.assertEqual(len(sources), 2)
            # Both chunks have same pdf_path, so is_file should only be called once!
            self.assertEqual(mock_is_file.call_count, 1)

    def test_pdf_page_viewer_lru_cache_bounded(self) -> None:
        """Verify PdfPageViewerDialog caps its page pixmap cache to 4 entries."""
        import fitz
        pdf_path = Path(self.temp_dir) / "sample_doc.pdf"
        doc = fitz.open()
        for i in range(10):
            page = doc.new_page()
            page.insert_text((50, 50), f"Test Page Number {i+1}")
        doc.save(str(pdf_path))
        doc.close()

        viewer = PdfPageViewerDialog(
            pdf_path=pdf_path,
            page_number=1,
            book_title="Sample Document",
        )
        try:
            # Navigate through 6 pages
            for p in range(1, 7):
                viewer.go_to_page(p)

            # Ensure page cache does not exceed 4
            self.assertLessEqual(len(viewer._page_cache), 4)
        finally:
            viewer.close()

    def test_hybrid_retriever_preserves_dense_score(self) -> None:
        """Verify hybrid retriever retains the true dense similarity score alongside rrf_score."""
        mock_dense_res = SearchResult(
            chunk_id=1,
            book_id=1,
            book_title="AI Book",
            original_chunk_text="Deep learning content",
            start_page=1,
            end_page=1,
            chunk_index=0,
            similarity_score=0.875,
            model_name="test",
        )

        mock_doc_retriever = MagicMock()
        mock_doc_retriever.retrieve.return_value = [mock_dense_res]
        mock_fts_indexer = MagicMock()
        mock_fts_indexer.search.return_value = [(1, -5.0)]

        retriever = HybridRetriever(
            doc_retriever=mock_doc_retriever,
            fts_indexer=mock_fts_indexer,
            book_repo=self.repo,
        )

        results = retriever.retrieve("deep learning", top_k=1)
        self.assertEqual(len(results), 1)
        # dense_score must retain original dense score 0.875, not rrf score!
        self.assertAlmostEqual(results[0].dense_score, 0.875, places=3)
        self.assertIsNotNone(results[0].lexical_score)


if __name__ == "__main__":
    unittest.main()
