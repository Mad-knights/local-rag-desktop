"""Phase 6 unit and integration tests: FAISS vector indexing, similarity search,
SQLite metadata joining, book deletion synchronization, background worker, and GUI integration."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.models import BookChunk, BookRecord, ChunkEmbedding
from app.gui.main_window import MainWindow
from app.vectorstore.faiss_store import FaissVectorStore
from app.vectorstore.index_manager import VectorIndexManager
from app.vectorstore.indexing_worker import IndexingWorker
from app.vectorstore.vector_config import IndexMetadata, SearchResult, VectorIndexConfig
from app.vectorstore.vector_errors import (
    CorruptedIndexError,
    IndexNotFoundError,
    InvalidVectorDataError,
    VectorDimensionMismatchError,
    VectorStoreError,
)


def _create_synthetic_vector(dim: int, seed: int = 42) -> np.ndarray:
    """Generate a deterministic synthetic L2-normalized float32 vector."""
    rng = np.random.RandomState(seed)
    vec = rng.randn(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


class TestVectorConfigAndMetadata(unittest.TestCase):
    """Test VectorIndexConfig and IndexMetadata dataclasses and serialization."""

    def test_vector_config_defaults(self) -> None:
        cfg = VectorIndexConfig(dimensions=384, model_name="all-MiniLM-L6-v2")
        self.assertEqual(cfg.dimensions, 384)
        self.assertEqual(cfg.model_name, "all-MiniLM-L6-v2")
        self.assertEqual(cfg.index_type, "IndexIDMap2(IndexFlatIP)")
        self.assertEqual(cfg.metric, "inner_product")

    def test_index_metadata_serialization(self) -> None:
        meta = IndexMetadata(
            model_name="test-model",
            dimensions=384,
            vector_count=42,
            index_type="IndexIDMap2(IndexFlatIP)",
            metric="inner_product",
        )
        d = meta.to_dict()
        self.assertEqual(d["model_name"], "test-model")
        self.assertEqual(d["dimensions"], 384)
        self.assertEqual(d["vector_count"], 42)

        reconstructed = IndexMetadata.from_dict(d)
        self.assertEqual(reconstructed.model_name, meta.model_name)
        self.assertEqual(reconstructed.dimensions, meta.dimensions)
        self.assertEqual(reconstructed.vector_count, meta.vector_count)


class TestFaissVectorStore(unittest.TestCase):
    """Test low-level FAISS IndexIDMap2 vector store, persistence, and search."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.config = VectorIndexConfig(dimensions=384, model_name="test-model")
        self.store = FaissVectorStore(self.tmp_dir, self.config)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_add_vectors_and_persistence(self) -> None:
        v1 = _create_synthetic_vector(384, seed=1)
        v2 = _create_synthetic_vector(384, seed=2)
        vectors = np.vstack([v1, v2])
        ids = [101, 102]

        added = self.store.add_vectors(vectors, ids)
        self.assertEqual(added, 2)
        self.assertEqual(self.store.total_vectors, 2)

        # Save index to disk
        self.store.save_index()
        self.assertTrue((self.store.index_dir / "index.faiss").exists())
        self.assertTrue((self.store.index_dir / "index_metadata.json").exists())

        # Reload store in fresh instance
        reloaded = FaissVectorStore(self.tmp_dir, self.config)
        reloaded.load_index()
        self.assertEqual(reloaded.total_vectors, 2)
        self.assertIn(101, reloaded.indexed_chunk_ids)
        self.assertIn(102, reloaded.indexed_chunk_ids)

    def test_dimension_mismatch_and_invalid_data(self) -> None:
        # Wrong dimension
        bad_dim = np.ones((1, 128), dtype=np.float32)
        with self.assertRaises(VectorDimensionMismatchError):
            self.store.add_vectors(bad_dim, [1])

        # NaN / Inf rejection
        nan_vec = np.full((1, 384), np.nan, dtype=np.float32)
        with self.assertRaises(InvalidVectorDataError):
            self.store.add_vectors(nan_vec, [2])

        inf_vec = np.full((1, 384), np.inf, dtype=np.float32)
        with self.assertRaises(InvalidVectorDataError):
            self.store.add_vectors(inf_vec, [3])

        # Mismatched length between vectors and ids
        v1 = _create_synthetic_vector(384)
        with self.assertRaises(InvalidVectorDataError):
            self.store.add_vectors(np.vstack([v1]), [10, 20])

    def test_similarity_search_and_threshold(self) -> None:
        v1 = _create_synthetic_vector(384, seed=10)
        v2 = _create_synthetic_vector(384, seed=20)
        self.store.add_vectors(np.vstack([v1, v2]), [1001, 1002])

        # Search with exact v1 query -> score should be very close to 1.0
        results = self.store.search_vectors(v1, top_k=2, min_similarity=-1.0)
        self.assertEqual(len(results), 2)
        top_id, top_score = results[0]
        self.assertEqual(top_id, 1001)
        self.assertAlmostEqual(top_score, 1.0, places=4)

        # Threshold filter test
        filtered = self.store.search_vectors(v1, top_k=2, min_similarity=0.999)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0][0], 1001)

    def test_remove_vectors(self) -> None:
        v1 = _create_synthetic_vector(384, seed=30)
        v2 = _create_synthetic_vector(384, seed=31)
        self.store.add_vectors(np.vstack([v1, v2]), [201, 202])
        self.assertEqual(self.store.total_vectors, 2)

        removed = self.store.remove_vectors([201])
        self.assertEqual(removed, 1)
        self.assertEqual(self.store.total_vectors, 1)
        self.assertNotIn(201, self.store.indexed_chunk_ids)
        self.assertIn(202, self.store.indexed_chunk_ids)

    def test_corrupted_metadata_handling(self) -> None:
        self.store.initialize_new_index()
        self.store.save_index()
        meta_file = self.store.index_dir / "index_metadata.json"
        meta_file.write_text("{bad_json...", encoding="utf-8")

        store = FaissVectorStore(self.tmp_dir, self.config)
        with self.assertRaises(CorruptedIndexError):
            store.load_index()


class TestVectorIndexManagerIntegration(unittest.TestCase):
    """Test VectorIndexManager integration with SQLite database, search, and sync."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.db_path = self.tmp_dir / "test_library.db"
        self.vector_dir = self.tmp_dir / "vectorstore"
        self.repo = BookRepository(self.db_path)
        self.config = VectorIndexConfig(
            dimensions=384,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
        self.manager = VectorIndexManager(
            repository=self.repo,
            vectorstore_dir=self.vector_dir,
            config=self.config,
        )

        # Populate SQLite with a test book, chunks, and embeddings
        self.book = self.repo.add_book(
            BookRecord(
                id=None,
                title="Vector Test Book",
                original_filename="test.pdf",
                stored_filename="test_stored.pdf",
                stored_file_path=str(self.tmp_dir / "test.pdf"),
                file_size_bytes=1024,
                page_count=2,
                added_at=datetime.now(tz=timezone.utc),
                last_accessed=datetime.now(tz=timezone.utc),
            )
        )
        self.chunk1 = BookChunk(
            id=None,
            book_id=self.book.id,
            chunk_index=0,
            start_page=1,
            end_page=1,
            chunk_text="Artificial intelligence and machine learning principles.",
            token_count=10,
            created_at=datetime.now(tz=timezone.utc),
        )
        self.chunk2 = BookChunk(
            id=None,
            book_id=self.book.id,
            chunk_index=1,
            start_page=2,
            end_page=2,
            chunk_text="Vector embeddings and fast similarity retrieval.",
            token_count=10,
            created_at=datetime.now(tz=timezone.utc),
        )
        self.repo.save_chunks(self.book.id, [self.chunk1, self.chunk2])

        # Retrieve saved chunks to get assigned DB IDs
        saved_chunks = self.repo.get_chunks(self.book.id)
        self.chunk1_id = saved_chunks[0].id
        self.chunk2_id = saved_chunks[1].id

        self.vec1 = _create_synthetic_vector(384, seed=101)
        self.vec2 = _create_synthetic_vector(384, seed=102)

        emb1 = ChunkEmbedding(
            id=None,
            chunk_id=self.chunk1_id,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_version="1.0.0",
            dimensions=384,
            vector=self.vec1.tolist(),
            created_at=datetime.now(tz=timezone.utc),
        )
        emb2 = ChunkEmbedding(
            id=None,
            chunk_id=self.chunk2_id,
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_version="1.0.0",
            dimensions=384,
            vector=self.vec2.tolist(),
            created_at=datetime.now(tz=timezone.utc),
        )
        self.repo.save_embeddings_batch(self.book.id, [emb1, emb2])

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_index_book_and_statistics(self) -> None:
        indexed_count = self.manager.index_book(self.book.id)
        self.assertEqual(indexed_count, 2)

        stats = self.manager.get_index_statistics()
        self.assertEqual(stats["indexed_vectors"], 2)
        self.assertEqual(stats["dimensions"], 384)
        self.assertEqual(stats["database_embeddings"], 2)
        self.assertTrue(stats["is_synchronized"])
        self.assertTrue(stats["persisted_on_disk"])

    def test_search_similar_chunks(self) -> None:
        self.manager.index_book(self.book.id)

        # Search with exact vec1
        results = self.manager.search_similar_chunks(
            query_vector=self.vec1,
            top_k=2,
            min_similarity=-1.0,
        )
        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], SearchResult)
        self.assertEqual(results[0].chunk_id, self.chunk1_id)
        self.assertEqual(results[0].book_id, self.book.id)
        self.assertEqual(results[0].book_title, "Vector Test Book")
        self.assertEqual(results[0].start_page, 1)
        self.assertEqual(results[0].end_page, 1)
        self.assertIn("Artificial intelligence", results[0].original_chunk_text)
        self.assertAlmostEqual(results[0].similarity_score, 1.0, places=4)

    def test_synchronize_book_deletion(self) -> None:
        self.manager.index_book(self.book.id)
        self.assertEqual(self.manager.store.total_vectors, 2)

        # Synchronize book deletion
        removed = self.manager.synchronize_book_deletion(self.book.id)
        self.assertEqual(removed, 2)
        self.assertEqual(self.manager.store.total_vectors, 0)

    def test_rebuild_index(self) -> None:
        self.manager.index_book(self.book.id)
        self.assertEqual(self.manager.store.total_vectors, 2)

        rebuilt = self.manager.rebuild_index()
        self.assertEqual(rebuilt, 2)
        self.assertEqual(self.manager.store.total_vectors, 2)


class TestIndexingWorker(unittest.TestCase):
    """Test asynchronous IndexingWorker QThread execution and signals."""

    @classmethod
    def setUpClass(cls) -> None:
        if not QApplication.instance():
            cls.app = QApplication([])
        else:
            cls.app = QApplication.instance()

    def setUp(self) -> None:
        self.mock_manager = MagicMock()
        self.mock_manager.index_book.return_value = 5
        self.mock_manager.index_all_books.return_value = 12
        self.mock_manager.rebuild_index.return_value = 12

    def test_worker_index_book_success(self) -> None:
        worker = IndexingWorker(self.mock_manager, book_id=1)
        results: list[int] = []
        worker.finished_indexing.connect(results.append)

        loop = QEventLoop()
        worker.finished_indexing.connect(lambda _: loop.quit())
        worker.failed_indexing.connect(lambda _: loop.quit())
        worker.start()
        loop.exec()

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], 5)

    def test_worker_cancellation(self) -> None:
        worker = IndexingWorker(self.mock_manager, book_id=None, rebuild=False)
        worker.request_cancel()
        self.assertTrue(worker._cancelled)


class TestPhase6GUIIntegration(unittest.TestCase):
    """Test GUI integration of vector indexing actions, buttons, and status."""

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

    def test_vector_gui_elements_exist(self) -> None:
        self.assertTrue(hasattr(self.window, "index_button"))
        self.assertTrue(hasattr(self.window, "rebuild_index_action"))
        self.assertTrue(hasattr(self.window, "index_stats_action"))
        self.assertIsNotNone(self.window._vector_manager)

    def test_vector_stats_display(self) -> None:
        stats = self.window._vector_manager.get_index_statistics()
        self.assertEqual(stats["indexed_vectors"], 0)


if __name__ == "__main__":
    unittest.main()
