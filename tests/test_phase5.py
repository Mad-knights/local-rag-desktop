"""Phase 5 unit and integration tests: embedding model loading, float32 BLOB storage,
batching, offline loading, cascade deletion, background worker, and error handling."""

from __future__ import annotations

import os
import shutil
import struct
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.models import BookChunk, BookRecord, ChunkEmbedding
from app.gui.main_window import MainWindow
from app.pdf.embedding_manager import (
    EmbeddingError,
    EmbeddingModelConfig,
    LocalEmbeddingManager,
    ModelNotFoundError,
)
from app.pdf.embedding_worker import EmbeddingWorker


class MockEmbeddingModel:
    """Mock model to test embedding generation without network downloads."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> list[list[float]]:
        # Deterministic synthetic embedding vector
        results: list[list[float]] = []
        for text in texts:
            val = float(len(text) % 100) / 100.0
            vec = [val] * self.dimensions
            results.append(vec)
        return results


class TestChunkEmbeddingModel(unittest.TestCase):
    """Test ChunkEmbedding data model, BLOB serialization, and float32 integrity."""

    def test_to_blob_and_from_blob_float32(self) -> None:
        vector = [0.123456, -0.987654, 1.0, 0.0, 3.14159]
        embedding = ChunkEmbedding(
            id=1,
            chunk_id=10,
            model_name="test-model",
            model_version="1.0.0",
            dimensions=len(vector),
            vector=vector,
            created_at=datetime.now(tz=timezone.utc),
        )

        blob = embedding.to_blob()
        self.assertIsInstance(blob, bytes)
        self.assertEqual(len(blob), len(vector) * 4)  # 4 bytes per float32

        deserialized = ChunkEmbedding.from_blob(blob, len(vector))
        self.assertEqual(len(deserialized), len(vector))
        for orig, res in zip(vector, deserialized):
            self.assertAlmostEqual(orig, res, places=5)


class TestLocalEmbeddingManager(unittest.TestCase):
    """Test LocalEmbeddingManager configuration, offline checks, batch generation, and empty chunks."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.mock_model = MockEmbeddingModel(dimensions=384)
        self.config = EmbeddingModelConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            dimensions=384,
            batch_size=4,
        )
        self.manager = LocalEmbeddingManager(
            models_dir=self.tmp,
            config=self.config,
            model_instance=self.mock_model,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_single_and_batch_embedding_generation(self) -> None:
        vec = self.manager.generate_embedding("Hello world")
        self.assertEqual(len(vec), 384)
        self.assertIsInstance(vec[0], float)

        batch_vecs = self.manager.generate_embeddings_batch(["One", "Two", "Three"])
        self.assertEqual(len(batch_vecs), 3)
        self.assertEqual(len(batch_vecs[0]), 384)

    def test_empty_chunk_returns_zero_vector(self) -> None:
        vec = self.manager.generate_embedding("")
        self.assertEqual(vec, [0.0] * 384)

        vec_space = self.manager.generate_embedding("   \t  ")
        self.assertEqual(vec_space, [0.0] * 384)

    def test_embed_chunks_associates_chunk_id(self) -> None:
        now = datetime.now(tz=timezone.utc)
        chunks = [
            BookChunk(id=101, book_id=1, start_page=1, end_page=1, chunk_index=0, chunk_text="Chunk text 1", token_count=10, created_at=now),
            BookChunk(id=102, book_id=1, start_page=1, end_page=2, chunk_index=1, chunk_text="Chunk text 2", token_count=12, created_at=now),
        ]
        progress_calls: list[tuple[int, int]] = []
        embeddings = self.manager.embed_chunks(
            chunks,
            progress_callback=lambda p, t: progress_calls.append((p, t)),
        )

        self.assertEqual(len(embeddings), 2)
        self.assertEqual(embeddings[0].chunk_id, 101)
        self.assertEqual(embeddings[1].chunk_id, 102)
        self.assertEqual(embeddings[0].dimensions, 384)
        self.assertEqual(len(embeddings[0].vector), 384)
        self.assertGreater(len(progress_calls), 0)

    def test_offline_mode_raises_when_model_missing(self) -> None:
        fresh_dir = self.tmp / "empty_models"
        fresh_dir.mkdir()
        unloaded_manager = LocalEmbeddingManager(models_dir=fresh_dir)
        with self.assertRaises(ModelNotFoundError):
            unloaded_manager.load_model(offline_only=True)


class TestBookRepositoryEmbeddings(unittest.TestCase):
    """Test SQLite storage for embeddings, batch insertion, duplicate handling, and cascade deletion."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "library.db"
        self.repo = BookRepository(self.db_path)
        now = datetime.now(tz=timezone.utc)
        self.book = self.repo.add_book(
            BookRecord(
                id=None,
                title="Embedding Test Book",
                original_filename="test.pdf",
                stored_filename="test.pdf",
                stored_file_path=str(self.tmp / "test.pdf"),
                file_size_bytes=1024,
                page_count=1,
                added_at=now,
                last_accessed=now,
            )
        )
        assert self.book.id is not None
        # Add chunks
        self.repo.save_chunks(
            self.book.id,
            [
                BookChunk(id=None, book_id=self.book.id, start_page=1, end_page=1, chunk_index=0, chunk_text="C0", token_count=5, created_at=now),
                BookChunk(id=None, book_id=self.book.id, start_page=1, end_page=1, chunk_index=1, chunk_text="C1", token_count=5, created_at=now),
            ],
        )
        self.chunks = self.repo.get_chunks(self.book.id)

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_and_retrieve_single_embedding(self) -> None:
        now = datetime.now(tz=timezone.utc)
        emb = ChunkEmbedding(
            id=None,
            chunk_id=self.chunks[0].id,  # type: ignore[arg-type]
            model_name="test-model",
            model_version="1.0",
            dimensions=3,
            vector=[0.1, 0.2, 0.3],
            created_at=now,
        )
        saved = self.repo.save_embedding(emb)
        self.assertIsNotNone(saved.id)

        retrieved = self.repo.get_embedding(self.chunks[0].id)  # type: ignore[arg-type]
        assert retrieved is not None
        self.assertEqual(retrieved.chunk_id, self.chunks[0].id)
        self.assertEqual(retrieved.dimensions, 3)
        self.assertAlmostEqual(retrieved.vector[0], 0.1, places=5)
        self.assertAlmostEqual(retrieved.vector[2], 0.3, places=5)

    def test_save_embeddings_batch_and_unembedded_tracking(self) -> None:
        assert self.book.id is not None
        now = datetime.now(tz=timezone.utc)
        model_name = "sentence-transformers/all-MiniLM-L6-v2"

        unembedded_init = self.repo.get_unembedded_chunks(self.book.id, model_name)
        self.assertEqual(len(unembedded_init), 2)

        batch = [
            ChunkEmbedding(id=None, chunk_id=self.chunks[0].id, model_name=model_name, model_version="1.0", dimensions=2, vector=[1.0, 2.0], created_at=now),  # type: ignore[arg-type]
            ChunkEmbedding(id=None, chunk_id=self.chunks[1].id, model_name=model_name, model_version="1.0", dimensions=2, vector=[3.0, 4.0], created_at=now),  # type: ignore[arg-type]
        ]
        self.repo.save_embeddings_batch(self.book.id, batch)

        unembedded_after = self.repo.get_unembedded_chunks(self.book.id, model_name)
        self.assertEqual(len(unembedded_after), 0)

        book_embeddings = self.repo.get_embeddings_for_book(self.book.id)
        self.assertEqual(len(book_embeddings), 2)

    def test_duplicate_prevention_on_conflict_update(self) -> None:
        now = datetime.now(tz=timezone.utc)
        chunk_id = self.chunks[0].id
        assert chunk_id is not None

        emb1 = ChunkEmbedding(id=None, chunk_id=chunk_id, model_name="m1", model_version="1.0", dimensions=2, vector=[1.0, 2.0], created_at=now)
        self.repo.save_embedding(emb1)

        # Same chunk_id and model_name with updated vector
        emb2 = ChunkEmbedding(id=None, chunk_id=chunk_id, model_name="m1", model_version="2.0", dimensions=2, vector=[8.0, 9.0], created_at=now)
        self.repo.save_embedding(emb2)

        retrieved = self.repo.get_embedding(chunk_id, "m1")
        assert retrieved is not None
        self.assertAlmostEqual(retrieved.vector[0], 8.0, places=5)
        self.assertEqual(retrieved.model_version, "2.0")

    def test_book_deletion_cascades_embeddings(self) -> None:
        assert self.book.id is not None
        now = datetime.now(tz=timezone.utc)
        self.repo.save_embeddings_batch(
            self.book.id,
            [
                ChunkEmbedding(id=None, chunk_id=self.chunks[0].id, model_name="m", model_version="1.0", dimensions=2, vector=[1.0, 2.0], created_at=now),  # type: ignore[arg-type]
            ],
        )
        self.assertEqual(len(self.repo.get_embeddings_for_book(self.book.id)), 1)

        self.repo.delete_book(self.book.id)
        self.assertEqual(len(self.repo.get_embeddings_for_book(self.book.id)), 0)


class TestEmbeddingWorkerAndGUI(unittest.TestCase):
    """Test background EmbeddingWorker and MainWindow GUI embedding integration."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_embedding_worker_runs_and_emits_signals(self) -> None:
        now = datetime.now(tz=timezone.utc)
        chunks = [
            BookChunk(id=1, book_id=42, start_page=1, end_page=1, chunk_index=0, chunk_text="Worker chunk 1", token_count=10, created_at=now),
            BookChunk(id=2, book_id=42, start_page=1, end_page=1, chunk_index=1, chunk_text="Worker chunk 2", token_count=12, created_at=now),
        ]
        mock_model = MockEmbeddingModel(dimensions=384)
        manager = LocalEmbeddingManager(
            models_dir=self.tmp,
            config=EmbeddingModelConfig(dimensions=384, batch_size=2),
            model_instance=mock_model,
        )

        worker = EmbeddingWorker(book_id=42, chunks=chunks, embedding_manager=manager)
        results: dict[str, object] = {}
        loop = QEventLoop()

        def on_done(b_id: int, embs: list[ChunkEmbedding]) -> None:
            results["book_id"] = b_id
            results["embeddings"] = embs
            loop.quit()

        worker.finished_book.connect(on_done)
        QTimer.singleShot(4000, loop.quit)
        worker.start()
        loop.exec()
        worker.wait(2000)

        self.assertEqual(results.get("book_id"), 42)
        embs = results.get("embeddings")
        assert isinstance(embs, list)
        self.assertEqual(len(embs), 2)
        self.assertEqual(embs[0].dimensions, 384)

    def test_main_window_generates_embeddings_with_mock_manager(self) -> None:
        config = AppConfig(project_root=self.tmp)
        window = MainWindow(config=config)
        # Inject mock model into window's embedding manager to avoid network downloading in test
        window._embedding_manager = LocalEmbeddingManager(
            models_dir=config.models_dir,
            config=EmbeddingModelConfig(dimensions=384, batch_size=2),
            model_instance=MockEmbeddingModel(dimensions=384),
        )

        now = datetime.now(tz=timezone.utc)
        book = window.repository.add_book(
            BookRecord(
                id=None,
                title="GUI Embed Book",
                original_filename="gui.pdf",
                stored_filename="gui.pdf",
                stored_file_path=str(self.tmp / "gui.pdf"),
                file_size_bytes=1024,
                page_count=1,
                added_at=now,
                last_accessed=now,
                processing_status="completed",
                chunking_status="completed",
                chunk_count=2,
            )
        )
        assert book.id is not None
        window.repository.save_chunks(
            book.id,
            [
                BookChunk(id=None, book_id=book.id, start_page=1, end_page=1, chunk_index=0, chunk_text="Text 1", token_count=5, created_at=now),
                BookChunk(id=None, book_id=book.id, start_page=1, end_page=1, chunk_index=1, chunk_text="Text 2", token_count=5, created_at=now),
            ],
        )

        window._refresh_book_list()
        window.show()
        window.book_list.setCurrentRow(0)

        # Trigger embedding generation via GUI method
        window._on_embed_selected_book()

        loop = QEventLoop()
        QTimer.singleShot(1800, loop.quit)
        loop.exec()
        self._app.processEvents()

        self.assertTrue(window.repository.has_embeddings(book.id))
        refreshed = window.repository.find_by_id(book.id)
        assert refreshed is not None
        self.assertEqual(refreshed.embedding_status, "completed")
        self.assertEqual(refreshed.embedding_count, 2)
        self.assertTrue(window.close())


if __name__ == "__main__":
    unittest.main()
