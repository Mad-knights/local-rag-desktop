"""Phase 4 unit and integration tests: text chunking, overlap, metadata,
page boundary tracking, background worker, cascade deletion, and re-chunking."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.models import BookChunk, BookPage, BookRecord
from app.gui.main_window import MainWindow
from app.pdf.chunker import ChunkConfig, TextChunker, estimate_tokens
from app.pdf.chunking_worker import ChunkingWorker
from app.pdf.storage import PdfStorage


def _create_sample_pdf(directory: Path, name: str = "sample.pdf") -> Path:
    """Create a sample 3-page PDF."""
    path = directory / name
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_text((72, 72), "Chapter 1: Artificial Intelligence.\n\nMachine learning is a subset of AI.")

    p2 = doc.new_page()
    p2.insert_text((72, 72), "Deep learning uses neural networks.\n\nTransformers revolutionize NLP.")

    doc.new_page()  # empty page 3

    doc.save(str(path))
    doc.close()
    return path


class TestTextChunker(unittest.TestCase):
    """Verify chunking algorithm, size limits, overlap, paragraph & sentence handling."""

    def test_estimate_tokens_empty_and_valid(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("   "), 0)
        # 10 words -> approx 13 tokens
        text = "one two three four five six seven eight nine ten"
        tokens = estimate_tokens(text)
        self.assertEqual(tokens, 13)

    def test_chunk_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=0)
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=100, chunk_overlap=150)
        with self.assertRaises(ValueError):
            ChunkConfig(chunk_size=100, chunk_overlap=-1)

    def test_basic_chunking_and_metadata(self) -> None:
        pages = [
            BookPage(id=1, book_id=10, page_number=1, text_content="Intro text on page one.", char_count=23),
            BookPage(id=2, book_id=10, page_number=2, text_content="More text on page two.", char_count=22),
        ]
        chunker = TextChunker(ChunkConfig(chunk_size=100, chunk_overlap=20))
        chunks = chunker.chunk_pages(book_id=10, pages=pages)

        self.assertGreater(len(chunks), 0)
        first = chunks[0]
        self.assertEqual(first.book_id, 10)
        self.assertEqual(first.chunk_index, 0)
        self.assertEqual(first.start_page, 1)
        self.assertIn("Intro text", first.chunk_text)
        self.assertGreater(first.token_count, 0)
        self.assertIsNotNone(first.created_at)

    def test_chunk_size_limits_respected(self) -> None:
        # Create 10 paragraphs of 15 words (~20 tokens each)
        paragraphs = [f"Paragraph {i}: " + "word " * 15 for i in range(15)]
        full_text = "\n\n".join(paragraphs)
        pages = [BookPage(id=1, book_id=1, page_number=1, text_content=full_text, char_count=len(full_text))]

        # chunk_size = 50 tokens (roughly 2 paragraphs per chunk)
        chunker = TextChunker(ChunkConfig(chunk_size=50, chunk_overlap=10))
        chunks = chunker.chunk_pages(book_id=1, pages=pages)

        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(c.token_count, 65)  # allows boundary margin

    def test_chunk_overlap_present_in_subsequent_chunks(self) -> None:
        p1 = "First unique paragraph about apples and bananas."
        p2 = "Second unique paragraph discussing quantum physics."
        p3 = "Third unique paragraph reviewing classical architecture."
        pages = [
            BookPage(id=1, book_id=1, page_number=1, text_content=f"{p1}\n\n{p2}\n\n{p3}", char_count=100)
        ]
        # Low chunk_size forcing split, with overlap
        chunker = TextChunker(ChunkConfig(chunk_size=20, chunk_overlap=10))
        chunks = chunker.chunk_pages(book_id=1, pages=pages)

        self.assertGreaterEqual(len(chunks), 2)
        # Overlap content from end of chunk 0 should appear in chunk 1
        words_c0 = set(chunks[0].chunk_text.split())
        words_c1 = set(chunks[1].chunk_text.split())
        self.assertTrue(len(words_c0.intersection(words_c1)) > 0)

    def test_paragraph_and_sentence_preservation(self) -> None:
        text = "Sentence one is here. Sentence two follows it.\n\nNew paragraph starts here."
        pages = [BookPage(id=1, book_id=1, page_number=1, text_content=text, char_count=len(text))]
        chunker = TextChunker(ChunkConfig(chunk_size=100, chunk_overlap=20))
        chunks = chunker.chunk_pages(book_id=1, pages=pages)

        self.assertEqual(len(chunks), 1)
        self.assertIn("\n\n", chunks[0].chunk_text)

    def test_empty_text_and_empty_pages_handled_gracefully(self) -> None:
        pages = [
            BookPage(id=1, book_id=1, page_number=1, text_content="", char_count=0),
            BookPage(id=2, book_id=1, page_number=2, text_content="   \n\t  ", char_count=0),
        ]
        chunker = TextChunker()
        chunks = chunker.chunk_pages(book_id=1, pages=pages)
        self.assertEqual(chunks, [])

    def test_very_long_paragraph_decomposed(self) -> None:
        # A single paragraph of 200 words (~260 tokens)
        long_p = "This is a sentence inside a very long paragraph. " * 30
        pages = [BookPage(id=1, book_id=1, page_number=1, text_content=long_p, char_count=len(long_p))]

        chunker = TextChunker(ChunkConfig(chunk_size=60, chunk_overlap=15))
        chunks = chunker.chunk_pages(book_id=1, pages=pages)

        self.assertGreaterEqual(len(chunks), 3)
        for c in chunks:
            self.assertGreater(c.token_count, 0)
            self.assertLessEqual(c.token_count, 80)

    def test_page_number_range_preservation(self) -> None:
        pages = [
            BookPage(id=1, book_id=5, page_number=1, text_content="Page one short text.", char_count=20),
            BookPage(id=2, book_id=5, page_number=2, text_content="Page two short text.", char_count=20),
            BookPage(id=3, book_id=5, page_number=3, text_content="Page three short text.", char_count=22),
        ]
        # High chunk size so all fit into one chunk
        chunker = TextChunker(ChunkConfig(chunk_size=200, chunk_overlap=30))
        chunks = chunker.chunk_pages(book_id=5, pages=pages)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].start_page, 1)
        self.assertEqual(chunks[0].end_page, 3)


class TestBookRepositoryChunks(unittest.TestCase):
    """Verify SQLite book_chunks persistence, re-chunking, cascade delete, and querying."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "library.db"
        self.repo = BookRepository(self.db_path)
        now = datetime.now(tz=timezone.utc)
        self.book = self.repo.add_book(
            BookRecord(
                id=None,
                title="Test Book",
                original_filename="test.pdf",
                stored_filename="test.pdf",
                stored_file_path=str(self.tmp / "test.pdf"),
                file_size_bytes=1024,
                page_count=2,
                added_at=now,
                last_accessed=now,
            )
        )

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_and_retrieve_chunks(self) -> None:
        assert self.book.id is not None
        now = datetime.now(tz=timezone.utc)
        chunks = [
            BookChunk(
                id=None,
                book_id=self.book.id,
                start_page=1,
                end_page=1,
                chunk_index=0,
                chunk_text="Chunk zero text",
                token_count=15,
                created_at=now,
            ),
            BookChunk(
                id=None,
                book_id=self.book.id,
                start_page=1,
                end_page=2,
                chunk_index=1,
                chunk_text="Chunk one text",
                token_count=18,
                created_at=now,
            ),
        ]
        self.assertFalse(self.repo.has_chunks(self.book.id))
        self.repo.save_chunks(self.book.id, chunks)

        self.assertTrue(self.repo.has_chunks(self.book.id))
        retrieved = self.repo.get_chunks(self.book.id)
        self.assertEqual(len(retrieved), 2)
        self.assertEqual(retrieved[0].chunk_text, "Chunk zero text")
        self.assertEqual(retrieved[1].start_page, 1)
        self.assertEqual(retrieved[1].end_page, 2)

        refreshed_book = self.repo.find_by_id(self.book.id)
        assert refreshed_book is not None
        self.assertEqual(refreshed_book.chunking_status, "completed")
        self.assertEqual(refreshed_book.chunk_count, 2)

    def test_rechunking_replaces_old_chunks(self) -> None:
        assert self.book.id is not None
        now = datetime.now(tz=timezone.utc)
        old_chunks = [
            BookChunk(id=None, book_id=self.book.id, start_page=1, end_page=1, chunk_index=0, chunk_text="Old", token_count=5, created_at=now)
        ]
        self.repo.save_chunks(self.book.id, old_chunks)
        self.assertEqual(len(self.repo.get_chunks(self.book.id)), 1)

        new_chunks = [
            BookChunk(id=None, book_id=self.book.id, start_page=1, end_page=1, chunk_index=0, chunk_text="New 1", token_count=5, created_at=now),
            BookChunk(id=None, book_id=self.book.id, start_page=1, end_page=2, chunk_index=1, chunk_text="New 2", token_count=6, created_at=now),
        ]
        self.repo.save_chunks(self.book.id, new_chunks)
        reloaded = self.repo.get_chunks(self.book.id)
        self.assertEqual(len(reloaded), 2)
        self.assertEqual(reloaded[0].chunk_text, "New 1")

    def test_delete_book_cascades_chunks(self) -> None:
        assert self.book.id is not None
        now = datetime.now(tz=timezone.utc)
        self.repo.save_chunks(
            self.book.id,
            [BookChunk(id=None, book_id=self.book.id, start_page=1, end_page=1, chunk_index=0, chunk_text="C", token_count=2, created_at=now)],
        )
        self.assertEqual(len(self.repo.get_chunks(self.book.id)), 1)

        self.repo.delete_book(self.book.id)
        self.assertEqual(self.repo.get_chunks(self.book.id), [])


class TestChunkingWorkerAndGUI(unittest.TestCase):
    """Verify background ChunkingWorker and MainWindow chunking integration."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_chunking_worker_runs_and_emits_signals(self) -> None:
        pages = [
            BookPage(id=1, book_id=7, page_number=1, text_content="Background worker page 1 text.", char_count=30),
            BookPage(id=2, book_id=7, page_number=2, text_content="Background worker page 2 text.", char_count=30),
        ]
        worker = ChunkingWorker(book_id=7, pages=pages, config=ChunkConfig(chunk_size=50, chunk_overlap=10))

        results: dict[str, object] = {}
        loop = QEventLoop()

        def on_done(b_id: int, chunks: list[BookChunk]) -> None:
            results["book_id"] = b_id
            results["chunks"] = chunks
            loop.quit()

        worker.finished_book.connect(on_done)
        QTimer.singleShot(4000, loop.quit)
        worker.start()
        loop.exec()
        worker.wait(2000)

        self.assertEqual(results.get("book_id"), 7)
        chunks = results.get("chunks")
        assert isinstance(chunks, list)
        self.assertGreater(len(chunks), 0)

    def test_main_window_chunks_book_and_displays_tabs(self) -> None:
        config = AppConfig(project_root=self.tmp)
        pdf = _create_sample_pdf(self.tmp, "chunk_gui.pdf")

        window = MainWindow(config=config)
        storage = PdfStorage(config.data_dir)
        record = storage.import_pdf(pdf)
        saved = window.repository.add_book(record)
        assert saved.id is not None

        window._refresh_book_list()
        window.show()
        window.book_list.setCurrentRow(0)

        # Allow extraction and automatic chunking to complete
        loop = QEventLoop()
        QTimer.singleShot(1600, loop.quit)
        loop.exec()
        self._app.processEvents()

        self.assertTrue(window.repository.has_extracted_pages(saved.id))
        self.assertTrue(window.repository.has_chunks(saved.id))
        self.assertEqual(window.pdf_viewer.tabs.count(), 3)
        self.assertIn("Total Chunks", window.pdf_viewer.chunks_view.toPlainText())
        self.assertTrue(window.close())


if __name__ == "__main__":
    unittest.main()
