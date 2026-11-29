"""Phase 3 unit and integration tests: text extraction, background worker,
SQLite page storage, and integrated PDF viewer."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import fitz  # PyMuPDF
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.models import BookPage, BookRecord
from app.gui.main_window import MainWindow
from app.gui.pdf_viewer import PdfViewerWidget
from app.pdf.extractor import ExtractedPage, PdfExtractionError, PdfTextExtractor
from app.pdf.storage import PdfStorage
from app.pdf.worker import PdfExtractionWorker


def _create_sample_pdf(directory: Path, name: str = "sample.pdf") -> Path:
    """Create a 3-page PDF: page 1 has text, page 2 is empty, page 3 has 2 paragraphs."""
    path = directory / name
    doc = fitz.open()

    page1 = doc.new_page()
    page1.insert_text((72, 72), "Chapter 1: Introduction\n\nSupervised learning uses labels.")

    doc.new_page()  # Page 2 intentionally empty

    page3 = doc.new_page()
    page3.insert_text((72, 72), "First paragraph on page three.\n\nSecond paragraph on page three.")

    doc.save(str(path))
    doc.close()
    return path


class TestPdfTextExtractor(unittest.TestCase):
    """Verify page-by-page extraction, whitespace cleanup, and error handling."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_clean_text_preserves_paragraphs_and_normalizes_spaces(self) -> None:
        raw = "  Hello   world \t here \r\n\r\n\r\n  Second   paragraph.  \n"
        cleaned = PdfTextExtractor.clean_text(raw)
        self.assertEqual(cleaned, "Hello world here\n\nSecond paragraph.")

    def test_extract_pages_preserves_numbers_and_empty_pages(self) -> None:
        pdf = _create_sample_pdf(self.tmp)
        progress_events: list[tuple[int, int]] = []

        pages = PdfTextExtractor.extract_pages(
            pdf,
            progress_callback=lambda cur, tot: progress_events.append((cur, tot)),
        )

        self.assertEqual(len(pages), 3)
        self.assertEqual([p.page_number for p in pages], [1, 2, 3])
        self.assertIn("Supervised learning", pages[0].text_content)
        self.assertEqual(pages[1].text_content, "")
        self.assertEqual(pages[1].char_count, 0)
        self.assertIn("First paragraph", pages[2].text_content)
        self.assertIn("Second paragraph", pages[2].text_content)
        self.assertEqual(progress_events, [(1, 3), (2, 3), (3, 3)])

    def test_extract_pages_missing_file_raises(self) -> None:
        with self.assertRaises(PdfExtractionError):
            PdfTextExtractor.extract_pages(self.tmp / "missing.pdf")

    def test_extract_pages_corrupted_file_raises(self) -> None:
        bad = self.tmp / "corrupt.pdf"
        bad.write_bytes(b"%PDF-1.4\nnot valid pdf data")
        with self.assertRaises(PdfExtractionError):
            PdfTextExtractor.extract_pages(bad)


class TestBookRepositoryPages(unittest.TestCase):
    """Verify SQLite book_pages storage, migration, caching check, and cascade delete."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.db_path = self.tmp / "library.db"
        self.storage = PdfStorage(self.tmp / "data")
        self.repo = BookRepository(self.db_path)

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_and_retrieve_pages(self) -> None:
        pdf = _create_sample_pdf(self.source_dir, "book.pdf")
        saved = self.repo.add_book(self.storage.import_pdf(pdf))
        assert saved.id is not None

        self.assertFalse(self.repo.has_extracted_pages(saved.id))

        pages = [
            BookPage(id=None, book_id=saved.id, page_number=1, text_content="Page 1", char_count=6),
            BookPage(id=None, book_id=saved.id, page_number=2, text_content="", char_count=0),
        ]
        self.repo.save_pages(saved.id, pages)

        self.assertTrue(self.repo.has_extracted_pages(saved.id))
        refreshed = self.repo.find_by_id(saved.id)
        assert refreshed is not None
        self.assertEqual(refreshed.processing_status, "completed")
        self.assertEqual(refreshed.page_count, 2)

        loaded = self.repo.get_pages(saved.id)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].text_content, "Page 1")
        self.assertEqual(self.repo.get_page(saved.id, 2).char_count, 0)  # type: ignore[union-attr]

    def test_delete_book_cascades_pages(self) -> None:
        pdf = _create_sample_pdf(self.source_dir, "cascade.pdf")
        saved = self.repo.add_book(self.storage.import_pdf(pdf))
        assert saved.id is not None

        self.repo.save_pages(
            saved.id,
            [BookPage(id=None, book_id=saved.id, page_number=1, text_content="Hi", char_count=2)],
        )
        self.assertTrue(self.repo.delete_book(saved.id))
        self.assertEqual(self.repo.get_pages(saved.id), [])

    def test_phase2_schema_migrates_cleanly(self) -> None:
        legacy_db = self.tmp / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            """
            CREATE TABLE books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL UNIQUE,
                stored_file_path TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                added_at TEXT NOT NULL,
                last_accessed TEXT NOT NULL
            )
            """
        )
        conn.commit()
        conn.close()

        migrated_repo = BookRepository(legacy_db)
        try:
            self.assertEqual(migrated_repo.all_books(), [])
        finally:
            migrated_repo.close()


class TestPdfExtractionWorkerAndViewer(unittest.TestCase):
    """Verify background QThread worker, PdfViewerWidget, and MainWindow integration."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_worker_extracts_pages_in_background(self) -> None:
        pdf = _create_sample_pdf(self.tmp, "worker.pdf")
        worker = PdfExtractionWorker(book_id=42, pdf_path=pdf)

        results: dict[str, object] = {}
        loop = QEventLoop()

        def on_done(book_id: int, pages: list[ExtractedPage]) -> None:
            results["book_id"] = book_id
            results["pages"] = pages
            loop.quit()

        def on_fail(book_id: int, err: str) -> None:
            results["error"] = err
            loop.quit()

        worker.finished_book.connect(on_done)
        worker.failed_book.connect(on_fail)
        QTimer.singleShot(5000, loop.quit)
        worker.start()
        loop.exec()
        worker.wait(2000)

        self.assertNotIn("error", results)
        self.assertEqual(results.get("book_id"), 42)
        pages = results.get("pages")
        assert isinstance(pages, list)
        self.assertEqual(len(pages), 3)

    def test_pdf_viewer_navigation_zoom_and_text_display(self) -> None:
        pdf = _create_sample_pdf(self.tmp, "viewer.pdf")
        viewer = PdfViewerWidget()
        pages = [
            BookPage(id=1, book_id=1, page_number=1, text_content="Page one text", char_count=13),
            BookPage(id=2, book_id=1, page_number=2, text_content="", char_count=0),
            BookPage(id=3, book_id=1, page_number=3, text_content="Page three text", char_count=15),
        ]
        viewer.load_book(pdf, extracted_pages=pages)

        self.assertEqual(viewer.total_pages, 3)
        self.assertEqual(viewer.current_page, 1)
        self.assertIn("Page one text", viewer.extracted_text_view.toPlainText())

        viewer.next_page()
        self.assertEqual(viewer.current_page, 2)
        self.assertIn("no extractable text", viewer.extracted_text_view.toPlainText())

        viewer.go_to_page(3)
        self.assertEqual(viewer.current_page, 3)
        self.assertIn("Page three text", viewer.extracted_text_view.toPlainText())

        viewer.zoom_in()
        self.assertGreater(viewer.zoom, 1.0)
        viewer.reset_zoom()
        self.assertEqual(viewer.zoom, 1.0)

        viewer.clear()
        self.assertEqual(viewer.total_pages, 0)

    def test_main_window_selects_book_opens_viewer_and_extracts(self) -> None:
        config = AppConfig(project_root=self.tmp)
        pdf = _create_sample_pdf(self.tmp, "integrated.pdf")

        window = MainWindow(config=config)
        record = window._storage.import_pdf(pdf)
        saved = window.repository.add_book(record)
        assert saved.id is not None

        window._refresh_book_list()
        window.show()
        window.book_list.setCurrentRow(0)

        # Wait briefly for background extraction to finish
        loop = QEventLoop()
        QTimer.singleShot(1200, loop.quit)
        loop.exec()
        self._app.processEvents()

        self.assertEqual(window.workspace_stack.currentWidget(), window.pdf_viewer)
        self.assertEqual(window.pdf_viewer.total_pages, 3)
        self.assertTrue(window.repository.has_extracted_pages(saved.id))
        self.assertTrue(window.close())


if __name__ == "__main__":
    unittest.main()
