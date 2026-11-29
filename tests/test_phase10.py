"""Unit and integration test suite for Phase 10 — PDF References & Source Page Viewer."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import fitz  # PyMuPDF
from PySide6.QtWidgets import QApplication

from app.gui.chat_message import ChatMessageWidget, ExcerptCardWidget
from app.gui.pdf_page_viewer import PdfPageViewerDialog
from app.gui.rag_diagnostics_dialog import RagDiagnosticsDialog
from app.rag.citation_manager import Citation, CitationManager
from app.rag.rag_pipeline import RAGPipeline
from app.rag.source_reference import (
    RAGResponse,
    SourceReference,
    build_source_references,
    to_display_page_number,
    to_internal_page_index,
)
from app.vectorstore.vector_config import SearchResult


def create_sample_pdf(path: Path, num_pages: int = 5) -> Path:
    """Create a valid sample PDF document using PyMuPDF for visual testing."""
    doc = fitz.open()
    for i in range(1, num_pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 100), f"Sample Book - Page {i}\nSupporting text on page {i}")
    doc.save(str(path))
    doc.close()
    return path


class TestPdfSourceReferences(unittest.TestCase):
    """Test SourceReference model, page conversions, deduplication, and propagation."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.sample_pdf = create_sample_pdf(self.tmp / "deep_learning.pdf", num_pages=10)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_source_reference_contains_pdf_metadata(self) -> None:
        ref = SourceReference(
            book_id=1,
            book_title="Deep Learning",
            pdf_path=str(self.sample_pdf),
            page_start=42,
            page_end=42,
            chunk_id=1837,
            chunk_text="Gradient descent is an optimization algorithm...",
            relevance_score=0.91,
            source_tag="S1",
            file_available=True,
        )

        self.assertEqual(ref.book_id, 1)
        self.assertEqual(ref.book_title, "Deep Learning")
        self.assertEqual(ref.page_number, 42)
        self.assertEqual(ref.page_start, 42)
        self.assertEqual(ref.page_end, 42)
        self.assertEqual(ref.page_label, "Page 42")
        self.assertIn("Deep Learning", ref.label)
        self.assertIn("Page 42", ref.label)
        self.assertTrue(ref.file_available)

        # Dictionary serialization
        d = ref.to_dict()
        self.assertEqual(d["chunk_id"], 1837)
        self.assertEqual(d["pdf_path"], str(self.sample_pdf))

        # Reconstitution
        reconstructed = SourceReference.from_dict(d)
        self.assertEqual(reconstructed.chunk_id, 1837)
        self.assertEqual(reconstructed.page_label, "Page 42")

    def test_pdf_page_index_conversion(self) -> None:
        # 1-based display number to 0-based internal index
        self.assertEqual(to_internal_page_index(1), 0)
        self.assertEqual(to_internal_page_index(42), 41)
        self.assertEqual(to_internal_page_index(100), 99)
        self.assertEqual(to_internal_page_index(0), 0)  # clamped

        # 0-based internal index to 1-based display number
        self.assertEqual(to_display_page_number(0), 1)
        self.assertEqual(to_display_page_number(41), 42)
        self.assertEqual(to_display_page_number(99), 100)

    def test_duplicate_page_sources_are_deduplicated(self) -> None:
        # 3 chunks from the exact same book and page
        c1 = SearchResult(101, 1, "Deep Learning", "Text chunk 1", 42, 42, 1, 0.95, "m", pdf_path=str(self.sample_pdf))
        c2 = SearchResult(102, 1, "Deep Learning", "Text chunk 2", 42, 42, 2, 0.88, "m", pdf_path=str(self.sample_pdf))
        c3 = SearchResult(103, 1, "Deep Learning", "Text chunk 3", 42, 42, 3, 0.82, "m", pdf_path=str(self.sample_pdf))

        sources = build_source_references([c1, c2, c3])
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].page_number, 42)
        self.assertEqual(sources[0].chunk_id, 101)  # preserved highest rank

    def test_multi_page_source_reference(self) -> None:
        c1 = SearchResult(201, 1, "Deep Learning", "Text spanning pages", 42, 44, 1, 0.92, "m", pdf_path=str(self.sample_pdf))
        sources = build_source_references([c1])

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].page_start, 42)
        self.assertEqual(sources[0].page_end, 44)
        self.assertEqual(sources[0].page_label, "Pages 42–44")
        self.assertEqual(sources[0].page_number, 42)

    def test_missing_pdf_is_handled_gracefully(self) -> None:
        missing_path = self.tmp / "deleted_book.pdf"
        c = SearchResult(301, 2, "Missing Book", "Some text", 10, 10, 1, 0.9, "m", pdf_path=str(missing_path))

        sources = build_source_references([c], validate_files=True)
        self.assertEqual(len(sources), 1)
        self.assertFalse(sources[0].file_available)
        self.assertEqual(sources[0].validation_status, "missing_file")

    def test_source_propagation(self) -> None:
        c1 = SearchResult(401, 1, "Deep Learning", "Excerpt 1", 5, 5, 1, 0.9, "m", pdf_path=str(self.sample_pdf))
        c2 = SearchResult(402, 1, "Deep Learning", "Excerpt 2", 6, 6, 2, 0.85, "m", pdf_path=str(self.sample_pdf))

        sources = build_source_references([c1, c2])
        response = RAGResponse(
            answer="Gradient descent optimizes the objective function.",
            sources=sources,
            diagnostics={"total_prep_ms": 12.5},
        )

        self.assertEqual(len(response.sources), 2)
        self.assertEqual(response.sources[0].page_number, 5)
        self.assertEqual(response.sources[1].page_number, 6)
        self.assertIn("Gradient descent", response.answer)

    def test_only_verified_sources_are_displayed(self) -> None:
        # Simulated search result
        c = SearchResult(501, 1, "Deep Learning", "Ground truth snippet", 3, 3, 1, 0.91, "m", pdf_path=str(self.sample_pdf))
        citations = CitationManager.from_search_results([c])

        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0].start_page, 3)
        self.assertEqual(citations[0].pdf_path, str(self.sample_pdf))

    def test_sources_are_isolated_between_conversations(self) -> None:
        c_a = SearchResult(601, 1, "Book A", "Topic A", 1, 1, 1, 0.9, "m", pdf_path=str(self.sample_pdf))
        c_b = SearchResult(602, 2, "Book B", "Topic B", 8, 8, 1, 0.9, "m", pdf_path=str(self.sample_pdf))

        src_a = build_source_references([c_a])
        src_b = build_source_references([c_b])

        self.assertEqual(src_a[0].book_title, "Book A")
        self.assertEqual(src_a[0].page_number, 1)

        self.assertEqual(src_b[0].book_title, "Book B")
        self.assertEqual(src_b[0].page_number, 8)


class TestPdfPageViewer(unittest.TestCase):
    """Test dedicated PySide6 PdfPageViewerDialog rendering, navigation, and error handling."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.sample_pdf = create_sample_pdf(self.tmp / "test_viewer.pdf", num_pages=5)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pdf_page_viewer_opens_requested_page(self) -> None:
        viewer = PdfPageViewerDialog(
            pdf_path=self.sample_pdf,
            page_number=3,
            book_title="Test Viewer Book",
            chunk_text="Test supporting excerpt",
        )
        self.assertEqual(viewer.current_page, 3)
        self.assertEqual(viewer.total_pages, 5)
        self.assertIn("Page 3", viewer.windowTitle())
        self.assertFalse(viewer.page_image_label.pixmap().isNull())
        viewer.close()

    def test_pdf_page_navigation(self) -> None:
        viewer = PdfPageViewerDialog(
            pdf_path=self.sample_pdf,
            page_number=2,
            book_title="Test Nav Book",
        )
        self.assertEqual(viewer.current_page, 2)

        # Next page
        viewer.next_page()
        self.assertEqual(viewer.current_page, 3)

        # Previous page
        viewer.previous_page()
        self.assertEqual(viewer.current_page, 2)

        # Jump directly
        viewer.go_to_page(5)
        self.assertEqual(viewer.current_page, 5)
        self.assertFalse(viewer.next_btn.isEnabled())  # at last page

        # Zoom in and reset
        viewer.zoom_in()
        self.assertGreater(viewer._zoom, 1.0)
        viewer.reset_zoom()
        self.assertEqual(viewer._zoom, 1.0)

        viewer.close()

    def test_invalid_page_number_is_handled(self) -> None:
        # Request page 999 on 5-page PDF -> clamped to 5
        viewer = PdfPageViewerDialog(
            pdf_path=self.sample_pdf,
            page_number=999,
            book_title="Clamp Test",
        )
        self.assertEqual(viewer.current_page, 5)
        self.assertEqual(viewer.total_pages, 5)

        # Negative page -> clamped to 1
        viewer.go_to_page(-5)
        self.assertEqual(viewer.current_page, 1)

        viewer.close()

    def test_missing_pdf_is_handled_gracefully(self) -> None:
        missing_path = self.tmp / "does_not_exist.pdf"
        viewer = PdfPageViewerDialog(
            pdf_path=missing_path,
            page_number=1,
            book_title="Missing Book",
        )
        self.assertIsNotNone(viewer._error_message)
        self.assertIn("unavailable", viewer._error_message.lower())
        self.assertFalse(viewer.prev_btn.isEnabled())
        self.assertFalse(viewer.next_btn.isEnabled())
        viewer.close()

    def test_pdf_source_button_exists(self) -> None:
        c = SearchResult(701, 1, "Deep Learning", "Supporting excerpt content", 4, 4, 1, 0.93, "m", pdf_path=str(self.sample_pdf))
        card = ExcerptCardWidget(c, index=1)

        self.assertIsNotNone(card.view_page_btn)
        self.assertEqual(card.view_page_btn.text(), "View Page")

        # Test clicking emits view_page_requested
        emitted_args: list[tuple] = []
        card.view_page_requested.connect(lambda *args: emitted_args.append(args))
        card.view_page_btn.click()

        self.assertEqual(len(emitted_args), 1)
        book_id, page_num, pdf_path, title, snippet = emitted_args[0]
        self.assertEqual(book_id, 1)
        self.assertEqual(page_num, 4)
        self.assertEqual(title, "Deep Learning")
        self.assertEqual(pdf_path, str(self.sample_pdf))

    def test_rag_diagnostics_dialog_source_references(self) -> None:
        diag = {
            "query": {"original": "What is backprop?", "effective": "What is backprop?", "intent": "factual"},
            "retrieval": {"mode": "hybrid", "reranker_used": False},
            "chunks": [
                {
                    "chunk_id": 801,
                    "book_id": 1,
                    "book": "Deep Learning",
                    "pages": "42",
                    "start_page": 42,
                    "end_page": 42,
                    "similarity_score": 0.912,
                    "method": "hybrid",
                    "snippet": "Backpropagation computes gradient...",
                    "pdf_path": str(self.sample_pdf),
                }
            ],
        }
        dlg = RagDiagnosticsDialog(diag)
        self.assertIsNotNone(dlg.open_page_btn)
        self.assertEqual(dlg.open_page_btn.text(), "Open Selected Page")
        self.assertEqual(dlg.table.rowCount(), 1)
        self.assertEqual(dlg.table.item(0, 1).text(), "Deep Learning")
        self.assertEqual(dlg.table.item(0, 5).text(), "Available")
        dlg.close()


if __name__ == "__main__":
    unittest.main()
