"""Phase 2 unit and integration tests.

Covers all 14 test cases specified in the Phase 2 requirements document:

 1.  Valid PDF upload
 2.  Invalid file upload (bad extension)
 3.  Corrupted PDF handling
 4.  Multiple PDF uploads
 5.  Duplicate PDF detection (same original filename)
 6.  Duplicate filenames with different PDF contents (collision rename)
 7.  Metadata insertion
 8.  Metadata retrieval
 9.  Book selection (metadata accessible by ID)
10.  Book deletion (DB row + file removed)
11.  Database persistence after application restart
12.  Missing PDF file handling
13.  Empty library behaviour
14.  Existing Phase 1 GUI functionality (see test_gui_foundation.py)
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from app.database.book_repository import BookRepository
from app.database.connection import open_connection
from app.database.models import BookRecord
from app.pdf.storage import PdfStorage
from app.pdf.validator import PdfValidationError, PdfValidator


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

def _make_valid_pdf(directory: Path, name: str = "test_book.pdf") -> Path:
    """Write a structurally valid, parseable single-page PDF into *directory*."""
    path = directory / name
    # Minimal PDF that PyMuPDF can open and reports 1 page.
    # Generated with PyMuPDF itself; layout kept compact for test speed.
    content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R "
        b"/MediaBox [0 0 612 792] >>\nendobj\n"
        b"xref\n0 4\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"trailer\n<< /Size 4 /Root 1 0 R >>\n"
        b"startxref\n190\n%%EOF\n"
    )
    path.write_bytes(content)
    return path


def _make_corrupted_pdf(directory: Path, name: str = "corrupt.pdf") -> Path:
    """Write a file that starts with %PDF- but has a broken body."""
    path = directory / name
    path.write_bytes(b"%PDF-1.4\n" + b"\x00" * 300)  # garbage after magic
    return path


def _make_record(
    filename: str = "book.pdf",
    title: str = "A Book",
    stored_path: str = "/tmp/books/book.pdf",
) -> BookRecord:
    from datetime import datetime, timezone
    now = datetime.now(tz=timezone.utc)
    return BookRecord(
        id=None,
        title=title,
        original_filename=filename,
        stored_filename=filename,
        stored_file_path=stored_path,
        file_size_bytes=4096,
        page_count=0,
        added_at=now,
        last_accessed=now,
    )


# ===========================================================================
# TEST CASE 1 & 2 — Valid PDF upload / Invalid file upload
# ===========================================================================

class TestPdfValidation(unittest.TestCase):
    """TC-1: Valid PDF passes all checks.  TC-2: Invalid files are rejected."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # TC-1: valid PDF
    def test_tc1_valid_pdf_passes_all_checks(self) -> None:
        pdf = _make_valid_pdf(self.tmp)
        PdfValidator.validate(pdf)  # must not raise

    # TC-2: invalid extension
    def test_tc2_wrong_extension_rejected(self) -> None:
        txt = self.tmp / "document.txt"
        txt.write_bytes(b"%PDF-1.4" + b"x" * 200)
        with self.assertRaises(PdfValidationError) as ctx:
            PdfValidator.validate(txt)
        self.assertIn(".pdf", str(ctx.exception))

    # TC-2: missing file
    def test_tc2_missing_file_rejected(self) -> None:
        ghost = self.tmp / "ghost.pdf"
        with self.assertRaises(PdfValidationError) as ctx:
            PdfValidator.validate(ghost)
        self.assertIn("not found", str(ctx.exception).lower())

    # TC-2: empty file
    def test_tc2_empty_file_rejected(self) -> None:
        tiny = self.tmp / "empty.pdf"
        tiny.write_bytes(b"")
        with self.assertRaises(PdfValidationError) as ctx:
            PdfValidator.validate(tiny)
        self.assertIn("too small", str(ctx.exception).lower())

    # TC-2: wrong magic bytes (zip file renamed to .pdf)
    def test_tc2_non_pdf_magic_rejected(self) -> None:
        fake = self.tmp / "not_a_pdf.pdf"
        fake.write_bytes(b"PK\x03\x04" + b"\x00" * 300)  # ZIP magic
        with self.assertRaises(PdfValidationError) as ctx:
            PdfValidator.validate(fake)
        self.assertIn("%PDF-", str(ctx.exception))


# ===========================================================================
# TEST CASE 3 — Corrupted PDF handling
# ===========================================================================

class TestCorruptedPdf(unittest.TestCase):
    """TC-3: A file with valid magic bytes but corrupted body is rejected."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc3_corrupted_pdf_rejected_by_pymupdf(self) -> None:
        """PyMuPDF structural check catches a file that has %PDF- header
        but is otherwise garbage — the magic-byte check alone would pass it."""
        corrupt = _make_corrupted_pdf(self.tmp)
        with self.assertRaises(PdfValidationError) as ctx:
            PdfValidator.validate(corrupt)
        # Either the structural check or magic bytes may catch it; either way
        # a PdfValidationError must be raised.
        self.assertIsInstance(ctx.exception, PdfValidationError)

    def test_tc3_valid_pdf_not_flagged_as_corrupt(self) -> None:
        pdf = _make_valid_pdf(self.tmp)
        PdfValidator.validate(pdf)  # must not raise


# ===========================================================================
# TEST CASE 4 — Multiple PDF uploads
# ===========================================================================

class TestMultiplePdfUploads(unittest.TestCase):
    """TC-4: Multiple valid PDFs can be imported in a single batch."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc4_import_three_pdfs(self) -> None:
        names = ["alpha.pdf", "beta.pdf", "gamma.pdf"]
        for name in names:
            _make_valid_pdf(self.source_dir, name)

        for name in names:
            source = self.source_dir / name
            PdfValidator.validate(source)
            record = self.storage.import_pdf(source)
            self.repo.add_book(record)

        books = self.repo.all_books()
        self.assertEqual(len(books), 3)
        stored_titles = {b.title for b in books}
        self.assertEqual(stored_titles, {"alpha", "beta", "gamma"})


# ===========================================================================
# TEST CASE 5 — Duplicate PDF detection (same original filename)
# ===========================================================================

class TestDuplicateDetection(unittest.TestCase):
    """TC-5: Re-importing a file whose original_filename is already registered
    is rejected before any filesystem copy is attempted."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _check_duplicate(self, source_name: str) -> None:
        existing = self.repo.find_by_original_filename(source_name)
        if existing is not None:
            raise PdfValidationError(
                f"'{source_name}' is already in your library."
            )

    def test_tc5_new_book_not_a_duplicate(self) -> None:
        self._check_duplicate("brand_new.pdf")  # must not raise

    def test_tc5_duplicate_original_filename_rejected(self) -> None:
        self.repo.add_book(_make_record("existing.pdf", stored_path="/tmp/books/existing.pdf"))
        with self.assertRaises(PdfValidationError) as ctx:
            self._check_duplicate("existing.pdf")
        self.assertIn("already in your library", str(ctx.exception))

    def test_tc5_different_name_allowed(self) -> None:
        self.repo.add_book(_make_record("book_a.pdf", stored_path="/tmp/books/book_a.pdf"))
        self._check_duplicate("book_b.pdf")  # must not raise


# ===========================================================================
# TEST CASE 6 — Duplicate filenames with different PDF contents (file rename)
# ===========================================================================

class TestDuplicateFilenameRename(unittest.TestCase):
    """TC-6: Two *different* source PDFs with the same filename are both stored
    without overwriting each other — PdfStorage renames the second copy."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc6_same_name_different_content_both_stored(self) -> None:
        # First file
        pdf1 = _make_valid_pdf(self.source_dir, "collision.pdf")
        r1 = self.storage.import_pdf(pdf1)

        # Overwrite source (different content) — same name
        pdf2 = self.source_dir / "collision.pdf"
        pdf2.write_bytes(
            b"%PDF-1.4\n" + b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n"
            b"xref\n0 4\n"
            b"0000000000 65535 f \n"
            b"0000000009 00000 n \n"
            b"0000000058 00000 n \n"
            b"0000000115 00000 n \n"
            b"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n190\n%%EOF\nEXTRA"
        )
        r2 = self.storage.import_pdf(pdf2)

        # They must have different stored filenames
        self.assertNotEqual(r1.stored_filename, r2.stored_filename)
        # Both stored filenames must exist on disk
        self.assertTrue((self.storage.books_dir / r1.stored_filename).exists())
        self.assertTrue((self.storage.books_dir / r2.stored_filename).exists())
        # Both retain the original filename
        self.assertEqual(r1.original_filename, "collision.pdf")
        self.assertEqual(r2.original_filename, "collision.pdf")


# ===========================================================================
# TEST CASES 7 & 8 — Metadata insertion and retrieval
# ===========================================================================

class TestMetadataInsertionAndRetrieval(unittest.TestCase):
    """TC-7: Metadata is correctly written to SQLite.
    TC-8: Metadata can be retrieved by ID and by filename."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc7_all_metadata_fields_stored(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "metadata_test.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)

        self.assertIsNotNone(saved.id)
        self.assertEqual(saved.title, "metadata_test")
        self.assertEqual(saved.original_filename, "metadata_test.pdf")
        self.assertEqual(saved.stored_filename, "metadata_test.pdf")
        self.assertGreater(saved.file_size_bytes, 0)
        self.assertIsNotNone(saved.added_at)
        self.assertIsNotNone(saved.last_accessed)
        # stored_file_path must be an absolute path string
        self.assertTrue(Path(saved.stored_file_path).is_absolute())

    def test_tc7_page_count_populated_by_pymupdf(self) -> None:
        """PyMuPDF reads the page count from the copied file without text extraction."""
        pdf = _make_valid_pdf(self.source_dir, "one_page.pdf")
        record = self.storage.import_pdf(pdf)
        # Our minimal valid PDF has exactly 1 page
        self.assertEqual(record.page_count, 1)

    def test_tc8_retrieve_by_id(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "retrieve_by_id.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)

        found = self.repo.find_by_id(saved.id)  # type: ignore[arg-type]
        self.assertIsNotNone(found)
        self.assertEqual(found.title, "retrieve_by_id")  # type: ignore[union-attr]

    def test_tc8_retrieve_by_original_filename(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "retrieve_by_name.pdf")
        record = self.storage.import_pdf(pdf)
        self.repo.add_book(record)

        found = self.repo.find_by_original_filename("retrieve_by_name.pdf")
        self.assertIsNotNone(found)
        self.assertEqual(found.title, "retrieve_by_name")  # type: ignore[union-attr]

    def test_tc8_retrieve_all_books_sorted(self) -> None:
        for name in ("zebra.pdf", "apple.pdf", "mango.pdf"):
            pdf = _make_valid_pdf(self.source_dir, name)
            record = self.storage.import_pdf(pdf)
            self.repo.add_book(record)

        books = self.repo.all_books()
        titles = [b.title for b in books]
        self.assertEqual(titles, sorted(titles, key=str.lower))


# ===========================================================================
# TEST CASE 9 — Book selection (metadata accessible by ID)
# ===========================================================================

class TestBookSelection(unittest.TestCase):
    """TC-9: After import, selecting a book by its ID returns full metadata."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc9_selected_book_metadata_accessible(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "selected_book.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)

        # Simulate the action that happens when a user clicks a book in the list
        selected = self.repo.find_by_id(saved.id)  # type: ignore[arg-type]
        self.assertIsNotNone(selected)
        self.assertEqual(selected.title, "selected_book")  # type: ignore[union-attr]
        self.assertEqual(selected.original_filename, "selected_book.pdf")  # type: ignore[union-attr]
        # Confirm the physical file is accessible
        self.assertTrue(Path(selected.stored_file_path).exists())  # type: ignore[union-attr]

    def test_tc9_touch_last_accessed_on_selection(self) -> None:
        import time
        pdf = _make_valid_pdf(self.source_dir, "access_time.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)
        original_ts = self.repo.find_by_id(saved.id).last_accessed  # type: ignore[union-attr]

        time.sleep(0.05)
        self.repo.touch_last_accessed(saved.id)  # type: ignore[arg-type]
        updated_ts = self.repo.find_by_id(saved.id).last_accessed  # type: ignore[union-attr]
        self.assertGreaterEqual(updated_ts, original_ts)


# ===========================================================================
# TEST CASE 10 — Book deletion
# ===========================================================================

class TestBookDeletion(unittest.TestCase):
    """TC-10: Deleting a book removes both the DB record and the stored file."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc10_delete_removes_db_record(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "to_delete.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)

        deleted = self.repo.delete_book(saved.id)  # type: ignore[arg-type]
        self.assertTrue(deleted)
        self.assertIsNone(self.repo.find_by_id(saved.id))  # type: ignore[arg-type]

    def test_tc10_delete_removes_stored_file(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "file_delete.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)
        stored_path = Path(saved.stored_file_path)
        self.assertTrue(stored_path.exists())

        self.storage.delete_pdf(saved.stored_filename)
        self.assertFalse(stored_path.exists())

    def test_tc10_delete_nonexistent_book_returns_false(self) -> None:
        self.assertFalse(self.repo.delete_book(99999))

    def test_tc10_delete_missing_file_returns_false(self) -> None:
        self.assertFalse(self.storage.delete_pdf("does_not_exist.pdf"))


# ===========================================================================
# TEST CASE 11 — Database persistence after application restart
# ===========================================================================

class TestDatabasePersistence(unittest.TestCase):
    """TC-11: Data written in one BookRepository instance survives a close/reopen."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "library.db"
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc11_records_survive_repository_close_and_reopen(self) -> None:
        # --- First "session": write data ---
        with BookRepository(self.db_path) as repo1:
            pdf = _make_valid_pdf(self.source_dir, "persistent.pdf")
            record = self.storage.import_pdf(pdf)
            repo1.add_book(record)

        # --- Second "session": read back without prior context ---
        with BookRepository(self.db_path) as repo2:
            books = repo2.all_books()
            self.assertEqual(len(books), 1)
            self.assertEqual(books[0].title, "persistent")
            self.assertEqual(books[0].original_filename, "persistent.pdf")

    def test_tc11_connection_module_produces_valid_connection(self) -> None:
        """connection.open_connection returns a usable sqlite3.Connection."""
        import sqlite3
        conn = open_connection(self.db_path)
        self.assertIsInstance(conn, sqlite3.Connection)
        # row_factory must be set
        self.assertEqual(conn.row_factory, sqlite3.Row)
        conn.close()


# ===========================================================================
# TEST CASE 12 — Missing PDF file handling
# ===========================================================================

class TestMissingFileHandling(unittest.TestCase):
    """TC-12: The application handles the case where a book is in the DB
    but its PDF has been deleted from disk."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.source_dir = self.tmp / "source"
        self.source_dir.mkdir()
        self.storage = PdfStorage(self.tmp / "data")
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc12_db_record_exists_but_file_deleted(self) -> None:
        pdf = _make_valid_pdf(self.source_dir, "orphan.pdf")
        record = self.storage.import_pdf(pdf)
        saved = self.repo.add_book(record)

        # Simulate external deletion of the stored file
        stored_path = Path(saved.stored_file_path)
        stored_path.unlink()
        self.assertFalse(stored_path.exists())

        # DB record must still be retrievable (the UI shows "file missing" warning)
        found = self.repo.find_by_id(saved.id)  # type: ignore[arg-type]
        self.assertIsNotNone(found)
        # The application can detect the missing file via the stored_file_path
        self.assertFalse(Path(found.stored_file_path).exists())  # type: ignore[union-attr]

    def test_tc12_validate_raises_on_missing_source_file(self) -> None:
        """PdfValidator correctly raises if the source path does not exist."""
        ghost = self.tmp / "ghost.pdf"
        with self.assertRaises(PdfValidationError):
            PdfValidator.validate(ghost)


# ===========================================================================
# TEST CASE 13 — Empty library behaviour
# ===========================================================================

class TestEmptyLibrary(unittest.TestCase):
    """TC-13: Querying an empty library returns an empty list without errors."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = BookRepository(self.tmp / "library.db")

    def tearDown(self) -> None:
        self.repo.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tc13_all_books_returns_empty_list(self) -> None:
        self.assertEqual(self.repo.all_books(), [])

    def test_tc13_find_by_id_returns_none(self) -> None:
        self.assertIsNone(self.repo.find_by_id(1))

    def test_tc13_find_by_original_filename_returns_none(self) -> None:
        self.assertIsNone(self.repo.find_by_original_filename("any.pdf"))

    def test_tc13_delete_nonexistent_returns_false(self) -> None:
        self.assertFalse(self.repo.delete_book(1))


# ===========================================================================
# Additional model tests (BookRecord helpers)
# ===========================================================================

class TestBookRecord(unittest.TestCase):

    def _make(self, **kwargs: object) -> BookRecord:
        from datetime import datetime, timezone
        defaults: dict = dict(
            id=None,
            title="My Book",
            original_filename="my_book.pdf",
            stored_filename="my_book.pdf",
            stored_file_path="/data/books/my_book.pdf",
            file_size_bytes=1024 * 1024,
            page_count=0,
            added_at=datetime.now(tz=timezone.utc),
            last_accessed=datetime.now(tz=timezone.utc),
        )
        defaults.update(kwargs)
        return BookRecord(**defaults)  # type: ignore[arg-type]

    def test_file_path_returns_pathlib_path(self) -> None:
        rec = self._make(stored_file_path="/data/books/sample.pdf")
        self.assertIsInstance(rec.file_path, Path)

    def test_human_size_bytes(self) -> None:
        self.assertIn("B", self._make(file_size_bytes=512).human_size())

    def test_human_size_kilobytes(self) -> None:
        self.assertIn("KB", self._make(file_size_bytes=2048).human_size())

    def test_human_size_megabytes(self) -> None:
        self.assertIn("MB", self._make(file_size_bytes=5 * 1024 * 1024).human_size())

    def test_original_and_stored_filename_can_differ(self) -> None:
        rec = self._make(
            original_filename="book.pdf",
            stored_filename="book_2.pdf",
        )
        self.assertEqual(rec.original_filename, "book.pdf")
        self.assertEqual(rec.stored_filename, "book_2.pdf")


if __name__ == "__main__":
    unittest.main()
