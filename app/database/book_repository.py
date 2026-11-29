"""SQLite-backed repository for BookRecord, BookPage, BookChunk, and ChunkEmbedding persistence."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from app.database.connection import open_connection
from app.database.models import BookChunk, BookPage, BookRecord, ChunkEmbedding

_DDL = """
CREATE TABLE IF NOT EXISTS books (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    title              TEXT    NOT NULL,
    original_filename  TEXT    NOT NULL,
    stored_filename    TEXT    NOT NULL UNIQUE,
    stored_file_path   TEXT    NOT NULL,
    file_size_bytes    INTEGER NOT NULL,
    page_count         INTEGER NOT NULL DEFAULT 0,
    added_at           TEXT    NOT NULL,
    last_accessed      TEXT    NOT NULL,
    processing_status  TEXT    NOT NULL DEFAULT 'pending',
    processing_error   TEXT,
    chunking_status    TEXT    NOT NULL DEFAULT 'pending',
    chunk_count        INTEGER NOT NULL DEFAULT 0,
    embedding_status   TEXT    NOT NULL DEFAULT 'pending',
    embedding_count    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS book_pages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id      INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    page_number  INTEGER NOT NULL,
    text_content TEXT    NOT NULL,
    char_count   INTEGER NOT NULL DEFAULT 0,
    UNIQUE(book_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_book_pages_book_id ON book_pages(book_id);
CREATE INDEX IF NOT EXISTS idx_book_pages_composite ON book_pages(book_id, page_number);

CREATE TABLE IF NOT EXISTS book_chunks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id      INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    start_page   INTEGER NOT NULL,
    end_page     INTEGER NOT NULL,
    chunk_index  INTEGER NOT NULL,
    chunk_text   TEXT    NOT NULL,
    token_count  INTEGER NOT NULL,
    created_at   TEXT    NOT NULL,
    UNIQUE(book_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_book_chunks_book_id ON book_chunks(book_id);
CREATE INDEX IF NOT EXISTS idx_book_chunks_composite ON book_chunks(book_id, chunk_index);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id      INTEGER NOT NULL REFERENCES book_chunks(id) ON DELETE CASCADE,
    model_name    TEXT    NOT NULL,
    model_version TEXT,
    dimensions    INTEGER NOT NULL,
    embedding     BLOB    NOT NULL,
    created_at    TEXT    NOT NULL,
    UNIQUE(chunk_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_chunk_id ON chunk_embeddings(chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_model_name ON chunk_embeddings(model_name);

CREATE VIRTUAL TABLE IF NOT EXISTS book_chunks_fts USING fts5(
    chunk_text,
    content='book_chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS book_chunks_ai AFTER INSERT ON book_chunks BEGIN
    INSERT INTO book_chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
END;

CREATE TRIGGER IF NOT EXISTS book_chunks_ad AFTER DELETE ON book_chunks BEGIN
    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, chunk_text) VALUES('delete', old.id, old.chunk_text);
END;

CREATE TRIGGER IF NOT EXISTS book_chunks_au AFTER UPDATE ON book_chunks BEGIN
    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, chunk_text) VALUES('delete', old.id, old.chunk_text);
    INSERT INTO book_chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
END;
"""


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


def _row_to_record(row: sqlite3.Row) -> BookRecord:
    keys = row.keys()
    chunking_status = row["chunking_status"] if "chunking_status" in keys else "pending"
    chunk_count = row["chunk_count"] if "chunk_count" in keys else 0
    embedding_status = row["embedding_status"] if "embedding_status" in keys else "pending"
    embedding_count = row["embedding_count"] if "embedding_count" in keys else 0

    return BookRecord(
        id=row["id"],
        title=row["title"],
        original_filename=row["original_filename"],
        stored_filename=row["stored_filename"],
        stored_file_path=row["stored_file_path"],
        file_size_bytes=row["file_size_bytes"],
        page_count=row["page_count"],
        added_at=datetime.fromisoformat(row["added_at"]),
        last_accessed=datetime.fromisoformat(row["last_accessed"]),
        processing_status=row["processing_status"],
        processing_error=row["processing_error"],
        chunking_status=chunking_status,
        chunk_count=chunk_count,
        embedding_status=embedding_status,
        embedding_count=embedding_count,
    )


def _row_to_page(row: sqlite3.Row) -> BookPage:
    return BookPage(
        id=row["id"],
        book_id=row["book_id"],
        page_number=row["page_number"],
        text_content=row["text_content"],
        char_count=row["char_count"],
    )


def _row_to_chunk(row: sqlite3.Row) -> BookChunk:
    return BookChunk(
        id=row["id"],
        book_id=row["book_id"],
        start_page=row["start_page"],
        end_page=row["end_page"],
        chunk_index=row["chunk_index"],
        chunk_text=row["chunk_text"],
        token_count=row["token_count"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def _row_to_embedding(row: sqlite3.Row) -> ChunkEmbedding:
    dims = row["dimensions"]
    blob = row["embedding"]
    vector = ChunkEmbedding.from_blob(blob, dims)
    return ChunkEmbedding(
        id=row["id"],
        chunk_id=row["chunk_id"],
        model_name=row["model_name"],
        model_version=row["model_version"],
        dimensions=dims,
        vector=vector,
        created_at=datetime.fromisoformat(row["created_at"]),
    )


class BookRepository:
    """Manages all CRUD operations for books, extracted pages, chunks, and embeddings."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn = open_connection(db_path)
        self._conn.executescript(_DDL)
        self._migrate_books_table()
        self._ensure_fts_table()
        self._conn.commit()

    def _ensure_fts_table(self) -> None:
        """Ensure FTS5 virtual table and synchronization triggers are properly initialized."""
        # Check if table exists
        exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'book_chunks_fts'"
        ).fetchone()
        if not exists:
            self._conn.executescript("""
                CREATE VIRTUAL TABLE IF NOT EXISTS book_chunks_fts USING fts5(
                    chunk_text,
                    content='book_chunks',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS book_chunks_ai AFTER INSERT ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
                END;

                CREATE TRIGGER IF NOT EXISTS book_chunks_ad AFTER DELETE ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, chunk_text) VALUES('delete', old.id, old.chunk_text);
                END;

                CREATE TRIGGER IF NOT EXISTS book_chunks_au AFTER UPDATE ON book_chunks BEGIN
                    INSERT INTO book_chunks_fts(book_chunks_fts, rowid, chunk_text) VALUES('delete', old.id, old.chunk_text);
                    INSERT INTO book_chunks_fts(rowid, chunk_text) VALUES (new.id, new.chunk_text);
                END;
            """)
        # If book_chunks has rows but book_chunks_fts is empty, backfill
        try:
            total_chunks = self._conn.execute("SELECT COUNT(*) as cnt FROM book_chunks").fetchone()["cnt"]
            if total_chunks > 0:
                fts_count = self._conn.execute("SELECT COUNT(*) as cnt FROM book_chunks_fts").fetchone()["cnt"]
                if fts_count == 0:
                    self._conn.execute("INSERT INTO book_chunks_fts(book_chunks_fts) VALUES('rebuild')")
        except sqlite3.OperationalError:
            pass

    def rebuild_fts_index(self) -> None:
        """Rebuild the FTS5 full-text search index from the underlying book_chunks table."""
        with self._conn:
            self._conn.execute("INSERT INTO book_chunks_fts(book_chunks_fts) VALUES('rebuild')")

    def check_fts_integrity(self) -> bool:
        """Verify the integrity of the FTS5 full-text index. Returns True if valid."""
        try:
            self._conn.execute("INSERT INTO book_chunks_fts(book_chunks_fts) VALUES('integrity-check')")
            return True
        except sqlite3.OperationalError:
            return False

    def search_chunks_fts(
        self,
        query: str,
        limit: int = 20,
        book_ids: Sequence[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Search chunks using SQLite FTS5 BM25.

        Returns a list of tuples: (chunk_id, bm25_score).
        bm25_score is negative, where more negative indicates a stronger match.
        """
        if not query or not query.strip():
            return []

        if book_ids is not None:
            ids = list(book_ids)
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            sql = f"""
                SELECT bc.id, bm25(book_chunks_fts) AS rank
                  FROM book_chunks_fts
                  JOIN book_chunks bc ON book_chunks_fts.rowid = bc.id
                 WHERE book_chunks_fts MATCH ?
                   AND bc.book_id IN ({placeholders})
                 ORDER BY rank ASC LIMIT ?
            """
            params: list[object] = [query.strip(), *ids, limit]
        else:
            sql = """
                SELECT rowid AS id, bm25(book_chunks_fts) AS rank
                  FROM book_chunks_fts
                 WHERE book_chunks_fts MATCH ?
                 ORDER BY rank ASC LIMIT ?
            """
            params = [query.strip(), limit]

        try:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            return [(int(r["id"]), float(r["rank"])) for r in rows]
        except sqlite3.OperationalError:
            return []

    def _migrate_books_table(self) -> None:
        """Ensure Phase 3, Phase 4, and Phase 5 columns exist when opening older databases."""
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(books)").fetchall()
        }
        if "processing_status" not in columns:
            self._conn.execute(
                "ALTER TABLE books ADD COLUMN processing_status TEXT NOT NULL DEFAULT 'pending'"
            )
        if "processing_error" not in columns:
            self._conn.execute(
                "ALTER TABLE books ADD COLUMN processing_error TEXT"
            )
        if "chunking_status" not in columns:
            self._conn.execute(
                "ALTER TABLE books ADD COLUMN chunking_status TEXT NOT NULL DEFAULT 'pending'"
            )
        if "chunk_count" not in columns:
            self._conn.execute(
                "ALTER TABLE books ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0"
            )
        if "embedding_status" not in columns:
            self._conn.execute(
                "ALTER TABLE books ADD COLUMN embedding_status TEXT NOT NULL DEFAULT 'pending'"
            )
        if "embedding_count" not in columns:
            self._conn.execute(
                "ALTER TABLE books ADD COLUMN embedding_count INTEGER NOT NULL DEFAULT 0"
            )

    # ------------------------------------------------------------------
    # Book queries
    # ------------------------------------------------------------------

    def all_books(self) -> list[BookRecord]:
        """Return all books ordered by title (case-insensitive)."""
        rows = self._conn.execute(
            "SELECT * FROM books ORDER BY LOWER(title)"
        ).fetchall()
        return [_row_to_record(r) for r in rows]

    def find_by_stored_filename(self, stored_filename: str) -> BookRecord | None:
        """Return the record matching *stored_filename* or None if absent."""
        row = self._conn.execute(
            "SELECT * FROM books WHERE stored_filename = ?", (stored_filename,)
        ).fetchone()
        return _row_to_record(row) if row else None

    def find_by_original_filename(self, original_filename: str) -> BookRecord | None:
        """Return the first record whose original_filename matches, or None."""
        row = self._conn.execute(
            "SELECT * FROM books WHERE original_filename = ?", (original_filename,)
        ).fetchone()
        return _row_to_record(row) if row else None

    def find_by_id(self, book_id: int) -> BookRecord | None:
        """Return the record with the given primary key or None."""
        row = self._conn.execute(
            "SELECT * FROM books WHERE id = ?", (book_id,)
        ).fetchone()
        return _row_to_record(row) if row else None

    # ------------------------------------------------------------------
    # Book mutations
    # ------------------------------------------------------------------

    def add_book(self, record: BookRecord) -> BookRecord:
        """Insert a new book and return the record with its assigned id."""
        now = _now_utc().isoformat()
        cursor = self._conn.execute(
            """
            INSERT INTO books (title, original_filename, stored_filename,
                               stored_file_path, file_size_bytes, page_count,
                               added_at, last_accessed, processing_status,
                               processing_error, chunking_status, chunk_count,
                               embedding_status, embedding_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.title,
                record.original_filename,
                record.stored_filename,
                record.stored_file_path,
                record.file_size_bytes,
                record.page_count,
                record.added_at.isoformat(),
                now,
                record.processing_status,
                record.processing_error,
                record.chunking_status,
                record.chunk_count,
                record.embedding_status,
                record.embedding_count,
            ),
        )
        self._conn.commit()
        record.id = cursor.lastrowid
        return record

    def delete_book(self, book_id: int) -> bool:
        """Delete a book by its id (cascades to pages, chunks, and embeddings)."""
        cursor = self._conn.execute(
            "DELETE FROM books WHERE id = ?", (book_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def touch_last_accessed(self, book_id: int) -> None:
        """Update last_accessed to the current UTC time."""
        self._conn.execute(
            "UPDATE books SET last_accessed = ? WHERE id = ?",
            (_now_utc().isoformat(), book_id),
        )
        self._conn.commit()

    def update_processing_status(
        self,
        book_id: int,
        status: str,
        error: str | None = None,
        page_count: int | None = None,
    ) -> None:
        """Update extraction status (and optionally error / page_count) for a book."""
        if page_count is not None:
            self._conn.execute(
                """
                UPDATE books
                   SET processing_status = ?,
                       processing_error  = ?,
                       page_count        = ?
                 WHERE id = ?
                """,
                (status, error, page_count, book_id),
            )
        else:
            self._conn.execute(
                """
                UPDATE books
                   SET processing_status = ?,
                       processing_error  = ?
                 WHERE id = ?
                """,
                (status, error, book_id),
            )
        self._conn.commit()

    def update_chunking_status(
        self,
        book_id: int,
        status: str,
        chunk_count: int | None = None,
    ) -> None:
        """Update chunking status and optionally chunk_count."""
        if chunk_count is not None:
            self._conn.execute(
                """
                UPDATE books
                   SET chunking_status = ?,
                       chunk_count     = ?
                 WHERE id = ?
                """,
                (status, chunk_count, book_id),
            )
        else:
            self._conn.execute(
                """
                UPDATE books
                   SET chunking_status = ?
                 WHERE id = ?
                """,
                (status, book_id),
            )
        self._conn.commit()

    def update_embedding_status(
        self,
        book_id: int,
        status: str,
        embedding_count: int | None = None,
    ) -> None:
        """Update embedding status and optionally embedding_count."""
        if embedding_count is not None:
            self._conn.execute(
                """
                UPDATE books
                   SET embedding_status = ?,
                       embedding_count  = ?
                 WHERE id = ?
                """,
                (status, embedding_count, book_id),
            )
        else:
            self._conn.execute(
                """
                UPDATE books
                   SET embedding_status = ?
                 WHERE id = ?
                """,
                (status, book_id),
            )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Extracted page queries & mutations
    # ------------------------------------------------------------------

    def save_pages(self, book_id: int, pages: Sequence[BookPage]) -> None:
        """Replace extracted pages for *book_id* and mark the book completed."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM book_pages WHERE book_id = ?", (book_id,)
            )
            self._conn.executemany(
                """
                INSERT INTO book_pages (book_id, page_number, text_content, char_count)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (book_id, p.page_number, p.text_content, p.char_count)
                    for p in pages
                ],
            )
            self._conn.execute(
                """
                UPDATE books
                   SET processing_status = 'completed',
                       processing_error  = NULL,
                       page_count        = ?
                 WHERE id = ?
                """,
                (len(pages), book_id),
            )

    def get_pages(self, book_id: int) -> list[BookPage]:
        """Return all extracted pages for *book_id* ordered by page_number."""
        rows = self._conn.execute(
            "SELECT * FROM book_pages WHERE book_id = ? ORDER BY page_number ASC",
            (book_id,),
        ).fetchall()
        return [_row_to_page(r) for r in rows]

    def get_page(self, book_id: int, page_number: int) -> BookPage | None:
        """Return a single extracted page by 1-based *page_number*, or None."""
        row = self._conn.execute(
            "SELECT * FROM book_pages WHERE book_id = ? AND page_number = ?",
            (book_id, page_number),
        ).fetchone()
        return _row_to_page(row) if row else None

    def has_extracted_pages(self, book_id: int) -> bool:
        """Return True when *book_id* is marked completed and has stored pages."""
        book = self.find_by_id(book_id)
        if book is None or book.processing_status != "completed":
            return False
        row = self._conn.execute(
            "SELECT 1 FROM book_pages WHERE book_id = ? LIMIT 1",
            (book_id,),
        ).fetchone()
        return row is not None or book.page_count == 0

    # ------------------------------------------------------------------
    # Book chunk queries & mutations
    # ------------------------------------------------------------------

    def save_chunks(self, book_id: int, chunks: Sequence[BookChunk]) -> None:
        """Replace all text chunks for *book_id* atomically and update book metadata."""
        now_str = _now_utc().isoformat()
        with self._conn:
            self._conn.execute(
                "DELETE FROM book_chunks WHERE book_id = ?", (book_id,)
            )
            self._conn.executemany(
                """
                INSERT INTO book_chunks (book_id, start_page, end_page, chunk_index,
                                         chunk_text, token_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        book_id,
                        c.start_page,
                        c.end_page,
                        c.chunk_index,
                        c.chunk_text,
                        c.token_count,
                        c.created_at.isoformat() if c.created_at else now_str,
                    )
                    for c in chunks
                ],
            )
            self._conn.execute(
                """
                UPDATE books
                   SET chunking_status = 'completed',
                       chunk_count     = ?
                 WHERE id = ?
                """,
                (len(chunks), book_id),
            )

    def get_chunks(self, book_id: int) -> list[BookChunk]:
        """Return all chunks for *book_id* ordered by chunk_index."""
        rows = self._conn.execute(
            "SELECT * FROM book_chunks WHERE book_id = ? ORDER BY chunk_index ASC",
            (book_id,),
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def get_chunk_by_id(self, chunk_id: int) -> BookChunk | None:
        """Return a single chunk by its primary key ID, or None if absent."""
        row = self._conn.execute(
            "SELECT * FROM book_chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_chunk_neighbor(self, book_id: int, chunk_index: int) -> BookChunk | None:
        """Return adjacent chunk by book_id and chunk_index (for boundary expansion)."""
        row = self._conn.execute(
            "SELECT * FROM book_chunks WHERE book_id = ? AND chunk_index = ?",
            (book_id, chunk_index),
        ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_chunks_with_metadata(self, chunk_ids: Sequence[int]) -> dict[int, dict]:
        """Fetch metadata for multiple chunks joined with their book titles.

        Returns a dictionary mapping chunk_id to a dict of chunk and book attributes.
        """
        if not chunk_ids:
            return {}
        ids = list(chunk_ids)
        placeholders = ",".join("?" for _ in ids)
        query = f"""
            SELECT bc.id, bc.book_id, bc.start_page, bc.end_page, bc.chunk_index,
                   bc.chunk_text, bc.token_count, b.title as book_title,
                   b.stored_file_path
              FROM book_chunks bc
              JOIN books b ON bc.book_id = b.id
             WHERE bc.id IN ({placeholders})
        """
        rows = self._conn.execute(query, tuple(ids)).fetchall()
        result: dict[int, dict] = {}
        for r in rows:
            result[r["id"]] = {
                "chunk_id": r["id"],
                "book_id": r["book_id"],
                "book_title": r["book_title"],
                "stored_file_path": r["stored_file_path"],
                "start_page": r["start_page"],
                "end_page": r["end_page"],
                "chunk_index": r["chunk_index"],
                "chunk_text": r["chunk_text"],
                "token_count": r["token_count"],
            }
        return result

    def has_chunks(self, book_id: int) -> bool:
        """Return True if the book has chunking_status 'completed' and chunk records."""
        book = self.find_by_id(book_id)
        if book is None or book.chunking_status != "completed":
            return False
        row = self._conn.execute(
            "SELECT 1 FROM book_chunks WHERE book_id = ? LIMIT 1",
            (book_id,),
        ).fetchone()
        return row is not None or book.chunk_count == 0

    def delete_chunks(self, book_id: int) -> int:
        """Delete all chunks for a book and reset chunking_status."""
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM book_chunks WHERE book_id = ?", (book_id,)
            )
            self._conn.execute(
                """
                UPDATE books
                   SET chunking_status  = 'pending',
                       chunk_count      = 0,
                       embedding_status = 'pending',
                       embedding_count  = 0
                 WHERE id = ?
                """,
                (book_id,),
            )
            return cursor.rowcount

    # ------------------------------------------------------------------
    # Chunk embedding queries & mutations (Phase 5)
    # ------------------------------------------------------------------

    def save_embedding(self, embedding: ChunkEmbedding) -> ChunkEmbedding:
        """Insert or replace an embedding for a chunk."""
        blob = embedding.to_blob()
        now_str = embedding.created_at.isoformat() if embedding.created_at else _now_utc().isoformat()
        cursor = self._conn.execute(
            """
            INSERT INTO chunk_embeddings (chunk_id, model_name, model_version,
                                         dimensions, embedding, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(chunk_id, model_name) DO UPDATE SET
                dimensions = excluded.dimensions,
                embedding = excluded.embedding,
                created_at = excluded.created_at,
                model_version = excluded.model_version
            """,
            (
                embedding.chunk_id,
                embedding.model_name,
                embedding.model_version,
                embedding.dimensions,
                blob,
                now_str,
            ),
        )
        self._conn.commit()
        embedding.id = cursor.lastrowid
        return embedding

    def save_embeddings_batch(
        self,
        book_id: int,
        embeddings: Sequence[ChunkEmbedding],
    ) -> None:
        """Persist a batch of embeddings atomically and update book metadata count."""
        now_str = _now_utc().isoformat()
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO chunk_embeddings (chunk_id, model_name, model_version,
                                             dimensions, embedding, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id, model_name) DO UPDATE SET
                    dimensions = excluded.dimensions,
                    embedding = excluded.embedding,
                    created_at = excluded.created_at,
                    model_version = excluded.model_version
                """,
                [
                    (
                        e.chunk_id,
                        e.model_name,
                        e.model_version,
                        e.dimensions,
                        e.to_blob(),
                        e.created_at.isoformat() if e.created_at else now_str,
                    )
                    for e in embeddings
                ],
            )
            # Count total embeddings for this book
            count = self._conn.execute(
                """
                SELECT COUNT(*) as cnt
                  FROM chunk_embeddings ce
                  JOIN book_chunks bc ON ce.chunk_id = bc.id
                 WHERE bc.book_id = ?
                """,
                (book_id,),
            ).fetchone()["cnt"]

            self._conn.execute(
                """
                UPDATE books
                   SET embedding_count = ?
                 WHERE id = ?
                """,
                (count, book_id),
            )

    def get_embedding(self, chunk_id: int, model_name: str | None = None) -> ChunkEmbedding | None:
        """Retrieve the embedding for *chunk_id* (optionally filtered by *model_name*)."""
        if model_name is not None:
            row = self._conn.execute(
                "SELECT * FROM chunk_embeddings WHERE chunk_id = ? AND model_name = ?",
                (chunk_id, model_name),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM chunk_embeddings WHERE chunk_id = ? LIMIT 1",
                (chunk_id,),
            ).fetchone()
        return _row_to_embedding(row) if row else None

    def get_embeddings_for_book(
        self,
        book_id: int,
        model_name: str | None = None,
    ) -> list[ChunkEmbedding]:
        """Return all embeddings for all chunks belonging to *book_id*."""
        query = """
            SELECT ce.*
              FROM chunk_embeddings ce
              JOIN book_chunks bc ON ce.chunk_id = bc.id
             WHERE bc.book_id = ?
        """
        params: list[object] = [book_id]
        if model_name:
            query += " AND ce.model_name = ?"
            params.append(model_name)
        query += " ORDER BY bc.chunk_index ASC"

        rows = self._conn.execute(query, tuple(params)).fetchall()
        return [_row_to_embedding(r) for r in rows]

    def get_unembedded_chunks(
        self,
        book_id: int,
        model_name: str,
    ) -> list[BookChunk]:
        """Return all chunks for *book_id* that do not yet have an embedding for *model_name*."""
        query = """
            SELECT bc.*
              FROM book_chunks bc
             WHERE bc.book_id = ?
               AND bc.id NOT IN (
                   SELECT chunk_id
                     FROM chunk_embeddings
                    WHERE model_name = ?
               )
             ORDER BY bc.chunk_index ASC
        """
        rows = self._conn.execute(query, (book_id, model_name)).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def has_embeddings(self, book_id: int, model_name: str | None = None) -> bool:
        """Return True if all chunks for *book_id* have been embedded with *model_name*."""
        book = self.find_by_id(book_id)
        if book is None or book.chunk_count == 0:
            return False
        if model_name is not None:
            unembedded = self.get_unembedded_chunks(book_id, model_name)
            return len(unembedded) == 0
        return book.embedding_status == "completed" and book.embedding_count >= book.chunk_count

    def delete_embeddings(self, book_id: int, model_name: str | None = None) -> int:
        """Delete embeddings for a book and reset status."""
        with self._conn:
            if model_name:
                cursor = self._conn.execute(
                    """
                    DELETE FROM chunk_embeddings
                     WHERE model_name = ?
                       AND chunk_id IN (SELECT id FROM book_chunks WHERE book_id = ?)
                    """,
                    (model_name, book_id),
                )
            else:
                cursor = self._conn.execute(
                    """
                    DELETE FROM chunk_embeddings
                     WHERE chunk_id IN (SELECT id FROM book_chunks WHERE book_id = ?)
                    """,
                    (book_id,),
                )
            self._conn.execute(
                """
                UPDATE books
                   SET embedding_status = 'pending',
                       embedding_count  = 0
                 WHERE id = ?
                """,
                (book_id,),
            )
            return cursor.rowcount

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying database connection."""
        self._conn.close()

    def __enter__(self) -> "BookRepository":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
