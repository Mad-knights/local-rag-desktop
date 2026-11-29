"""Local SQLite database layer for persistent book, page, chunk, and embedding metadata."""

from app.database.book_repository import BookRepository
from app.database.connection import open_connection
from app.database.models import BookChunk, BookPage, BookRecord, ChunkEmbedding

__all__ = [
    "open_connection",
    "BookRepository",
    "BookRecord",
    "BookPage",
    "BookChunk",
    "ChunkEmbedding",
]
