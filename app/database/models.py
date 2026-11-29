"""Plain data classes representing rows in the local SQLite database."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(slots=True)
class BookRecord:
    """Represents one PDF book stored in the local library."""

    id: int | None                 # None until persisted; assigned by the DB on INSERT
    title: str                     # Derived from the original filename stem; editable later
    original_filename: str         # The filename as chosen by the user (source basename)
    stored_filename: str           # The actual filename inside data/books/
    stored_file_path: str          # Absolute path of the file inside books/ at import time
    file_size_bytes: int           # Size of the copied file in bytes
    page_count: int                # Number of pages (0 if unknown)
    added_at: datetime             # UTC timestamp of initial import
    last_accessed: datetime        # UTC timestamp of last open / selection
    processing_status: str = "pending"   # pending | processing | completed | failed
    processing_error: str | None = None
    chunking_status: str = "pending"     # pending | processing | completed | failed
    chunk_count: int = 0
    embedding_status: str = "pending"    # pending | processing | completed | failed
    embedding_count: int = 0

    @property
    def file_path(self) -> Path:
        """Return the stored file path as a :class:`pathlib.Path`."""
        return Path(self.stored_file_path)

    def human_size(self) -> str:
        """Return a human-readable file size string."""
        size: float = float(self.file_size_bytes)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"


@dataclass(slots=True)
class BookPage:
    """Represents extracted text for a single page of a PDF book."""

    id: int | None
    book_id: int
    page_number: int   # 1-based PDF page number
    text_content: str
    char_count: int


@dataclass(slots=True)
class BookChunk:
    """Represents a discrete text chunk prepared for embedding and retrieval."""

    id: int | None
    book_id: int
    start_page: int
    end_page: int
    chunk_index: int
    chunk_text: str
    token_count: int
    created_at: datetime


@dataclass(slots=True)
class ChunkEmbedding:
    """Represents a numerical vector embedding for a single text chunk."""

    id: int | None
    chunk_id: int
    model_name: str
    model_version: str | None
    dimensions: int
    vector: list[float]
    created_at: datetime

    def to_blob(self) -> bytes:
        """Serialize the float32 vector into a raw binary buffer."""
        return struct.pack(f"{len(self.vector)}f", *self.vector)

    @staticmethod
    def from_blob(blob: bytes, dimensions: int) -> list[float]:
        """Deserialize raw binary bytes back into a list of Python floats."""
        return list(struct.unpack(f"{dimensions}f", blob))
