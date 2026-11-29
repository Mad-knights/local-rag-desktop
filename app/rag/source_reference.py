"""PDF SourceReference models, page indexing helpers, and structured RAGResponse."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.vectorstore.vector_config import SearchResult


def to_internal_page_index(display_page: int) -> int:
    """Convert a 1-based human display page number into a 0-based PDF internal index.

    Example:
        display_page = 42 -> internal_index = 41
    """
    return max(0, display_page - 1)


def to_display_page_number(internal_index: int) -> int:
    """Convert a 0-based PDF internal index into a 1-based human display page number.

    Example:
        internal_index = 41 -> display_page = 42
    """
    return max(1, internal_index + 1)


@dataclass(slots=True)
class SourceReference:
    """Detailed reference to an authoritative PDF source page with metadata and file status."""

    book_id: int
    book_title: str
    pdf_path: str
    page_start: int
    page_end: int
    chunk_id: int
    chunk_text: str = ""
    relevance_score: float = 0.0
    source_tag: str = ""
    file_available: bool = True
    validation_status: str = "valid"  # valid, unverified, missing_file

    @property
    def page_number(self) -> int:
        """Primary (start) 1-based display page number."""
        return self.page_start

    @property
    def display_page_number(self) -> int:
        """Primary (start) 1-based display page number."""
        return self.page_start

    @property
    def page_label(self) -> str:
        """Formatted page label, e.g. 'Page 42' or 'Pages 42–43'."""
        if self.page_start == self.page_end:
            return f"Page {self.page_start}"
        return f"Pages {self.page_start}–{self.page_end}"

    @property
    def label(self) -> str:
        """Formatted human-readable reference label."""
        tag_str = f"[{self.source_tag}] " if self.source_tag else ""
        return f"{tag_str}{self.book_title} — {self.page_label}"

    def content_snippet(self, max_length: int = 160) -> str:
        """Return a trimmed single-line snippet of chunk text."""
        cleaned = " ".join(self.chunk_text.split())
        if len(cleaned) <= max_length:
            return cleaned
        return cleaned[:max_length].rstrip() + "..."

    def to_dict(self) -> dict[str, Any]:
        """Serialize source reference into dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceReference:
        """Reconstruct SourceReference from dictionary."""
        return cls(
            book_id=int(data["book_id"]),
            book_title=str(data["book_title"]),
            pdf_path=str(data.get("pdf_path", "")),
            page_start=int(data.get("page_start", data.get("page_number", 1))),
            page_end=int(data.get("page_end", data.get("page_start", data.get("page_number", 1)))),
            chunk_id=int(data.get("chunk_id", 0)),
            chunk_text=str(data.get("chunk_text", "")),
            relevance_score=float(data.get("relevance_score", 0.0)),
            source_tag=str(data.get("source_tag", "")),
            file_available=bool(data.get("file_available", True)),
            validation_status=str(data.get("validation_status", "valid")),
        )


@dataclass(slots=True)
class RAGResponse:
    """Structured response container holding generated answer, source references, and diagnostics."""

    answer: str
    sources: list[SourceReference] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def build_source_references(
    chunks: Sequence[SearchResult],
    book_repo: Any = None,
    validate_files: bool = True,
) -> list[SourceReference]:
    """Convert retrieved search results into deduplicated, page-accurate SourceReferences.

    Deduplication Rule:
        If multiple chunks originate from the exact same book and page range
        (e.g., Deep Learning, Page 42), only the highest-ranked chunk is retained.
        If chunks come from different pages or ranges, each unique page/range is preserved.

    Args:
        chunks: Ranked list of search result chunks from hybrid retrieval.
        book_repo: Optional BookRepository to resolve missing stored_file_paths.
        validate_files: If True, checks local filesystem for PDF file existence.
    """
    sources: list[SourceReference] = []
    seen_keys: set[tuple[int, int, int]] = set()

    # Cache book paths and file existence checks to eliminate repetitive disk stat calls
    path_cache: dict[int, str] = {}
    file_exists_cache: dict[str, bool] = {}

    for idx, c in enumerate(chunks, start=1):
        key = (c.book_id, c.start_page, c.end_page)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        pdf_path = getattr(c, "pdf_path", "")
        if not pdf_path and book_repo is not None:
            if c.book_id not in path_cache:
                try:
                    book_record = book_repo.find_by_id(c.book_id)
                    path_cache[c.book_id] = str(book_record.file_path) if book_record else ""
                except Exception:
                    path_cache[c.book_id] = ""
            pdf_path = path_cache[c.book_id]

        file_available = True
        status = "valid"
        if validate_files and pdf_path:
            if pdf_path not in file_exists_cache:
                file_exists_cache[pdf_path] = Path(pdf_path).is_file()
            file_exists = file_exists_cache[pdf_path]
            if not file_exists:
                file_available = False
                status = "missing_file"
        elif validate_files and not pdf_path:
            file_available = False
            status = "missing_file"

        sources.append(
            SourceReference(
                book_id=c.book_id,
                book_title=c.book_title,
                pdf_path=pdf_path,
                page_start=c.start_page,
                page_end=c.end_page,
                chunk_id=c.chunk_id,
                chunk_text=c.original_chunk_text,
                relevance_score=c.similarity_score,
                source_tag=f"S{idx}",
                file_available=file_available,
                validation_status=status,
            )
        )

    return sources
