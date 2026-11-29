"""Citation metadata extraction and deterministic citation formatting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from app.vectorstore.vector_config import SearchResult


@dataclass(slots=True)
class Citation:
    """Structured citation referencing an authoritative PDF source page."""

    book_id: int
    book_title: str
    start_page: int
    end_page: int
    chunk_id: int
    similarity_score: float
    source_tag: str = ""
    pdf_path: str = ""

    @property
    def label(self) -> str:
        """Formatted human-readable citation label, e.g. '[Book Title, Page 12]'."""
        tag_prefix = f"{self.source_tag} " if self.source_tag else ""
        if self.start_page == self.end_page:
            return f"{tag_prefix}[{self.book_title}, Page {self.start_page}]"
        return f"{tag_prefix}[{self.book_title}, Pages {self.start_page}–{self.end_page}]"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Citation:
        return cls(
            book_id=int(data["book_id"]),
            book_title=str(data["book_title"]),
            start_page=int(data["start_page"]),
            end_page=int(data["end_page"]),
            chunk_id=int(data["chunk_id"]),
            similarity_score=float(data.get("similarity_score", 0.0)),
            source_tag=str(data.get("source_tag", "")),
            pdf_path=str(data.get("pdf_path", "")),
        )


class CitationManager:
    """Extracts and deduplicates citations directly from verified search results."""

    @staticmethod
    def from_search_results(results: Sequence[SearchResult]) -> list[Citation]:
        """Convert a sequence of SearchResult objects into unique, page-accurate Citations."""
        citations: list[Citation] = []
        seen: set[tuple[int, int, int]] = set()

        for res in results:
            key = (res.book_id, res.start_page, res.end_page)
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                Citation(
                    book_id=res.book_id,
                    book_title=res.book_title,
                    start_page=res.start_page,
                    end_page=res.end_page,
                    chunk_id=res.chunk_id,
                    similarity_score=res.similarity_score,
                    pdf_path=getattr(res, "pdf_path", ""),
                )
            )

        return citations
