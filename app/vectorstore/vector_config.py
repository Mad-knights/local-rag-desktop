"""Configuration dataclasses for the local vector store and index management."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _now_utc_str() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class VectorIndexConfig:
    """Configuration for a specific FAISS vector index."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimensions: int = 384
    index_type: str = "IndexIDMap2(IndexFlatIP)"
    metric: str = "inner_product"  # cosine similarity with L2 normalized vectors
    model_version: str = "1.0.0"


@dataclass(slots=True)
class IndexMetadata:
    """Persisted metadata tracking the state of a FAISS index on disk."""

    model_name: str
    dimensions: int
    vector_count: int
    index_type: str
    metric: str
    created_at: str = field(default_factory=_now_utc_str)
    last_updated: str = field(default_factory=_now_utc_str)
    index_version: str = "1.0"
    model_version: str = "1.0.0"

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "vector_count": self.vector_count,
            "index_type": self.index_type,
            "metric": self.metric,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "index_version": self.index_version,
            "model_version": self.model_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> IndexMetadata:
        return cls(
            model_name=str(data["model_name"]),
            dimensions=int(data["dimensions"]),
            vector_count=int(data["vector_count"]),
            index_type=str(data["index_type"]),
            metric=str(data["metric"]),
            created_at=str(data.get("created_at", _now_utc_str())),
            last_updated=str(data.get("last_updated", _now_utc_str())),
            index_version=str(data.get("index_version", "1.0")),
            model_version=str(data.get("model_version", "1.0.0")),
        )


@dataclass(slots=True)
class SearchResult:
    """Result of a similarity search mapped back to its original chunk and document context."""

    chunk_id: int
    book_id: int
    book_title: str
    original_chunk_text: str
    start_page: int
    end_page: int
    chunk_index: int
    similarity_score: float
    model_name: str
    retrieval_method: str = "dense"
    dense_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None
    pdf_path: str = ""
