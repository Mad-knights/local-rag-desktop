"""Local vector database package using FAISS and SQLite for semantic chunk retrieval."""

from app.vectorstore.faiss_store import FaissVectorStore
from app.vectorstore.index_manager import VectorIndexManager
from app.vectorstore.indexing_worker import IndexingWorker
from app.vectorstore.vector_config import (
    IndexMetadata,
    SearchResult,
    VectorIndexConfig,
)
from app.vectorstore.vector_errors import (
    CorruptedIndexError,
    IndexNotFoundError,
    InvalidVectorDataError,
    VectorDimensionMismatchError,
    VectorStoreError,
)

__all__ = [
    "VectorStoreError",
    "VectorDimensionMismatchError",
    "InvalidVectorDataError",
    "CorruptedIndexError",
    "IndexNotFoundError",
    "VectorIndexConfig",
    "IndexMetadata",
    "SearchResult",
    "FaissVectorStore",
    "VectorIndexManager",
    "IndexingWorker",
]
