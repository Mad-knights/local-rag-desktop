"""Document chunk retriever coordinating local query embeddings and FAISS search."""

from __future__ import annotations

from collections.abc import Sequence

from app.pdf.embedding_manager import LocalEmbeddingManager
from app.vectorstore.index_manager import VectorIndexManager
from app.vectorstore.vector_config import SearchResult


class DocumentRetriever:
    """Embeds user questions and retrieves relevant book chunks from the FAISS vector index."""

    def __init__(
        self,
        embedding_manager: LocalEmbeddingManager,
        vector_manager: VectorIndexManager,
        default_top_k: int = 5,
        default_min_similarity: float = 0.0,
    ) -> None:
        self.embedding_manager = embedding_manager
        self.vector_manager = vector_manager
        self.default_top_k = default_top_k
        self.default_min_similarity = default_min_similarity

    def retrieve(
        self,
        query_text: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        book_ids: Sequence[int] | None = None,
    ) -> list[SearchResult]:
        """Convert query into embedding vector and search the FAISS vector database.

        Args:
            query_text: Natural language user query.
            top_k: Maximum chunks to retrieve (defaults to configured top_k).
            min_similarity: Minimum cosine similarity threshold (defaults to configured threshold).
            book_ids: Optional sequence of book IDs to restrict retrieval to.
        """
        clean_query = query_text.strip()
        if not clean_query:
            return []

        # Generate query embedding on CPU
        query_vector = self.embedding_manager.generate_embedding(clean_query)

        k = top_k if top_k is not None else self.default_top_k
        threshold = min_similarity if min_similarity is not None else self.default_min_similarity

        return self.vector_manager.search_similar_chunks(
            query_vector=query_vector,
            top_k=k,
            min_similarity=threshold,
            book_ids=book_ids,
        )
