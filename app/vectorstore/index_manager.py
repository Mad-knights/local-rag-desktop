"""High-level VectorIndexManager coordinating SQLite embeddings, FAISS indexing, and similarity search."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from app.database.book_repository import BookRepository
from app.database.models import BookChunk, BookRecord, ChunkEmbedding
from app.vectorstore.faiss_store import FaissVectorStore
from app.vectorstore.vector_config import (
    IndexMetadata,
    SearchResult,
    VectorIndexConfig,
)
from app.vectorstore.vector_errors import (
    CorruptedIndexError,
    IndexNotFoundError,
    VectorStoreError,
)


class VectorIndexManager:
    """Coordinates local FAISS vector indexing with SQLite as the authoritative source of truth."""

    def __init__(
        self,
        repository: BookRepository,
        vectorstore_dir: Path,
        config: VectorIndexConfig | None = None,
    ) -> None:
        self._repo = repository
        self._vectorstore_dir = vectorstore_dir
        self._vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self._config = config or VectorIndexConfig()
        self._store = FaissVectorStore(
            base_dir=self._vectorstore_dir,
            config=self._config,
        )

    @property
    def config(self) -> VectorIndexConfig:
        return self._config

    @property
    def store(self) -> FaissVectorStore:
        return self._store

    @property
    def total_vectors(self) -> int:
        return self._store.total_vectors

    def ensure_index_loaded(self) -> None:
        """Load the existing index from disk if present, otherwise initialize a new one."""
        if self._store.total_vectors > 0:
            return

        if self._store.is_index_persisted():
            try:
                self._store.load_index()
                return
            except CorruptedIndexError:
                # If corrupted, re-initialize new index
                self._store.initialize_new_index()
        else:
            self._store.initialize_new_index()

    def index_book(
        self,
        book_id: int,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int:
        """Index all embeddings belonging to *book_id* that are not yet in the FAISS index."""
        self.ensure_index_loaded()

        embeddings = self._repo.get_embeddings_for_book(
            book_id=book_id,
            model_name=self._config.model_name,
        )
        if not embeddings:
            return 0

        # Filter out embeddings whose chunk_id is already indexed
        already_indexed = self._store.indexed_chunk_ids
        to_add = [e for e in embeddings if e.chunk_id not in already_indexed]
        if not to_add:
            return 0

        total = len(to_add)
        batch_size = 64
        added_count = 0

        for i in range(0, total, batch_size):
            if cancel_check is not None and cancel_check():
                break

            batch = to_add[i : i + batch_size]
            vectors = [e.vector for e in batch]
            ids = [e.chunk_id for e in batch]

            num_added = self._store.add_vectors(vectors, ids)
            added_count += num_added

            if progress_callback is not None:
                progress_callback(min(i + len(batch), total), total)

        if added_count > 0:
            self._store.save_index()

        return added_count

    def index_all_books(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int:
        """Index all unindexed embeddings across the entire local book library."""
        self.ensure_index_loaded()
        books = self._repo.all_books()
        total_books = len(books)
        total_added = 0

        for idx, book in enumerate(books):
            if cancel_check is not None and cancel_check():
                break
            if book.id is not None:
                total_added += self.index_book(book.id, cancel_check=cancel_check)

            if progress_callback is not None:
                progress_callback(idx + 1, total_books)

        return total_added

    def synchronize_book_deletion(self, book_id: int) -> int:
        """Remove all chunk vectors for *book_id* from the FAISS index."""
        if not self._store.is_index_persisted() and self._store.total_vectors == 0:
            return 0

        self.ensure_index_loaded()
        chunks = self._repo.get_chunks(book_id)
        if not chunks:
            return 0

        chunk_ids = [c.id for c in chunks if c.id is not None]
        removed_count = self._store.remove_vectors(chunk_ids)
        if removed_count > 0:
            self._store.save_index()

        return removed_count

    def rebuild_index(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> int:
        """Completely rebuild the vector index from all embeddings stored in SQLite."""
        self._store.initialize_new_index()

        books = self._repo.all_books()
        total_added = 0
        total_books = len(books)

        for idx, book in enumerate(books):
            if cancel_check is not None and cancel_check():
                break
            if book.id is not None:
                embeddings = self._repo.get_embeddings_for_book(
                    book_id=book.id,
                    model_name=self._config.model_name,
                )
                if embeddings:
                    vectors = [e.vector for e in embeddings]
                    ids = [e.chunk_id for e in embeddings]
                    total_added += self._store.add_vectors(vectors, ids)

            if progress_callback is not None:
                progress_callback(idx + 1, total_books)

        self._store.save_index()
        return total_added

    def search_similar_chunks(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        min_similarity: float = -1.0,
        book_ids: Sequence[int] | None = None,
    ) -> list[SearchResult]:
        """Search the FAISS index and join results with SQLite to return full chunk metadata.

        Args:
            query_vector: Numerical vector representation of user query.
            top_k: Number of most similar chunks to return.
            min_similarity: Minimum cosine similarity score (-1.0 to 1.0).
            book_ids: Optional list of book IDs to restrict the search to.
        """
        self.ensure_index_loaded()

        # If filtering by specific books, fetch more raw vector candidates to satisfy top_k
        fetch_k = top_k * 5 if book_ids is not None else top_k
        raw_results = self._store.search_vectors(
            query_vector=query_vector,
            top_k=fetch_k,
            min_similarity=min_similarity,
        )
        if not raw_results:
            return []

        allowed_books = set(book_ids) if book_ids is not None else None
        
        # Batch retrieve chunk metadata to eliminate N+1 queries
        chunk_ids = [cid for cid, _ in raw_results]
        metadata_map = self._repo.get_chunks_with_metadata(chunk_ids)

        search_results: list[SearchResult] = []
        for chunk_id, score in raw_results:
            row = metadata_map.get(chunk_id)
            if row is not None:
                if allowed_books is not None and row["book_id"] not in allowed_books:
                    continue

                pdf_path = row.get("stored_file_path", "")
                search_results.append(
                    SearchResult(
                        chunk_id=chunk_id,
                        book_id=row["book_id"],
                        book_title=row["book_title"],
                        original_chunk_text=row["chunk_text"],
                        start_page=row["start_page"],
                        end_page=row["end_page"],
                        chunk_index=row["chunk_index"],
                        similarity_score=score,
                        model_name=self._config.model_name,
                        pdf_path=pdf_path,
                    )
                )
                if len(search_results) >= top_k:
                    break

        return search_results

    def get_index_statistics(self) -> dict[str, object]:
        """Return diagnostic statistics about the current index and SQLite synchronization status."""
        self.ensure_index_loaded()
        total_indexed = self._store.total_vectors

        # Count total embeddings in SQLite for this model
        row = self._repo._conn.execute(
            "SELECT COUNT(*) as cnt FROM chunk_embeddings WHERE model_name = ?",
            (self._config.model_name,),
        ).fetchone()
        total_in_db = row["cnt"] if row else 0

        return {
            "model_name": self._config.model_name,
            "dimensions": self._config.dimensions,
            "indexed_vectors": total_indexed,
            "database_embeddings": total_in_db,
            "is_synchronized": total_indexed == total_in_db,
            "persisted_on_disk": self._store.is_index_persisted(),
            "index_path": str(self._store.index_dir),
        }
