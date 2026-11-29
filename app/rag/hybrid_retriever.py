"""Hybrid retriever combining dense FAISS search and FTS5 BM25 lexical search with Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import Any

from app.database.book_repository import BookRepository
from app.rag.fts_indexer import FTSIndexer
from app.rag.retriever import DocumentRetriever
from app.vectorstore.vector_config import SearchResult


class RetrievalMode(str, Enum):
    """Retrieval operation modes."""

    HYBRID = "hybrid"
    DENSE = "dense"
    LEXICAL = "lexical"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Compute Reciprocal Rank Fusion (RRF) over multiple ranked lists of chunk IDs.

    Formula:
        score(d) = sum_{m in M} ( w_m / (k + rank_m(d)) )
    where rank_m(d) is the 1-based index of item d in ranked list m.

    Args:
        ranked_lists: Sequence of lists of chunk IDs, ordered from highest to lowest rank.
        k: Smoothing constant (default 60, as established by Cormack et al.).
        weights: Optional weighting factors for each ranked list.

    Returns:
        Sorted list of (chunk_id, fused_score) tuples, highest score first.
    """
    scores: dict[int, float] = {}
    if not ranked_lists:
        return []

    w = list(weights) if weights is not None else [1.0] * len(ranked_lists)

    for list_idx, id_list in enumerate(ranked_lists):
        weight = w[list_idx] if list_idx < len(w) else 1.0
        for rank, item_id in enumerate(id_list, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (weight / (k + rank))

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    """Coordinates dense vector search and FTS5 BM25 lexical search with RRF."""

    def __init__(
        self,
        doc_retriever: DocumentRetriever,
        fts_indexer: FTSIndexer,
        book_repo: BookRepository,
        default_top_k: int = 5,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
    ) -> None:
        self.doc_retriever = doc_retriever
        self.fts_indexer = fts_indexer
        self.book_repo = book_repo
        self.default_top_k = default_top_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight

    def retrieve(
        self,
        query_text: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        book_ids: Sequence[int] | None = None,
        mode: RetrievalMode | str = RetrievalMode.HYBRID,
    ) -> list[SearchResult]:
        """Retrieve relevant book chunks using the specified retrieval mode.

        Args:
            query_text: Natural language user query.
            top_k: Maximum final chunks to return.
            min_similarity: Minimum cosine similarity for dense retrieval.
            book_ids: Optional list of book IDs to restrict retrieval to.
            mode: RetrievalMode (HYBRID, DENSE, or LEXICAL).
        """
        clean_query = query_text.strip()
        if not clean_query:
            return []

        k = top_k if top_k is not None else self.default_top_k
        mode_str = mode.value if isinstance(mode, RetrievalMode) else str(mode).lower()

        if mode_str == RetrievalMode.DENSE.value:
            return self._retrieve_dense(clean_query, k, min_similarity, book_ids)
        elif mode_str == RetrievalMode.LEXICAL.value:
            return self._retrieve_lexical(clean_query, k, book_ids)
        else:
            return self._retrieve_hybrid(clean_query, k, min_similarity, book_ids)

    def _retrieve_dense(
        self,
        query: str,
        top_k: int,
        min_similarity: float | None,
        book_ids: Sequence[int] | None,
    ) -> list[SearchResult]:
        """Perform purely dense FAISS cosine similarity retrieval."""
        results = self.doc_retriever.retrieve(
            query_text=query,
            top_k=top_k,
            min_similarity=min_similarity,
            book_ids=book_ids,
        )
        for r in results:
            r.retrieval_method = "dense"
            r.dense_score = r.similarity_score
        return results

    def _retrieve_lexical(
        self,
        query: str,
        top_k: int,
        book_ids: Sequence[int] | None,
    ) -> list[SearchResult]:
        """Perform purely lexical SQLite FTS5 BM25 retrieval."""
        lexical_hits = self.fts_indexer.search(query, limit=top_k, book_ids=book_ids)
        if not lexical_hits:
            return []

        chunk_ids = [cid for cid, _ in lexical_hits]
        meta_map = self.book_repo.get_chunks_with_metadata(chunk_ids)

        results: list[SearchResult] = []
        for chunk_id, bm25_score in lexical_hits:
            if chunk_id in meta_map:
                meta = meta_map[chunk_id]
                results.append(
                    SearchResult(
                        chunk_id=chunk_id,
                        book_id=meta["book_id"],
                        book_title=meta["book_title"],
                        original_chunk_text=meta["chunk_text"],
                        start_page=meta["start_page"],
                        end_page=meta["end_page"],
                        chunk_index=meta["chunk_index"],
                        similarity_score=abs(bm25_score),
                        model_name="fts5-bm25",
                        retrieval_method="lexical",
                        lexical_score=bm25_score,
                    )
                )
        return results

    def _retrieve_hybrid(
        self,
        query: str,
        top_k: int,
        min_similarity: float | None,
        book_ids: Sequence[int] | None,
    ) -> list[SearchResult]:
        """Execute dense and lexical searches in parallel/sequence and fuse via RRF."""
        # Over-fetch candidates to ensure fusion pool diversity
        candidate_k = max(top_k * 3, 15)

        # 1. Fetch dense candidates
        dense_results: list[SearchResult] = []
        try:
            dense_results = self.doc_retriever.retrieve(
                query_text=query,
                top_k=candidate_k,
                min_similarity=min_similarity,
                book_ids=book_ids,
            )
        except Exception:
            dense_results = []

        # 2. Fetch lexical candidates
        lexical_hits: list[tuple[int, float]] = []
        try:
            lexical_hits = self.fts_indexer.search(
                query=query,
                limit=candidate_k,
                book_ids=book_ids,
            )
        except Exception:
            lexical_hits = []

        # Graceful fallbacks if one component yields no results
        if not dense_results and not lexical_hits:
            return []
        if not dense_results:
            return self._retrieve_lexical(query, top_k, book_ids)
        if not lexical_hits:
            return dense_results[:top_k]

        # 3. Apply Reciprocal Rank Fusion
        dense_id_list = [r.chunk_id for r in dense_results]
        lexical_id_list = [cid for cid, _ in lexical_hits]

        fused_scores = reciprocal_rank_fusion(
            ranked_lists=[dense_id_list, lexical_id_list],
            k=self.rrf_k,
            weights=[self.dense_weight, self.lexical_weight],
        )

        top_fused = fused_scores[:top_k]
        top_ids = [cid for cid, _ in top_fused]

        # 4. Hydrate metadata
        dense_map = {r.chunk_id: r for r in dense_results}
        lexical_score_map = dict(lexical_hits)

        # Identify any chunk IDs that came solely from lexical hits
        missing_ids = [cid for cid in top_ids if cid not in dense_map]
        meta_map: dict[int, dict[str, Any]] = {}
        if missing_ids:
            meta_map = self.book_repo.get_chunks_with_metadata(missing_ids)

        final_results: list[SearchResult] = []
        for chunk_id, rrf_score in top_fused:
            if chunk_id in dense_map:
                item = dense_map[chunk_id]
                original_dense_score = item.similarity_score
                item.similarity_score = rrf_score
                item.retrieval_method = "hybrid"
                item.dense_score = original_dense_score
                item.lexical_score = lexical_score_map.get(chunk_id)
                final_results.append(item)
            elif chunk_id in meta_map:
                meta = meta_map[chunk_id]
                final_results.append(
                    SearchResult(
                        chunk_id=chunk_id,
                        book_id=meta["book_id"],
                        book_title=meta["book_title"],
                        original_chunk_text=meta["chunk_text"],
                        start_page=meta["start_page"],
                        end_page=meta["end_page"],
                        chunk_index=meta["chunk_index"],
                        similarity_score=rrf_score,
                        model_name=self.doc_retriever.embedding_manager.model_name,
                        retrieval_method="hybrid",
                        dense_score=None,
                        lexical_score=lexical_score_map.get(chunk_id),
                        pdf_path=meta.get("stored_file_path", ""),
                    )
                )

        return final_results

    def retrieve_multi_query(
        self,
        sub_queries: Sequence[str],
        top_k: int | None = None,
        book_ids: Sequence[int] | None = None,
        mode: RetrievalMode | str = RetrievalMode.HYBRID,
    ) -> list[SearchResult]:
        """Execute retrieval across multiple sub-queries and fuse results using multi-list RRF."""
        clean_queries = [q.strip() for q in sub_queries if q.strip()]
        if not clean_queries:
            return []
        if len(clean_queries) == 1:
            return self.retrieve(clean_queries[0], top_k=top_k, book_ids=book_ids, mode=mode)

        k = top_k if top_k is not None else self.default_top_k
        sub_results_lists: list[list[SearchResult]] = []

        for sq in clean_queries:
            hits = self.retrieve(sq, top_k=max(k * 2, 10), book_ids=book_ids, mode=mode)
            if hits:
                sub_results_lists.append(hits)

        if not sub_results_lists:
            return []

        # Extract ranked IDs per sub-query
        ranked_id_lists = [[r.chunk_id for r in res] for res in sub_results_lists]
        fused = reciprocal_rank_fusion(ranked_id_lists, k=self.rrf_k)
        top_fused = fused[:k]

        # Index all seen results for quick hydration
        seen_items: dict[int, SearchResult] = {}
        for sub_list in sub_results_lists:
            for item in sub_list:
                if item.chunk_id not in seen_items:
                    seen_items[item.chunk_id] = item

        final_results: list[SearchResult] = []
        for cid, score in top_fused:
            if cid in seen_items:
                res = seen_items[cid]
                res.similarity_score = score
                final_results.append(res)

        return final_results
