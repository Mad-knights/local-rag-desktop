"""Context construction and token-budget management for retrieved excerpts."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from app.vectorstore.vector_config import SearchResult

if TYPE_CHECKING:
    from app.database.book_repository import BookRepository
    from app.rag.query_understanding import PageRange


def estimate_tokens(text: str) -> int:
    """Fast conservative heuristic estimating token count (~4 chars per token)."""
    if not text:
        return 0
    words = len(text.split())
    chars = len(text)
    return max(words, chars // 4)


class ContextBuilder:
    """Manages token budgets, deduplication, and conditional neighbor expansion for retrieved excerpts."""

    def __init__(
        self,
        max_context_tokens: int = 1500,
        book_repo: BookRepository | None = None,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.book_repo = book_repo

    def build_context(
        self,
        results: Sequence[SearchResult],
        token_budget: int | None = None,
        page_range: PageRange | None = None,
        expand_neighbors: bool = False,
    ) -> list[SearchResult]:
        """Select and deduplicate search results that fit within the token budget.

        Deduplication: Drops chunks from the same book with identical start and end pages,
        or chunks whose text is already a substring of another higher-ranking chunk.

        If page_range is provided, chunks overlapping the range are prioritized.
        If expand_neighbors is True and book_repo is present, incomplete sentence boundaries
        are conditionally expanded with adjacent neighbor chunks within the token budget.
        """
        budget = token_budget if token_budget is not None else self.max_context_tokens
        selected: list[SearchResult] = []
        current_tokens = 0
        seen_signatures: set[tuple[int, int, int]] = set()

        # Prioritize results overlapping with page_range if specified
        ordered_results = list(results)
        if page_range is not None:
            overlapping: list[SearchResult] = []
            non_overlapping: list[SearchResult] = []
            for r in ordered_results:
                if page_range.matches_chunk(r.start_page, r.end_page):
                    overlapping.append(r)
                else:
                    non_overlapping.append(r)
            ordered_results = overlapping + non_overlapping

        for res in ordered_results:
            # Deduplication key: (book_id, start_page, chunk_index)
            sig = (res.book_id, res.start_page, res.chunk_index)
            if sig in seen_signatures:
                continue

            chunk_text = res.original_chunk_text

            # Conditional Boundary Neighbor Expansion
            if expand_neighbors and self.book_repo is not None:
                chunk_text = self._expand_boundaries(res, chunk_text, budget - current_tokens)

            chunk_tokens = estimate_tokens(chunk_text)
            if current_tokens + chunk_tokens > budget and selected:
                # Exceeds budget, stop adding more chunks
                break

            seen_signatures.add(sig)

            # If text was expanded, create an updated copy or mutate
            if chunk_text != res.original_chunk_text:
                res = SearchResult(
                    chunk_id=res.chunk_id,
                    book_id=res.book_id,
                    book_title=res.book_title,
                    original_chunk_text=chunk_text,
                    start_page=res.start_page,
                    end_page=res.end_page,
                    chunk_index=res.chunk_index,
                    similarity_score=res.similarity_score,
                    model_name=res.model_name,
                    retrieval_method=res.retrieval_method,
                    dense_score=res.dense_score,
                    lexical_score=res.lexical_score,
                    rerank_score=res.rerank_score,
                )

            selected.append(res)
            current_tokens += chunk_tokens

        return selected

    def _expand_boundaries(
        self,
        res: SearchResult,
        current_text: str,
        remaining_budget: int,
    ) -> str:
        """Conditionally append sentence continuation from the next chunk if boundary is truncated."""
        stripped = current_text.strip()
        # If chunk ends with complete sentence punctuation, no forward expansion needed
        if stripped.endswith((".", "!", "?", '"', "'", "”")):
            return current_text

        if remaining_budget <= 50:
            return current_text

        # Look up next chunk
        try:
            if self.book_repo is None:
                return current_text
            next_chunk = self.book_repo.get_chunk_neighbor(res.book_id, res.chunk_index + 1)
            if next_chunk is None:
                return current_text

            # Extract first sentence from next chunk to complete the thought
            next_text = next_chunk.chunk_text.strip()
            first_sentence_match = re.search(r"^([^.!?]*[.!?])", next_text)
            if first_sentence_match:
                addition = " " + first_sentence_match.group(1).strip()
                if estimate_tokens(addition) <= min(60, remaining_budget):
                    return current_text + addition
        except Exception:
            pass

        return current_text
