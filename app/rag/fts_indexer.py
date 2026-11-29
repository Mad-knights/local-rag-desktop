"""Full-text search (FTS5) indexer and query sanitization for lexical retrieval."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.database.book_repository import BookRepository

# Common English stopwords to downweight/skip when constructing broad OR queries
STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves",
})


def sanitize_fts5_query(query: str) -> str:
    """Sanitize and structure a raw user query for safe FTS5 BM25 execution.

    - Preserves explicit quoted phrases like "deep learning".
    - Strips special FTS5 operators and punctuation (+, *, :, ^, etc.).
    - Extracts alphanumeric words and escapes them inside quotes to prevent keyword collision.
    - Uses 'OR' combination so that documents matching any key terms are considered,
      with BM25 naturally giving higher ranking to documents matching more terms.
    - If all tokens are stopwords, preserves all tokens to avoid empty queries.
    """
    clean_query = query.strip()
    if not clean_query:
        return ""

    phrases: list[str] = []

    # 1. Extract and preserve double-quoted phrases
    def _extract_phrase(match: re.Match[str]) -> str:
        phrase_content = match.group(1).strip()
        # Clean phrase words
        words = re.findall(r"\w+", phrase_content, re.UNICODE)
        if words:
            phrases.append(f'"{ " ".join(words) }"')
        return " "

    remaining = re.sub(r'"([^"]*)"', _extract_phrase, clean_query)

    # 2. Extract remaining words
    raw_tokens = re.findall(r"\w+", remaining, re.UNICODE)

    # Filter stopwords if content words exist
    content_tokens = [t for t in raw_tokens if t.lower() not in STOPWORDS]
    selected_tokens = content_tokens if content_tokens else raw_tokens

    # Wrap tokens in quotes to prevent reserved word collisions (e.g., AND, OR, NOT)
    token_terms = [f'"{t}"' for t in selected_tokens]

    all_terms = phrases + token_terms
    if not all_terms:
        return ""

    # Combine with OR for broad lexical recall; BM25 naturally ranks multiple term hits higher
    return " OR ".join(all_terms)


class FTSIndexer:
    """Encapsulates full-text search operations over SQLite FTS5."""

    def __init__(self, book_repo: BookRepository) -> None:
        self.book_repo = book_repo

    def search(
        self,
        query: str,
        limit: int = 20,
        book_ids: Sequence[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Execute a sanitized FTS5 BM25 search.

        Returns list of (chunk_id, bm25_score) ordered by relevance (best match first).
        """
        sanitized = sanitize_fts5_query(query)
        if not sanitized:
            return []
        return self.book_repo.search_chunks_fts(sanitized, limit=limit, book_ids=book_ids)

    def rebuild_index(self) -> None:
        """Rebuild the virtual table index."""
        self.book_repo.rebuild_fts_index()

    def check_integrity(self) -> bool:
        """Verify the integrity of the FTS index."""
        return self.book_repo.check_fts_integrity()
