"""Query understanding, intent classification, page range extraction, and query decomposition."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.memory.models import ConversationMemory


class QueryIntent(str, Enum):
    """Categorized intent of user questions for adaptive RAG processing."""

    FACTUAL = "factual"
    CONCEPTUAL = "conceptual"
    COMPARISON = "comparison"
    SUMMARY = "summary"
    MULTI_HOP = "multi_hop"
    PAGE_OR_CHAPTER_SPECIFIC = "page_or_chapter_specific"
    EXAMPLE_REQUEST = "example_request"


@dataclass(frozen=True, slots=True)
class PageRange:
    """Extracted page or chapter restriction from user query."""

    start_page: int
    end_page: int
    chapter_number: int | None = None

    def matches_chunk(self, chunk_start: int, chunk_end: int) -> bool:
        """Check if chunk page bounds overlap with this page range."""
        return chunk_start <= self.end_page and chunk_end >= self.start_page


@dataclass(slots=True)
class QueryAnalysis:
    """Structured understanding of user query."""

    original_query: str
    cleaned_query: str
    intent: QueryIntent
    page_range: PageRange | None = None
    sub_queries: list[str] = field(default_factory=list)
    is_follow_up: bool = False
    resolved_query: str = ""
    is_topic_change: bool = False
    resolution_confidence: str = "none"
    referenced_entities: list[str] = field(default_factory=list)

    @property
    def effective_query(self) -> str:
        """Return resolved query if follow-up, otherwise cleaned query."""
        return self.resolved_query if self.resolved_query else self.cleaned_query


# Deterministic Intent Heuristic Patterns
_COMPARISON_PATTERNS = [
    re.compile(r"\bcompare\b", re.IGNORECASE),
    re.compile(r"\bdifference(?:s)?\s+between\b", re.IGNORECASE),
    re.compile(r"\bversus\b", re.IGNORECASE),
    re.compile(r"\bvs\.?\b", re.IGNORECASE),
    re.compile(r"\bcontrast\b", re.IGNORECASE),
    re.compile(r"\bpros\s+and\s+cons\b", re.IGNORECASE),
    re.compile(r"\badvarntages?\s+(?:and|or)\s+disadvantages?\b", re.IGNORECASE),
]

_SUMMARY_PATTERNS = [
    re.compile(r"\bsummar(?:y|ize)\b", re.IGNORECASE),
    re.compile(r"\boverview\b", re.IGNORECASE),
    re.compile(r"\btl;?dr\b", re.IGNORECASE),
    re.compile(r"\bmain\s+points?\b", re.IGNORECASE),
    re.compile(r"\bkey\s+takeaways?\b", re.IGNORECASE),
    re.compile(r"\brecap\b", re.IGNORECASE),
    re.compile(r"\bbriefly\s+describe\b", re.IGNORECASE),
]

_PAGE_CHAPTER_PATTERNS = [
    re.compile(r"\b(?:pages?|p\.?)\s*(\d+)\s*(?:-|–|to)\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:pages?|p\.?)\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\bchapter\s+(\d+)\b", re.IGNORECASE),
]

_EXAMPLE_PATTERNS = [
    re.compile(r"\bexample(?:s)?\b", re.IGNORECASE),
    re.compile(r"\bsample\s+code\b", re.IGNORECASE),
    re.compile(r"\bshow\s+(?:me\s+)?how\s+to\b", re.IGNORECASE),
    re.compile(r"\bcode\s+snippet\b", re.IGNORECASE),
    re.compile(r"\bimplementation\b", re.IGNORECASE),
]

_MULTI_HOP_PATTERNS = [
    re.compile(r"\bhow\s+does\s+.+\s+(?:affect|influence|impact|relate\s+to)\b", re.IGNORECASE),
    re.compile(r"\brelationship\s+between\b", re.IGNORECASE),
    re.compile(r"\bconnection\s+between\b", re.IGNORECASE),
    re.compile(r"\blead\s+to\b", re.IGNORECASE),
]

_CONCEPTUAL_PATTERNS = [
    re.compile(r"\bhow\s+does\b", re.IGNORECASE),
    re.compile(r"\bwhy\s+does\b", re.IGNORECASE),
    re.compile(r"\bwhy\s+is\b", re.IGNORECASE),
    re.compile(r"\bexplain\b", re.IGNORECASE),
    re.compile(r"\bconcept\s+of\b", re.IGNORECASE),
    re.compile(r"\bhow\s+do\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+causes\b", re.IGNORECASE),
]

_PRONOUNS_PATTERN = re.compile(
    r"\b(it|this|that|these|those|they|them|its|their|the\s+former|the\s+latter)\b",
    re.IGNORECASE,
)


def extract_page_range(query: str) -> PageRange | None:
    """Extract explicit page ranges or chapter numbers from query text."""
    # 1. Multi-page: "pages 10-15", "p. 20 to 25"
    m_range = re.search(r"\b(?:pages?|p\.?)\s*(\d+)\s*(?:-|–|to)\s*(\d+)\b", query, re.IGNORECASE)
    if m_range:
        start = int(m_range.group(1))
        end = int(m_range.group(2))
        if start > end:
            start, end = end, start
        return PageRange(start_page=start, end_page=end)

    # 2. Single page: "page 42", "p. 100"
    m_single = re.search(r"\b(?:pages?|p\.?)\s*(\d+)\b", query, re.IGNORECASE)
    if m_single:
        page = int(m_single.group(1))
        return PageRange(start_page=page, end_page=page)

    # 3. Chapter: "chapter 3"
    m_chap = re.search(r"\bchapter\s+(\d+)\b", query, re.IGNORECASE)
    if m_chap:
        chap_num = int(m_chap.group(1))
        return PageRange(start_page=0, end_page=0, chapter_number=chap_num)

    return None


def classify_intent(query: str, page_range: PageRange | None = None) -> QueryIntent:
    """Classify user query into a primary QueryIntent using deterministic rule ordering."""
    pr = page_range if page_range is not None else extract_page_range(query)
    if pr is not None:
        return QueryIntent.PAGE_OR_CHAPTER_SPECIFIC

    for p in _COMPARISON_PATTERNS:
        if p.search(query):
            return QueryIntent.COMPARISON

    for p in _SUMMARY_PATTERNS:
        if p.search(query):
            return QueryIntent.SUMMARY

    for p in _EXAMPLE_PATTERNS:
        if p.search(query):
            return QueryIntent.EXAMPLE_REQUEST

    for p in _MULTI_HOP_PATTERNS:
        if p.search(query):
            return QueryIntent.MULTI_HOP

    for p in _CONCEPTUAL_PATTERNS:
        if p.search(query):
            return QueryIntent.CONCEPTUAL

    return QueryIntent.FACTUAL


def decompose_query(query: str, intent: QueryIntent) -> list[str]:
    """Decompose complex queries (comparison, multi-hop) into targeted sub-queries."""
    sub_queries: list[str] = []

    if intent == QueryIntent.COMPARISON:
        # Pattern 1: Compare X and Y / Difference between X and Y
        m_diff = re.search(
            r"(?:compare|difference(?:s)?\s+between|contrast)\s+(.+?)\s+(?:and|with|to)\s+(.+?)(?:\?|$|\.)",
            query,
            re.IGNORECASE,
        )
        if m_diff:
            x_term = m_diff.group(1).strip()
            y_term = m_diff.group(2).strip()
            sub_queries.extend([x_term, y_term, query])
            return sub_queries

        # Pattern 2: X vs Y / X versus Y
        m_vs = re.search(r"(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\?|$|\.)", query, re.IGNORECASE)
        if m_vs:
            x_term = m_vs.group(1).strip()
            y_term = m_vs.group(2).strip()
            sub_queries.extend([x_term, y_term, query])
            return sub_queries

    elif intent == QueryIntent.MULTI_HOP:
        # Relationship between X and Y
        m_rel = re.search(
            r"relationship\s+between\s+(.+?)\s+and\s+(.+?)(?:\?|$|\.)",
            query,
            re.IGNORECASE,
        )
        if m_rel:
            sub_queries.extend([m_rel.group(1).strip(), m_rel.group(2).strip(), query])
            return sub_queries

    # Default: single original query
    return [query]


def resolve_follow_up(
    query: str,
    conversation_history: Sequence[dict[str, str]] | None = None,
) -> tuple[bool, str]:
    """Detect conversational follow-up pronouns and enrich query with prior context."""
    if not conversation_history:
        return False, query

    clean = query.strip()
    words = clean.split()

    # Only treat as follow-up if short (< 10 words) and contains pronouns
    if len(words) <= 10 and _PRONOUNS_PATTERN.search(clean):
        # Find the most recent user or assistant message to extract topic context
        for msg in reversed(conversation_history):
            content = msg.get("content", "").strip()
            if content and msg.get("role") in ("user", "assistant"):
                # Extract first significant phrase or query from prior turn
                prior_subject = content.split("?")[0].strip()
                if len(prior_subject) > 80:
                    prior_subject = prior_subject[:80]
                enriched = f"{clean} (Context: {prior_subject})"
                return True, enriched

    return False, query


class QueryUnderstanding:
    """End-to-end query analyzer producing QueryAnalysis for RAG routing."""

    def analyze(
        self,
        query: str,
        conversation_history: Sequence[dict[str, str]] | None = None,
        memory: ConversationMemory | None = None,
    ) -> QueryAnalysis:
        """Analyze user query and return comprehensive QueryAnalysis."""
        clean = query.strip()
        page_range = extract_page_range(clean)
        intent = classify_intent(clean, page_range=page_range)

        try:
            from app.memory.follow_up_resolver import AdvancedFollowUpResolver
            resolver = AdvancedFollowUpResolver()
            res = resolver.resolve(clean, conversation_history, memory)
            is_follow_up = res.is_follow_up
            resolved = res.resolved_query
            is_topic_change = res.is_topic_change
            confidence = res.confidence
            entities = res.referenced_entities
        except Exception:
            is_follow_up, resolved = resolve_follow_up(clean, conversation_history)
            is_topic_change = False
            confidence = "medium" if is_follow_up else "none"
            entities = []

        sub_queries = decompose_query(resolved if is_follow_up else clean, intent)

        return QueryAnalysis(
            original_query=query,
            cleaned_query=clean,
            intent=intent,
            page_range=page_range,
            sub_queries=sub_queries,
            is_follow_up=is_follow_up,
            resolved_query=resolved if is_follow_up else clean,
            is_topic_change=is_topic_change,
            resolution_confidence=confidence,
            referenced_entities=entities,
        )
