"""Advanced follow-up resolution, pronoun resolution, ordinal step reference, and topic-shift detection."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.memory.models import ConversationMemory, EntityRecord


@dataclass(slots=True)
class FollowUpResolution:
    """Outcome of resolving pronouns, references, and topic continuity in user queries."""

    original_query: str
    resolved_query: str
    is_follow_up: bool = False
    is_topic_change: bool = False
    confidence: str = "none"  # high, medium, low, none
    referenced_entities: list[str] = field(default_factory=list)
    referenced_turns: list[int] = field(default_factory=list)
    resolution_method: str = "none"  # pronoun, ordinal_step, entity_focus, topic_continuation, independent
    explanation_ref: str | None = None

    @property
    def effective_query(self) -> str:
        return self.resolved_query if self.is_follow_up else self.original_query


_PRONOUNS_PATTERN = re.compile(
    r"\b(it|this|that|these|those|they|them|its|their|the\s+former|the\s+latter)\b",
    re.IGNORECASE,
)

_COMPARATIVE_PATTERN = re.compile(
    r"\b(which\s+one|which\s+of(?:\s+them)?|between\s+them|compare\s+them|which|either|neither|both)\b",
    re.IGNORECASE,
)

_ORDINAL_STEP_PATTERN = re.compile(
    r"\b(?:(?:the\s+)?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\s+(?:step|point|method|phase|approach|part|item|one)|(?:step|method|phase|approach|item|point)\s+\d+|(?:explain|expand\s+on|tell\s+me\s+about|elaborate\s+on)\s+(?:the\s+)?(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th))\b",
    re.IGNORECASE,
)

_ORDINAL_MAP: dict[str, int] = {
    "first": 1, "1st": 1, "step 1": 1, "method 1": 1, "approach 1": 1, "point 1": 1,
    "second": 2, "2nd": 2, "step 2": 2, "method 2": 2, "approach 2": 2, "point 2": 2,
    "third": 3, "3rd": 3, "step 3": 3, "method 3": 3, "approach 3": 3, "point 3": 3,
    "fourth": 4, "4th": 4, "step 4": 4, "method 4": 4, "approach 4": 4, "point 4": 4,
    "fifth": 5, "5th": 5, "step 5": 5, "method 5": 5, "approach 5": 5, "point 5": 5,
}

_TOPIC_CHANGE_PHRASES = [
    re.compile(r"\b(?:now\s+)?(?:let's\s+)?(?:talk\s+about|switch\s+to|moving\s+on\s+to|changing\s+the\s+topic\s+to|on\s+another\s+note|unrelated\s+question)\b", re.IGNORECASE),
    re.compile(r"\b(?:different\s+topic|separate\s+topic|new\s+subject)\b", re.IGNORECASE),
]

_COMMON_WORDS: frozenset[str] = frozenset({
    "what", "is", "how", "why", "who", "when", "where", "can", "could", "would",
    "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "explain", "describe", "tell", "me", "more", "detail", "about", "please",
})


def _extract_nouns_and_acronyms(text: str) -> list[str]:
    """Extract candidate keywords, acronyms, and proper nouns from a query or message."""
    words = re.findall(r"\b[A-Za-z0-9_\-\.]{2,}\b", text)
    candidates: list[str] = []
    for w in words:
        clean = w.strip(".,;:?!")
        if clean.lower() not in _COMMON_WORDS and len(clean) > 1:
            candidates.append(clean)
    return candidates


class AdvancedFollowUpResolver:
    """Intelligently interprets follow-up questions, pronouns, ordinal steps, and topic transitions."""

    def resolve(
        self,
        query: str,
        conversation_history: Sequence[dict[str, str]] | None = None,
        memory: ConversationMemory | None = None,
    ) -> FollowUpResolution:
        """Resolve pronouns and conversational context into a self-contained question.

        Args:
            query: Current raw user input.
            conversation_history: List of recent message dicts with role and content.
            memory: Active structured conversation memory state.
        """
        clean_query = query.strip()
        if not clean_query:
            return FollowUpResolution(original_query="", resolved_query="")

        # 1. Detect explicit topic-change intent
        for p in _TOPIC_CHANGE_PHRASES:
            if p.search(clean_query):
                return FollowUpResolution(
                    original_query=clean_query,
                    resolved_query=clean_query,
                    is_follow_up=False,
                    is_topic_change=True,
                    confidence="high",
                    resolution_method="topic_change_explicit",
                )

        if not conversation_history:
            return FollowUpResolution(
                original_query=clean_query,
                resolved_query=clean_query,
                is_follow_up=False,
                confidence="none",
                resolution_method="independent",
            )

        words = clean_query.split()
        has_pronoun = bool(_PRONOUNS_PATTERN.search(clean_query))
        has_ordinal = bool(_ORDINAL_STEP_PATTERN.search(clean_query))
        has_comparative = bool(_COMPARATIVE_PATTERN.search(clean_query))

        # 2. Reference to previous assistant explanation / steps
        if has_ordinal:
            resolution = self._resolve_ordinal_step(clean_query, conversation_history, memory)
            if resolution.is_follow_up:
                return resolution

        # 3. Comparative follow-up across tracked entities
        if has_comparative:
            resolution = self._resolve_comparative_or_entity(clean_query, conversation_history, memory)
            if resolution.is_follow_up:
                return resolution

        # 4. Detect implicit subject shift (disjoint technical topics)
        if not has_pronoun and not has_comparative and len(words) >= 4:
            if self._is_implicit_topic_shift(clean_query, conversation_history, memory):
                return FollowUpResolution(
                    original_query=clean_query,
                    resolved_query=clean_query,
                    is_follow_up=False,
                    is_topic_change=True,
                    confidence="high",
                    resolution_method="topic_change_implicit",
                )

        # 5. Pronoun and entity resolution
        if has_pronoun or len(words) <= 7:
            return self._resolve_pronoun_or_short_query(clean_query, conversation_history, memory)

        # Default: independent query
        return FollowUpResolution(
            original_query=clean_query,
            resolved_query=clean_query,
            is_follow_up=False,
            confidence="none",
            resolution_method="independent",
        )

    def _resolve_comparative_or_entity(
        self,
        query: str,
        conversation_history: Sequence[dict[str, str]],
        memory: ConversationMemory | None,
    ) -> FollowUpResolution:
        """Resolve comparative questions comparing multiple entities from memory."""
        active_entities = [e.name for e in memory.entities[-4:]] if memory and memory.entities else []
        turn_idx = len(conversation_history) - 1

        if len(active_entities) >= 2:
            entity_str = " vs ".join(active_entities[:3])
            resolved = f"{query} (Comparing: {entity_str})"
            return FollowUpResolution(
                original_query=query,
                resolved_query=resolved,
                is_follow_up=True,
                confidence="high",
                referenced_entities=active_entities[:3],
                referenced_turns=[turn_idx],
                resolution_method="entity_focus",
            )

        if active_entities:
            resolved = f"{query} (Context: {active_entities[-1]})"
            return FollowUpResolution(
                original_query=query,
                resolved_query=resolved,
                is_follow_up=True,
                confidence="medium",
                referenced_entities=[active_entities[-1]],
                referenced_turns=[turn_idx],
                resolution_method="entity_focus",
            )

        return FollowUpResolution(original_query=query, resolved_query=query)

    def _resolve_ordinal_step(
        self,
        query: str,
        conversation_history: Sequence[dict[str, str]],
        memory: ConversationMemory | None,
    ) -> FollowUpResolution:
        """Resolve references to numbered steps, items, or points from the previous assistant reply."""
        # Find the last assistant message
        last_assistant_msg: str | None = None
        turn_idx = len(conversation_history) - 1
        for idx in range(len(conversation_history) - 1, -1, -1):
            msg = conversation_history[idx]
            if msg.get("role") == "assistant":
                last_assistant_msg = msg.get("content", "")
                turn_idx = idx
                break

        if not last_assistant_msg:
            return FollowUpResolution(original_query=query, resolved_query=query)

        # Determine requested step number
        target_num = 1
        for word, val in _ORDINAL_MAP.items():
            if re.search(r"\b" + re.escape(word) + r"\b", query, re.IGNORECASE):
                target_num = val
                break

        # Parse numbered or bulleted lines in the assistant response
        lines = [line.strip() for line in last_assistant_msg.split("\n") if line.strip()]
        matched_step_text = ""
        current_step = 0

        for line in lines:
            # Check for "1.", "1)", "Step 1:", "- "
            m_num = re.match(r"^(?:(?:Step\s+)?(\d+)[\.:\)]|[-*•])\s*(.*)", line, re.IGNORECASE)
            if m_num:
                num_str = m_num.group(1)
                content = m_num.group(2) if m_num.lastindex and m_num.lastindex >= 2 else line
                if num_str and num_str.isdigit():
                    current_step = int(num_str)
                else:
                    current_step += 1

                if current_step == target_num:
                    matched_step_text = content.strip()
                    break

        # Fallback to topic context if specific numbered item not found
        topic = memory.current_topic if memory and memory.current_topic else ""
        if matched_step_text:
            enriched = f"{query} [Referring to step {target_num}: '{matched_step_text}' from previous answer on {topic}]"
            return FollowUpResolution(
                original_query=query,
                resolved_query=enriched,
                is_follow_up=True,
                confidence="high",
                referenced_turns=[turn_idx],
                resolution_method="ordinal_step",
                explanation_ref=matched_step_text,
            )

        if topic:
            enriched = f"{query} [Context: {topic}]"
            return FollowUpResolution(
                original_query=query,
                resolved_query=enriched,
                is_follow_up=True,
                confidence="medium",
                referenced_turns=[turn_idx],
                resolution_method="ordinal_step",
            )

        return FollowUpResolution(original_query=query, resolved_query=query)

    def _resolve_pronoun_or_short_query(
        self,
        query: str,
        conversation_history: Sequence[dict[str, str]],
        memory: ConversationMemory | None,
    ) -> FollowUpResolution:
        """Resolve pronouns using memory entities, recent questions, and rolling topics."""
        # Find the most recent user turn and assistant turn
        last_user_query = ""
        last_assistant_snippet = ""
        user_turn_idx = 0

        for idx in range(len(conversation_history) - 1, -1, -1):
            msg = conversation_history[idx]
            if msg.get("role") == "user" and not last_user_query:
                last_user_query = msg.get("content", "").strip()
                user_turn_idx = idx
            elif msg.get("role") == "assistant" and not last_assistant_snippet:
                last_assistant_snippet = msg.get("content", "").strip()[:100]

        # Candidate entities from structured memory
        active_entities = [e.name for e in memory.entities[-4:]] if memory and memory.entities else []
        topic = memory.current_topic if memory and memory.current_topic else ""

        # Check for multiple entities in comparison context
        # E.g.: "Compare CNNs and Transformers" -> "Which one is faster?"
        if len(active_entities) >= 2 and any(w in query.lower() for w in ("which one", "which of", "between them", "compare")):
            entity_str = " vs ".join(active_entities[:3])
            resolved = f"{query} (Comparing: {entity_str})"
            return FollowUpResolution(
                original_query=query,
                resolved_query=resolved,
                is_follow_up=True,
                confidence="high",
                referenced_entities=active_entities[:3],
                referenced_turns=[user_turn_idx],
                resolution_method="entity_focus",
            )

        # Single antecedent determination
        subject = ""
        if active_entities:
            subject = active_entities[-1]
        elif topic:
            subject = topic
        elif last_user_query:
            # Extract first noun phrase or subject
            subject = last_user_query.split("?")[0].strip()
            if len(subject) > 60:
                subject = subject[:60]

        if not subject:
            return FollowUpResolution(original_query=query, resolved_query=query)

        # Substitute pronoun or append context
        resolved = f"{query} (Context: {subject})"
        return FollowUpResolution(
            original_query=query,
            resolved_query=resolved,
            is_follow_up=True,
            confidence="high" if active_entities or topic else "medium",
            referenced_entities=[subject] if subject else [],
            referenced_turns=[user_turn_idx],
            resolution_method="pronoun",
        )

    def _is_implicit_topic_shift(
        self,
        query: str,
        conversation_history: Sequence[dict[str, str]],
        memory: ConversationMemory | None,
    ) -> bool:
        """Determine whether the new query introduces a completely disjoint subject."""
        query_terms = set(w.lower() for w in _extract_nouns_and_acronyms(query))
        if not query_terms:
            return False

        # Check overlap with current topic and remembered entities
        known_terms: set[str] = set()
        if memory:
            if memory.current_topic:
                known_terms.update(w.lower() for w in _extract_nouns_and_acronyms(memory.current_topic))
            for e in memory.entities:
                known_terms.update(w.lower() for w in _extract_nouns_and_acronyms(e.name))

        if not known_terms and conversation_history:
            # Check last 2 turns
            for msg in conversation_history[-2:]:
                known_terms.update(w.lower() for w in _extract_nouns_and_acronyms(msg.get("content", "")))

        if not known_terms:
            return False

        # If zero overlap between query terms and known conversation terms, it is a topic shift
        overlap = query_terms.intersection(known_terms)
        return len(overlap) == 0
