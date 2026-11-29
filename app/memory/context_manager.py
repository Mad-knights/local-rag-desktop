"""Conversation context manager maintaining structured memory, entity tracking, and rolling summaries."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.database.conversation_repository import ConversationRepository, MessageRecord
    from app.rag.citation_manager import Citation

from app.memory.follow_up_resolver import AdvancedFollowUpResolver, FollowUpResolution
from app.memory.models import ConversationMemory, EntityRecord, SourceProvenanceRecord


_ENTITY_EXTRACTION_REGEX = re.compile(
    r"\b([A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)*|[A-Z]{2,}(?:-[A-Za-z0-9]+)*)\b"
)

_COMMON_TERMS: frozenset[str] = frozenset({
    "What", "How", "Why", "When", "Where", "Explain", "Describe", "Tell", "Summarize",
    "Compare", "Please", "Can", "Could", "Would", "Yes", "No", "True", "False",
    "Book", "Page", "Pages", "Chapter", "Assistant", "User", "AI",
    "It", "They", "This", "That", "These", "Those", "Which", "We", "You", "Step", "Steps",
})


class ConversationContextManager:
    """Manages persistent conversation memory, rolling summaries, entity tracking, and follow-up query resolution."""

    def __init__(
        self,
        conversation_repo: ConversationRepository,
        resolver: AdvancedFollowUpResolver | None = None,
    ) -> None:
        self.conversation_repo = conversation_repo
        self.resolver = resolver or AdvancedFollowUpResolver()

    def get_or_create_memory(self, conversation_id: int) -> ConversationMemory:
        """Fetch persistent conversation memory or initialize an empty state."""
        mem = self.conversation_repo.get_conversation_memory(conversation_id)
        if not isinstance(mem, ConversationMemory):
            mem = ConversationMemory(conversation_id=conversation_id)
            self.conversation_repo.save_conversation_memory(mem)
        return mem

    def resolve_query(
        self,
        query: str,
        conversation_id: int,
        conversation_history: Sequence[dict[str, str]] | None = None,
    ) -> FollowUpResolution:
        """Analyze query continuity, resolve pronouns, and identify topic shifts using conversation memory."""
        memory = self.get_or_create_memory(conversation_id)
        return self.resolver.resolve(
            query=query,
            conversation_history=conversation_history,
            memory=memory,
        )

    def update_after_turn(
        self,
        conversation_id: int,
        user_query: str,
        assistant_response: str,
        citations: Sequence[Citation] | None = None,
    ) -> ConversationMemory:
        """Update conversation memory with newly completed exchange and persist to SQLite."""
        memory = self.get_or_create_memory(conversation_id)
        memory.turn_count += 1
        turn = memory.turn_count

        # 1. Extract and update entities
        detected_entities = self._extract_entities(user_query) + self._extract_entities(assistant_response)
        for ent_name in detected_entities:
            memory.add_or_update_entity(ent_name, turn=turn)

        # 2. Topic continuity & shift detection
        main_subject = self._determine_topic(user_query, detected_entities)
        if not memory.current_topic:
            memory.current_topic = main_subject
            if main_subject and main_subject not in memory.topics:
                memory.topics.append(main_subject)
        elif main_subject and main_subject.lower() != memory.current_topic.lower():
            # Check if this represents a genuine topic shift
            query_resolution = self.resolver.resolve(user_query, memory=memory)
            if query_resolution.is_topic_change or (detected_entities and not any(e.lower() in memory.current_topic.lower() for e in detected_entities)):
                memory.previous_topic = memory.current_topic
                memory.current_topic = main_subject
                if main_subject not in memory.topics:
                    memory.topics.append(main_subject)

        # 3. Track source provenance from citations
        if citations:
            for cit in citations:
                p_str = f"Page {cit.start_page}" if cit.start_page == cit.end_page else f"Pages {cit.start_page}–{cit.end_page}"
                rec = SourceProvenanceRecord(
                    chunk_id=cit.chunk_id,
                    book_id=cit.book_id,
                    book_title=cit.book_title,
                    start_page=cit.start_page,
                    end_page=cit.end_page,
                    topic=memory.current_topic,
                    turn_index=turn,
                    snippet=cit.label,
                )
                # Deduplicate by chunk_id
                if not any(s.chunk_id == cit.chunk_id for s in memory.source_provenance):
                    memory.source_provenance.append(rec)

        # 4. Synthesize rolling summary
        memory.rolling_summary = self._synthesize_rolling_summary(memory)

        # 5. Persist to SQLite
        self.conversation_repo.save_conversation_memory(memory)
        return memory

    def clear_memory(self, conversation_id: int) -> bool:
        """Clear memory for a conversation without deleting message history."""
        return self.conversation_repo.clear_conversation_memory(conversation_id)

    def rebuild_summary(self, conversation_id: int) -> ConversationMemory:
        """Reconstruct memory and rolling summary from stored conversation messages."""
        self.clear_memory(conversation_id)
        memory = ConversationMemory(conversation_id=conversation_id)

        messages = self.conversation_repo.get_messages(conversation_id)
        # Pair up user and assistant messages
        user_msg: str | None = None
        turn = 0

        for msg in messages:
            if msg.role == "user":
                user_msg = msg.content
            elif msg.role == "assistant" and user_msg:
                turn += 1
                citations = msg.citations
                detected = self._extract_entities(user_msg) + self._extract_entities(msg.content)
                for e in detected:
                    memory.add_or_update_entity(e, turn=turn)

                subject = self._determine_topic(user_msg, detected)
                if not memory.current_topic:
                    memory.current_topic = subject
                elif subject and subject.lower() != memory.current_topic.lower():
                    memory.previous_topic = memory.current_topic
                    memory.current_topic = subject
                if subject and subject not in memory.topics:
                    memory.topics.append(subject)

                if citations:
                    for cit in citations:
                        rec = SourceProvenanceRecord(
                            chunk_id=cit.chunk_id,
                            book_id=cit.book_id,
                            book_title=cit.book_title,
                            start_page=cit.start_page,
                            end_page=cit.end_page,
                            topic=memory.current_topic,
                            turn_index=turn,
                            snippet=cit.label,
                        )
                        if not any(s.chunk_id == cit.chunk_id for s in memory.source_provenance):
                            memory.source_provenance.append(rec)

                user_msg = None

        memory.turn_count = turn
        memory.rolling_summary = self._synthesize_rolling_summary(memory)
        self.conversation_repo.save_conversation_memory(memory)
        return memory

    def _extract_entities(self, text: str) -> list[str]:
        """Extract candidate technical entities and concepts from text."""
        entities: list[str] = []

        def add_entity(e: str) -> None:
            clean = e.strip(".,;:?!'\"()[]{}")
            if clean and clean not in _COMMON_TERMS and len(clean) > 1 and clean not in entities:
                entities.append(clean)

        # 1. Acronyms (e.g. CNN, CNNs, LLM, LLMs, FAISS, PDF, WAL, ACID, SQL)
        for m in re.finditer(r"\b([A-Z]{2,})(s)?\b", text):
            base = m.group(1)
            add_entity(base)

        # 2. Mixed-case / CamelCase identifiers (e.g. SQLite, PyMuPDF, PySide6, ChromaDB)
        for m in re.finditer(r"\b([A-Z][a-z0-9]+[A-Z][a-zA-Z0-9]*)\b", text):
            add_entity(m.group(1))

        # 3. Capitalized noun phrases (e.g. "Convolutional Neural Networks", "SQLite Transactions", "Decision Trees")
        for m in re.finditer(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b", text):
            phrase = m.group(0)
            words = phrase.split()
            filtered = [w for w in words if w not in _COMMON_TERMS]
            if filtered:
                clean_phrase = " ".join(filtered)
                if clean_phrase not in _COMMON_TERMS and len(clean_phrase) > 1:
                    add_entity(clean_phrase)
                    if len(filtered) > 1:
                        for w in filtered:
                            if len(w) > 2:
                                add_entity(w)

        return entities

    def _determine_topic(self, query: str, entities: list[str]) -> str:
        """Extract primary topic descriptor from query."""
        if entities:
            return entities[0]
        # Fallback to query title phrase
        clean = query.split("?")[0].strip()
        words = clean.split()
        if len(words) > 6:
            clean = " ".join(words[:6])
        return clean

    def _synthesize_rolling_summary(self, memory: ConversationMemory) -> str:
        """Produce a structured, concise rolling summary of the conversation."""
        lines: list[str] = []
        if memory.current_topic:
            lines.append(f"Current Discussion Focus: {memory.current_topic}")
        if memory.previous_topic and memory.previous_topic != memory.current_topic:
            lines.append(f"Previously Discussed: {memory.previous_topic}")

        # Top entities mentioned
        if memory.entities:
            top_entities = sorted(memory.entities, key=lambda e: e.mention_count, reverse=True)[:5]
            ent_names = [e.name for e in top_entities]
            lines.append(f"Key Concepts & Entities: {', '.join(ent_names)}")

        # Source references
        if memory.source_provenance:
            recent_sources = memory.source_provenance[-3:]
            source_labels = [s.label for s in recent_sources]
            lines.append(f"Referenced Book Sources: {', '.join(source_labels)}")

        return "\n".join(lines)
