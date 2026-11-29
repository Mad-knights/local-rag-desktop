"""Data structures and representations for conversation memory, entities, and provenance."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_utc_str() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass(slots=True)
class EntityRecord:
    """An entity, subject, or concept tracked across conversation turns."""

    name: str
    category: str = "concept"  # concept, technology, algorithm, person, book
    first_turn: int = 0
    last_turn: int = 0
    mention_count: int = 1
    attributes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityRecord:
        return cls(
            name=str(data.get("name", "")),
            category=str(data.get("category", "concept")),
            first_turn=int(data.get("first_turn", 0)),
            last_turn=int(data.get("last_turn", 0)),
            mention_count=int(data.get("mention_count", 1)),
            attributes=dict(data.get("attributes", {})),
        )


@dataclass(slots=True)
class SourceProvenanceRecord:
    """Historical record of an authoritative book passage retrieved in earlier conversation turns."""

    chunk_id: int
    book_id: int
    book_title: str
    start_page: int
    end_page: int
    topic: str
    turn_index: int
    snippet: str = ""

    @property
    def label(self) -> str:
        if self.start_page == self.end_page:
            return f"[{self.book_title}, Page {self.start_page}]"
        return f"[{self.book_title}, Pages {self.start_page}–{self.end_page}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceProvenanceRecord:
        return cls(
            chunk_id=int(data.get("chunk_id", 0)),
            book_id=int(data.get("book_id", 0)),
            book_title=str(data.get("book_title", "")),
            start_page=int(data.get("start_page", 1)),
            end_page=int(data.get("end_page", 1)),
            topic=str(data.get("topic", "")),
            turn_index=int(data.get("turn_index", 0)),
            snippet=str(data.get("snippet", "")),
        )


@dataclass(slots=True)
class ConversationMemory:
    """Structured memory state for a single persistent conversation."""

    conversation_id: int
    current_topic: str = ""
    previous_topic: str = ""
    rolling_summary: str = ""
    entities: list[EntityRecord] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    source_provenance: list[SourceProvenanceRecord] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    turn_count: int = 0
    updated_at: str = field(default_factory=_now_utc_str)

    def get_entity(self, name: str) -> EntityRecord | None:
        """Find an entity case-insensitively."""
        name_lower = name.strip().lower()
        for e in self.entities:
            if e.name.lower() == name_lower:
                return e
        return None

    def add_or_update_entity(self, name: str, category: str = "concept", turn: int = 0) -> EntityRecord:
        """Add a new entity or increment its mention count."""
        clean = name.strip()
        existing = self.get_entity(clean)
        if existing:
            existing.last_turn = turn
            existing.mention_count += 1
            return existing
        new_ent = EntityRecord(name=clean, category=category, first_turn=turn, last_turn=turn, mention_count=1)
        self.entities.append(new_ent)
        return new_ent

    def to_db_row(self) -> tuple[int, str, str, str, str, str, str, str, int, str]:
        """Convert into SQLite row tuple."""
        return (
            self.conversation_id,
            self.current_topic,
            self.previous_topic,
            self.rolling_summary,
            json.dumps([e.to_dict() for e in self.entities]),
            json.dumps(self.topics),
            json.dumps([s.to_dict() for s in self.source_provenance]),
            json.dumps(self.unresolved_questions),
            self.turn_count,
            self.updated_at,
        )

    @classmethod
    def from_db_row(cls, row: dict[str, Any] | Any) -> ConversationMemory:
        """Parse SQLite database row into ConversationMemory object."""
        try:
            entities_data = json.loads(row["entities_json"]) if row["entities_json"] else []
            entities = [EntityRecord.from_dict(d) for d in entities_data]
        except Exception:
            entities = []

        try:
            topics = json.loads(row["topics_json"]) if row["topics_json"] else []
        except Exception:
            topics = []

        try:
            sources_data = json.loads(row["source_provenance_json"]) if row["source_provenance_json"] else []
            sources = [SourceProvenanceRecord.from_dict(d) for d in sources_data]
        except Exception:
            sources = []

        try:
            unresolved = json.loads(row["unresolved_json"]) if row["unresolved_json"] else []
        except Exception:
            unresolved = []

        return cls(
            conversation_id=int(row["conversation_id"]),
            current_topic=str(row["current_topic"] or ""),
            previous_topic=str(row["previous_topic"] or ""),
            rolling_summary=str(row["rolling_summary"] or ""),
            entities=entities,
            topics=topics,
            source_provenance=sources,
            unresolved_questions=unresolved,
            turn_count=int(row["turn_count"] or 0),
            updated_at=str(row["updated_at"] or _now_utc_str()),
        )
