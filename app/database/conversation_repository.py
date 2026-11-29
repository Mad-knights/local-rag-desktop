"""SQLite repository for local conversation threads, messages, and citation persistence."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.database.connection import open_connection
from app.memory.models import ConversationMemory
from app.rag.citation_manager import Citation

_DDL = """
CREATE TABLE IF NOT EXISTS conversations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    title          TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,
    updated_at     TEXT    NOT NULL,
    selected_model TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT    NOT NULL,
    content         TEXT    NOT NULL,
    created_at      TEXT    NOT NULL,
    metadata_json   TEXT
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_id 
    ON conversation_messages(conversation_id);

CREATE TABLE IF NOT EXISTS conversation_memory (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id        INTEGER NOT NULL UNIQUE REFERENCES conversations(id) ON DELETE CASCADE,
    current_topic          TEXT    NOT NULL DEFAULT '',
    previous_topic         TEXT    NOT NULL DEFAULT '',
    rolling_summary        TEXT    NOT NULL DEFAULT '',
    entities_json          TEXT    NOT NULL DEFAULT '[]',
    topics_json            TEXT    NOT NULL DEFAULT '[]',
    source_provenance_json TEXT    NOT NULL DEFAULT '[]',
    unresolved_json        TEXT    NOT NULL DEFAULT '[]',
    turn_count             INTEGER NOT NULL DEFAULT 0,
    updated_at             TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conv_memory_cid 
    ON conversation_memory(conversation_id);
"""


def _now_utc_str() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass(slots=True)
class MessageRecord:
    """Represents a single message turn in a conversation."""

    id: int | None
    conversation_id: int
    role: str
    content: str
    created_at: str = field(default_factory=_now_utc_str)
    metadata_json: str | None = None

    @property
    def citations(self) -> list[Citation]:
        if not self.metadata_json:
            return []
        try:
            data = json.loads(self.metadata_json)
            raw_cites = data.get("citations", [])
            return [Citation.from_dict(c) for c in raw_cites]
        except Exception:
            return []


@dataclass(slots=True)
class ConversationRecord:
    """Represents a persistent conversation thread."""

    id: int | None
    title: str
    selected_model: str
    created_at: str = field(default_factory=_now_utc_str)
    updated_at: str = field(default_factory=_now_utc_str)
    message_count: int = 0


class ConversationRepository:
    """Provides thread-safe SQLite CRUD operations for conversations and their message histories."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn = open_connection(db_path)
        self._conn.executescript(_DDL)
        self._ensure_memory_table()
        self._conn.commit()

    def _ensure_memory_table(self) -> None:
        """Ensure conversation_memory table exists when opening existing database files."""
        exists = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'conversation_memory'"
        ).fetchone()
        if not exists:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversation_memory (
                    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id        INTEGER NOT NULL UNIQUE REFERENCES conversations(id) ON DELETE CASCADE,
                    current_topic          TEXT    NOT NULL DEFAULT '',
                    previous_topic         TEXT    NOT NULL DEFAULT '',
                    rolling_summary        TEXT    NOT NULL DEFAULT '',
                    entities_json          TEXT    NOT NULL DEFAULT '[]',
                    topics_json            TEXT    NOT NULL DEFAULT '[]',
                    source_provenance_json TEXT    NOT NULL DEFAULT '[]',
                    unresolved_json        TEXT    NOT NULL DEFAULT '[]',
                    turn_count             INTEGER NOT NULL DEFAULT 0,
                    updated_at             TEXT    NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conv_memory_cid 
                    ON conversation_memory(conversation_id);
            """)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def create_conversation(self, title: str, model_name: str) -> ConversationRecord:
        """Create a new conversation record and return it."""
        now = _now_utc_str()
        cursor = self._conn.execute(
            """
            INSERT INTO conversations (title, created_at, updated_at, selected_model)
            VALUES (?, ?, ?, ?)
            """,
            (title, now, now, model_name),
        )
        self._conn.commit()
        return ConversationRecord(
            id=cursor.lastrowid,
            title=title,
            selected_model=model_name,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def list_conversations(self) -> list[ConversationRecord]:
        """Return all conversations ordered by last update (most recent first)."""
        rows = self._conn.execute(
            """
            SELECT c.*, COUNT(m.id) as message_count
              FROM conversations c
              LEFT JOIN conversation_messages m ON c.id = m.conversation_id
             GROUP BY c.id
             ORDER BY c.updated_at DESC
            """
        ).fetchall()

        return [
            ConversationRecord(
                id=r["id"],
                title=r["title"],
                selected_model=r["selected_model"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                message_count=r["message_count"],
            )
            for r in rows
        ]

    def get_conversation(self, conversation_id: int) -> ConversationRecord | None:
        """Fetch a conversation by primary key."""
        row = self._conn.execute(
            """
            SELECT c.*, COUNT(m.id) as message_count
              FROM conversations c
              LEFT JOIN conversation_messages m ON c.id = m.conversation_id
             WHERE c.id = ?
             GROUP BY c.id
            """,
            (conversation_id,),
        ).fetchone()

        if not row:
            return None

        return ConversationRecord(
            id=row["id"],
            title=row["title"],
            selected_model=row["selected_model"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=row["message_count"],
        )

    def delete_conversation(self, conversation_id: int) -> bool:
        """Delete a conversation and its messages via cascade delete."""
        cursor = self._conn.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def update_conversation_title(self, conversation_id: int, new_title: str) -> None:
        """Update conversation title."""
        now = _now_utc_str()
        self._conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (new_title, now, conversation_id),
        )
        self._conn.commit()

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        citations: list[Citation] | None = None,
    ) -> MessageRecord:
        """Append a message turn to the conversation and update conversation timestamp."""
        now = _now_utc_str()
        meta_json = None
        if citations:
            meta_json = json.dumps({"citations": [c.to_dict() for c in citations]})

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO conversation_messages (conversation_id, role, content, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, now, meta_json),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

        return MessageRecord(
            id=cursor.lastrowid,
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=now,
            metadata_json=meta_json,
        )

    def get_messages(self, conversation_id: int) -> list[MessageRecord]:
        """Fetch all messages in chronological order for a conversation."""
        rows = self._conn.execute(
            """
            SELECT * FROM conversation_messages
             WHERE conversation_id = ?
             ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()

        return [
            MessageRecord(
                id=r["id"],
                conversation_id=r["conversation_id"],
                role=r["role"],
                content=r["content"],
                created_at=r["created_at"],
                metadata_json=r["metadata_json"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Conversation memory queries & mutations (Phase 9)
    # ------------------------------------------------------------------

    def get_conversation_memory(self, conversation_id: int) -> ConversationMemory | None:
        """Fetch the persistent structured memory state for a conversation."""
        row = self._conn.execute(
            "SELECT * FROM conversation_memory WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if not row:
            return None
        return ConversationMemory.from_db_row(row)

    def save_conversation_memory(self, memory: ConversationMemory) -> None:
        """Persist or update conversation memory atomically."""
        now = _now_utc_str()
        memory.updated_at = now
        row_tuple = memory.to_db_row()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO conversation_memory (
                    conversation_id, current_topic, previous_topic, rolling_summary,
                    entities_json, topics_json, source_provenance_json, unresolved_json,
                    turn_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    current_topic = excluded.current_topic,
                    previous_topic = excluded.previous_topic,
                    rolling_summary = excluded.rolling_summary,
                    entities_json = excluded.entities_json,
                    topics_json = excluded.topics_json,
                    source_provenance_json = excluded.source_provenance_json,
                    unresolved_json = excluded.unresolved_json,
                    turn_count = excluded.turn_count,
                    updated_at = excluded.updated_at
                """,
                row_tuple,
            )

    def clear_conversation_memory(self, conversation_id: int) -> bool:
        """Clear memory for a conversation without deleting the message history."""
        with self._conn:
            cursor = self._conn.execute(
                "DELETE FROM conversation_memory WHERE conversation_id = ?",
                (conversation_id,),
            )
            return cursor.rowcount > 0
