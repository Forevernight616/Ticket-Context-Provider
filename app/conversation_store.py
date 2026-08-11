"""
conversation_store.py — persistent conversation threads backed by SQLite.
"""

from __future__ import annotations
import sqlite3
import uuid
import threading
import time
from pathlib import Path

DISPLAY_LIMIT = 100  # messages loaded into the UI when reopening a thread
CONTEXT_LIMIT = 20  # messages fed back to the model on a new turn


class ConversationStore:
    def __init__(self, db_path: str = "conversations.db"):
        self._db_path = str(db_path)
        self._write_lock = threading.Lock()
        self._init_schema()

    # ---- connection helper -------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self):
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id          TEXT PRIMARY KEY,
                    user_id     TEXT NOT NULL,
                    title       TEXT NOT NULL,
                    ticket_id   TEXT,
                    created_at  REAL NOT NULL,
                    updated_at  REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conv_user
                    ON conversations(user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id  TEXT NOT NULL,
                    role             TEXT NOT NULL,
                    content          TEXT NOT NULL,
                    created_at       REAL NOT NULL,
                    FOREIGN KEY(conversation_id)
                        REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_msg_conv
                    ON messages(conversation_id, id);
                """)

    # ---- threads -----------------------------------------------------------
    def create_conversation(self, user_id: str, title: str = "New conversation") -> str:
        cid = str(uuid.uuid4())
        now = time.time()
        with self._write_lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO conversations (id, user_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (cid, user_id, title, now, now),
            )
        return cid

    def list_conversations(self, user_id: str) -> list[dict]:
        """All threads for a user, most recently updated first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations "
                "WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def rename_conversation(self, conversation_id: str, title: str):
        with self._write_lock, self._conn() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, time.time(), conversation_id),
            )

    def delete_conversation(self, conversation_id: str):
        with self._write_lock, self._conn() as conn:
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    def _conversation_exists(self, conversation_id: str, user_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
        return row is not None

    def set_ticket(self, conversation_id: str, ticket_id: str):
        with self._write_lock, self._conn() as conn:
            conn.execute(
                "UPDATE conversations SET ticket_id = ? WHERE id = ?",
                (ticket_id, conversation_id),
            )

    def get_ticket(self, conversation_id: str) -> str | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT ticket_id FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return row["ticket_id"] if row else None

    def count_ticket_threads(self, user_id: str, ticket_id: str) -> int:
        """How many of this user's threads are already tied to this ticket."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM conversations "
                "WHERE user_id = ? AND ticket_id = ?",
                (user_id, ticket_id),
            ).fetchone()
        return row["n"]

    # ---- messages ----------------------------------------------------------
    def add_message(self, conversation_id: str, role: str, content: str):
        now = time.time()
        with self._write_lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conversation_id, role, content, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

    def get_messages(
        self, conversation_id: str, limit: int = DISPLAY_LIMIT
    ) -> list[dict]:
        """Most recent `limit` messages for a thread, in chronological order.
        Used to repopulate the UI when a thread is opened."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        # fetched newest-first for the LIMIT; reverse to chronological.
        return [dict(r) for r in reversed(rows)]

    def get_context_messages(
        self, conversation_id: str, limit: int = CONTEXT_LIMIT
    ) -> list[dict]:
        """The last `limit` messages, capped tighter, for feeding the model.
        Returns [{'role','content'}] ready to convert to LangChain messages."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages "
                "WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    # ---- convenience: get-or-create the user's active thread ---------------
    def ensure_conversation(self, user_id: str, conversation_id: str | None) -> str:
        """Return a valid conversation_id for this user. If the given id is
        missing/invalid, fall back to the user's most recent thread, or
        create a fresh one."""
        if conversation_id and self._conversation_exists(conversation_id, user_id):
            return conversation_id
        existing = self.list_conversations(user_id)
        if existing:
            return existing[0]["id"]
        return self.create_conversation(user_id)
