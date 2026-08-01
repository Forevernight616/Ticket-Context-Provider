"""
data_sources.py — the abstraction layer between the agent and its data.

The agent (ticket_agent.py) never touches JSON files, Chroma collections,
or API clients directly. It calls methods on a DataSource instance, and
this module decides where the data actually comes from.

Usage:
    from data_sources import get_data_source
    ds = get_data_source()
    ticket = ds.get_ticket("TICKET-1001")
    results = ds.search_code("rebuild_auth")
"""

from __future__ import annotations
import json
from abc import ABC, abstractmethod
from pathlib import Path
import os
import chromadb
import re
from chromadb.utils import embedding_functions

from config import DATA_DIR, USE_ADO, ADO_ORG, ADO_PROJECT, ADO_PAT
from ado_source import ADOClient


# ---------- Interface ----------
class DataSource(ABC):
    """Base interface that every data backend must satisfy."""

    # -- Users --
    @abstractmethod
    def get_user(self, user_id: str) -> dict | None:
        """Return {"id", "name", "role", "note"} or None."""

    @abstractmethod
    def list_users(self) -> list[dict]:
        """Return all users."""

    # -- Tickets --
    @abstractmethod
    def get_ticket(self, ticket_id: str) -> dict | None:
        """Return {"id", "title", "body", "assigned_to", "reporter", "status"}
        or None if not found."""

    # -- Code search --
    @abstractmethod
    def search_code(self, query: str, n_results: int = 4) -> list[dict]:
        """Semantic search over the codebase.
        Returns list of {"id", "file", "symbol", "text"}."""

    # -- Knowledge / history search --
    @abstractmethod
    def search_knowledge(self, query: str, n_results: int = 4) -> list[dict]:
        """Semantic search over project history, wiki pages, or docs.
        Returns list of {"id", "type", "status", "date", "title", "body",
        and optional "resolved_by", "closes", "parent"}."""

    # -- Investigations (read + write) --
    @abstractmethod
    def get_investigation(self, ticket_id: str) -> dict | None:
        """Return the most recent investigation brief for a ticket, or None."""

    @abstractmethod
    def save_investigation(self, ticket_id: str, user_id: str, brief: str) -> str:
        """Persist an investigation brief. Returns a confirmation message."""


# ---------- JSON + Chroma implementation ----------
class JsonDataSource(DataSource):
    """Reads users/tickets/history from JSON files, indexes code+history
    into persistent Chroma for semantic search. Uses skip-if-already-indexed
    so restarts don't re-embed everything."""

    def __init__(self, data_dir: Path):
        self._data_dir = data_dir

        # -- Load flat files --
        with open(data_dir / "users.json") as f:
            users = json.load(f)
            self._users = {u["id"]: u for u in users}

        with open(data_dir / "tickets.json") as f:
            tickets = json.load(f)
            self._tickets = {t["id"]: t for t in tickets}

        with open(data_dir / "code_chunks.json") as f:
            self._code_chunks = json.load(f)

        with open(data_dir / "real_history.json") as f:
            history = json.load(f)
            self._history = history
            self._history_by_id = {h["id"]: h for h in history}

        self._investigations_path = data_dir / "investigations.json"
        if not self._investigations_path.exists():
            self._investigations_path.write_text("[]")
        self._investigations: list[dict] = json.loads(
            self._investigations_path.read_text()
        )

        # -- Build / load Chroma indexes --
        print("Initializing vector store...")
        chroma = chromadb.PersistentClient(path="./chroma_db")
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        self._code_col = chroma.get_or_create_collection(
            name="code_chunks",
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        if self._code_col.count() == 0:
            print("Indexing code chunks...")
            self._code_col.upsert(
                ids=[c["id"] for c in self._code_chunks],
                documents=[
                    f"{c['file']} :: {c['symbol']}\n\n{c['text']}"
                    for c in self._code_chunks
                ],
            )
        else:
            print(f"Loaded {self._code_col.count()} indexed code chunks.")

        self._history_col = chroma.get_or_create_collection(
            name="project_history",
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        if self._history_col.count() == 0:
            print("Indexing project history...")
            self._history_col.upsert(
                ids=[h["id"] for h in self._history],
                documents=[f"{h['title']}\n\n{h['body']}" for h in self._history],
            )
        else:
            print(f"Loaded {self._history_col.count()} project history items.")

        print(
            f"  indexed {len(self._code_chunks)} code chunks, "
            f"{len(self._history)} history items."
        )

    # -- Users --
    def get_user(self, user_id: str) -> dict | None:
        return self._users.get(user_id)

    def list_users(self) -> list[dict]:
        return list(self._users.values())

    # -- Tickets --
    def get_ticket(self, ticket_id: str) -> dict | None:
        return self._tickets.get(ticket_id)

    # -- Code search --
    def search_code(self, query: str, n_results: int = 4) -> list[dict]:
        results = self._code_col.query(query_texts=[query], n_results=n_results)
        docs = results["documents"][0]
        ids = results["ids"][0]
        out = []
        for chunk_id, doc in zip(ids, docs):
            parts = chunk_id.split(":")
            out.append(
                {
                    "id": chunk_id,
                    "file": parts[0] if parts else "",
                    "symbol": parts[1] if len(parts) > 1 else "",
                    "text": doc,
                }
            )
        return out

    # -- Knowledge / history search --
    def search_knowledge(self, query: str, n_results: int = 4) -> list[dict]:
        results = self._history_col.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "distances"],
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        out = []
        for hid, dist in zip(ids, distances):
            # Cosine distance > 0.5 means very weak match — skip it
            if dist > 0.5:
                continue
            h = self._history_by_id.get(hid)
            if h:
                out.append(dict(h))
        return out

    # -- Investigations --
    def get_investigation(self, ticket_id: str) -> dict | None:
        matches = [r for r in self._investigations if r["ticket_id"] == ticket_id]
        return matches[-1] if matches else None

    def save_investigation(self, ticket_id: str, user_id: str, brief: str) -> str:
        record = {
            "ticket_id": ticket_id,
            "posted_by": user_id,
            "brief": brief,
        }
        self._investigations.append(record)
        self._investigations_path.write_text(json.dumps(self._investigations, indent=2))
        return f"Investigation brief saved on {ticket_id}."


# ---------- Factory ----------
def get_data_source() -> DataSource:
    """Build the data source based on config.

    USE_ADO=false (default):
        Everything comes from local JSON + Chroma.

    USE_ADO=true:
        Tickets come from Azure DevOps.
        Code search and history search still come from local Chroma.
    """

    local = JsonDataSource(DATA_DIR)

    if not USE_ADO:
        return local

    # ADO mode: wrap the local source so get_ticket() hits ADO
    # but everything else stays local

    ado = ADOClient(ADO_ORG, ADO_PROJECT, ADO_PAT)
    return ADODataSource(local, ado)


class ADODataSource(DataSource):
    """Thin wrapper: tickets from ADO, everything else from local."""

    def __init__(self, local: JsonDataSource, ado):
        self._local = local
        self._ado = ado

    def get_ticket(self, ticket_id: str) -> dict | None:
        # Try ADO first, fall back to local (so golden set tickets still work
        m = re.search(r"\d+", str(ticket_id or ""))
        if m:
            result = self._ado.get_work_item(m.group(0))
            if result:
                # Map ADO display name to local user ID
                result["assigned_to"] = self._match_user(result["assigned_to"])
                return result
        return self._local.get_ticket(ticket_id)

    def _match_user(self, ado_display_name: str) -> str:
        """Match an ADO display name to a users.json ID."""
        for user in self._local.list_users():
            if ado_display_name and user["name"].lower() in ado_display_name.lower():
                return user["id"]
        return "U001"

    # Everything else goes straight to local
    def get_user(self, user_id):
        return self._local.get_user(user_id)

    def list_users(self):
        return self._local.list_users()

    def search_code(self, query, n_results=4):
        return self._local.search_code(query, n_results)

    def search_knowledge(self, query, n_results=4):
        return self._local.search_knowledge(query, n_results)

    def get_investigation(self, tid):
        return self._local.get_investigation(tid)

    def save_investigation(self, tid, uid, b):
        return self._local.save_investigation(tid, uid, b)
