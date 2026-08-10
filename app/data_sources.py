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
        """Semantic search over the codebase. Returns list of
        {"id", "file", "symbol", "kind", "start_line", "end_line",
        "references", "bases", "parent_class", "text"}."""

    @abstractmethod
    def expand_symbol(self, name: str, file: str | None = None) -> dict:
        """Return {"status", ...} call-graph info for a symbol. See
        JsonDataSource.expand_symbol for the contract."""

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

        # Loading in metadata
        self._code_by_id = {c["id"]: c for c in self._code_chunks}
        # --- call-graph indexes (in-memory, no Chroma) ---
        # symbol name -> list of chunks defining that symbol (bare + qualified)
        self._chunks_by_symbol: dict[str, list[dict]] = {}
        for c in self._code_chunks:
            sym = c["symbol"]
            self._chunks_by_symbol.setdefault(sym, []).append(c)
            # also index the bare method name so "send" finds "HTTPAdapter.send"
            if "." in sym:
                bare = sym.rsplit(".", 1)[1]
                self._chunks_by_symbol.setdefault(bare, []).append(c)

        # reverse edges: symbol name -> chunks whose `references` mention it.
        # This is the "who calls X" index that item 1 could not answer.
        self._callers_of: dict[str, list[dict]] = {}
        for c in self._code_chunks:
            for ref in c.get("references", []):
                self._callers_of.setdefault(ref, []).append(c)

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

        # Rebuild if the chunk set changed (e.g. re-ran build_code_chunks.py).
        # count()==0 alone never picks up added/removed chunks.
        if self._code_col.count() != len(self._code_chunks):
            print("Indexing code chunks (chunk set changed, rebuilding)...")
            existing = self._code_col.get()["ids"]
            if existing:
                self._code_col.delete(ids=existing)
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

        history_docs = [f"{h['title']}\n\n{h['body']}" for h in self._history]
        history_ids = [h["id"] for h in self._history]

        self._history_ticket_lookup = {}
        ticket_docs, ticket_ids = [], []
        for t in self._tickets.values():
            hid = f"hist-{t['id']}"  # e.g. hist-TICKET-1
            ticket_docs.append(f"{t['title']}\n\n{t.get('body', '')}")
            ticket_ids.append(hid)
            self._history_ticket_lookup[hid] = t

        combined_ids = history_ids + ticket_ids
        combined_docs = history_docs + ticket_docs

        # Size-based rebuild (NOT == 0), so adding tickets/history re-indexes.
        if self._history_col.count() != len(combined_ids):
            print(
                f"Indexing project history ({len(history_ids)} history + "
                f"{len(ticket_ids)} tickets)..."
            )
            existing = self._history_col.get()["ids"]
            if existing:
                self._history_col.delete(ids=existing)
            self._history_col.upsert(ids=combined_ids, documents=combined_docs)
        else:
            print(f"Loaded {self._history_col.count()} history+ticket items.")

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
        """Semantic search over the codebase. Chroma returns matching IDs +
        distances; we join IDs back to the full structured chunk and attach
        the cosine distance so callers can judge match quality."""
        results = self._code_col.query(
            query_texts=[query],
            n_results=n_results,
            include=["distances"],
        )
        ids = results["ids"][0]
        dists = results["distances"][0]
        out = []
        for chunk_id, dist in zip(ids, dists):
            chunk = self._code_by_id.get(chunk_id)
            if chunk is None:
                continue
            out.append(
                {
                    "id": chunk["id"],
                    "file": chunk["file"],
                    "symbol": chunk["symbol"],
                    "kind": chunk.get("kind", ""),
                    "start_line": chunk.get("start_line"),
                    "end_line": chunk.get("end_line"),
                    "references": chunk.get("references", []),
                    "bases": chunk.get("bases", []),
                    "parent_class": chunk.get("parent_class"),
                    "distance": dist,
                    "text": chunk["text"],
                }
            )
        return out

    def _compact(self, c: dict) -> dict:
        """One-line descriptor of a chunk: enough to locate and understand
        it without shipping the whole body."""
        return {
            "id": c["id"],
            "file": c["file"],
            "symbol": c["symbol"],
            "kind": c.get("kind", ""),
            "start_line": c.get("start_line"),
            "end_line": c.get("end_line"),
        }

    def expand_symbol(self, name: str, file: str | None = None) -> dict:
        """Return the local call graph for a symbol: what it calls (callees)
        and what calls it (callers), as compact descriptors.

        Resolution (Option 3):
        - exact/bare name match, optionally narrowed by `file`
        - if 0 matches  -> {"status": "not_found"}
        - if >1 matches and no disambiguation -> {"status": "ambiguous",
            "candidates": [...]}, agent re-calls with a qualified name/file
        - if exactly 1 -> {"status": "ok", "symbol": ..., "callees":[...],
            "callers":[...]}
        """
        matches = self._chunks_by_symbol.get(name, [])
        if file:
            matches = [c for c in matches if c["file"] == file]
        # de-dupe (bare + qualified can point at the same chunk)
        seen, uniq = set(), []
        for c in matches:
            if c["id"] not in seen:
                seen.add(c["id"])
                uniq.append(c)
        matches = uniq

        if not matches:
            return {"status": "not_found", "name": name}
        if len(matches) > 1:
            return {
                "status": "ambiguous",
                "name": name,
                "candidates": [self._compact(c) for c in matches],
            }

        target = matches[0]

        # Callees: names this chunk references that resolve to a known chunk.
        callees = []
        for ref in target.get("references", []):
            for c in self._chunks_by_symbol.get(ref, []):
                callees.append(self._compact(c))
        # de-dupe callees
        seen, uniq = set(), []
        for c in callees:
            if c["id"] not in seen:
                seen.add(c["id"])
                uniq.append(c)
        callees = uniq

        # Callers: chunks whose references include this symbol (bare or qualified).
        bare = target["symbol"].rsplit(".", 1)[-1]
        callers = []
        for key in {target["symbol"], bare}:
            for c in self._callers_of.get(key, []):
                if c["id"] != target["id"]:
                    callers.append(self._compact(c))
        seen, uniq = set(), []
        for c in callers:
            if c["id"] not in seen:
                seen.add(c["id"])
                uniq.append(c)
        callers = uniq

        return {
            "status": "ok",
            "symbol": target["symbol"],
            "file": target["file"],
            "kind": target.get("kind", ""),
            "start_line": target.get("start_line"),
            "end_line": target.get("end_line"),
            "callees": callees,
            "callers": callers,
        }

    # -- Knowledge / history search --
    def search_knowledge(
        self, query: str, n_results: int = 4, exclude_ticket_id: str | None = None
    ) -> list[dict]:
        results = self._history_col.query(
            query_texts=[query],
            n_results=n_results
            + 1,  # fetch one extra in case ADO ticket exists in tickets.json
            include=["documents", "distances"],
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        exclude_key = f"hist-{exclude_ticket_id}" if exclude_ticket_id else None
        out = []
        for hid, dist in zip(ids, distances):
            if dist > 0.5:
                continue
            if hid == exclude_key:
                continue
            if hid in self._history_by_id:
                out.append(dict(self._history_by_id[hid]))
            elif hid in self._history_ticket_lookup:
                t = self._history_ticket_lookup[hid]
                out.append(
                    {
                        "id": t["id"],
                        "type": "ticket",
                        "status": t.get("status", "n/a"),
                        "date": t.get("date", "n/a"),
                        "title": t["title"],
                        "body": t.get("body", ""),
                    }
                )
            if len(out) >= n_results:  # stop once we have enough post-exclusion
                break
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
        return f"Finished Investigation for {ticket_id}"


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
        """Match an ADO display name to a users.json ID.

        Fails CLOSED on no match: returns a sentinel that matches no real
        user ID, rather than defaulting to a real account. Defaulting to a
        real user (e.g. the maintainer) would silently hand them ownership
        of a ticket they were never actually assigned -- only a maintainer
        should be able to touch an unresolved-assignee ticket, via the
        existing role bypass, not via a fake assignment match.
        """
        for user in self._local.list_users():
            if ado_display_name and user["name"].lower() in ado_display_name.lower():
                return user["id"]
        return "UNASSIGNED"

    # Everything else goes straight to local
    def get_user(self, user_id):
        return self._local.get_user(user_id)

    def list_users(self):
        return self._local.list_users()

    def search_code(self, query, n_results=4):
        return self._local.search_code(query, n_results)

    def search_knowledge(self, query, n_results=4, exclude_ticket_id=None):
        return self._local.search_knowledge(query, n_results, exclude_ticket_id)

    def get_investigation(self, tid):
        return self._local.get_investigation(tid)

    def save_investigation(self, tid, uid, b):
        return self._local.save_investigation(tid, uid, b)

    def expand_symbol(self, name, file=None):
        return self._local.expand_symbol(name, file)
