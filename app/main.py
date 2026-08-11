"""Ticket Context Provider — FastAPI backend.

Run:
    cd app
    uvicorn main:app --reload

Then open http://127.0.0.1:8000
"""

from pathlib import Path

from fastapi import FastAPI, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel

from langchain_core.messages import HumanMessage, AIMessage

from data_sources import get_data_source
from ticket_agent import ask, _extract_ticket_id
from conversation_store import ConversationStore

app = FastAPI(title="Ticket Context Provider")

ds = get_data_source()
store = ConversationStore(str(Path(__file__).parent / "conversations.db"))

DEFAULT_TITLE = "New conversation"


@app.get("/api/users")
def users():
    return ds.list_users()


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None
    new_conversation: bool = False  # explicit "make a fresh thread"


@app.post("/api/chat")
def chat(req: ChatRequest, x_user_id: str = Header(default="U001", alias="X-User-Id")):
    # --- Resolve the thread from EXPLICIT intent, never from ambiguity. ---
    # new_conversation=True  -> always create fresh
    # valid conversation_id  -> resume it
    # anything else          -> create fresh (safe fallback; never overwrites)
    if req.new_conversation:
        conversation_id = store.create_conversation(x_user_id)
    elif req.conversation_id and store._conversation_exists(
        req.conversation_id, x_user_id
    ):
        conversation_id = req.conversation_id
    else:
        conversation_id = store.create_conversation(x_user_id)

    # --- History fed to the model (capped to CONTEXT_LIMIT). ---
    ctx = store.get_context_messages(conversation_id)
    history = []
    for m in ctx:
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))
        else:
            history.append(AIMessage(content=m["content"]))

    # --- Persist the user message first (chronological order). ---
    store.add_message(conversation_id, "user", req.message)

    # --- If this message references a real ticket, persist the ticket text
    # BEFORE running/investigating, so it lands in history ahead of the brief
    # and future follow-ups can see the ticket (fixes the confabulation bug). ---
    _maybe_attach_ticket(conversation_id, x_user_id, req.message)

    # --- Run the agent. ---
    thread_ticket_id = store.get_ticket(conversation_id) or ""
    reply, _ = ask(req.message, user_id=x_user_id, history=history, ticket_id=thread_ticket_id)

    # --- Persist the assistant reply. ---
    store.add_message(conversation_id, "assistant", reply)

    return {"reply": reply, "conversation_id": conversation_id}


def _maybe_attach_ticket(conversation_id: str, user_id: str, message: str):
    """When a message references a real ticket and the thread is still
    unnamed, (1) name the thread '<ID>: <title>' with a (N) suffix if the
    user already has threads for that ticket, (2) tag it with ticket_id, and
    (3) persist the ticket text so later follow-ups have it in context."""
    conv = next(
        (c for c in store.list_conversations(user_id) if c["id"] == conversation_id),
        None,
    )
    if not conv or conv["title"] != DEFAULT_TITLE:
        return  # already named/attached — leave the first ticket's name in place

    ticket_id = _extract_ticket_id(message)
    if not ticket_id:
        return
    ticket = ds.get_ticket(ticket_id)
    if not ticket:
        return

    # Count existing threads for this ticket (by column, survives deletes).
    n = store.count_ticket_threads(user_id, ticket["id"])
    base = f"{ticket['id']}: {ticket['title']}"
    title = base if n == 0 else f"{base} ({n + 1})"

    store.rename_conversation(conversation_id, title)
    store.set_ticket(conversation_id, ticket["id"])
    store.add_message(
        conversation_id,
        "assistant",
        f"[Ticket {ticket['id']}] {ticket['title']}\n\n{ticket['body']}",
    )


@app.get("/api/conversations")
def list_conversations(x_user_id: str = Header(default="U001", alias="X-User-Id")):
    return store.list_conversations(x_user_id)


@app.post("/api/conversations")
def new_conversation(x_user_id: str = Header(default="U001", alias="X-User-Id")):
    cid = store.create_conversation(x_user_id)
    return {"conversation_id": cid}


@app.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str, x_user_id: str = Header(default="U001", alias="X-User-Id")
):
    # Ownership check -- without this, any known/guessed conversation_id can
    # be deleted by any caller, regardless of who created it.
    if not store._conversation_exists(conversation_id, x_user_id):
        return {"ok": False, "error": "Conversation not found."}
    store.delete_conversation(conversation_id)
    return {"ok": True}


@app.get("/api/history")
def history(
    conversation_id: str = "",
    x_user_id: str = Header(default="U001", alias="X-User-Id"),
):
    # Ownership check -- conversations can contain ticket bodies and saved
    # investigation briefs, some of which are sensitive (e.g. security
    # findings); do not serve them to a caller who didn't create the thread.
    if not conversation_id or not store._conversation_exists(
        conversation_id, x_user_id
    ):
        return []
    return store.get_messages(conversation_id)


@app.get("/api/mode")
def mode():
    from config import USE_ADO

    return {"mode": "ado" if USE_ADO else "json"}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")
