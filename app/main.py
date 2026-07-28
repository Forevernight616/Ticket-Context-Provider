"""Ticket Context Provider — FastAPI backend.

Wires the LangGraph agent in ticket_agent.py into the shell's chat UI.
Each browser session keeps its own message history so the agent's
conversation-level classify_intent step has context across turns.
"""

from pathlib import Path

from fastapi import FastAPI, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config
from .ticket_agent import ask, USERS

app = FastAPI(title="Ticket Context Provider")

# session_id -> list of langchain messages, so multi-turn context (e.g. a
# clarification exchange) works without re-sending everything from the client.
_SESSIONS: dict[str, list] = {}
# _SESSIONS: dict[str, list[tuple(str, str)]] = {}


@app.get("/api/users")
def users():
    return list(USERS.values())


class ChatRequest(BaseModel):
    message: str


# TODO: update for more secure session management and/or per-user history persistence.
@app.post("/api/chat")
def chat(req: ChatRequest, x_user_id: str = Header(default="Unknown", alias="X-User-Id")):
    history = _SESSIONS.get(x_user_id, [])
    reply, full_messages = ask(req.message, user_id=x_user_id, history=history)
    _SESSIONS[x_user_id] = full_messages
    return {"reply": reply}


@app.post("/api/reset")
def reset(x_user_id: str = Header(default="Unknown", alias="X-User-Id")):
    _SESSIONS.pop(x_user_id, None)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")
