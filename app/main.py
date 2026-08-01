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

from data_sources import get_data_source
from ticket_agent import ask

app = FastAPI(title="Ticket Context Provider")

ds = get_data_source()

_SESSIONS: dict[str, list] = {}


@app.get("/api/users")
def users():
    return ds.list_users()


class ChatRequest(BaseModel):
    message: str


@app.post("/api/chat")
def chat(req: ChatRequest, x_user_id: str = Header(default="U001", alias="X-User-Id")):
    history = _SESSIONS.get(x_user_id, [])
    reply, full_messages = ask(req.message, user_id=x_user_id, history=history)
    _SESSIONS[x_user_id] = full_messages
    return {"reply": reply}


@app.post("/api/reset")
def reset(x_user_id: str = Header(default="U001", alias="X-User-Id")):
    _SESSIONS.pop(x_user_id, None)
    return {"ok": True}


@app.get("/api/mode")
def mode():
    from config import USE_ADO

    return {"mode": "ado" if USE_ADO else "json"}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")
