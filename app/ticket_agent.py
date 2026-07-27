from __future__ import annotations
import os, json, uuid
from datetime import date
from pathlib import Path
from typing import TypedDict, Annotated
from config import DATA_DIR, ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL
from prompts import INTENT_IDENTIFICATION, INVESTIGATE_PROMPT, DECOMPOSE_PROMPT, EVALUATE_PROMPT

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
import chromadb
from chromadb.utils import embedding_functions
import re

# ---------- Setup ----------
assert os.environ.get("ANTHROPIC_API_KEY"), "Set ANTHROPIC_API_KEY in your shell first."

with open(DATA_DIR / "users.json") as f:
    USERS = {u["id"]: u for u in json.load(f)}
with open(DATA_DIR / "tickets.json") as f:
    TICKETS = {t["id"]: t for t in json.load(f)}
with open(DATA_DIR / "code_chunks.json") as f:
    CODE_CHUNKS = json.load(f)
with open(DATA_DIR / "synthetic_history.json") as f:
    HISTORY = json.load(f)
    HISTORY_BY_ID = {h["id"]: h for h in HISTORY}

INVESTIGATIONS_PATH = DATA_DIR / "investigations.json"
if not INVESTIGATIONS_PATH.exists():
    INVESTIGATIONS_PATH.write_text("[]")
INVESTIGATIONS = json.loads(INVESTIGATIONS_PATH.read_text())

# ---------- RAG ----------
print("Initializing vector store...")
_chroma = chromadb.PersistentClient(path="./chroma_db")
_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

code_collection = _chroma.get_or_create_collection(
    name="code_chunks",
    embedding_function=_ef,
    metadata={"hnsw:space": "cosine"},
)
if code_collection.count() == 0:
    print("Indexing code chunks...")
    code_collection.upsert(
        ids=[c["id"] for c in CODE_CHUNKS],
        documents=[f"{c['file']} :: {c['symbol']}\n\n{c['text']}" for c in CODE_CHUNKS],
    )
else:
    print(f"Loaded {code_collection.count()} indexed code chunks.")

history_collection = _chroma.get_or_create_collection(
    name="project_history",
    embedding_function=_ef,
    metadata={"hnsw:space": "cosine"},
)
if history_collection.count() == 0:
    print("Indexing project history...")
    history_collection.upsert(
        ids=[h["id"] for h in HISTORY],
        documents=[f"{h['title']}\n\n{h['body']}" for h in HISTORY],
    )
else:
    print(f"Loaded {history_collection.count()} project history items.")

print(f"  indexed {len(CODE_CHUNKS)} code chunks, {len(HISTORY)} history items.")

model = ChatAnthropic(model="claude-haiku-4-5", temperature=0)
# model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)


# ---------- Tools ----------
@tool
def get_ticket(ticket_id: str) -> str:
    """Look up the raw text of a ticket by its ID"""
    ticket = TICKETS.get(ticket_id)
    if not ticket:
        return f"No ticket found with ID {ticket_id}."
    return (
        f"[{ticket['id']}] {ticket['title']}\n"
        f"Reporter: {ticket['reporter']} | Assigned to: {ticket['assigned_to']} | Status: {ticket['status']}\n\n"
        f"{ticket['body']}"
    )


@tool
def search_code(query: str, n_results: int = 4) -> str:
    """Search the actual codebase (real source, chunked by function/class) for
    files, functions, or classes relevant to a question. Use this to answer
    'which file/function implements X' or 'is claim Y about the code true'.

    Do NOT use this for questions about past bugs, fixes, or whether something
    was already reported -- use search_project_history for that instead.
    """
    results = code_collection.query(query_texts=[query], n_results=n_results)
    docs = results["documents"][0]
    ids = results["ids"][0]
    if not docs:
        return "No relevant code found for that query."
    out = []
    for cid, doc in zip(ids, docs):
        out.append(f"--- {cid} ---\n{doc}")
    return "\n\n".join(out)


@tool
def search_project_history(query: str, n_results: int = 4) -> str:
    """Search past issues, merged PRs, and comments for prior context on a
    topic -- e.g. 'has this been reported before', 'was this already fixed',
    'is this a known open issue'. Returns status (open/closed/merged) and
    links between related items (resolved_by / closes / parent) so you can
    tell a fixed bug apart from a still-open one.

    Do NOT use this to look up what the code currently does -- use
    search_code for that instead.
    """
    results = history_collection.query(query_texts=[query], n_results=n_results)
    ids = results["ids"][0]
    if not ids:
        return "No related history found for that query."
    out = []
    for hid in ids:
        h = HISTORY_BY_ID[hid]
        line = f"[{h['id']}] ({h['type']}, {h['status']}, {h['date']}) {h['title']}\n{h['body']}"
        if h.get("resolved_by"):
            line += f"\n  -> resolved_by: {h['resolved_by']}"
        if h.get("closes"):
            line += f"\n  -> closes: {h['closes']}"
        if h.get("parent"):
            line += f"\n  -> comment on: {h['parent']}"
        out.append(line)
    return "\n\n".join(out)


@tool
def post_investigation_note(ticket_id: str, user_id: str, brief_markdown: str) -> str:
    """Save the completed investigation brief onto the ticket record. Any
    developer assigned to the ticket, or a maintainer, may do this. This is
    the agent's one state-changing action for the investigate flow.
    """
    ticket = TICKETS.get(ticket_id)
    user = USERS.get(user_id)
    if not ticket:
        return f"No ticket found with ID {ticket_id}."
    if not user:
        return f"Unknown user {user_id}."
    if user["role"] != "maintainer" and ticket["assigned_to"] != user_id:
        return (
            f"Permission denied: {user['name']} is not assigned to {ticket_id} "
            f"and is not a maintainer, so cannot post an investigation note on it."
        )
    record = {
        "ticket_id": ticket_id,
        "posted_by": user_id,
        "brief": brief_markdown,
    }
    INVESTIGATIONS.append(record)
    INVESTIGATIONS_PATH.write_text(json.dumps(INVESTIGATIONS, indent=2))
    return f"Investigation brief saved on {ticket_id}."


TOOLS = [search_code, search_project_history]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
model_with_tools = model.bind_tools(TOOLS)

MAX_TOTAL_STEPS = 8  # hard budget across the whole investigation
MAX_ATTEMPTS_PER_Q = 2  # try at most 2 different angles per open question


# ---------- Agent state ----------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str
    user_id: str
    ticket_id: str
    ticket_text: str
    auth_error: str
    open_questions: list[dict]
    q_idx: int
    total_steps: int
    scratch: list  # working messages for the CURRENT open question only
    advanced: bool  # set by evaluate_question: did we move to the next question?


# ---------- Intent + setup ----------
def classify_intent(state: AgentState) -> dict:
    last_user_msg = state["messages"][-1].content
    response = model.invoke(
        [
            SystemMessage(content=(INTENT_IDENTIFICATION)),
            HumanMessage(content=last_user_msg),
        ]
    )
    label = response.content.strip().upper()
    intent = next(
        (x for x in ["INVESTIGATE", "STATUS", "CODE_QA"] if x in label), "OTHER"
    )
    return {"intent": intent}


def _extract_ticket_id(text: str) -> str | None:
    m = re.search(r"TICKET-\d+", text.upper())
    if m:
        return m.group(0)
    return None


def load_ticket(state: AgentState) -> dict:
    """ticket authorization + loading step"""
    text = state["messages"][-1].content
    ticket_id = _extract_ticket_id(text)
    if not ticket_id or ticket_id not in TICKETS:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I couldn't find a ticket ID in that message (expected something "
                        "like TICKET-1001). Which ticket should I investigate?"
                    )
                )
            ],
            "auth_error": "no_ticket",
        }
    ticket = TICKETS[ticket_id]
    user = USERS.get(state["user_id"])
    if (
        user
        and user["role"] != "maintainer"
        and ticket["assigned_to"] != state["user_id"]
    ):
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"{ticket_id} is assigned to someone else, and only the assignee "
                        f"or a maintainer can trigger an investigation on it."
                    )
                )
            ],
            "auth_error": "forbidden",
        }
    return {
        "ticket_id": ticket_id,
        "ticket_text": f"{ticket['title']}\n\n{ticket['body']}",
        "auth_error": "",
    }


def route_after_load(state: AgentState) -> str:
    return "blocked" if state.get("auth_error") else "decompose"


# ---------- Decompose into open questions ----------
DECOMPOSE_PROMPT = """You are helping a developer get context on a vague or
underspecified ticket before they start work.

Break the ticket down into 2-4 concrete open questions that need answers
before someone can act on it confidently. Each question must be one of two
types:
- "locate_code": a question about which file/function/class is actually
  relevant, or whether a specific claim about the code is true.
- "prior_context": a question about whether this has been reported/fixed/
  discussed before, and what the outcome was.

Respond with ONLY a JSON array, no prose, like:
[{{"question": "...", "type": "locate_code"}}, {{"question": "...", "type": "prior_context"}}]

Ticket:
{ticket_text}
"""


def decompose_ticket(state: AgentState) -> dict:
    response = model.invoke(
        [
            HumanMessage(
                content=DECOMPOSE_PROMPT.format(ticket_text=state["ticket_text"])
            )
        ]
    )
    text = re.sub(
        r"^```json|^```|```$", "", response.content.strip(), flags=re.M
    ).strip()
    try:
        raw_questions = json.loads(text)
    except Exception:
        raw_questions = [
            {
                "question": "What part of the codebase does this ticket concern?",
                "type": "locate_code",
            }
        ]
    questions = [
        {
            "question": q["question"],
            "type": q.get("type", "locate_code"),
            "status": "unresolved",
            "attempts": 0,
            "evidence": [],
        }
        for q in raw_questions
    ]
    return {
        "open_questions": questions,
        "q_idx": 0,
        "total_steps": 0,
        "scratch": [],
        "advanced": False,
    }


# ---------- Investigate loop (the agentic core) ----------
def pick_question(state: AgentState) -> dict:
    """Set up scratch context for whichever open question is next.

    Guard against q_idx being out of range: route_pick runs AFTER this node,
    not before. So if all questions are done or the budget is spent, this node
    must be a safe no-op, and route_pick will send control to compose_brief.
    """
    if (
        state["q_idx"] >= len(state["open_questions"])
        or state["total_steps"] >= MAX_TOTAL_STEPS
    ):
        return {}
    q = state["open_questions"][state["q_idx"]]
    system = SystemMessage(
        content=(
            "You are investigating ONE specific open question about a ticket. "
            "Call exactly one tool (search_code or search_project_history) that "
            "best fits this question. If a previous attempt on THIS question "
            "already used one tool without success, try the other tool or a "
            "meaningfully different query -- do not repeat the same search."
        )
    )
    human = HumanMessage(
        content=(
            f"Ticket:\n{state['ticket_text']}\n\n"
            f"Open question ({q['type']}): {q['question']}"
        )
    )
    return {"scratch": [system, human]}


def route_pick(state: AgentState) -> str:
    if (
        state["q_idx"] >= len(state["open_questions"])
        or state["total_steps"] >= MAX_TOTAL_STEPS
    ):
        return "compose"
    return "investigate"


def ask_for_question(state: AgentState) -> dict:
    response = model_with_tools.invoke(state["scratch"])
    return {
        "scratch": state["scratch"] + [response],
        "total_steps": state["total_steps"] + 1,
    }


def route_ask(state: AgentState) -> str:
    last = state["scratch"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "evaluate"


def run_tools(state: AgentState) -> dict:
    last = state["scratch"][-1]
    tool_msgs = []
    for call in last.tool_calls:
        fn = TOOLS_BY_NAME[call["name"]]
        try:
            result = fn.invoke(call["args"])
        except Exception as e:
            result = f"[ERROR] {type(e).__name__}: {e}"
        tool_msgs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"scratch": state["scratch"] + tool_msgs}


EVALUATE_PROMPT = """Given the evidence gathered so far for this one open
question, classify it. Reply with ONLY one word on the first line, then an
optional one-line evidence summary on the second line:

RESOLVED - the evidence clearly answers the question.
CONTINUE - inconclusive so far, worth trying a different tool/angle.
DEAD_END - unlikely to be resolvable with the available tools.
"""


def evaluate_question(state: AgentState) -> dict:
    q = dict(state["open_questions"][state["q_idx"]])
    q["attempts"] += 1
    response = model.invoke(state["scratch"] + [HumanMessage(content=EVALUATE_PROMPT)])
    lines = response.content.strip().splitlines()
    verdict = lines[0].strip().upper() if lines else "CONTINUE"
    summary = lines[1].strip() if len(lines) > 1 else ""

    exhausted = (
        q["attempts"] >= MAX_ATTEMPTS_PER_Q or state["total_steps"] >= MAX_TOTAL_STEPS
    )
    if "RESOLVED" in verdict:
        q["status"] = "resolved"
    elif exhausted:
        q["status"] = "dead_end"
        if "DEAD_END" not in verdict and not summary:
            summary = f"No conclusive evidence after {q['attempts']} attempt(s)."
    else:
        q["status"] = "unresolved"  # loop again, try a different angle
    q["evidence"].append(summary or verdict)

    questions = list(state["open_questions"])
    questions[state["q_idx"]] = q
    advance = q["status"] in ("resolved", "dead_end")
    return {
        "open_questions": questions,
        "q_idx": state["q_idx"] + 1 if advance else state["q_idx"],
        "advanced": advance,
    }


def route_evaluate(state: AgentState) -> str:
    # Budget exhausted -> finish up with whatever we have so far.
    if state["total_steps"] >= MAX_TOTAL_STEPS:
        return "compose"
    # Ran past the last question -> all done.
    if state["q_idx"] >= len(state["open_questions"]):
        return "compose"
    # evaluate_question set advanced=True -> move to the next question.
    if state.get("advanced", False):
        return "pick"
    # Still on the same question, try a different angle.
    return "retry"


# ---------- Compose final brief ----------
def compose_brief(state: AgentState) -> dict:
    lines = [f"**Context brief for {state['ticket_id']}**\n"]
    for q in state["open_questions"]:
        icon = {"resolved": "✅", "dead_end": "⚠️"}.get(q["status"], "⏳")
        lines.append(f"{icon} **{q['question']}**")
        for e in q["evidence"]:
            lines.append(f"   - {e}")
        if q["status"] == "unresolved":
            lines.append("   - (stopped: investigation step budget reached)")
        lines.append("")
    brief = "\n".join(lines).strip()

    note = post_investigation_note.invoke(
        {"ticket_id": state["ticket_id"], "user_id": state["user_id"], "brief_markdown": brief}
    )
    return {"messages": [AIMessage(content=brief + f"\n\n_{note}_")]}


# ---------- CODE_QA path (Part 1 style single-shot RAG) ----------
def answer_codebase_question(state: AgentState) -> dict:
    question = state["messages"][-1].content
    evidence = search_code.invoke({"query": question})
    response = model.invoke(
        [
            SystemMessage(content=(
                "Answer the user's question about the codebase using ONLY the "
                "retrieved code below. If it doesn't contain the answer, say so "
                "plainly rather than guessing.\n\n" + evidence
            )),
            HumanMessage(content=question),
        ]
    )
    return {"messages": [response]}


# ---------- STATUS path ----------
def answer_status(state: AgentState) -> dict:
    text = state["messages"][-1].content
    ticket_id = _extract_ticket_id(text)
    matches = [r for r in INVESTIGATIONS if r["ticket_id"] == ticket_id]
    if not matches:
        content = f"No saved investigation found for {ticket_id or 'that ticket'} yet."
    else:
        content = matches[-1]["brief"]
    return {"messages": [AIMessage(content=content)]}


def route_intent(state: AgentState) -> str:
    return {"INVESTIGATE": "load_ticket", "STATUS": "status", "CODE_QA": "code_qa"}.get(
        state["intent"], "other"
    )


def answer_other(state: AgentState) -> dict:
    return {"messages": [AIMessage(content=(
        "I can investigate a specific ticket (mention its ID, e.g. TICKET-1001), "
        "check the status of a past investigation, or answer questions about the "
        "codebase. What would you like?"
    ))]}


# ---------- Graph ----------
graph = StateGraph(AgentState)
graph.add_node("classify_intent", classify_intent)
graph.add_node("load_ticket", load_ticket)
graph.add_node("decompose_ticket", decompose_ticket)
graph.add_node("pick_question", pick_question)
graph.add_node("ask_for_question", ask_for_question)
graph.add_node("run_tools", run_tools)
graph.add_node("evaluate_question", evaluate_question)
graph.add_node("compose_brief", compose_brief)
graph.add_node("code_qa", answer_codebase_question)
graph.add_node("status", answer_status)
graph.add_node("other", answer_other)

graph.set_entry_point("classify_intent")
graph.add_conditional_edges(
    "classify_intent", route_intent,
    {"load_ticket": "load_ticket", "status": "status", "code_qa": "code_qa", "other": "other"},
)
graph.add_conditional_edges(
    "load_ticket", route_after_load, {"blocked": END, "decompose": "decompose_ticket"}
)
graph.add_edge("decompose_ticket", "pick_question")
graph.add_conditional_edges(
    "pick_question", route_pick, {"investigate": "ask_for_question", "compose": "compose_brief"}
)
graph.add_conditional_edges(
    "ask_for_question", route_ask, {"tools": "run_tools", "evaluate": "evaluate_question"}
)
graph.add_edge("run_tools", "evaluate_question")
graph.add_conditional_edges(
    "evaluate_question", route_evaluate,
    {"pick": "pick_question", "retry": "ask_for_question", "compose": "compose_brief"},
)
graph.add_edge("compose_brief", END)
graph.add_edge("code_qa", END)
graph.add_edge("status", END)
graph.add_edge("other", END)

compiled = graph.compile()


# ---------- Public entry ----------
def ask(text: str, user_id: str = "U001", history: list | None = None):
    """Send a message to the agent as a given user. Returns (reply, full_messages)."""
    messages = (history or []) + [HumanMessage(content=text)]
    result = compiled.invoke({
        "messages": messages,
        "intent": "",
        "user_id": user_id,
        "ticket_id": "",
        "ticket_text": "",
        "auth_error": "",
        "open_questions": [],
        "q_idx": 0,
        "total_steps": 0,
        "scratch": [],
        "advanced": False,
    })
    return result["messages"][-1].content, result["messages"]


if __name__ == "__main__":
    demo_cases = [
        ("U001", "Please investigate TICKET-1001"),
        ("U001", "Investigate TICKET-1002"),
        ("U002", "Look into TICKET-1004"),
        ("U001", "Can you look into TICKET-1003?"),  # not assigned to U001 -> should be blocked
        ("U001", "What does CaseInsensitiveDict actually do?"),
    ]
    for user_id, msg in demo_cases:
        print("=" * 70)
        print(f"[{user_id}] {msg}")
        reply, _ = ask(msg, user_id=user_id)
        print(reply)
        print()
