"""
ticket_agent.py — the Ticket Context Provider agent.

All data access goes through data_sources.py — this file has ZERO direct
references to JSON files, Chroma collections, or any specific backend.
To swap from local JSON to Azure DevOps + Confluence, only data_sources.py
changes; this file stays exactly as-is.

Run standalone:  python ticket_agent.py
Import from app:  from ticket_agent import ask
"""

from __future__ import annotations
import os, json, uuid, re
from datetime import date
from typing import TypedDict, Annotated

from config import ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, model
from prompts import *
from data_sources import get_data_source

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# ---------- Setup ----------
assert os.environ.get("ANTHROPIC_API_KEY"), "Set ANTHROPIC_API_KEY in your shell first."

ds = get_data_source()


# ---------- Tools ----------
@tool
def search_code(query: str, n_results: int = 4) -> str:
    """Search the actual codebase (real source, chunked by function/class) for
    files, functions, or classes relevant to a question. Use this to answer
    'which file/function implements X' or 'is claim Y about the code true'.

    Do NOT use this for questions about past bugs, fixes, or whether something
    was already reported -- use search_project_history for that instead.
    """
    results = ds.search_code(query, n_results=n_results)
    if not results:
        return "No relevant code found for that query."
    out = []
    for r in results:
        header = f"{r['file']} :: {r['symbol']}"
        meta = r.get("kind", "")
        if r.get("start_line"):
            meta += f", lines {r['start_line']}-{r['end_line']}"
        rel = []
        if r.get("bases"):
            rel.append(f"inherits: {', '.join(r['bases'])}")
        if r.get("parent_class"):
            rel.append(f"member of: {r['parent_class']}")
        if r.get("references"):
            rel.append(f"calls/uses: {', '.join(r['references'][:15])}")
        rel_line = ("\n" + " | ".join(rel)) if rel else ""
        out.append(f"--- {header} ({meta}) ---{rel_line}\n{r['text']}")
    return "\n\n".join(out)


_CURRENT_TICKET_ID: str | None = None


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
    results = ds.search_knowledge(
        query, n_results=n_results, exclude_ticket_id=_CURRENT_TICKET_ID
    )
    if not results:
        return "No related history found for that query."
    out = []
    for h in results:
        line = (
            f"[{h['id']}] ({h.get('type', 'doc')}, {h.get('status', 'n/a')}, "
            f"{h.get('date', 'n/a')}) {h['title']}\n{h['body']}"
        )
        if h.get("resolved_by"):
            line += f"\n  -> resolved_by: {h['resolved_by']}"
        if h.get("closes"):
            line += f"\n  -> closes: {h['closes']}"
        if h.get("parent"):
            line += f"\n  -> comment on: {h['parent']}"
        out.append(line)
    return "\n\n".join(out)


@tool
def expand_symbol(name: str, file: str = "") -> str:
    """Trace the call graph around a function/method/class you have ALREADY
    found. Given a symbol name, returns what it CALLS (callees) and what
    CALLS it (callers), as compact file:symbol:line pointers — not full code.

    Use this to follow a root cause through a chain,if the name is ambiguous you will get a
    candidate list to choose from.

    To read the actual body of a caller/callee, use search_code on its name.
    Do NOT use this to find code you have not located yet — use search_code
    first.
    """
    res = ds.expand_symbol(name, file=file or None)

    if res["status"] == "not_found":
        return (
            f"No symbol '{name}' found in the indexed code. "
            f"Use search_code to locate it first."
        )
    if res["status"] == "ambiguous":
        lines = [
            f"'{name}' is ambiguous — {len(res['candidates'])} matches. "
            f"Re-call with a qualified name or file:"
        ]
        for c in res["candidates"]:
            lines.append(
                f"  - {c['symbol']}  ({c['file']}, {c['kind']}, "
                f"lines {c['start_line']}-{c['end_line']})"
            )
        return "\n".join(lines)

    def fmt(items):
        if not items:
            return "  (none in indexed code)"
        return "\n".join(
            f"  - {c['symbol']}  ({c['file']}:{c['start_line']}, {c['kind']})"
            for c in items
        )

    header = (
        f"{res['symbol']} ({res['file']}:{res['start_line']}-"
        f"{res['end_line']}, {res['kind']})"
    )
    return (
        f"{header}\n"
        f"CALLED BY (callers):\n{fmt(res['callers'])}\n"
        f"CALLS (callees):\n{fmt(res['callees'])}"
    )


TOOLS = [search_code, search_project_history, expand_symbol]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
model_with_tools = model.bind_tools(TOOLS)

MAX_TOTAL_STEPS = 8  # hard budget across the whole investigation
MAX_ATTEMPTS_PER_Q = 2  # try at most 3 different angles per open question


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
    valid = ["INVESTIGATE", "STATUS", "CODE_QA", "FOLLOW_UP"]
    intent = next((v for v in valid if v == label), "OTHER")
    print(f"[classify] → {intent}")
    return {"intent": intent}


def _extract_ticket_id(text: str) -> str | None:
    """Find a ticket ID in a user message.
    Accepts: TICKET-42, ticket 42, work item 42, #42, or just a number.
    """
    up = text.upper()
    patterns = [
        r"TICKET[-\s#]*(\d+)",
        r"WORK\s*ITEM[-\s#]*(\d+)",
        r"#(\d+)",
    ]
    for p in patterns:
        m = re.search(p, up)
        if m:
            return f"TICKET-{m.group(1)}"
    return None


def load_ticket(state: AgentState) -> dict:
    """ticket authorization + loading step"""
    global _CURRENT_TICKET_ID # its smelly code, ik
    text = state["messages"][-1].content
    ticket_id = _extract_ticket_id(text)
    print(f"[load] Ticket ID: {ticket_id}")
    ticket = ds.get_ticket(ticket_id) if ticket_id else None
    if not ticket:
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
    user = ds.get_user(state["user_id"])
    if (
        user
        and user["role"] != "maintainer"
        and ticket["assigned_to"] != state["user_id"]
    ):
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"{ticket['id']} is assigned to someone else, and only the assignee "
                        f"or a maintainer can trigger an investigation on it."
                    )
                )
            ],
            "auth_error": "forbidden",
        }

    print(f"[load] → {ticket['title']}")
    _CURRENT_TICKET_ID = ticket["id"]
    return {
        "ticket_id": ticket["id"],
        "ticket_text": f"{ticket['title']}\n\n{ticket['body']}",
        "auth_error": "",
    }


def route_after_load(state: AgentState) -> str:
    return "blocked" if state.get("auth_error") else "decompose"


# ---------- Decompose into open questions ----------


def decompose_ticket(state: AgentState) -> dict:
    print(f"[decompose] Breaking ticket into questions...")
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
    # Debug
    for i, q in enumerate(questions):
        print(f"[decompose] Q{i+1} ({q['type']}): {q['question']}")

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
    # Debug
    print(
        f"\n[investigate] Q{state['q_idx']+1}/{len(state['open_questions'])} "
        f"(step {state['total_steps']+1}/{MAX_TOTAL_STEPS})"
    )
    print(f"[investigate] {q['question']}")

    system = SystemMessage(content=(INVESTIGATE_PROMPT))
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
    print(f"\033[36m[tokens] {response.usage_metadata}\033[0m")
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
        arg_str = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
        print(f"[tool] {call['name']}({arg_str})")
        fn = TOOLS_BY_NAME[call["name"]]
        try:
            result = fn.invoke(call["args"])
        except Exception as e:
            result = f"[ERROR] {type(e).__name__}: {e}"

        print(f"[tool] → {len(str(result))} chars returned")
        tool_msgs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"scratch": state["scratch"] + tool_msgs}


def evaluate_question(state: AgentState) -> dict:
    q = dict(state["open_questions"][state["q_idx"]])
    q["attempts"] += 1
    response = model.invoke(state["scratch"] + [HumanMessage(content=EVALUATE_PROMPT)])
    print(f"\033[36m[tokens] {response.usage_metadata}\033[0m")

    raw = response.content.strip()
    raw_lines = [ln for ln in raw.splitlines() if ln.strip()]  # drop blank lines
    first = raw_lines[0] if raw_lines else ""
    upper_first = first.upper()

    if "PARTIAL" in upper_first:
        verdict = "PARTIAL"
    elif "RESOLVED" in upper_first:
        verdict = "RESOLVED"
    elif "DEAD_END" in upper_first or "DEAD END" in upper_first:
        verdict = "DEAD_END"
    else:
        verdict = "CONTINUE"

    # Strip the verdict keyword off the first line, keep any inline summary.
    after_verdict = first
    for kw in ("PARTIAL", "RESOLVED", "DEAD_END", "DEAD END", "CONTINUE"):
        idx = after_verdict.upper().find(kw)
        if idx != -1:
            after_verdict = after_verdict[idx + len(kw):]
            break
    after_verdict = after_verdict.lstrip(" -:—|").strip()

    # Summary = inline-after-verdict + any subsequent non-blank lines.
    rest = " ".join(raw_lines[1:]).strip()
    summary = (after_verdict + " " + rest).strip()

    # What was searched (for framing/fallback text), from the last tool call.
    search_description = ""
    for msg in reversed(state["scratch"]):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tool_name = msg.tool_calls[0]["name"]
            query = msg.tool_calls[0]["args"].get("query", "")
            search_description = f"Searched {tool_name} for '{query}'"
            break

    # Whether the last tool actually returned anything.
    got_results = False
    for msg in reversed(state["scratch"]):
        if isinstance(msg, ToolMessage):
            c = msg.content.strip()
            got_results = bool(c) and "No relevant" not in c and "No related" not in c
            break

    if not summary:
        if verdict == "RESOLVED":
            summary = f"{search_description} — resolved (model gave no detail)."
        elif verdict == "PARTIAL":
            summary = f"{search_description} — partial answer within this codebase; the rest lives outside it."
        elif verdict == "DEAD_END":
            summary = (
                f"{search_description} — results not relevant to this question."
                if got_results
                else f"{search_description} — no relevant results."
            )
        else:  # CONTINUE
            summary = f"{search_description} — inconclusive, needs another angle."

    # -----------------------------------------------------------
    # Verdict logic
    # -----------------------------------------------------------
    exhausted = (
        q["attempts"] >= MAX_ATTEMPTS_PER_Q or state["total_steps"] >= MAX_TOTAL_STEPS
    )
    if verdict == "RESOLVED":
        q["status"] = "resolved"
    elif verdict == "PARTIAL":
        q["status"] = "partial"
    elif exhausted:
        q["status"] = "dead_end"
        if verdict != "DEAD_END":
            # Budget ran out before the model reached a genuine dead end —
            # don't let hedging ("hasn't yet", "need to search more") leak
            # into the brief as if it were a committed conclusion.
            summary = (
                f"{search_description or 'Searched'} — no conclusive evidence "
                f"after {q['attempts']} attempt(s); stopping here."
            )
    else:
        q["status"] = "unresolved"
    q["evidence"].append(summary or verdict)

    questions = list(state["open_questions"])
    questions[state["q_idx"]] = q
    advance = q["status"] in ("resolved", "partial", "dead_end")

    print(f"[evaluate] → {verdict} | {summary if summary else '(no summary)'}")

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
    # Sort: resolved first, then partial, then dead_end, then unresolved
    sorted_questions = sorted(
        state["open_questions"],
        key=lambda q: {
            "resolved": 0,
            "partial": 1,
            "dead_end": 2,
            "unresolved": 3,
        }.get(q["status"], 4),
    )

    lines = [f"## Context brief for {state['ticket_id']}\n"]

    for q in sorted_questions:
        icon = {"resolved": "✅", "partial": "🟡", "dead_end": "⚠️"}.get(
            q["status"], "⏳"
        )
        print(f"[compose] {q['status']} -> {icon} | {q['question'][:50]}")
        # Headline
        lines.append(f"{icon} **{q['question']}**\n")

        # Action items — extract file:line references from evidence
        import re

        actions = []
        for e in q["evidence"]:
            # Find patterns like "filename.py:FunctionName:123" or "filename.py line 123"
            refs = re.findall(r"(\w+\.py)(?::[\w.]+)?:(\d+)", e)
            if not refs:
                refs = re.findall(r"(\w+\.py)\s+.*?line\s+(\d+)", e, re.I)
            for filename, lineno in refs:
                action = f"→ `{filename}` line {lineno}"
                if action not in actions:
                    actions.append(action)

        if actions:
            lines.append("**Look at:**")
            for a in actions:
                lines.append(f"  {a}")
            lines.append("")

        # Explanation — evidence as concise prose
        evidence_entries = [
            e
            for e in q["evidence"]
            if e and e not in ("RESOLVED", "PARTIAL", "CONTINUE", "DEAD_END")
        ]
        if q["status"] in ("resolved", "partial", "dead_end") and evidence_entries:
            to_show = [evidence_entries[-1]]
        else:
            seen = set()
            to_show = []
            for e in evidence_entries:
                if e not in seen:
                    seen.add(e)
                    to_show.append(e)
        for e in to_show:
            lines.append(f"{e}\n")

    brief = "\n".join(lines).strip()

    # Save
    user = ds.get_user(state["user_id"])
    ticket = ds.get_ticket(state["ticket_id"])
    if not user or not ticket:
        note = "Could not save investigation (user or ticket not found)."
    elif user["role"] != "maintainer" and ticket["assigned_to"] != state["user_id"]:
        note = (
            f"Permission denied: {user['name']} is not assigned to "
            f"{state['ticket_id']} and is not a maintainer."
        )
    else:
        note = ds.save_investigation(state["ticket_id"], state["user_id"], brief)

    return {"messages": [AIMessage(content=brief + f"\n\n_{note}_")]}


# Distance above which a match is "not really about the question."
# Cosine distance: 0 = identical, ~1 = unrelated. 0.5 mirrors the
# threshold already used in search_knowledge.
CODEQA_RELEVANCE_THRESHOLD = 0.5


def answer_code_question(state: AgentState) -> dict:
    """Unified path for CODE_QA and FOLLOW_UP. Searches the code (mini-loop:
    search + expand top symbol), grounds in retrieved code, and passes
    conversation history + any prior investigation as optional context."""
    question = state["messages"][-1].content

    # --- Hop 1: search the codebase ---
    hits = ds.search_code(question, n_results=4)
    evidence_blocks = [search_code.invoke({"query": question})]

    # --- Hop 2: expand the top hit's call graph, but ONLY if it's a
    # genuinely relevant match. Out-of-domain questions (weak top hit)
    # skip this so we don't expand something random. ---
    if hits and hits[0].get("distance", 1.0) <= CODEQA_RELEVANCE_THRESHOLD:
        top_symbol = hits[0].get("symbol", "")
        if top_symbol:
            expanded = expand_symbol.invoke({"name": top_symbol})
            evidence_blocks.append(f"Call graph for {top_symbol}:\n{expanded}")

    evidence = "\n\n".join(evidence_blocks)

    # --- Context: prior investigation for the ticket in play, if any ---
    ctx = ""
    inv = ds.get_investigation(state.get("ticket_id") or "")
    if inv:
        ctx = f"\n\nRelevant prior investigation:\n{inv['brief']}\n"

    # --- Synthesize: history passed through so "in this case" resolves ---
    sys = SystemMessage(
        content=(
            CODE_QA_PROMPT
            + ctx
            + "\n\nRetrieved code (ground your answer in this):\n"
            + evidence
        )
    )
    response = model.invoke([sys] + state["messages"])
    return {"messages": [response]}


# ---------- STATUS path ----------
def answer_status(state: AgentState) -> dict:
    text = state["messages"][-1].content
    ticket_id = _extract_ticket_id(text)
    if not ticket_id:
        return {
            "messages": [
                AIMessage(content="I couldn't find a ticket ID in that message.")
            ]
        }

    # Same assignee-or-maintainer rule as triggering an investigation —
    # a saved brief can contain sensitive findings (e.g. security issues)
    # and must not be readable by anyone who merely knows the ticket ID.
    ticket = ds.get_ticket(ticket_id)
    user = ds.get_user(state["user_id"])
    if not ticket or not user:
        return {
            "messages": [
                AIMessage(content=f"No saved investigation found for {ticket_id} yet.")
            ]
        }
    if user["role"] != "maintainer" and ticket["assigned_to"] != state["user_id"]:
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"{ticket_id} is assigned to someone else, and only the "
                        f"assignee or a maintainer can view its investigation status."
                    )
                )
            ]
        }

    investigation = ds.get_investigation(ticket_id)
    content = (
        investigation["brief"]
        if investigation
        else f"No saved investigation found for {ticket_id} yet."
    )
    return {"messages": [AIMessage(content=content)]}


def route_intent(state: AgentState) -> str:
    return {
        "INVESTIGATE": "load_ticket",
        "FOLLOW_UP": "code_qa",
        "STATUS": "status",
        "CODE_QA": "code_qa",
    }.get(state["intent"], "other")


def answer_other(state: AgentState) -> dict:
    return {
        "messages": [
            AIMessage(
                content=(
                    "I can investigate a specific ticket (mention its ID, e.g. TICKET-1001), "
                    "check the status of a past investigation, or answer questions about the "
                    "codebase. What would you like?"
                )
            )
        ]
    }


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
graph.add_node("code_qa", answer_code_question)
graph.add_node("status", answer_status)
graph.add_node("other", answer_other)

graph.set_entry_point("classify_intent")
graph.add_conditional_edges(
    "classify_intent",
    route_intent,
    {
        "load_ticket": "load_ticket",
        "status": "status",
        "code_qa": "code_qa",
        "other": "other",
    },
)
graph.add_conditional_edges(
    "load_ticket",
    route_after_load,
    {"blocked": END, "decompose": "decompose_ticket"},
)
graph.add_edge("decompose_ticket", "pick_question")
graph.add_conditional_edges(
    "pick_question",
    route_pick,
    {"investigate": "ask_for_question", "compose": "compose_brief"},
)
graph.add_conditional_edges(
    "ask_for_question",
    route_ask,
    {"tools": "run_tools", "evaluate": "evaluate_question"},
)
graph.add_edge("run_tools", "evaluate_question")
graph.add_conditional_edges(
    "evaluate_question",
    route_evaluate,
    {"pick": "pick_question", "retry": "ask_for_question", "compose": "compose_brief"},
)

graph.add_edge("compose_brief", END)
graph.add_edge("code_qa", END)
graph.add_edge("status", END)
graph.add_edge("other", END)

compiled = graph.compile()


# ---------- Public entry ----------
def ask(text: str, user_id: str = "U001", history: list | None = None, ticket_id: str = ""):
    """Send a message to the agent as a given user. Returns (reply, full_messages).

    ticket_id: the ticket already associated with this conversation thread (if
    any), so FOLLOW_UP/STATUS/CODE_QA turns can find the saved investigation
    even though INVESTIGATE is the only path that re-derives it itself.
    """
    global _CURRENT_TICKET_ID
    _CURRENT_TICKET_ID = ticket_id or None
    messages = (history or []) + [HumanMessage(content=text)]
    result = compiled.invoke(
        {
            "messages": messages,
            "intent": "",
            "user_id": user_id,
            "ticket_id": ticket_id,
            "ticket_text": "",
            "auth_error": "",
            "open_questions": [],
            "q_idx": 0,
            "total_steps": 0,
            "scratch": [],
            "advanced": False,
        }
    )
    return result["messages"][-1].content, result["messages"]


if __name__ == "__main__":
    demo_cases = [
        ("U001", "Please investigate TICKET-1001"),
        ("U001", "Investigate TICKET-1002"),
        ("U002", "Look into TICKET-1004"),
        (
            "U001",
            "Can you look into TICKET-1003?",
        ),  # not assigned to U001 -> should be blocked
        ("U001", "What does CaseInsensitiveDict actually do?"),
    ]
    for user_id, msg in demo_cases:
        print("=" * 70)
        print(f"[{user_id}] {msg}")
        reply, _ = ask(msg, user_id=user_id)
        print(reply)
        print()
