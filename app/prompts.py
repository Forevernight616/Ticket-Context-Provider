INTENT_IDENTIFICATION = (
    "Classify the user's message into exactly one label. Reply with "
    "ONLY the label.\n"
    "INVESTIGATE - asks to investigate/look into/get context on a "
    "specific ticket (a ticket ID like TICKET-1001 is mentioned or "
    "clearly implied).\n"
    "STATUS - asks what a previous investigation found for a ticket.\n"
    "CODE_QA - a general question about the codebase, not tied to "
    "investigating a specific ticket.\n"
    "OTHER - anything else (small talk, unrelated request)."
)

DECOMPOSE_PROMPT = """You are helping a developer get context on a vague or
underspecified ticket before they start work.

Break the ticket down into 2-4 concrete open questions that need answers
before someone can act on it confidently. Each question must be one of two
types:
- "locate_code": a question about which file/function/class is actually
  relevant, or whether a specific claim about the code is true.
- "prior_context": a question about whether this has been reported/fixed/
  discussed before, and what the outcome was.

Keep questions specific and answerable from code or project history.
Do NOT generate questions that require:
- Access to test files (we don't index tests)
- Specific error logs or runtime data from the reporter
- Information the ticket itself should have provided

BAD: "What specific unicode characters cause the issue?"
     (only the reporter knows this — unanswerable from code/history)
GOOD: "Which functions handle parameter encoding?"
     (answerable by searching the code)

Respond with ONLY a JSON array, no prose, like:
[{{"question": "...", "type": "locate_code"}}, {{"question": "...", "type": "prior_context"}}]

Ticket:
{ticket_text}
"""


EVALUATE_PROMPT = """Given the evidence gathered so far for this one open
question, classify it. Reply with ONLY one word on the first line, then
a REQUIRED evidence summary on the second line:

RESOLVED - the evidence DIRECTLY and SPECIFICALLY answers the question.
  Your summary MUST name the specific files, functions, classes, or
  history items that answer it. "RESOLVED" alone without specifics is
  NOT acceptable. If you cannot name what you found, it is not resolved.
CONTINUE - the search returned results but they do NOT directly answer
  the question. Worth trying a different tool or query.
DEAD_END - the question cannot be answered with the available tools.
  State what you searched for and why nothing matched.

IMPORTANT: Getting search results back does NOT mean the question is
resolved. Results about auth headers do not resolve a question about
cookies. Results about Session.get() do not resolve a question about
async support. Match the SPECIFIC topic of the question, not just
the general area.

Example good summaries:
  RESOLVED
  rewind_body() is in utils.py (not adapters.py); H-203/H-204 show this was closed as working-as-intended
  DEAD_END
  Searched for 'WebSocket' and '101 upgrade' in both code and history; no matches found
  CONTINUE
  Found Session class but no async/await patterns; should try searching for 'asyncio' or 'coroutine'
"""

INVESTIGATE_PROMPT = """You are investigating ONE specific open question
about a ticket. You MUST call exactly one tool (search_code or
search_project_history) right now.

Rules:
- Call a tool immediately. Do NOT respond with text describing what you
  would search for — that is not investigating, that is narrating.
- If a previous attempt on THIS question already used one tool without
  success, try the OTHER tool or a meaningfully different query.
- Do NOT repeat the same search query or tool as a previous attempt.
- Pick the tool that fits the question type:
  - "locate_code" questions -> search_code first
  - "prior_context" questions -> search_project_history first
"""