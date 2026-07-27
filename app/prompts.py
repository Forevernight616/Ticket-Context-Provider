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

Respond with ONLY a JSON array, no prose, like:
[{{"question": "...", "type": "locate_code"}}, {{"question": "...", "type": "prior_context"}}]

Ticket:
{ticket_text}
"""


EVALUATE_PROMPT = """Given the evidence gathered so far for this one open
question, classify it. Reply with ONLY one word on the first line, then an
optional one-line evidence summary on the second line:

RESOLVED - the evidence clearly answers the question.
CONTINUE - inconclusive so far, worth trying a different tool/angle.
DEAD_END - unlikely to be resolvable with the available tools.
"""

INVESTIGATE_PROMPT = (
    "You are investigating ONE specific open question about a ticket. "
    "Call exactly one tool (search_code or search_project_history) that "
    "best fits this question. If a previous attempt on THIS question "
    "already used one tool without success, try the other tool or a "
    "meaningfully different query -- do not repeat the same search."
)
