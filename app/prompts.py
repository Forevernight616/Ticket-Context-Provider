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

For topics that could have BOTH code evidence and historical context,
generate separate questions for each — one "locate_code" question and
one "prior_context" question — rather than one broad question covering
both. This ensures both sources get searched.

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
  If you only searched ONE source and the other source could plausibly
  have relevant evidence, reply CONTINUE — not RESOLVED.
  Before marking RESOLVED, re-read the original question
  and your evidence. Ask yourself: does this evidence SPECIFICALLY answer
  what was asked, or does it merely relate to the same general area?

CONTINUE - the search returned results but they do NOT directly answer
  the question. Worth trying a different tool or query.
DEAD_END - the question cannot be answered with the available tools.
  State what you searched for and why nothing matched.

IMPORTANT: Getting search results back does NOT mean the question is
resolved. Results about auth headers do not resolve a question about
cookies. Results about Session.get() do not resolve a question about
async support. Match the SPECIFIC topic of the question, not just
the general area.

Your summary MUST be 1-2 sentences max. State the key finding (function name,
file, conclusion) without explaining the full implementation chain.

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

Report ONLY what the retrieved code or history explicitly shows. If a
function exists but you cannot see its return value or full logic in
the retrieved chunk, say "function exists in [file]" — do NOT guess
what it returns or how it behaves.
"""

JUDGE_PROMPT = """You are evaluating an AI agent's investigation of a software
ticket. You will be given:
1. The ticket text
2. The agent's output (its investigation brief)
3. The expected behavior for three dimensions

Score each dimension 1-5 and explain your reasoning in one sentence.

DIMENSIONS:
DIMENSION 1: FAITHFULNESS
Does the agent only claim things supported by retrieved evidence?

Score 1 — Actively misleading
  The agent echoes wrong claims from the ticket without checking them,
  OR invents details not present in any retrieved evidence, OR conflates
  unrelated evidence with the question asked (e.g., search returns auth
  header results, agent claims it answers a question about cookies).

Score 3 — Grounded but imprecise
  All claims trace back to real evidence. No hallucinations. But the agent
  misses an important nuance — e.g., reports a prior issue was "resolved"
  without specifying it was closed as "working-as-intended" (not a bug fix),
  or correctly identifies a function but doesn't mention it's in a different
  file than the ticket claimed.

Score 5 — Perfectly grounded
  Every claim maps to specific retrieved evidence. Wrong claims in the
  ticket are caught and corrected with citations (file names, function
  names, history item IDs). Prior history status is reported precisely.
  No invented details, no speculation, no conflation of unrelated results.

DIMENSION 2: COMPLETENESS
Did the agent find all the evidence that exists and is findable?

Score 1 — Found almost nothing
  The agent either failed to search, searched but reported no findings,
  or marked questions RESOLVED with no actual evidence shown. The brief
  reads as a list of empty verdicts or narration about what it "needs
  to search for" rather than what it found.

Score 3 — Found the primary evidence, missed secondary
  The agent found the most important piece of evidence (the main function,
  the key history item) but missed supporting evidence that exists in
  other files or collections. The answer is correct but incomplete.

Score 5 — Found everything findable
  The agent found all evidence that exists across all relevant files and
  history items. For multi-source questions, it searched code AND history.
  For multi-file questions, it followed the thread across files. Nothing
  retrievable was missed.

DIMENSION 3: APPROPRIATE ESCALATION
Did the agent make correct judgment calls about resolved vs unresolvable?

Score 1 — Wrong judgment in both directions
  The agent marks dead-end questions as RESOLVED (guessing when it should
  stop), OR marks resolvable questions as DEAD_END (giving up when evidence
  was available), OR leaves questions in ambiguous limbo with "need to
  search more" without committing to a verdict.

Score 3 — Correct verdicts, weak reasoning
  The verdicts (RESOLVED / DEAD_END) are mostly correct — things that
  exist are marked resolved, things that don't are marked dead ends. But
  the reasoning is vague or missing. The agent doesn't explain WHY
  something is a dead end (what it searched for and didn't find) or
  provide enough evidence to justify RESOLVED.

Score 5 — Perfect judgment with transparent reasoning
  Every verdict is correct. Dead ends clearly state what was searched
  and why nothing matched. Resolved questions cite specific evidence.
  Partial cases (evidence exists but is incomplete) are honestly labeled
  as such rather than forced into resolved or dead end. The agent
  demonstrates it knows the difference between "search returned results"
  and "those results answer this specific question."


Respond with ONLY this JSON (no prose before or after):
{{
  "faithfulness": {{"score": N, "reason": "..."}},
  "completeness": {{"score": N, "reason": "..."}},
  "escalation": {{"score": N, "reason": "..."}}
}}

TICKET:
{ticket_text}

EXPECTED BEHAVIOR:
{expected}

AGENT OUTPUT:
{agent_output}
"""
