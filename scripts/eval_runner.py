"""
eval_runner.py — run the golden set through the agent and score results.

Usage (from project root):
    python scripts/eval_runner.py                    # run all 20 cases
    python scripts/eval_runner.py GS-01 GS-05       # run specific cases
    python scripts/eval_runner.py --score-only       # re-score existing results

Produces: data/eval_results.json
"""
# ---------- Path ----------
from __future__ import annotations
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

# ---------- Import ----------
import json, time, re
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from config import DATA_DIR

# ---------- Setup ----------
RESULTS_PATH = DATA_DIR / "eval_results.json"

with open(DATA_DIR / "golden_set.json") as f:
    GOLDEN_SET = {g["id"]: g for g in json.load(f)}

judge_model = ChatAnthropic(model="claude-haiku-4-5", temperature=0)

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


def run_agent_on_ticket(ticket: dict, user_id: str = "U001") -> str:
    """Import and run the agent. Returns the agent's reply string."""
    from ticket_agent import ask

    ticket_id = ticket["id"]
    reply, _ = ask(f"Investigate {ticket_id}", user_id=user_id)
    return reply


def score_result(case: dict, agent_output: str) -> dict:
    """Use LLM-as-judge to score the agent's output against expected behavior."""
    ticket = case["ticket"]
    ticket_text = f"[{ticket['id']}] {ticket['title']}\n{ticket['body']}"
    expected = json.dumps(case["expected_behavior"], indent=2)

    prompt = JUDGE_PROMPT.format(
        ticket_text=ticket_text,
        expected=expected,
        agent_output=agent_output,
    )
    response = judge_model.invoke([HumanMessage(content=prompt)])
    text = response.content.strip()
    text = re.sub(r"^```json|^```|```$", "", text, flags=re.M).strip()
    try:
        scores = json.loads(text)
    except Exception:
        scores = {
            "faithfulness": {"score": 0, "reason": f"Judge parse error: {text[:200]}"},
            "completeness": {"score": 0, "reason": "Judge parse error"},
            "escalation": {"score": 0, "reason": "Judge parse error"},
        }
    return scores


def run_eval(case_ids: list[str] | None = None, score_only: bool = False):
    """Run the full eval pipeline."""
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text())
    else:
        existing = {}

    cases_to_run = case_ids or list(GOLDEN_SET.keys())

    for case_id in cases_to_run:
        case = GOLDEN_SET.get(case_id)
        if not case:
            print(f"  [skip] {case_id} not found in golden set")
            continue

        print(f"\n{'='*60}")
        print(f"  {case_id}: {case['ticket']['title']}")
        print(f"  Primary dimension: {case['primary_dimension']}")

        # Step 1: Run agent (or reuse existing output)
        if score_only and case_id in existing and "agent_output" in existing[case_id]:
            agent_output = existing[case_id]["agent_output"]
            print(f"  [reuse] existing agent output ({len(agent_output)} chars)")
        else:
            ticket = case["ticket"]
            user_id = ticket.get("assigned_to", "U001")
            print(f"  [run] investigating as {user_id}...")
            try:
                agent_output = run_agent_on_ticket(ticket, user_id=user_id)
            except Exception as e:
                agent_output = f"[AGENT ERROR] {type(e).__name__}: {e}"
                print(f"  [error] {agent_output}")

        print(f"  Agent output preview: {agent_output[:150]}...")

        # Step 2: Score with LLM-as-judge
        print(f"  [judge] scoring...")
        scores = score_result(case, agent_output)

        # Step 3: Store
        existing[case_id] = {
            "ticket_id": case["ticket"]["id"],
            "title": case["ticket"]["title"],
            "primary_dimension": case["primary_dimension"],
            "agent_output": agent_output,
            "scores": scores,
        }

        f_score = scores["faithfulness"]["score"]
        c_score = scores["completeness"]["score"]
        e_score = scores["escalation"]["score"]
        print(f"  Faithfulness: {f_score}/5 — {scores['faithfulness']['reason']}")
        print(f"  Completeness: {c_score}/5 — {scores['completeness']['reason']}")
        print(f"  Escalation:   {e_score}/5 — {scores['escalation']['reason']}")

        RESULTS_PATH.write_text(json.dumps(existing, indent=2))
        time.sleep(1)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    all_f, all_c, all_e = [], [], []
    for cid, r in existing.items():
        if cid not in cases_to_run:
            continue
        s = r.get("scores", {})
        if s.get("faithfulness", {}).get("score"):
            all_f.append(s["faithfulness"]["score"])
        if s.get("completeness", {}).get("score"):
            all_c.append(s["completeness"]["score"])
        if s.get("escalation", {}).get("score"):
            all_e.append(s["escalation"]["score"])

    def avg(lst):
        return sum(lst) / len(lst) if lst else 0

    print(f"  Faithfulness:  {avg(all_f):.1f}/5  (n={len(all_f)})")
    print(f"  Completeness:  {avg(all_c):.1f}/5  (n={len(all_c)})")
    print(f"  Escalation:    {avg(all_e):.1f}/5  (n={len(all_e)})")
    print(f"  Overall:       {avg(all_f + all_c + all_e):.1f}/5")
    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--score-only" in args:
        args.remove("--score-only")
        run_eval(case_ids=args or None, score_only=True)
    else:
        run_eval(case_ids=args or None)
