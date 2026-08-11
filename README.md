# Ticket Context Provider

An investigation agent for engineering tickets. Give it a ticket ID and it
breaks the ticket into open questions, searches the codebase and project
history to answer them, and produces a context brief pointing at the
relevant files, past related work, and open unknowns — so whoever picks up
the ticket doesn't start from zero.

It also answers ad-hoc codebase questions and remembers past investigations
per ticket, so follow-up questions in the same thread stay grounded in what
was already found.

## What it does

- **Investigate a ticket** — `"Investigate TICKET-1001"` decomposes the
  ticket into open questions (e.g. "which function handles X", "was this
  reported before"), works through each one using tool calls, and composes a
  markdown brief with per-question verdicts (✅ resolved / 🟡 partial /
  ⚠️ dead end) and file:line pointers.
- **Ask about the code** — `"What does CaseInsensitiveDict do?"` searches the
  indexed codebase and answers grounded in the retrieved source.
- **Follow-up questions** — asked in the same conversation thread, these
  reuse the ticket's saved investigation and history for context.
- **Check status** — `"What's the status of TICKET-1001?"` returns the last
  saved investigation brief for that ticket, if one exists.
- **Access control** — only a ticket's assignee or a user with the
  `maintainer` role can trigger an investigation or view its saved brief.

### Tools available to the agent

- `search_code` — semantic search over a chunked, structure-aware index of
  the codebase (function/class level, with call references).
- `search_project_history` — semantic search over past issues, merged PRs,
  and comments, with open/closed/merged status and links between related
  items.
- `expand_symbol` — given a function/class already found, returns its
  callers and callees (a lightweight call graph) without re-fetching bodies.

## Architecture

```
app/
  main.py             FastAPI backend: /api/chat, /api/conversations, /api/history, /api/users
  ticket_agent.py      LangGraph agent: intent routing → investigate / code QA / status
  prompts.py           All prompt templates (intent classification, decompose, evaluate, judge, ...)
  data_sources.py      Abstraction layer: JsonDataSource (local) or ADODataSource (Azure DevOps)
  ado_source.py        Minimal Azure DevOps REST client (work item lookup)
  conversation_store.py SQLite-backed conversation/thread persistence
  config.py            Env vars, model config, USE_ADO switch
  index.html            Single-file chat UI with a user switcher and thread list
data/
  users.json           Local user roster (id, name, role)
  tickets.json          Local ticket set, used as a fallback / when USE_ADO=false
  code_chunks.json       Pre-built code index consumed by search_code (see scripts/build_code_chunks.py)
  real_history.json      Pulled issue/PR/comment history consumed by search_project_history
  golden_set.json        Eval cases (ticket + expected questions/verdicts/claims)
  investigations.json    Saved investigation briefs (write target of save_investigation)
  eval_results.json      Output of scripts/eval_runner.py
scripts/
  build_code_chunks.py   Chunk a Python repo (by function/class) into data/code_chunks.json
  pull_github_history.py Pull issues/PRs/comments from a GitHub repo into data/real_history.json
  eval_runner.py          Run the golden set through the agent and score with an LLM judge
```

Data access is fully abstracted behind `data_sources.py`: the agent
(`ticket_agent.py`) never touches JSON files, Chroma, or the ADO API
directly, only `DataSource` methods. This is what lets ticket lookups be
swapped between local JSON and Azure DevOps via a single config flag,
without touching the agent or the FastAPI routes.

## Setup

Requires Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(Alternatively, use the provided conda env: `conda env create -f environment.yml`.)

### Environment variables

Create a `.env` file in the project root:

```bash
# Required — the agent + judge model (Anthropic)
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_BASE_URL=            # optional, e.g. for a proxy/gateway

# Optional — used by scripts/pull_github_history.py
GITHUB_TOKEN=ghp_...

# Azure DevOps — required if USE_ADO=True (see below)
ADO_ORG=your-org
ADO_PROJECT=your-project
ADO_PAT=your-personal-access-token
```

### Run the app

```bash
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. Pick a user from the switcher (drives the
access-control checks), then chat — mention a ticket ID (e.g.
`TICKET-1001`, `#1001`, `work item 1001`) to trigger an investigation.

On first run, `JsonDataSource` builds local Chroma indexes for code and
project history under `./chroma_db` (skipped on subsequent runs unless the
underlying data changed).

## Using Azure DevOps

By default the agent looks up tickets from Azure DevOps and falls back to
`data/tickets.json` for anything ADO doesn't have (e.g. the golden-set
tickets used in evals). This is controlled by `USE_ADO` in `app/config.py`
(currently hardcoded `True`; flip it to `False` to run entirely off local
JSON).

To connect a real ADO project:

1. Create a Personal Access Token in Azure DevOps with **Work Items (Read)**
   scope: *User settings → Personal access tokens → New Token*.
2. Set in `.env`:
   ```bash
   ADO_ORG=your-organization-name
   ADO_PROJECT=your-project-name
   ADO_PAT=your-generated-pat
   ```
3. Reference ADO work items by number in chat, e.g. `"Investigate TICKET-4821"`
   for work item `4821` — `ado_source.py` extracts the numeric ID, calls
   `GET /_apis/wit/workitems/{id}`, and maps `System.Title`,
   `System.Description`, `Microsoft.VSTS.Common.AcceptanceCriteria`,
   `Microsoft.VSTS.TCM.ReproSteps`, `System.AssignedTo`, `System.CreatedBy`,
   and `System.State` into the ticket shape the agent expects.
4. `System.AssignedTo`'s display name is matched (case-insensitive
   substring) against `data/users.json` names to resolve access control. A
   work item assigned to someone not in `users.json` maps to a sentinel
   `UNASSIGNED` user — nobody can trigger an investigation on it except a
   `maintainer`.

Code search and project history search always come from the local Chroma
indexes (`data/code_chunks.json`, `data/real_history.json`), regardless of
`USE_ADO` — only ticket lookup is swapped.

## Building the data indexes

**Code index** — chunk a Python repo by function/class for `search_code`:

```bash
python scripts/build_code_chunks.py /path/to/repo            # -> data/code_chunks.json
python scripts/build_code_chunks.py /path/to/repo --include-tests
```

**History index** — pull real issues/PRs/comments for `search_project_history`:

```bash
export GITHUB_TOKEN=ghp_...   # optional, raises the rate limit to 5000/hr
python scripts/pull_github_history.py         # -> data/real_history.json
```

(Currently configured to pull from `psf/requests` — edit `REPO` in
`scripts/pull_github_history.py` to point at a different repository.)

## Running evals

`scripts/eval_runner.py` runs each case in `data/golden_set.json` through
the agent, scores the output with an LLM judge (faithfulness, completeness,
escalation, each 1–5) against the case's expected questions/verdicts/claims,
and writes `data/eval_results.json`.

```bash
python scripts/eval_runner.py                 # run + score every case
python scripts/eval_runner.py GS-01 GS-05      # run + score specific cases
python scripts/eval_runner.py --score-only     # re-score existing agent outputs (no re-run)
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/users` | List available users (for the UI switcher) |
| POST | `/api/chat` | Send a message; `{message, conversation_id?, new_conversation?}`, requires `X-User-Id` header |
| GET | `/api/conversations` | List a user's conversation threads |
| POST | `/api/conversations` | Create a new empty thread |
| DELETE | `/api/conversations/{id}` | Delete a thread (owner-only) |
| GET | `/api/history?conversation_id=` | Get a thread's messages (owner-only) |
| GET | `/api/mode` | Returns `{"mode": "ado"}` or `{"mode": "json"}` |

All endpoints except `/api/users` and `/api/mode` require the `X-User-Id`
header (defaults to `U001` if omitted); conversations and saved
investigation briefs are scoped to the requesting user.
