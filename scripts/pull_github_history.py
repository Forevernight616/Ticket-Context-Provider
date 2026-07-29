"""
pull_github_history.py — pull real issues, PRs, and comments from psf/requests.

Usage:
    export GITHUB_TOKEN=ghp_your_token_here
    python scripts/pull_github_history.py

Produces: data/real_history.json

Requires a GitHub Personal Access Token (free) for 5,000 requests/hour
instead of 60. Create one at:
  github.com → Settings → Developer settings → Personal access tokens
  → Fine-grained tokens → Generate (no special permissions needed)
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
import json, os, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from config import TOKEN, DATA_DIR

# ---------- Config ----------
REPO = "psf/requests"
BASE = f"https://api.github.com/repos/{REPO}"
OUT_PATH = DATA_DIR / "real_history.json"

# How many items to pull (adjust if you want more/fewer)
MAX_ISSUES = 40  # closed issues, sorted by most comments
MAX_PRS = 20  # merged PRs, sorted by most recently updated
MAX_COMMENTS = 3  # top N comments per issue/PR (keeps file size sane)


def api_get(url: str) -> dict | list:
    """Make a GitHub API request with auth and rate-limit handling."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"

    req = Request(url, headers=headers)
    try:
        with urlopen(req) as resp:
            remaining = resp.headers.get("X-RateLimit-Remaining", "?")
            if remaining != "?" and int(remaining) < 10:
                print(f"  [warn] Only {remaining} API requests remaining")
            return json.loads(resp.read())
    except HTTPError as e:
        if e.code == 403:
            reset = e.headers.get("X-RateLimit-Reset", "")
            print(f"\n  [error] Rate limited. Reset at unix timestamp {reset}")
            print(f"  Set GITHUB_TOKEN for 5000 req/hr instead of 60.")
            sys.exit(1)
        raise


def pull_issues() -> list[dict]:
    """Pull closed issues sorted by most comments (most discussed = richest context)."""
    print(f"Pulling top {MAX_ISSUES} closed issues by comment count...")
    items = []
    page = 1
    per_page = min(MAX_ISSUES, 100)

    while len(items) < MAX_ISSUES:
        url = (
            f"{BASE}/issues?state=closed&sort=comments&direction=desc"
            f"&per_page={per_page}&page={page}"
        )
        batch = api_get(url)
        if not batch:
            break

        for item in batch:
            # GitHub's issues endpoint includes PRs — skip them here
            if "pull_request" in item:
                continue
            items.append(item)
            if len(items) >= MAX_ISSUES:
                break

        page += 1
        time.sleep(0.5)  # gentle rate limiting

    print(f"  Got {len(items)} issues")
    return items


def pull_prs() -> list[dict]:
    """Pull recently updated merged PRs."""
    print(f"Pulling top {MAX_PRS} merged PRs...")
    items = []
    page = 1
    per_page = min(MAX_PRS, 100)

    while len(items) < MAX_PRS:
        url = (
            f"{BASE}/pulls?state=closed&sort=updated&direction=desc"
            f"&per_page={per_page}&page={page}"
        )
        batch = api_get(url)
        if not batch:
            break

        for pr in batch:
            if pr.get("merged_at"):  # only actually merged PRs
                items.append(pr)
            if len(items) >= MAX_PRS:
                break

        page += 1
        time.sleep(0.5)

    print(f"  Got {len(items)} merged PRs")
    return items


def pull_comments(issue_number: int) -> list[dict]:
    """Pull top N comments for a specific issue/PR."""
    url = f"{BASE}/issues/{issue_number}/comments?per_page={MAX_COMMENTS}"
    try:
        comments = api_get(url)
        time.sleep(0.3)
        return comments[:MAX_COMMENTS]
    except Exception as e:
        print(f"  [warn] Couldn't pull comments for #{issue_number}: {e}")
        return []


def transform_issue(item: dict, comments: list[dict]) -> list[dict]:
    """Transform a GitHub issue + its comments into our history format."""
    records = []

    # The issue itself
    issue_id = f"GH-{item['number']}"
    body = (item.get("body") or "")[:1000]  # cap at 1000 chars

    # Extract referenced files from body (crude but useful)
    import re

    referenced_files = list(set(re.findall(r"[\w]+\.py", body)))

    records.append(
        {
            "id": issue_id,
            "type": "issue",
            "status": "closed",
            "date": item["created_at"][:10],
            "title": item["title"],
            "body": body,
            "referenced_files": referenced_files[:5],
            "referenced_symbols": [],
            "resolved_by": None,
            "labels": [l["name"] for l in item.get("labels", [])],
        }
    )

    # Comments as separate records (linked to parent)
    for i, comment in enumerate(comments):
        comment_body = (comment.get("body") or "")[:500]
        if not comment_body.strip():
            continue
        records.append(
            {
                "id": f"GH-{item['number']}-C{i+1}",
                "type": "comment",
                "status": "n/a",
                "date": comment["created_at"][:10],
                "title": f"Comment on #{item['number']}",
                "body": comment_body,
                "referenced_files": [],
                "referenced_symbols": [],
                "parent": issue_id,
            }
        )

    return records


def transform_pr(pr: dict, comments: list[dict]) -> list[dict]:
    """Transform a GitHub PR + its comments into our history format."""
    records = []

    pr_id = f"GH-PR-{pr['number']}"
    body = (pr.get("body") or "")[:1000]

    import re

    referenced_files = list(set(re.findall(r"[\w]+\.py", body)))

    records.append(
        {
            "id": pr_id,
            "type": "pr",
            "status": "merged",
            "date": pr["merged_at"][:10],
            "title": pr["title"],
            "body": body,
            "referenced_files": referenced_files[:5],
            "referenced_symbols": [],
            "closes": None,
            "labels": [l["name"] for l in pr.get("labels", [])],
        }
    )

    for i, comment in enumerate(comments):
        comment_body = (comment.get("body") or "")[:500]
        if not comment_body.strip():
            continue
        records.append(
            {
                "id": f"GH-PR-{pr['number']}-C{i+1}",
                "type": "comment",
                "status": "n/a",
                "date": comment["created_at"][:10],
                "title": f"Comment on PR #{pr['number']}",
                "body": comment_body,
                "referenced_files": [],
                "referenced_symbols": [],
                "parent": pr_id,
            }
        )

    return records


def main():
    if not TOKEN:
        print("WARNING: No GITHUB_TOKEN set. Using unauthenticated access (60 req/hr).")

    # Check rate limit first
    rate = api_get("https://api.github.com/rate_limit")
    remaining = rate["resources"]["core"]["remaining"]
    limit = rate["resources"]["core"]["limit"]
    print(f"Rate limit: {remaining}/{limit} remaining\n")

    if remaining < 100:
        print(
            f"Only {remaining} requests remaining. Set GITHUB_TOKEN for higher limit."
        )
        if remaining < 20:
            print("Too few requests remaining. Exiting.")
            sys.exit(1)

    # Pull data
    issues = pull_issues()
    prs = pull_prs()

    # Transform with comments
    all_records = []

    print(f"\nPulling comments for {len(issues)} issues...")
    for i, issue in enumerate(issues):
        comments = pull_comments(issue["number"])
        records = transform_issue(issue, comments)
        all_records.extend(records)
        if (i + 1) % 10 == 0:
            print(f"  processed {i + 1}/{len(issues)} issues")

    print(f"\nPulling comments for {len(prs)} PRs...")
    for i, pr in enumerate(prs):
        comments = pull_comments(pr["number"])
        records = transform_pr(pr, comments)
        all_records.extend(records)
        if (i + 1) % 10 == 0:
            print(f"  processed {i + 1}/{len(prs)} PRs")

    # Save
    OUT_PATH.write_text(json.dumps(all_records, indent=2, ensure_ascii=False))

    # Summary
    issues_count = sum(1 for r in all_records if r["type"] == "issue")
    pr_count = sum(1 for r in all_records if r["type"] == "pr")
    comment_count = sum(1 for r in all_records if r["type"] == "comment")
    print(f"\n{'='*50}")
    print(f"Wrote {len(all_records)} total records to {OUT_PATH}")
    print(f"  {issues_count} issues")
    print(f"  {pr_count} merged PRs")
    print(f"  {comment_count} comments")

if __name__ == "__main__":
    main()
