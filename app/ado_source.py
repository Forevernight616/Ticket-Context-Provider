import base64
import json
import re
from urllib.request import Request, urlopen
from urllib.error import HTTPError


class ADOClient:
    """Simple client for Azure DevOps work item lookups."""

    def __init__(self, org: str, project: str, pat: str):
        self._base = f"https://dev.azure.com/{org}/{project}/_apis"
        token = base64.b64encode(f":{pat}".encode()).decode()
        self._auth = f"Basic {token}"

    def get_work_item(self, work_item_id: str) -> dict | None:
        """Fetch a single work item by numeric ID. Returns a dict matching
        the ticket format the agent expects, or None if not found."""

        url = f"{self._base}/wit/workitems/{work_item_id}?api-version=7.1"

        req = Request(
            url,
            headers={
                "Authorization": self._auth,
                "Accept": "application/json",
            },
        )

        try:
            with urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read())
        except HTTPError as e:
            if e.code == 404:
                return None
            print(f"  [ADO] Error {e.code} fetching #{work_item_id}")
            return None
        except Exception as e:
            print(f"  [ADO] Failed to fetch #{work_item_id}: {e}")
            return None

        fields = data.get("fields", {})

        # Strip HTML tags from description fields
        body_parts = []
        for field_name in (
            "System.Description",
            "Microsoft.VSTS.Common.AcceptanceCriteria",
            "Microsoft.VSTS.TCM.ReproSteps",
        ):
            raw = fields.get(field_name, "") or ""
            clean = re.sub(r"<[^>]+>", "", raw).strip()
            if clean:
                body_parts.append(clean)

        # Extract assigned user's display name
        assigned = fields.get("System.AssignedTo") or {}
        assigned_name = (
            assigned.get("displayName", "") if isinstance(assigned, dict) else ""
        )

        created = fields.get("System.CreatedBy") or {}
        reporter = (
            created.get("displayName", "unknown")
            if isinstance(created, dict)
            else "unknown"
        )

        return {
            "id": f"TICKET-{work_item_id}",
            "title": fields.get("System.Title", "(no title)"),
            "body": "\n\n".join(body_parts) or "(no description)",
            "assigned_to": assigned_name,
            "reporter": reporter,
            "status": fields.get("System.State", "unknown"),
        }
