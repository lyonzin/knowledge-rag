"""Read-only GitHub REST client for the PR intake gate (GET only, host allowlist, size and time caps).

By Ailton Rocha (Lyon.) · github.com/lyonzin
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable, Mapping, Optional

from scripts.pr_intake_model import ChangedFile, PullRequest, sanitize_inline
from scripts.pr_intake_policy import API_FILE_CAP

API_ROOT = "https://api.github.com"
PYPI_ROOT = "https://pypi.org/pypi/"
REQUEST_TIMEOUT_S = 20
MAX_RESPONSE_BYTES = 5_000_000
FILES_PER_PAGE = 100
MAX_FILE_PAGES = API_FILE_CAP // FILES_PER_PAGE
LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
STATUS_CONTEXT = "PR Intake"
WORKFLOW_BOT_LOGIN = "github-actions[bot]"
Opener = Callable[..., Any]


WAIVER_PERMISSIONS = frozenset({"admin", "maintain", "write"})


class IntakeError(RuntimeError):
    """Raised for API or input problems; the workflow turns it into a failed status."""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never follow 3xx: urllib would resend the Authorization header to wherever Location points."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


safe_urlopen: Opener = urllib.request.build_opener(NoRedirectHandler).open


def http_get_json(url: str, token: str, opener: Opener = safe_urlopen) -> Any:
    """GET a JSON document from the GitHub API or PyPI; the token is sent to GitHub only."""
    if not url.startswith((API_ROOT + "/", PYPI_ROOT)):
        raise IntakeError("refusing to fetch an unexpected host")
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "pr-intake"}
    if url.startswith(API_ROOT) and token:
        headers["Authorization"] = "Bearer " + token
    try:
        with opener(urllib.request.Request(url, headers=headers, method="GET"), timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read(MAX_RESPONSE_BYTES))
    except urllib.error.HTTPError as exc:
        raise IntakeError("HTTP %d for %s" % (exc.code, sanitize_inline(url, 120)), exc.code) from exc
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise IntakeError("request failed for %s: %s" % (sanitize_inline(url, 120), type(exc).__name__)) from exc


def fetch_changed_files(repo: str, number: int, token: str, opener: Opener = safe_urlopen) -> list[ChangedFile]:
    """Every file of the PR (API cap: 3000), paginated."""
    files: list[ChangedFile] = []
    for page in range(1, MAX_FILE_PAGES + 1):
        url = "%s/repos/%s/pulls/%d/files?per_page=%d&page=%d" % (API_ROOT, repo, number, FILES_PER_PAGE, page)
        batch = http_get_json(url, token, opener)
        files.extend(
            ChangedFile(
                item["filename"],
                item.get("status", "modified"),
                item.get("additions", 0),
                item.get("deletions", 0),
                item.get("patch"),
                item.get("previous_filename"),
            )
            for item in batch
        )
        if len(batch) < FILES_PER_PAGE:
            break
    return files


def build_pull_request(pull: Mapping[str, Any], author_age_days: Optional[int]) -> PullRequest:
    """Map the API payload to the model; fork means the head repo differs from the base repo."""
    head_repo = (pull["head"].get("repo") or {}).get("full_name")
    return PullRequest(
        title=pull.get("title") or "",
        body=pull.get("body") or "",
        author=pull["user"]["login"],
        author_type=pull["user"].get("type", "User"),
        association=pull.get("author_association", "NONE"),
        is_fork=head_repo != pull["base"]["repo"]["full_name"],
        additions=pull.get("additions", 0),
        deletions=pull.get("deletions", 0),
        changed_files=pull.get("changed_files", 0),
        author_age_days=author_age_days,
    )


def fetch_author_age_days(login: str, token: str, now: datetime, opener: Opener = safe_urlopen) -> Optional[int]:
    """Age of a human author's account in days; None for bots, odd logins or when the API does not say."""
    if not LOGIN_RE.match(login):
        return None
    created = http_get_json("%s/users/%s" % (API_ROOT, login), token, opener).get("created_at")
    if not created:
        return None
    return (now - datetime.fromisoformat(created.replace("Z", "+00:00"))).days


def can_waive(repo: str, login: str, token: str, opener: Opener = safe_urlopen) -> bool:
    """True only when the API confirms write, maintain or admin; triage can label but must not waive."""
    if not LOGIN_RE.match(login):
        return False
    try:
        grant = http_get_json("%s/repos/%s/collaborators/%s/permission" % (API_ROOT, repo, login), token, opener)
    except IntakeError:
        return False
    if not isinstance(grant, dict):
        return False
    return grant.get("permission") in WAIVER_PERMISSIONS or grant.get("role_name") in WAIVER_PERMISSIONS


def has_prior_waiver(repo: str, sha: str, token: str, opener: Opener = safe_urlopen) -> bool:
    """True when this workflow already recorded a waiver for exactly this commit."""
    statuses = http_get_json("%s/repos/%s/commits/%s/statuses?per_page=30" % (API_ROOT, repo, sha), token, opener)
    return any(
        s.get("context") == STATUS_CONTEXT
        and (s.get("description") or "").startswith("waived")
        and (s.get("creator") or {}).get("login") == WORKFLOW_BOT_LOGIN
        for s in statuses
    )
