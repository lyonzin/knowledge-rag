"""PR intake gate: read-only fetch of PR data from the REST API, deterministic analysis, report.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Runs from the BASE branch inside a `pull_request_target` workflow (see
.github/workflows/pr-intake.yml). It never checks out, imports or executes
anything from the pull request: the diff is data returned by the API.

Local use, no checkout of the PR:
    GH_TOKEN=... python -m scripts.check_pr_intake --repo OWNER/NAME --pr 123
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from scripts.pr_intake_github import (
    API_ROOT,
    IntakeError,
    Opener,
    build_pull_request,
    can_waive,
    fetch_author_age_days,
    fetch_changed_files,
    has_prior_waiver,
    http_get_json,
    safe_urlopen,
)
from scripts.pr_intake_model import sanitize_inline
from scripts.pr_intake_policy import (
    WAIVER_LABEL,
    Verdict,
    apply_trust,
    decide,
    render_report,
    run_detectors,
    waiver_is_valid,
)
from scripts.pr_intake_pypi import enrich_new_dependencies

REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
EXIT_OK = 0
EXIT_BLOCKED = 1
EXIT_ERROR = 2


def write_outputs(env: Mapping[str, str], verdict: Verdict, reports: tuple[str, str], head_sha: str) -> None:
    """Hand the verdict to the workflow via GITHUB_OUTPUT; comment text goes to a file, full report to the job summary."""
    comment, summary = reports
    temp = env.get("RUNNER_TEMP", "")
    if temp:
        with open(os.path.join(temp, "intake.md"), "w", encoding="utf-8") as handle:
            handle.write(comment)
    if env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(summary)
    if env.get("GITHUB_OUTPUT"):
        with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write(
                "state=%s\ndescription=%s\nhead_sha=%s\nhas_comment=%s\n"
                % (verdict.state, verdict.description, head_sha, "true" if temp and comment else "false")
            )


def analyse(
    repo: str, number: int, event: Mapping[str, Any], token: str, now: datetime, opener: Opener
) -> tuple[Verdict, tuple[str, str], str]:
    """Fetch, detect, apply policy; returns (verdict, (comment, summary) markdown, head sha analysed)."""
    pull = http_get_json("%s/repos/%s/pulls/%d" % (API_ROOT, repo, number), token, opener)
    head = pull["head"]["sha"]
    files = fetch_changed_files(repo, number, token, opener)
    if http_get_json("%s/repos/%s/pulls/%d" % (API_ROOT, repo, number), token, opener)["head"]["sha"] != head:
        return Verdict("pending", "STALE", 0, 0, 0, "head moved while analysing; a newer run follows"), ("", ""), head
    pr = build_pull_request(pull, fetch_author_age_days(pull["user"]["login"], token, now, opener))
    detected = run_detectors(files, pr)
    findings = apply_trust(detected, pr, files) + enrich_new_dependencies(detected, now, opener)
    labels = [item["name"] for item in pull.get("labels", [])]
    verdict = decide(findings, is_waived(repo, event, labels, head, token, opener))
    return verdict, (render_report(verdict, findings, head), render_report(verdict, findings, head, True)), head


def is_waived(repo: str, event: Mapping[str, Any], labels: list[str], head: str, token: str, opener: Opener) -> bool:
    """Waiver bound to the head commit; on the labeling event the applier must hold write access or more."""
    action = event.get("action", "local")
    label = (event.get("label") or {}).get("name", "")
    if action == "labeled" and label == WAIVER_LABEL:
        if not can_waive(repo, (event.get("sender") or {}).get("login", ""), token, opener):
            return False
    event_head = (event.get("pull_request") or {}).get("head", {}).get("sha", "")
    prior = has_prior_waiver(repo, head, token, opener)
    return waiver_is_valid(labels, action, label, event_head, head, prior)


def main(
    argv: Optional[Sequence[str]] = None,
    env: Optional[Mapping[str, str]] = None,
    opener: Opener = safe_urlopen,
) -> int:
    """Entry point: 0 clean/review/waived/pending, 1 blocked, 2 input or API error."""
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description="PR intake gate (read-only)")
    parser.add_argument("--repo", default=env.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--pr", type=int, default=0)
    args = parser.parse_args(argv)
    event: Mapping[str, Any] = {}
    if env.get("GITHUB_EVENT_PATH") and not args.pr:
        with open(env["GITHUB_EVENT_PATH"], encoding="utf-8") as handle:
            event = json.load(handle)
    number = args.pr or int(event.get("pull_request", {}).get("number", 0))
    if not REPO_RE.match(args.repo) or number <= 0:
        print("usage: --repo OWNER/NAME --pr N (or run inside a pull_request_target event)", file=sys.stderr)
        return EXIT_ERROR
    try:
        verdict, reports, head = analyse(
            args.repo, number, event, env.get("GH_TOKEN", ""), datetime.now(timezone.utc), opener
        )
    except IntakeError as exc:
        print("intake error: " + sanitize_inline(str(exc), 200), file=sys.stderr)
        return EXIT_ERROR
    write_outputs(env, verdict, reports, head)
    print(
        "PR Intake %s: %d blocking, %d warnings (waiver label: %s)"
        % (verdict.label, verdict.blocks, verdict.warns, WAIVER_LABEL)
    )
    if not env.get("GITHUB_OUTPUT"):
        print(reports[1])
    return EXIT_BLOCKED if verdict.state == "failure" else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
