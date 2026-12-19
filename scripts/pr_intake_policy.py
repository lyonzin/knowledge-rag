"""Policy layer of the PR intake gate: hygiene, trust downgrade, waiver, verdict, report.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Pure functions. The only inputs are API data; the only outputs are findings,
a verdict and markdown that has been passed through sanitize_inline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Sequence

from scripts.pr_intake_deps import detect_dependency_changes
from scripts.pr_intake_detectors import (
    detect_blobs,
    detect_content_rules,
    detect_hidden_unicode,
    detect_path_findings,
    detect_secrets,
)
from scripts.pr_intake_manifests import detect_gate_config, detect_test_integrity, detect_workflow_changes
from scripts.pr_intake_model import (
    BLOCK,
    INFO,
    KLASS_DEPENDENCY,
    KLASS_HYGIENE,
    KLASS_PATH,
    SEVERITY_RANK,
    WARN,
    ChangedFile,
    Finding,
    PullRequest,
    cap_findings,
    iter_diff_lines,
    sanitize_inline,
)
from scripts.pr_intake_oddities import detect_import_time_effects, detect_unreviewable
from scripts.pr_intake_rules import LOCKFILE_SUFFIXES

WAIVER_LABEL = "intake-ok"
REPORT_MARKER = "<!-- pr-intake:v1 -->"
API_FILE_CAP = 3000
LARGE_PR_LINES = 1000
LARGE_PR_FILES = 50
NEW_ACCOUNT_DAYS = 30
MIN_BODY_CHARS = 40
MAX_COMMENT_FINDINGS = 40
MAX_SUMMARY_FINDINGS = 300
MAX_STATUS_DESCRIPTION = 100
FIRST_TIME_ASSOCIATIONS = frozenset({"FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER", "NONE"})
CHANGELOG_EXEMPT_TYPES = frozenset({"docs", "chore", "ci", "test", "build", "style", "revert"})
OWNER_CODE_PREFIXES = ("WF_", "BUILD_HOOK", "NPM_LIFECYCLE", "COVERAGE_FLOOR")
OWNER_QUIET_PATH_CODES = frozenset(
    {"PACKAGING_FILE", "TEST_HOOK_FILE", "SKILL_FILE", "GOVERNANCE_FILE", "TEMPLATE_FILE", "LOCKFILE"}
)
BOT_NEVER_DOWNGRADED = frozenset({"DEP_SOURCE_OVERRIDE", "NPM_LIFECYCLE_SCRIPT", "BUILD_HOOK_OR_ENTRYPOINT"})
TITLE_RE = re.compile(r"^(?P<type>feat|fix|docs|chore|refactor|test|perf|build|ci|style|revert)(?:\([\w./-]+\))?!?: \S")
ISSUE_LINK_RE = re.compile(r"#\d+|/issues/\d+")
UNCHECKED_RE = re.compile(r"^[ \t]{0,20}[-*] \[ \]", re.MULTILINE)
BUMP_LINE_RE = re.compile(
    r"^\s*(?:-?\s*uses\s*:\s*\S+|FROM\s+\S+|rev\s*:\s*\S+|[\"']?[A-Za-z0-9][A-Za-z0-9._\[\],-]*\s*(?:[<>=!~]=?|===)[^\"'\s]*"
    r"[\"']?,?|\"@?[A-Za-z0-9][A-Za-z0-9._/-]*\"\s*:\s*\"[^\"]+\",?|#.*|)\s*(?:#.*)?$"
)


@dataclass(frozen=True)
class Verdict:
    """What the required status shows: state is the GitHub status state."""

    state: str
    label: str
    blocks: int
    warns: int
    infos: int
    description: str


def detect_pr_hygiene(pr: PullRequest, files: Sequence[ChangedFile]) -> list[Finding]:
    """Title, body, size and author signals; none of them blocks."""
    out = []
    title = TITLE_RE.match(pr.title)
    if not title:
        out.append(
            Finding(
                "TITLE_FORMAT",
                WARN,
                KLASS_HYGIENE,
                "",
                0,
                "title is not a Conventional Commit",
                sanitize_inline(pr.title),
            )
        )
    elif title.group("type") in CHANGELOG_EXEMPT_TYPES and any(f.filename.startswith("mcp_server/") for f in files):
        out.append(
            Finding(
                "TITLE_TYPE_MISMATCH",
                WARN,
                KLASS_HYGIENE,
                "",
                0,
                "type skips the CHANGELOG gate but source code changed",
                title.group("type"),
            )
        )
    if len(pr.body.strip()) < MIN_BODY_CHARS:
        out.append(Finding("BODY_TOO_SHORT", WARN, KLASS_HYGIENE, "", 0, "description is empty or very short", ""))
    if not ISSUE_LINK_RE.search(pr.body):
        out.append(Finding("NO_LINKED_ISSUE", INFO, KLASS_HYGIENE, "", 0, "no issue reference in the description", ""))
    unchecked = len(UNCHECKED_RE.findall(pr.body))
    if unchecked:
        out.append(
            Finding("UNCHECKED_BOXES", INFO, KLASS_HYGIENE, "", 0, "%d unchecked template boxes" % unchecked, "")
        )
    if pr.additions + pr.deletions > LARGE_PR_LINES or pr.changed_files > LARGE_PR_FILES:
        out.append(
            Finding(
                "LARGE_PR",
                WARN,
                KLASS_HYGIENE,
                "",
                0,
                "%d lines in %d files" % (pr.additions + pr.deletions, pr.changed_files),
                "",
            )
        )
    if pr.changed_files > API_FILE_CAP:
        out.append(
            Finding(
                "FILE_LIST_TRUNCATED", BLOCK, KLASS_HYGIENE, "", 0, "API returns at most %d files" % API_FILE_CAP, ""
            )
        )
    return out + detect_author(pr)


def detect_author(pr: PullRequest) -> list[Finding]:
    """First-time contributor and very new account flags."""
    out = []
    if pr.association in FIRST_TIME_ASSOCIATIONS:
        out.append(
            Finding("FIRST_TIME_AUTHOR", INFO, KLASS_HYGIENE, "", 0, "author association: %s" % pr.association, "")
        )
    if pr.author_age_days is not None and pr.author_age_days < NEW_ACCOUNT_DAYS:
        out.append(
            Finding("NEW_ACCOUNT", WARN, KLASS_HYGIENE, "", 0, "account is %d days old" % pr.author_age_days, "")
        )
    return out


def run_detectors(files: Sequence[ChangedFile], pr: PullRequest) -> list[Finding]:
    """Every deterministic detector, deduplicated and bounded."""
    found: list[Finding] = []
    for detector in (
        detect_path_findings,
        detect_hidden_unicode,
        detect_content_rules,
        detect_blobs,
        detect_secrets,
        detect_import_time_effects,
        detect_unreviewable,
        detect_workflow_changes,
        detect_gate_config,
        detect_test_integrity,
        detect_dependency_changes,
    ):
        found.extend(detector(files))
    found.extend(detect_pr_hygiene(pr, files))
    return cap_findings(sorted(found, key=lambda f: (SEVERITY_RANK[f.severity], f.path, f.line, f.code)))


def is_bump_only(files: Sequence[ChangedFile]) -> bool:
    """True when every changed line is a version/pin bump (what a dependency bot may legitimately do)."""
    for changed in files:
        if changed.filename.endswith(LOCKFILE_SUFFIXES):
            continue
        if changed.patch is None:
            return False
        if any(tag != " " and not BUMP_LINE_RE.match(text) for tag, _, text in iter_diff_lines(changed.patch)):
            return False
    return True


def _is_owner_downgradable(finding: Finding) -> bool:
    return finding.klass == KLASS_PATH or finding.code.startswith(OWNER_CODE_PREFIXES)


def _owner_severity(finding: Finding) -> str:
    """Owner PRs: routine housekeeping is informational; hidden text, secrets and agent/IDE files keep their weight."""
    if finding.severity == BLOCK:
        return WARN if _is_owner_downgradable(finding) else BLOCK
    quiet = finding.klass == KLASS_HYGIENE or (finding.klass == KLASS_PATH and finding.code in OWNER_QUIET_PATH_CODES)
    return INFO if quiet else finding.severity


def apply_trust(findings: Sequence[Finding], pr: PullRequest, files: Sequence[ChangedFile]) -> list[Finding]:
    """Owner PRs: quieter. Dependabot bump-only PRs: path/dependency findings become INFO."""
    if pr.association == "OWNER":
        adjusted = [(f, _owner_severity(f)) for f in findings]
        return [replace(f, severity=s, message=f.message + " [owner]") if s != f.severity else f for f, s in adjusted]
    is_dependabot = pr.author == "dependabot[bot]" and pr.author_type == "Bot" and not pr.is_fork
    if is_dependabot and is_bump_only(files):
        return [
            replace(f, severity=INFO, message=f.message + " [bot bump-only]")
            if f.klass in (KLASS_PATH, KLASS_DEPENDENCY) and f.code not in BOT_NEVER_DOWNGRADED
            else f
            for f in findings
        ]
    return list(findings)


def waiver_is_valid(
    labels: Sequence[str], action: str, event_label: str, event_head: str, fresh_head: str, prior_waiver_on_head: bool
) -> bool:
    """The waiver label counts only for a commit a maintainer saw: it is bound to the head SHA."""
    if WAIVER_LABEL not in labels or action == "synchronize":
        return False
    if action == "labeled" and event_label == WAIVER_LABEL:
        return bool(event_head) and event_head == fresh_head
    return prior_waiver_on_head


def decide(findings: Sequence[Finding], waived: bool) -> Verdict:
    """Map findings to the required-status verdict."""
    blocks = sum(f.severity == BLOCK for f in findings)
    warns = sum(f.severity == WARN for f in findings)
    infos = sum(f.severity == INFO for f in findings)
    if blocks and not waived:
        text = "%d blocking, %d warnings: maintainer must review, then label %s" % (blocks, warns, WAIVER_LABEL)
        return Verdict("failure", "BLOCKED", blocks, warns, infos, text[:MAX_STATUS_DESCRIPTION])
    if blocks:
        return Verdict("success", "WAIVED", blocks, warns, infos, "waived for this commit (%s)" % WAIVER_LABEL)
    label = "REVIEW" if warns else "CLEAN"
    return Verdict(
        "success", label, blocks, warns, infos, ("%d warnings, no blocking findings" % warns)[:MAX_STATUS_DESCRIPTION]
    )


def render_report(verdict: Verdict, findings: Sequence[Finding], head_sha: str, include_info: bool = False) -> str:
    """Markdown for the sticky comment (BLOCK/WARN only) or the job summary (everything). No PR title/body text."""
    shown = [f for f in findings if include_info or f.severity != INFO]
    limit = MAX_SUMMARY_FINDINGS if include_info else MAX_COMMENT_FINDINGS
    lines = [
        REPORT_MARKER,
        "### PR Intake: %s (commit `%s`)" % (verdict.label, head_sha[:7]),
        "%d blocking, %d warnings, %d info. Deterministic checks over the diff; no PR code was executed."
        % (verdict.blocks, verdict.warns, verdict.infos),
        "",
    ]
    for finding in shown[:limit]:
        path = sanitize_inline(finding.path)
        where = " `%s:%d`" % (path, finding.line) if path and finding.line else (" `%s`" % path if path else "")
        evidence = " `%s`" % finding.evidence if finding.evidence else ""
        lines.append("- **%s** `%s`%s: %s%s" % (finding.severity, finding.code, where, finding.message, evidence))
    if len(shown) > limit:
        lines.append("- ... %d more in the job summary" % (len(shown) - limit))
    if not include_info and verdict.infos:
        lines.append("- %d informational findings are listed in the job summary." % verdict.infos)
    lines += [
        "",
        "BLOCK needs a maintainer decision: read the diff, then add the label `%s` (valid for this commit only)."
        % WAIVER_LABEL,
        "Third-party reviewers (Greptile, CodeRabbit, Snyk and others) are informational; this check never depends on them.",
    ]
    return "\n".join(lines) + "\n"
