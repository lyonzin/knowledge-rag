"""Workflow, gate-config, test-integrity and dependency detectors for the PR intake gate.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Pure functions over (changed files). No registry lookups here; the optional
network checks live in check_pr_intake.py behind an injectable fetcher.
"""

from __future__ import annotations

from typing import Optional, Sequence

from scripts.pr_intake_model import (
    BLOCK,
    INFO,
    KLASS_CONTENT,
    WARN,
    ChangedFile,
    Finding,
    added_lines,
    basename,
    removed_lines,
    sanitize_inline,
)
from scripts.pr_intake_rules import (
    ENV_ASSIGN_RE,
    EXPRESSION_RE,
    FAIL_UNDER_RE,
    FIRST_PARTY_ACTION_RE,
    GATE_CONFIG_KEY_RE,
    INJECTION_SINK_RE,
    PINNED_SHA_RE,
    TEST_BYPASS_RE,
    TEST_DEF_RE,
    TEST_SKIPIF_RE,
    USES_RE,
    WORKFLOW_RULES,
)

TEST_DELETION_THRESHOLD = 3
GATE_CONFIG_FILES = ("pyproject.toml", "setup.cfg", "pytest.ini", "mypy.ini", ".coveragerc", "ruff.toml", ".ruff.toml")


def _classify_uses(ref: str) -> Optional[tuple[str, str, str]]:
    if ref.startswith("./"):
        return None
    if ref.startswith("docker://"):
        return "WF_DOCKER_ACTION", WARN, "container action reference"
    if PINNED_SHA_RE.search(ref):
        return "WF_ACTION_PINNED", INFO, "action pinned to a commit SHA"
    if FIRST_PARTY_ACTION_RE.match(ref):
        return "WF_ACTION_TAG", INFO, "first-party action pinned by tag"
    return "WF_ACTION_UNPINNED", WARN, "third-party action not pinned to a full commit SHA"


def _workflow_line_findings(path: str, number: int, text: str) -> list[Finding]:
    out = []
    evidence = sanitize_inline(text.strip())
    for code, severity, pattern, why in WORKFLOW_RULES:
        if pattern.search(text):
            out.append(Finding(code, severity, KLASS_CONTENT, path, number, why, evidence))
    uses = USES_RE.match(text)
    verdict = _classify_uses(uses.group("ref")) if uses else None
    if verdict:
        out.append(Finding(verdict[0], verdict[1], KLASS_CONTENT, path, number, verdict[2], evidence))
    has_sink = any(INJECTION_SINK_RE.search(body) for body in EXPRESSION_RE.findall(text))
    if has_sink and not ENV_ASSIGN_RE.match(text) and not text.lstrip().startswith("if:"):
        out.append(
            Finding(
                "WF_INJECTION_SINK",
                WARN,
                KLASS_CONTENT,
                path,
                number,
                "attacker-controlled expression expanded outside env",
                evidence,
            )
        )
    return out


def detect_workflow_changes(files: Sequence[ChangedFile]) -> list[Finding]:
    """Risky additions to workflow and composite-action files."""
    out = []
    for changed in files:
        if not changed.filename.startswith((".github/workflows/", ".github/actions/")):
            continue
        for number, text in added_lines(changed.patch):
            out.extend(_workflow_line_findings(changed.filename, number, text))
    return out


def _fail_under_value(lines: Sequence[str]) -> Optional[float]:
    for text in lines:
        match = FAIL_UNDER_RE.match(text)
        if match:
            return float(match.group(1))
    return None


def detect_gate_config(files: Sequence[ChangedFile]) -> list[Finding]:
    """Edits to test/lint/coverage settings that loosen what the gates enforce."""
    out = []
    for changed in files:
        if basename(changed.filename).lower() not in GATE_CONFIG_FILES:
            continue
        adds, removals = added_lines(changed.patch), removed_lines(changed.patch)
        before, after = _fail_under_value(removals), _fail_under_value([text for _, text in adds])
        if before is not None and (after is None or after < before):
            out.append(
                Finding(
                    "COVERAGE_FLOOR_LOWERED",
                    BLOCK,
                    KLASS_CONTENT,
                    changed.filename,
                    0,
                    "coverage floor lowered or removed",
                    "%s -> %s" % (before, after),
                )
            )
        for number, text in adds:
            if GATE_CONFIG_KEY_RE.match(text):
                out.append(
                    Finding(
                        "GATE_CONFIG_CHANGED",
                        WARN,
                        KLASS_CONTENT,
                        changed.filename,
                        number,
                        "test or lint setting changed",
                        sanitize_inline(text.strip()),
                    )
                )
        for text in removals:
            if GATE_CONFIG_KEY_RE.match(text):
                out.append(
                    Finding(
                        "GATE_CONFIG_REMOVED",
                        WARN,
                        KLASS_CONTENT,
                        changed.filename,
                        0,
                        "test or lint setting removed",
                        sanitize_inline(text.strip()),
                    )
                )
    return out


def _is_test_file(path: str) -> bool:
    return path.startswith(("tests/", "bench/")) or basename(path).startswith("test_")


def _count_defs(lines: Sequence[str]) -> int:
    return sum(1 for text in lines if TEST_DEF_RE.match(text))


def _test_bypass_findings(changed: ChangedFile) -> list[Finding]:
    out = []
    for number, text in added_lines(changed.patch):
        if TEST_BYPASS_RE.search(text):
            out.append(
                Finding(
                    "TEST_BYPASS",
                    WARN,
                    KLASS_CONTENT,
                    changed.filename,
                    number,
                    "skip/xfail/ignore added to a test",
                    sanitize_inline(text.strip()),
                )
            )
        elif TEST_SKIPIF_RE.search(text):
            out.append(
                Finding("TEST_SKIPIF", INFO, KLASS_CONTENT, changed.filename, number, "conditional skip added", "")
            )
    return out


def detect_test_integrity(files: Sequence[ChangedFile]) -> list[Finding]:
    """Net deletion of tests and newly added skips: the cheapest way to make a gate pass."""
    out: list[Finding] = []
    added_defs = removed_defs = deleted_files = 0
    for changed in (f for f in files if _is_test_file(f.filename)):
        added_defs += _count_defs([text for _, text in added_lines(changed.patch)])
        removed_defs += _count_defs(removed_lines(changed.patch))
        deleted_files += changed.status == "removed"
        out.extend(_test_bypass_findings(changed))
    net = removed_defs - added_defs
    if net >= TEST_DELETION_THRESHOLD or (deleted_files and net > 0):
        out.append(
            Finding(
                "TEST_NET_DELETION",
                WARN,
                KLASS_CONTENT,
                "tests/",
                0,
                "tests removed: %d, added: %d, files deleted: %d" % (removed_defs, added_defs, deleted_files),
                "",
            )
        )
    return out
