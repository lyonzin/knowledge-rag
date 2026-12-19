"""Data model and diff helpers for the PR intake gate.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Pure functions only: no network, no filesystem, no subprocess. Everything the
gate reads about a pull request is DATA from the REST API; nothing from the PR
is ever imported, executed or checked out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Optional

BLOCK = "BLOCK"
WARN = "WARN"
INFO = "INFO"
SEVERITY_RANK = {BLOCK: 0, WARN: 1, INFO: 2}

KLASS_PATH = "path"
KLASS_CONTENT = "content"
KLASS_DEPENDENCY = "dependency"
KLASS_HYGIENE = "hygiene"

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
MAX_PATCH_CHARS = 1_000_000
# Regex rules see at most this many characters per line; longer lines block as DIFF_TRUNCATED.
MAX_LINE_CHARS = 2_000
MAX_EVIDENCE_CHARS = 80
MAX_FINDINGS_PER_CODE_AND_FILE = 3


@dataclass(frozen=True)
class ChangedFile:
    """One entry of GET /repos/{r}/pulls/{n}/files (patch is None for binary/huge files)."""

    filename: str
    status: str = "modified"
    additions: int = 0
    deletions: int = 0
    patch: Optional[str] = None
    previous_filename: Optional[str] = None


@dataclass(frozen=True)
class PullRequest:
    """The few PR facts the detectors need; all of it is attacker-influenced text."""

    title: str = ""
    body: str = ""
    author: str = ""
    author_type: str = "User"
    association: str = "NONE"
    is_fork: bool = True
    additions: int = 0
    deletions: int = 0
    changed_files: int = 0
    author_age_days: Optional[int] = None


@dataclass(frozen=True)
class Finding:
    """A single observation. Evidence is always passed through sanitize_inline."""

    code: str
    severity: str
    klass: str
    path: str
    line: int
    message: str
    evidence: str = ""


def sanitize_inline(text: str, limit: int = MAX_EVIDENCE_CHARS) -> str:
    """Render attacker text safely for a markdown code span and for CI logs."""
    out = []
    for char in text[: limit * 3]:
        if char == "`":
            out.append("'")
        elif char == "|":
            out.append("/")
        elif char == " " or char.isprintable():
            out.append(char)
        else:
            out.append("<U+%04X>" % ord(char))
    cleaned = "".join(out).replace("::", ": :")
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def iter_diff_lines(patch: str, is_capped: bool = True) -> Iterator[tuple[str, int, str]]:
    """Yield (tag, new_file_line_no, text) for every line of an API-shaped patch (hunks only).

    is_capped=False walks the whole patch with whole lines, for linear scanners (Unicode, secrets).
    """
    new_no = 0
    source = patch[:MAX_PATCH_CHARS] if is_capped else patch
    for raw in source.split("\n"):
        hunk = HUNK_RE.match(raw)
        if hunk:
            new_no = int(hunk.group(1))
            continue
        tag = raw[:1]
        text = raw[1 : MAX_LINE_CHARS + 1] if is_capped else raw[1:]
        if tag == "+":
            yield "+", new_no, text
            new_no += 1
        elif tag == "-":
            yield "-", new_no, text
        elif tag == " " or raw == "":
            yield " ", new_no, text
            new_no += 1


def added_lines(patch: Optional[str], is_capped: bool = True) -> list[tuple[int, str]]:
    """Added lines of a patch as (line_no, text); capped for regex rules, whole for linear scanners."""
    if not patch:
        return []
    return [(no, text) for tag, no, text in iter_diff_lines(patch, is_capped) if tag == "+"]


def is_truncated(patch: Optional[str]) -> bool:
    """True when regex rules would not see all of the patch (patch or a line over its cap)."""
    if not patch:
        return False
    return len(patch) > MAX_PATCH_CHARS or any(len(raw) > MAX_LINE_CHARS + 1 for raw in patch.split("\n"))


def removed_lines(patch: Optional[str]) -> list[str]:
    """Removed lines of a patch (text only; they have no new-file number)."""
    if not patch:
        return []
    return [text for tag, _, text in iter_diff_lines(patch) if tag == "-"]


def basename(path: str) -> str:
    """Last path segment (GitHub paths always use forward slashes)."""
    return path.rsplit("/", 1)[-1]


def extension(path: str) -> str:
    """Lowercase extension with dot, or the lowercase basename for dotless files (Dockerfile)."""
    name = basename(path).lower()
    return name[name.rfind(".") :] if "." in name[1:] else name


def cap_findings(findings: list[Finding]) -> list[Finding]:
    """Keep at most MAX_FINDINGS_PER_CODE_AND_FILE per (code, path) so output stays bounded."""
    seen: dict[tuple[str, str], int] = {}
    kept = []
    for finding in findings:
        key = (finding.code, finding.path)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= MAX_FINDINGS_PER_CODE_AND_FILE:
            kept.append(finding)
    return kept
