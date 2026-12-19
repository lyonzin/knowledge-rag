"""Oddity detectors for the PR intake gate: import-time effects and diffs a human cannot review.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Pure functions over the unified diff the REST API returns; nothing from the PR is opened or run.
"""

from __future__ import annotations

import re
from typing import Sequence

from scripts.pr_intake_model import (
    BLOCK,
    INFO,
    KLASS_CONTENT,
    KLASS_PATH,
    WARN,
    ChangedFile,
    Finding,
    added_lines,
    basename,
    extension,
    is_truncated,
    sanitize_inline,
)
from scripts.pr_intake_rules import DOC_EXTS, IMAGE_EXTS, IMPORT_TIME_FILES, IMPORT_TIME_RE, LOCKFILE_SUFFIXES

LONG_LINE_CHARS = 1_000
LARGE_CHANGE_LINES = 1_500
SYMLINK_TARGET_RE = re.compile(r"^(?:\.\./|/|~/|[A-Za-z]:\\)\S*$")
NO_NEWLINE_MARKER = "\\ No newline at end of file"
PATCHED_STATUSES = ("added", "modified", "changed")


def detect_import_time_effects(files: Sequence[ChangedFile]) -> list[Finding]:
    """Top-level network or process calls in files that run on import."""
    out = []
    for changed in files:
        if basename(changed.filename) not in IMPORT_TIME_FILES:
            continue
        for number, text in added_lines(changed.patch):
            if IMPORT_TIME_RE.match(text):
                out.append(
                    Finding(
                        "IMPORT_TIME_EFFECT",
                        WARN,
                        KLASS_CONTENT,
                        changed.filename,
                        number,
                        "network or process call at import time",
                        sanitize_inline(text.strip()),
                    )
                )
    return out


def _is_symlink_like(changed: ChangedFile) -> bool:
    lines = added_lines(changed.patch)
    marker = changed.patch is not None and NO_NEWLINE_MARKER in changed.patch
    return changed.status == "added" and marker and len(lines) == 1 and bool(SYMLINK_TARGET_RE.match(lines[0][1]))


def _content(changed: ChangedFile, code: str, severity: str, message: str) -> Finding:
    return Finding(code, severity, KLASS_CONTENT, changed.filename, 0, message, "")


def detect_unreviewable(files: Sequence[ChangedFile]) -> list[Finding]:
    """Diffs the API did not return, minified lines, huge changes and symlink-looking files."""
    out = []
    for changed in files:
        is_lockfile = changed.filename.endswith(LOCKFILE_SUFFIXES)
        is_image = extension(changed.filename) in IMAGE_EXTS
        if changed.patch is None and changed.status in PATCHED_STATUSES and not (is_lockfile or is_image):
            out.append(_content(changed, "UNREVIEWABLE_DIFF", BLOCK, "no patch returned (binary, empty or too large)"))
        if is_truncated(changed.patch):
            out.append(_content(changed, "DIFF_TRUNCATED", BLOCK, "patch or line too long for the content rules"))
        is_prose = extension(changed.filename) in DOC_EXTS
        if not is_prose and any(len(text) >= LONG_LINE_CHARS for _, text in added_lines(changed.patch)):
            out.append(_content(changed, "LONG_LINE", WARN, "minified or generated line"))
        if changed.additions >= LARGE_CHANGE_LINES and not is_lockfile:
            out.append(_content(changed, "LARGE_CHANGE", INFO, "%d lines added" % changed.additions))
        if _is_symlink_like(changed):
            message = "single-line file that looks like a link target"
            out.append(Finding("POSSIBLE_SYMLINK", WARN, KLASS_PATH, changed.filename, 0, message, ""))
    return out
