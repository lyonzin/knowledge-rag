"""Path, Unicode and content detectors for the PR intake gate.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Each detector is a pure function: (changed files) -> findings. They read the
unified diff the REST API returns and never open, import or run anything from
the pull request.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Sequence

from scripts.pr_intake_model import (
    BLOCK,
    KLASS_CONTENT,
    KLASS_PATH,
    WARN,
    ChangedFile,
    Finding,
    added_lines,
    extension,
    sanitize_inline,
)
from scripts.pr_intake_rules import (
    BIDI_CONTROLS,
    BLOB_RE,
    CONFUSABLE_SCRIPTS,
    CONTENT_RULES,
    DOC_EXTS,
    HEX_ESCAPES_RE,
    INVISIBLES,
    LOCKFILE_SUFFIXES,
    PATH_RULES,
    PY_EXTS,
    SCRIPT_EXTS,
    SECRET_RES,
    TAG_CHARS,
    VARIATION_SELECTORS,
    PathRule,
)

MAX_PATH_CHARS = 200
HIDDEN_CODES = BIDI_CONTROLS | TAG_CHARS | INVISIBLES | VARIATION_SELECTORS


def match_path_rule(path: str) -> Optional[PathRule]:
    """First path rule matching the repo-relative path, if any."""
    for rule in PATH_RULES:
        if rule.pattern.search(path):
            return rule
    return None


def describe_odd_path(path: str) -> str:
    """Return why a path is unusual (traversal, backslash, control chars, absurd length) or ''."""
    if ".." in path.split("/") or path.startswith(("/", "-")) or "\\" in path:
        return "path traversal or non-POSIX separator"
    if len(path) > MAX_PATH_CHARS or not path.isprintable():
        return "unprintable or very long path"
    return ""


def detect_path_findings(files: Sequence[ChangedFile]) -> list[Finding]:
    """Sensitive, binary and unusual paths (also checks the old name of renames)."""
    out = []
    for changed in files:
        odd = describe_odd_path(changed.filename)
        if odd:
            out.append(
                Finding("PATH_ODD", BLOCK, KLASS_PATH, changed.filename, 0, odd, sanitize_inline(changed.filename))
            )
        for name in (changed.filename, changed.previous_filename or ""):
            rule = match_path_rule(name) if name else None
            if rule:
                note = " (deleted)" if changed.status == "removed" else ""
                out.append(
                    Finding(
                        rule.code,
                        rule.severity,
                        KLASS_PATH,
                        changed.filename,
                        0,
                        rule.why + note,
                        sanitize_inline(name),
                    )
                )
                break
    return out


def _allowed_hidden(cp: int, text: str, idx: int, is_first_char: bool) -> bool:
    """Legitimate uses: BOM at file start, emoji presentation selector and emoji ZWJ sequences."""
    prev_wide = idx > 0 and ord(text[idx - 1]) > 0x2000
    next_wide = idx + 1 < len(text) and ord(text[idx + 1]) > 0x2000
    if cp == 0xFEFF:
        return is_first_char
    if cp in (0xFE0E, 0xFE0F):
        return prev_wide
    return cp == 0x200D and prev_wide and next_wide


def _classify_hidden(cp: int, in_code: bool) -> tuple[str, str]:
    if cp in BIDI_CONTROLS:
        return "UNICODE_BIDI", BLOCK
    if cp in TAG_CHARS:
        return "UNICODE_TAG", BLOCK
    return "UNICODE_INVISIBLE", BLOCK if in_code else WARN


def mixed_script_tokens(text: str) -> list[str]:
    """Words that mix Latin letters with a confusable script (Cyrillic, Greek, ...)."""
    found = []
    for token in re.findall(r"\w+", text):
        if token.isascii():
            continue
        scripts = {unicodedata.name(ch, "?").split(" ")[0] for ch in token if ch.isalpha()}
        if "LATIN" in scripts and scripts & CONFUSABLE_SCRIPTS:
            found.append(token)
    return found


def scan_unicode(text: str, in_code: bool, is_file_start: bool = False) -> list[tuple[str, str, str]]:
    """(code, severity, evidence) for hidden or confusable characters in one line of text."""
    if text.isascii():
        return []
    hits = []
    for idx, char in enumerate(text):
        cp = ord(char)
        if cp in HIDDEN_CODES and not _allowed_hidden(cp, text, idx, is_file_start and idx == 0):
            code, severity = _classify_hidden(cp, in_code)
            hits.append((code, severity, sanitize_inline(text[max(0, idx - 20) : idx + 20])))
    for token in mixed_script_tokens(text):
        hits.append(("UNICODE_CONFUSABLE", BLOCK if in_code else WARN, sanitize_inline(token)))
    return hits


def detect_hidden_unicode(files: Sequence[ChangedFile]) -> list[Finding]:
    """Trojan-source style characters in file names and added lines."""
    out = []
    for changed in files:
        in_code = extension(changed.filename) in SCRIPT_EXTS
        for code, severity, evidence in scan_unicode(changed.filename, True):
            out.append(
                Finding(code, severity, KLASS_CONTENT, changed.filename, 0, "hidden character in file name", evidence)
            )
        for number, text in added_lines(changed.patch, is_capped=False):
            for code, severity, evidence in scan_unicode(text, in_code, is_file_start=number == 1):
                out.append(
                    Finding(
                        code,
                        severity,
                        KLASS_CONTENT,
                        changed.filename,
                        number,
                        "hidden or confusable character",
                        evidence,
                    )
                )
    return out


def detect_content_rules(files: Sequence[ChangedFile]) -> list[Finding]:
    """Execution and obfuscation primitives in added lines (tripwire, not a sandbox)."""
    out = []
    for changed in files:
        ext = extension(changed.filename)
        for number, text in added_lines(changed.patch):
            line = unicodedata.normalize("NFKC", text) if ext in PY_EXTS else text
            for rule in CONTENT_RULES:
                if ext in rule.exts and rule.pattern.search(line):
                    out.append(
                        Finding(
                            rule.code,
                            rule.severity,
                            KLASS_CONTENT,
                            changed.filename,
                            number,
                            rule.why,
                            sanitize_inline(text.strip()),
                        )
                    )
    return out


def detect_blobs(files: Sequence[ChangedFile]) -> list[Finding]:
    """Long encoded blobs and escape runs in non-documentation files."""
    out = []
    for changed in files:
        if extension(changed.filename) in DOC_EXTS or changed.filename.endswith(LOCKFILE_SUFFIXES):
            continue
        for number, text in added_lines(changed.patch):
            if BLOB_RE.search(text) or HEX_ESCAPES_RE.search(text):
                out.append(
                    Finding(
                        "ENCODED_BLOB",
                        WARN,
                        KLASS_CONTENT,
                        changed.filename,
                        number,
                        "long base64-like or escaped byte run",
                        sanitize_inline(text.strip(), 40),
                    )
                )
    return out


def detect_secrets(files: Sequence[ChangedFile]) -> list[Finding]:
    """Credential patterns in added lines; evidence never echoes the secret."""
    out = []
    for changed in files:
        for number, text in added_lines(changed.patch, is_capped=False):
            for kind, pattern in SECRET_RES:
                if pattern.search(text):
                    out.append(
                        Finding(
                            "SECRET_IN_DIFF",
                            BLOCK,
                            KLASS_CONTENT,
                            changed.filename,
                            number,
                            "credential-like string added",
                            kind,
                        )
                    )
    return out
