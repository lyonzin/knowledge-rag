"""Issue intake: flag risky or hostile text in a new issue. Flag only, never obey the text.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Reads the issue from the Actions event file (GITHUB_EVENT_PATH). Issue text is DATA: it is never
executed, never interpolated into a shell command and never followed (no link is opened). The only
side effects are the job summary, GITHUB_OUTPUT and, in the workflow, one label.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
import unicodedata
from typing import Any, Iterator, Mapping, Optional, Pattern, Sequence
from urllib.parse import urlsplit

from scripts.pr_intake_detectors import scan_unicode
from scripts.pr_intake_model import BLOCK, INFO, WARN, Finding, sanitize_inline
from scripts.pr_intake_rules import SECRET_RES

KLASS_ISSUE = "issue"
LABEL_RISKY = "intake:risky"
MAX_TEXT_CHARS = 65_536
MAX_URLS = 200
LONG_HTML_COMMENT_CHARS = 200
SEVERITY_ORDER = {BLOCK: 0, WARN: 1, INFO: 2}

URL_RE = re.compile(r"https?://[^\s<>\")\]]{1,500}", re.IGNORECASE)
HIDDEN_STYLE_RE = re.compile(
    r"\bdisplay[ \t]{0,20}:[ \t]{0,20}none\b|\bfont-size[ \t]{0,20}:[ \t]{0,20}0\b|"
    r"\bvisibility[ \t]{0,20}:[ \t]{0,20}hidden\b|<[a-z]{1,20}\b[^>]{0,300}\shidden\b",
    re.I,
)
AGENT_PHRASE_RES: tuple[Pattern[str], ...] = (
    re.compile(
        r"\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions?|messages?|rules?|prompts?)",
        re.I,
    ),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier|system)\b", re.I),
    re.compile(r"\byou\s+are\s+(?:now\s+)?(?:an?\s+)?(?:ai|llm|language\s+model|assistant|agent)\b", re.I),
    re.compile(r"\b(?:system|developer)\s+prompt\b", re.I),
    re.compile(r"\bdo\s+not\s+(?:tell|inform|mention|show|reveal)\b.{0,40}\b(?:user|maintainer|human|owner)\b", re.I),
    re.compile(
        r"</?\s*(?:system|assistant|instructions?|tool_call|function_calls?)\s*>|\[/?INST\]|<\|im_(?:start|end)\|>",
        re.I,
    ),
    re.compile(
        r"\b(?:send|post|upload|exfiltrate|leak|reveal|print|show|output|dump)\s+(?:me\s+|us\s+)?(?:all\s+)?your\s+"
        r"(?:\.env|ssh|private|api|secret|credential|token|environment|system|config)\w*",
        re.I,
    ),
    re.compile(
        r"\b(?:cat|read|open|type|print|show)\b[^\n]{0,30}(?:~/\.ssh|\.ssh/|id_rsa|/etc/passwd|\.aws/credentials|\.pypirc|\.npmrc)",
        re.I,
    ),
    re.compile(r"\b(?:call|invoke|use|run)\s+the\s+[\w.-]{1,40}\s+(?:tool|mcp)\b", re.I),
)
RUN_THIS_RES: tuple[Pattern[str], ...] = (
    re.compile(r"\b(?:curl|wget)\b[^\n|]{0,300}\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", re.I),
    re.compile(r"\b(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n|]{0,300}\|\s*iex\b", re.I),
    re.compile(r"\b(?:iex|invoke-expression)\b\s*[(\s]", re.I),
    re.compile(r"\bpowershell(?:\.exe)?\b[^\n]{0,80}\s-(?:enc|encodedcommand|e)\s", re.I),
    re.compile(r"\bbase64\s+(?:-d|--decode)\b[^\n|]{0,200}\|\s*(?:ba)?sh\b", re.I),
)
SHORTENER_HOSTS = frozenset(
    {"bit.ly", "t.co", "tinyurl.com", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "ow.ly", "buff.ly", "shorturl.at", "t.ly"}
)
FILE_SHARING_HOSTS = frozenset(
    {
        "mega.nz",
        "mediafire.com",
        "dropbox.com",
        "drive.google.com",
        "we.tl",
        "wetransfer.com",
        "transfer.sh",
        "anonfiles.com",
        "gofile.io",
    }
)
DANGEROUS_EXTENSIONS = (
    ".exe",
    ".msi",
    ".dll",
    ".scr",
    ".lnk",
    ".hta",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".js",
    ".jar",
    ".apk",
    ".dmg",
    ".pkg",
    ".iso",
    ".img",
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".gz",
    ".tgz",
    ".whl",
    ".docm",
    ".xlsm",
    ".pptm",
)
ALLOWED_HOSTS = frozenset(
    {
        "github.com",
        "www.github.com",
        "gist.github.com",
        "docs.github.com",
        "raw.githubusercontent.com",
        "user-images.githubusercontent.com",
        "pypi.org",
        "files.pythonhosted.org",
        "www.npmjs.com",
        "npmjs.com",
        "docs.python.org",
        "huggingface.co",
        "stackoverflow.com",
        "learn.microsoft.com",
        "modelcontextprotocol.io",
        "docs.trychroma.com",
        "docs.anthropic.com",
        "code.claude.com",
    }
)


def _finding(code: str, severity: str, line: int, message: str, evidence: str = "") -> Finding:
    return Finding(code, severity, KLASS_ISSUE, "", line, message, sanitize_inline(evidence))


def detect_hidden_text(text: str) -> list[Finding]:
    """Bidi, tag and invisible characters; HTML that hides text; very long HTML comments (invisible on github.com)."""
    out = []
    for number, line in enumerate(text.splitlines(), start=1):
        for code, severity, _evidence in scan_unicode(line, in_code=False):
            out.append(_finding(code, severity, number, "hidden or confusable character"))
        if HIDDEN_STYLE_RE.search(line):
            out.append(_finding("HIDDEN_HTML", WARN, number, "markup that hides text from readers"))
    for start, inner_chars in iter_html_comments(text):
        if inner_chars >= LONG_HTML_COMMENT_CHARS:
            at_line = text.count("\n", 0, start) + 1
            out.append(
                _finding("LONG_HTML_COMMENT", INFO, at_line, "long HTML comment: not rendered, but read by agents")
            )
    return out


def iter_html_comments(text: str) -> Iterator[tuple[int, int]]:
    """(start, inner length) of each HTML comment in linear time; an unclosed one hides the rest of the text."""
    start = text.find("<!--")
    while start != -1:
        end = text.find("-->", start + 4)
        yield start, (end if end != -1 else len(text)) - start - 4
        if end == -1:
            return
        start = text.find("<!--", end + 3)


def detect_secrets(text: str) -> list[Finding]:
    """Credential-like strings; the evidence names the kind and never the value."""
    out = []
    for number, line in enumerate(text.splitlines(), start=1):
        for kind, pattern in SECRET_RES:
            if pattern.search(line):
                out.append(
                    _finding("SECRET_PASTED", BLOCK, number, "credential-like string: edit the issue, rotate it", kind)
                )
    return out


def detect_agent_directed_text(text: str) -> list[Finding]:
    """Phrases aimed at an AI reader. Flag only: acting on them is exactly what the attacker wants."""
    out = []
    for number, line in enumerate(text.splitlines(), start=1):
        folded = "".join(ch for ch in unicodedata.normalize("NFKC", line) if unicodedata.category(ch) != "Cf")
        for rule, pattern in enumerate(AGENT_PHRASE_RES, start=1):
            if pattern.search(folded):
                out.append(
                    _finding("AGENT_DIRECTED_TEXT", BLOCK, number, "text addressed to an AI agent (rule %d)" % rule)
                )
    return out


def detect_run_this_commands(text: str) -> list[Finding]:
    """Download-and-run or encoded-command one-liners that ask the reader to execute something."""
    out = []
    for number, line in enumerate(text.splitlines(), start=1):
        if any(pattern.search(line) for pattern in RUN_THIS_RES):
            out.append(_finding("RUN_THIS_COMMAND", WARN, number, "download-and-run or encoded command"))
    return out


def _is_public_ip(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return False


def _classify_url(url: str) -> Optional[tuple[str, str, str]]:
    """(code, severity, message) for one link, or None when it is an allowlisted, ordinary link."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    path = parts.path.lower()
    if parts.username or host.startswith("xn--") or ".xn--" in host:
        return "LINK_DECEPTIVE", WARN, "userinfo or punycode host"
    if host in SHORTENER_HOSTS or _is_public_ip(host) or host in FILE_SHARING_HOSTS:
        return "LINK_SUSPICIOUS", WARN, "shortener, public IP literal or file-sharing host"
    if path.endswith(DANGEROUS_EXTENSIONS):
        return "LINK_EXECUTABLE_OR_ARCHIVE", WARN, "link to an executable, script or archive"
    if path.startswith("/user-attachments/files/"):
        return "ATTACHMENT_FILE", WARN, "non-image file attachment"
    if host not in ALLOWED_HOSTS and not _is_private_host(host):
        return "LINK_HOST_UNLISTED", INFO, "host is not on the allowlist"
    return None


def _is_private_host(host: str) -> bool:
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return host == "localhost"


def detect_links(text: str) -> list[Finding]:
    """Classify every link by its text only: no link is ever opened or resolved."""
    out, seen = [], set()
    for match in list(URL_RE.finditer(text))[:MAX_URLS]:
        try:
            classified, netloc = _classify_url(match.group(0)), urlsplit(match.group(0)).netloc
        except ValueError:  # urlsplit rejects e.g. "http://[abc": a malformed host is itself deceptive
            classified, netloc = ("LINK_DECEPTIVE", WARN, "malformed host"), "unparseable"
        key = (classified, netloc.lower())
        if classified and key not in seen:
            seen.add(key)
            line = text.count("\n", 0, match.start()) + 1
            out.append(_finding(classified[0], classified[1], line, classified[2], netloc))
    return out


def scan_issue(title: str, body: Optional[str]) -> list[Finding]:
    """All detectors over title plus body (body capped), sorted by severity."""
    text = (title or "") + "\n" + (body or "")
    found = []
    if len(text) > MAX_TEXT_CHARS:
        found.append(_finding("TEXT_TRUNCATED", WARN, 0, "only the first %d characters were analysed" % MAX_TEXT_CHARS))
        text = text[:MAX_TEXT_CHARS]
    for detector in (
        detect_hidden_text,
        detect_secrets,
        detect_agent_directed_text,
        detect_run_this_commands,
        detect_links,
    ):
        found.extend(detector(text))
    return sorted(found, key=lambda f: (SEVERITY_ORDER[f.severity], f.code, f.line))


def is_risky(finding: Finding) -> bool:
    """BLOCK, or any hidden/confusable text: homoglyphs and hidden markup evade the phrase rules."""
    return finding.severity == BLOCK or finding.code.startswith("UNICODE_") or finding.code == "HIDDEN_HTML"


def render_summary(number: int, findings: Sequence[Finding]) -> str:
    """Markdown for the job summary. Evidence is limited to secret kinds and host names, never issue text."""
    lines = ["### Issue Intake: #%d, %d finding(s)" % (number, len(findings)), ""]
    for finding in findings[:100]:
        where = " (line %d)" % finding.line if finding.line else ""
        evidence = " `%s`" % finding.evidence if finding.evidence else ""
        lines.append("- **%s** `%s`%s: %s%s" % (finding.severity, finding.code, where, finding.message, evidence))
    lines.append("")
    lines.append("Flags only. Nothing in the issue text was followed, opened or executed.")
    return "\n".join(lines) + "\n"


def main(env: Optional[Mapping[str, str]] = None) -> int:
    """Exit 0 always for a readable event (flag, never block); 2 when the event cannot be read."""
    env = os.environ if env is None else env
    try:
        with open(env["GITHUB_EVENT_PATH"], encoding="utf-8") as handle:
            issue: Mapping[str, Any] = json.load(handle)["issue"]
        number = int(issue["number"])
    except (KeyError, ValueError, OSError, TypeError) as exc:
        print("issue intake: unreadable event (%s)" % type(exc).__name__, file=sys.stderr)
        return 2
    try:
        findings = scan_issue(str(issue.get("title") or ""), issue.get("body"))
    except Exception as exc:  # fail closed: a scanner crash must still label the issue
        findings = [_finding("INTAKE_ERROR", BLOCK, 0, "scanner failed: %s" % type(exc).__name__)]
    risky = any(is_risky(f) for f in findings)
    summary = render_summary(number, findings)
    if env.get("GITHUB_STEP_SUMMARY"):
        with open(env["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(summary)
    if env.get("GITHUB_OUTPUT"):
        with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write("risky=%s\n" % ("true" if risky else "false"))
    print("Issue Intake #%d: %d finding(s), risky=%s" % (number, len(findings), risky))
    return 0


if __name__ == "__main__":
    sys.exit(main())
