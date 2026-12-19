"""Pattern tables for the PR intake gate (paths, content, Unicode, packages).

By Ailton Rocha (Lyon.) · github.com/lyonzin

Tuning lives here on purpose: change a severity or add a path without touching
detector logic. Every pattern is linear (no nested quantifiers) because the
gate runs with a privileged token over attacker-controlled text.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Pattern

from scripts.pr_intake_model import BLOCK, INFO, WARN


class PathRule(NamedTuple):
    """First matching rule wins; the regex runs against the repo-relative path."""

    pattern: Pattern[str]
    code: str
    severity: str
    why: str


def _path(pattern: str, code: str, severity: str, why: str) -> PathRule:
    return PathRule(re.compile(pattern, re.IGNORECASE), code, severity, why)


PATH_RULES: tuple[PathRule, ...] = (
    _path(
        r"^\.(claude|cursor|windsurf|gemini|codex|continue|roo|aider|clinerules|cursorrules)",
        "AGENT_FILE",
        BLOCK,
        "AI-agent project file: hooks, MCP servers or instructions run or steer a coding agent",
    ),
    _path(r"(^|/)(claude|agents|gemini|qwen)\.md$", "AGENT_FILE", BLOCK, "agent instruction file"),
    _path(r"(^|/)\.mcp\.json$", "AGENT_FILE", BLOCK, "MCP server definition read by coding agents"),
    _path(
        r"^\.github/(copilot-instructions\.md|instructions/|prompts/|chatmodes/|agents/)",
        "AGENT_FILE",
        BLOCK,
        "agent instruction file",
    ),
    _path(r"^\.(vscode|idea|devcontainer)", "IDE_FILE", BLOCK, "IDE/devcontainer file can run commands on open"),
    _path(
        r"(^|/)\.(envrc|npmrc|yarnrc|yarnrc\.yml|pypirc|netrc|condarc)$|(^|/)pip\.conf$",
        "ENV_REDIRECT",
        BLOCK,
        "registry, credential or environment redirection",
    ),
    _path(r"(^|/)\.gitmodules$|^\.git(hooks|config)", "GIT_CONFIG", BLOCK, "git submodule or config file"),
    _path(
        r"(^|/)setup\.py$|\.pth$|(^|/)(sitecustomize|usercustomize|hatch_build)\.py$",
        "AUTOEXEC_FILE",
        BLOCK,
        "runs at build or interpreter start",
    ),
    _path(
        r"(^|/)\.pre-commit-config\.yaml$", "AUTOEXEC_FILE", BLOCK, "runs on the maintainer's machine at commit time"
    ),
    _path(r"(^|/)(tox\.ini|noxfile\.py|Makefile|justfile)$", "AUTOEXEC_FILE", WARN, "task runner entry point"),
    _path(
        r"^\.github/(ISSUE_TEMPLATE/|PULL_REQUEST_TEMPLATE|FUNDING\.yml)",
        "TEMPLATE_FILE",
        WARN,
        "templates steer what the maintainer reads",
    ),
    _path(
        r"^\.github/(workflows|actions)/",
        "WORKFLOW_FILE",
        BLOCK,
        "CI definition: a PR can edit the gate that judges it",
    ),
    _path(
        r"^\.github/(CODEOWNERS|dependabot\.ya?ml|codecov\.ya?ml|scripts/)|^(CODEOWNERS|codecov\.ya?ml)$|^docs/CODEOWNERS$",
        "GATE_FILE",
        BLOCK,
        "review or gate configuration",
    ),
    _path(r"^scripts/(check_|pr_intake|issue_intake)", "GATE_FILE", BLOCK, "gate implementation"),
    _path(r"baseline[^/]*\.(json|txt)$", "GATE_FILE", BLOCK, "baseline data used by a gate"),
    _path(
        r"^(\.coveragerc|\.?ruff\.toml|mypy\.ini|pytest\.ini|setup\.cfg)$",
        "GATE_FILE",
        BLOCK,
        "linter/test gate config",
    ),
    _path(r"(^|/)conftest\.py$", "TEST_HOOK_FILE", WARN, "conftest runs at collection time in CI and locally"),
    _path(
        r"(^|/)(uv\.lock|poetry\.lock|Pipfile\.lock|package-lock\.json|npm-shrinkwrap\.json|yarn\.lock|pnpm-lock\.yaml|"
        r"Cargo\.lock|requirements[^/]*\.lock)$",
        "LOCKFILE",
        WARN,
        "lockfiles decide what gets installed and cannot be reviewed line by line",
    ),
    _path(
        r"^(pyproject\.toml|requirements[^/]*\.txt|npm/|(.*/)?package\.json|Dockerfile|docker-compose|"
        r"install\.(sh|ps1|py)|smithery\.yaml|glama\.json)",
        "PACKAGING_FILE",
        WARN,
        "build, install or dependency surface",
    ),
    _path(
        r"^skills/|^mcp_server/(assistants|skills_bundle|skills_cli)\.py$",
        "SKILL_FILE",
        WARN,
        "text installed into users' coding agents",
    ),
    _path(r"^(SECURITY|LICENSE|CODE_OF_CONDUCT|CONTRIBUTING)(\.md)?$", "GOVERNANCE_FILE", WARN, "governance document"),
    _path(r"\.(pkl|pickle|joblib|dill)$", "PICKLE_FILE", BLOCK, "pickle-family file executes code when loaded"),
    _path(
        r"\.(exe|dll|so|dylib|pyd|bin|com|scr|msi|apk|jar|class|whl|egg|zip|tar|gz|tgz|bz2|xz|7z|rar|iso|dmg|deb|rpm|"
        r"node|wasm)$",
        "BINARY_FILE",
        BLOCK,
        "binary, archive or executable cannot be reviewed as text",
    ),
    _path(
        r"\.(npy|npz|pt|ckpt|h5|hdf5|onnx|safetensors|svg)$", "OPAQUE_FILE", WARN, "opaque data or active image format"
    ),
    _path(r"\.(png|jpe?g|gif|webp|ico|bmp)$", "IMAGE_FILE", INFO, "image"),
)

DOC_EXTS = frozenset({".md", ".rst", ".txt", ".adoc", ".mdx"})
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp"})
LOCKFILE_SUFFIXES = (".lock", "package-lock.json")
PY_EXTS = frozenset({".py", ".pyi"})
JS_EXTS = frozenset({".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx"})
SHELL_EXTS = frozenset({".sh", ".bash", ".zsh", ".ps1", ".psm1", ".bat", ".cmd", ".command"})
CONFIG_EXTS = frozenset({".yml", ".yaml", ".toml", ".json", ".cfg", ".ini"})
BUILD_NAMES = frozenset({"dockerfile", "makefile", ".mk"})
SCRIPT_EXTS = PY_EXTS | JS_EXTS | SHELL_EXTS | CONFIG_EXTS | BUILD_NAMES


class ContentRule(NamedTuple):
    """Regex run on one added line; applies to the extension groups listed."""

    code: str
    severity: str
    pattern: Pattern[str]
    why: str
    exts: frozenset[str]


def _content(code: str, severity: str, pattern: str, why: str, exts: frozenset[str]) -> ContentRule:
    return ContentRule(code, severity, re.compile(pattern), why, exts)


CONTENT_RULES: tuple[ContentRule, ...] = (
    _content(
        "DYNAMIC_EXEC",
        WARN,
        r"(?<![\w.])(?:eval|exec|compile)\s*\(|\b__import__\s*\(",
        "dynamic code execution primitive",
        PY_EXTS,
    ),
    _content(
        "OS_EXEC",
        WARN,
        r"\bos\.(?:system|popen|spawn\w*|exec\w+|startfile)\s*\(",
        "process execution through os",
        PY_EXTS,
    ),
    _content(
        "SHELL_TRUE",
        WARN,
        r"\bsubprocess\.\w{1,40}\([^)]{0,300}\bshell[ \t]{0,20}=[ \t]{0,20}True",
        "subprocess with shell=True",
        PY_EXTS,
    ),
    _content(
        "UNSAFE_DESERIALIZE",
        WARN,
        r"\b(?:pickle|cPickle|dill|cloudpickle|marshal|shelve)\.(?:loads?|Unpickler)\b|\byaml\.(?:unsafe_load|load)\s*\(",
        "deserialization that can execute code",
        PY_EXTS,
    ),
    _content(
        "NATIVE_LOAD",
        WARN,
        r"\bctypes\.(?:CDLL|cdll|windll|WinDLL|oledll)\b|\bffi\.dlopen\b",
        "native library loading",
        PY_EXTS,
    ),
    _content(
        "DECODE_PRIMITIVE",
        WARN,
        r"\b(?:base64\.(?:b64|b32|b16|a85|b85|urlsafe_b64)decode|zlib\.decompress|bz2\.decompress|lzma\.decompress)\b",
        "decoder commonly used to hide a payload",
        PY_EXTS,
    ),
    _content(
        "PERSISTENCE_PATH",
        WARN,
        r"\.ssh\b|authorized_keys|\.bashrc|\.zshrc|crontab|CurrentVersion\\Run|\\Startup\b|schtasks|launchctl|systemctl",
        "touches a persistence or credential location",
        PY_EXTS | SHELL_EXTS | JS_EXTS,
    ),
    _content(
        "SHELL_PIPE",
        WARN,
        r"\b(?:curl|wget)\b[^|\n]{0,300}\|[ \t]{0,20}(?:sudo[ \t]{1,20})?(?:ba|z|da)?sh\b|Invoke-Expression|\biex\b|"
        r"-EncodedCommand|"
        r"FromBase64String|DownloadString\(",
        "download-and-execute or encoded command",
        SHELL_EXTS | CONFIG_EXTS | BUILD_NAMES | PY_EXTS,
    ),
    _content(
        "JS_EXEC",
        WARN,
        r"\bnew\s+Function\s*\(|(?<![\w.])eval\s*\(|\bchild_process\b|\bprocess\.binding\b|\batob\s*\(",
        "dynamic execution in JavaScript",
        JS_EXTS,
    ),
)

BLOB_RE = re.compile(r"[A-Za-z0-9+/]{120,}={0,2}")
HEX_ESCAPES_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){24,}")
IMPORT_TIME_RE = re.compile(
    r"^(?:requests|urllib|socket|http\.client|subprocess|webbrowser|smtplib|ftplib|os\.system)\b"
)
IMPORT_TIME_FILES = frozenset({"__init__.py", "conftest.py", "sitecustomize.py", "usercustomize.py"})

SECRET_RES: tuple[tuple[str, Pattern[str]], ...] = (
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{50,}\b")),
    ("openai-style-key", re.compile(r"\bsk-[A-Za-z0-9_-]{32,}\b")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{20,}\b")),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    ("pypi-token", re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{20,}")),
    ("npm-token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
)

BIDI_CONTROLS = (
    frozenset(range(0x202A, 0x202F)) | frozenset(range(0x2066, 0x206A)) | frozenset({0x200E, 0x200F, 0x061C})
)
TAG_CHARS = frozenset(range(0xE0000, 0xE0080))
INVISIBLES = (
    frozenset({0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x180E, 0x00AD, 0x034F, 0x115F, 0x1160, 0x3164, 0xFFA0})
    | frozenset(range(0x2061, 0x2065))
    | frozenset(range(0x206A, 0x2070))
)
VARIATION_SELECTORS = frozenset(range(0xFE00, 0xFE10)) | frozenset(range(0xE0100, 0xE01F0))
CONFUSABLE_SCRIPTS = frozenset({"CYRILLIC", "GREEK", "ARMENIAN", "COPTIC", "CHEROKEE"})

WORKFLOW_RULES: tuple[tuple[str, str, Pattern[str], str], ...] = (
    (
        "WF_DANGEROUS_TRIGGER",
        BLOCK,
        re.compile(r"\b(?:pull_request_target|workflow_run|issue_comment|pull_request_review_comment)\b"),
        "privileged or comment-driven trigger",
    ),
    (
        "WF_PERMISSION_WRITE",
        BLOCK,
        re.compile(
            r"\bwrite-all\b|^\s*(?:contents|actions|packages|pull-requests|issues|id-token|statuses|checks|"
            r"security-events|deployments|pages|attestations)\s*:\s*write\b"
        ),
        "write permission added",
    ),
    ("WF_SECRET_REF", BLOCK, re.compile(r"\bsecrets\.[A-Za-z_]|\bsecrets:\s*inherit\b"), "secret referenced"),
    ("WF_SELF_HOSTED", BLOCK, re.compile(r"\bself-hosted\b"), "self-hosted runner"),
    (
        "WF_GATE_DISABLED",
        BLOCK,
        re.compile(r"^\s*if\s*:\s*(?:\$\{\{\s*)?false\b"),
        "job disabled with a constant false",
    ),
    ("WF_GATE_SOFTENED", WARN, re.compile(r"\bcontinue-on-error\s*:\s*true\b"), "failure is ignored"),
    ("WF_CACHE_USE", WARN, re.compile(r"\buses\s*:\s*actions/cache\b"), "cache can be poisoned across runs"),
    ("WF_SCHEDULE", WARN, re.compile(r"^\s*-?\s*cron\s*:"), "scheduled run"),
)
USES_RE = re.compile(r"^\s*-?\s*uses\s*:\s*(?P<ref>[^\s#]+)")
PINNED_SHA_RE = re.compile(r"@[0-9a-f]{40}$")
FIRST_PARTY_ACTION_RE = re.compile(r"^(?:actions|github)/")
# Two steps keep it linear: find each ${{ }} body once, then look for a sink inside that short body only.
EXPRESSION_RE = re.compile(r"\$\{\{([^}]{0,300})\}\}")
INJECTION_SINK_RE = re.compile(
    r"\bgithub\.event\.(?:issue|pull_request|comment|review|review_comment|discussion|head_commit|commits|pages)\b"
    r"[^}]{0,300}\b(?:title|body|message|label|name|email|ref|head_ref)\b|\bgithub\.head_ref\b"
)
ENV_ASSIGN_RE = re.compile(r"^\s*[A-Z][A-Z0-9_]*\s*:\s")

GATE_CONFIG_KEY_RE = re.compile(
    r"^\s*(?:fail_under|addopts|filterwarnings|strict|ignore_errors|ignore_missing_imports|disallow_\w+|warn_\w+|"
    r"per-file-ignores|extend-ignore|ignore|select|minversion|testpaths|markers)\s*="
)
FAIL_UNDER_RE = re.compile(r"^\s*fail_under\s*=\s*(\d+(?:\.\d+)?)")
TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_\w+")
TEST_BYPASS_RE = re.compile(
    r"@pytest\.mark\.(?:skip|xfail)\b|\bunittest\.skip\b|\bcollect_ignore\b|--deselect|--ignore\b"
)
TEST_SKIPIF_RE = re.compile(r"@pytest\.mark\.skipif\b|\bpytest\.(?:skip|xfail|importorskip)\s*\(")
