"""Dependency, build-hook, npm and base-image detectors for the PR intake gate.

By Ailton Rocha (Lyon.) · github.com/lyonzin

Pure functions over (changed files). Registry lookups (age, existence, licence)
live in check_pr_intake.py behind an injectable fetcher.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from scripts.pr_intake_model import (
    BLOCK,
    INFO,
    KLASS_DEPENDENCY,
    WARN,
    ChangedFile,
    Finding,
    added_lines,
    basename,
    removed_lines,
    sanitize_inline,
)

MIN_TYPOSQUAT_NAME_LEN = 5
REQ_LINE_RE = re.compile(
    r"""^\s*["']?(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(?P<spec>(?:[<>=!~]=?|===|@)[^"'#;]*)?"""
    r"""(?:;[^"'#]*)?["']?\s*,?\s*(?:#.*)?$"""
)
REQUIREMENTS_SOURCE_RE = re.compile(r"://|\bgit\+|^\s*-[if]\b|--(?:index-url|extra-index-url|find-links|trusted-host)")
PYPROJECT_SOURCE_RE = re.compile(
    r"^\s*(?:index-url|extra-index-url|find-links|trusted-host)\s*=|\[\[?tool\.uv\.(?:sources|index)|"
    r"\[tool\.poetry\.source|allow-direct-references|\b(?:git|url|path)\s*=\s*[\"']"
)
PYPROJECT_HOOK_RE = re.compile(
    r"^\s*(?:requires|build-backend)\s*=|^\s*\[(?:tool\.hatch\.build[^\]]*hooks|tool\.setuptools\.cmdclass|"
    r"project\.(?:gui-)?scripts|project\.entry-points[^\]]*|tool\.poetry\.(?:scripts|plugins))"
)
ENTRYPOINT_RE = re.compile(r"^\s*[A-Za-z0-9_.-]+\s*=\s*[\"'][A-Za-z0-9_.]+:[A-Za-z0-9_.]+[\"']\s*$")
NPM_LIFECYCLE_RE = re.compile(
    r"\"(?:preinstall|install|postinstall|prepare|prepack|postpack|prepublish|prepublishOnly|publish|postpublish|"
    r"preuninstall|postuninstall)\"\s*:"
)
NPM_DEP_RE = re.compile(r"^\s*\"(?P<name>@?[A-Za-z0-9][A-Za-z0-9._/-]*)\"\s*:\s*\"(?P<spec>[^\"]+)\"\s*,?\s*$")
NPM_SPEC_RE = re.compile(r"^(?:[~^<>=*]|\d|latest\b|git|http|file:|github:|npm:|link:|workspace:)")
NPM_META_KEYS = frozenset(
    "version name description main license author homepage type module types node npm registry access url email directory tag".split()
)
DOCKER_FROM_RE = re.compile(r"^\s*FROM\s+(?P<image>\S+)", re.IGNORECASE)
DOCKER_ADD_URL_RE = re.compile(r"^\s*ADD\s+https?://", re.IGNORECASE)
KNOWN_PACKAGES = frozenset(
    """
    chromadb pymupdf fastembed mcp numpy requests beautifulsoup4 python-docx openpyxl python-pptx watchdog pyyaml
    onnxruntime onnxruntime-gpu pytest pytest-cov pytest-benchmark pytest-memray pytest-rerunfailures ruff mypy
    hypothesis interrogate radon vulture pre-commit bandit semgrep pip-audit coverage griffe build twine hatchling
    setuptools wheel pip urllib3 certifi charset-normalizer idna packaging typing-extensions pydantic pydantic-core
    attrs click rich tqdm httpx aiohttp pandas scipy scikit-learn torch transformers tokenizers huggingface-hub onnx
    sentence-transformers flask fastapi uvicorn starlette django sqlalchemy lxml pillow cryptography jinja2 markupsafe
    six python-dateutil pytz tzdata filelock platformdirs tomli tomli-w orjson ujson msgpack protobuf grpcio boto3
    botocore redis psycopg2-binary pypdf markdown tenacity backoff loguru structlog typer colorama watchfiles anyio
    sniffio h11 httpcore websockets sse-starlette python-dotenv prometheus-client openai anthropic langchain tiktoken
    """.split()
)


def normalize_package_name(name: str) -> str:
    """PEP 503 normalisation."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _dep(code: str, severity: str, where: tuple[str, int], message: str, evidence: str = "") -> Finding:
    return Finding(code, severity, KLASS_DEPENDENCY, where[0], where[1], message, evidence)


def edit_distance(left: str, right: str) -> int:
    """Optimal string alignment distance: insert, delete, substitute or swap two neighbours."""
    rows = [[max(i, j) if min(i, j) == 0 else 0 for j in range(len(right) + 1)] for i in range(len(left) + 1)]
    for i in range(1, len(left) + 1):
        for j in range(1, len(right) + 1):
            rows[i][j] = min(rows[i - 1][j] + 1, rows[i][j - 1] + 1, rows[i - 1][j - 1] + (left[i - 1] != right[j - 1]))
            if i > 1 and j > 1 and left[i - 1] == right[j - 2] and left[i - 2] == right[j - 1]:
                rows[i][j] = min(rows[i][j], rows[i - 2][j - 2] + 1)
    return rows[len(left)][len(right)]


def _typosquat_of(name: str, known: frozenset[str]) -> Optional[str]:
    if name in known or len(name) < MIN_TYPOSQUAT_NAME_LEN:
        return None
    near = (other for other in sorted(known) if abs(len(other) - len(name)) <= 1 and edit_distance(name, other) == 1)
    return next(near, None)


def _parse_requirement(text: str, need_spec: bool) -> Optional[tuple[str, str]]:
    # pyproject (need_spec): PEP 621 requirements are TOML strings; an unquoted `key = value` is config.
    if need_spec and text.lstrip()[:1] not in ("'", '"'):
        return None
    match = REQ_LINE_RE.match(text)
    if not match or (need_spec and not match.group("spec")):
        return None
    return normalize_package_name(match.group("name")), (match.group("spec") or "").strip()


def _new_dependency_findings(where: tuple[str, int], name: str, known: frozenset[str]) -> list[Finding]:
    out = [_dep("NEW_DEPENDENCY", WARN, where, "new dependency (check age, owner, licence)", name)]
    similar = _typosquat_of(name, known)
    if similar:
        out.append(_dep("DEP_TYPOSQUAT", WARN, where, "name close to a well-known package", similar))
    return out


def _python_dependency_findings(changed: ChangedFile, is_pyproject: bool, known: frozenset[str]) -> list[Finding]:
    out = []
    old = {p[0] for p in (_parse_requirement(t, is_pyproject) for t in removed_lines(changed.patch)) if p}
    source_re = PYPROJECT_SOURCE_RE if is_pyproject else REQUIREMENTS_SOURCE_RE
    for number, text in added_lines(changed.patch):
        parsed = _parse_requirement(text, is_pyproject)
        where = (changed.filename, number)
        if source_re.search(text) or (parsed and parsed[1].startswith("@")):
            out.append(
                _dep(
                    "DEP_SOURCE_OVERRIDE",
                    BLOCK,
                    where,
                    "dependency from URL/VCS/alternate index",
                    sanitize_inline(text.strip()),
                )
            )
        elif parsed and parsed[0] not in old:
            out.extend(_new_dependency_findings(where, parsed[0], known))
        elif parsed:
            out.append(
                _dep("DEP_VERSION_CHANGE", INFO, where, "version constraint changed", sanitize_inline(text.strip()))
            )
    return out


def _pyproject_hook_findings(changed: ChangedFile) -> list[Finding]:
    return [
        _dep(
            "BUILD_HOOK_OR_ENTRYPOINT",
            BLOCK,
            (changed.filename, number),
            "build backend, hook or console entry point changed",
            sanitize_inline(text.strip()),
        )
        for number, text in added_lines(changed.patch)
        if PYPROJECT_HOOK_RE.match(text) or ENTRYPOINT_RE.match(text)
    ]


def _npm_findings(changed: ChangedFile) -> list[Finding]:
    out = []
    old = {m.group("name") for m in (NPM_DEP_RE.match(t) for t in removed_lines(changed.patch)) if m}
    for number, text in added_lines(changed.patch):
        dep = NPM_DEP_RE.match(text)
        where = (changed.filename, number)
        if NPM_LIFECYCLE_RE.search(text):
            out.append(
                _dep(
                    "NPM_LIFECYCLE_SCRIPT",
                    BLOCK,
                    where,
                    "npm lifecycle script runs on install",
                    sanitize_inline(text.strip()),
                )
            )
        elif dep and dep.group("name") not in NPM_META_KEYS | old and NPM_SPEC_RE.match(dep.group("spec")):
            out.append(_dep("NEW_DEPENDENCY", WARN, where, "new npm dependency", dep.group("name")))
    return out


def _docker_findings(changed: ChangedFile) -> list[Finding]:
    out = []
    for number, text in added_lines(changed.patch):
        where = (changed.filename, number)
        if DOCKER_FROM_RE.match(text):
            out.append(_dep("BASE_IMAGE_CHANGED", WARN, where, "base image changed", sanitize_inline(text.strip())))
        elif DOCKER_ADD_URL_RE.match(text):
            out.append(_dep("DOCKER_ADD_URL", WARN, where, "ADD from a remote URL", sanitize_inline(text.strip())))
    return out


def detect_dependency_changes(files: Sequence[ChangedFile], known: frozenset[str] = KNOWN_PACKAGES) -> list[Finding]:
    """New or redirected dependencies, build hooks, npm lifecycle scripts and base images."""
    out: list[Finding] = []
    for changed in files:
        name = basename(changed.filename)
        if name == "pyproject.toml":
            out.extend(_python_dependency_findings(changed, True, known) + _pyproject_hook_findings(changed))
        elif name.startswith("requirements") and name.endswith(".txt"):
            out.extend(_python_dependency_findings(changed, False, known))
        elif name == "package.json":
            out.extend(_npm_findings(changed))
        elif name.startswith("Dockerfile"):
            out.extend(_docker_findings(changed))
    return out
