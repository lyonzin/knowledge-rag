"""PyPI enrichment for new Python dependencies: age, release freshness, licence (GET only, bounded).

By Ailton Rocha (Lyon.) · github.com/lyonzin
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence

from scripts.pr_intake_deps import normalize_package_name
from scripts.pr_intake_github import PYPI_ROOT, IntakeError, Opener, http_get_json, safe_urlopen
from scripts.pr_intake_model import BLOCK, INFO, KLASS_DEPENDENCY, WARN, Finding, sanitize_inline

MAX_PYPI_LOOKUPS = 10
FRESH_RELEASE_DAYS = 7
NEW_PACKAGE_DAYS = 30
PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
PYTHON_MANIFEST_RE = re.compile(r"(?:^|/)(?:pyproject\.toml|requirements[^/]*\.txt)$")


@dataclass(frozen=True)
class PackageInfo:
    """Facts from the PyPI JSON API that matter for a new dependency."""

    first_upload: datetime
    latest_upload: datetime
    license_text: str


def parse_pypi(data: Mapping[str, Any]) -> Optional[PackageInfo]:
    """Earliest and latest upload time plus the declared licence; None when no file exists."""
    times = [
        datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00"))
        for files in data.get("releases", {}).values()
        for f in files
        if not f.get("yanked")
    ]
    if not times:
        return None
    info = data.get("info", {})
    return PackageInfo(min(times), max(times), info.get("license_expression") or info.get("license") or "")


def _dep(code: str, severity: str, path: str, message: str, evidence: str) -> Finding:
    return Finding(code, severity, KLASS_DEPENDENCY, path, 0, message, evidence)


def assess_package(name: str, info: Optional[PackageInfo], now: datetime, path: str = "") -> list[Finding]:
    """Findings for one new dependency given what the index says about it."""
    if info is None:
        return [_dep("DEP_NOT_ON_PYPI", BLOCK, path, "package has no files on PyPI (typo or slopsquat)", name)]
    out = []
    if (now - info.first_upload).days < NEW_PACKAGE_DAYS:
        out.append(_dep("DEP_NEW_PACKAGE", WARN, path, "first release is under %d days old" % NEW_PACKAGE_DAYS, name))
    if (now - info.latest_upload).days < FRESH_RELEASE_DAYS:
        out.append(
            _dep("DEP_FRESH_RELEASE", WARN, path, "latest release is under %d days old" % FRESH_RELEASE_DAYS, name)
        )
    licence = sanitize_inline(info.license_text or "none", 40)
    out.append(_dep("DEP_LICENSE", INFO, path, "declared licence", "%s: %s" % (name, licence)))
    return out


def _lookup_package(finding: Finding, now: datetime, opener: Opener) -> list[Finding]:
    url = PYPI_ROOT + normalize_package_name(finding.evidence) + "/json"
    try:
        return assess_package(finding.evidence, parse_pypi(http_get_json(url, "", opener)), now, finding.path)
    except IntakeError as exc:
        if exc.status == 404:
            return assess_package(finding.evidence, None, now, finding.path)
        return [_dep("DEP_LOOKUP_FAILED", INFO, finding.path, "PyPI lookup did not complete", finding.evidence)]


def enrich_new_dependencies(findings: Sequence[Finding], now: datetime, opener: Opener = safe_urlopen) -> list[Finding]:
    """Look up each new Python dependency on PyPI (bounded). A failed lookup is a finding, never silence."""
    new = [
        f
        for f in findings
        if f.code == "NEW_DEPENDENCY" and PYTHON_MANIFEST_RE.search(f.path) and PACKAGE_NAME_RE.match(f.evidence)
    ]
    out: list[Finding] = []
    for finding in new[:MAX_PYPI_LOOKUPS]:
        out.extend(_lookup_package(finding, now, opener))
    return out
