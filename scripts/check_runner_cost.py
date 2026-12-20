"""Fail when a workflow could bill Actions minutes or run without a time cap.

Standard GitHub-hosted runners are free on public repositories; larger runners
(``-cores``, ``-gpu``, ``xlarge``) and anything unknown are not. Every job must
also set ``timeout-minutes`` so a hung step cannot burn the 6-hour default.

``runs-on: ${{ matrix.<key> }}`` is resolved from the job's matrix values and
``include:`` entries. Any other expression cannot be checked statically, so it
fails closed.

Exit codes:
    0  every job runs on a free standard runner and has timeout-minutes
    1  at least one violation

Run manually:
    python scripts/check_runner_cost.py [workflow files...]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"

FREE_RUNNERS = frozenset(
    {
        "ubuntu-latest",
        "ubuntu-24.04",
        "ubuntu-22.04",
        "ubuntu-24.04-arm",
        "ubuntu-22.04-arm",
        "windows-latest",
        "windows-2025",
        "windows-2022",
        "windows-11-arm",
        "macos-latest",
        "macos-15",
        "macos-14",
        "macos-15-intel",
        "macos-13",
    }
)

MATRIX_REF = re.compile(r"^\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}$")


def _matrix_values(job: dict[str, Any], key: str) -> list[Any] | None:
    """Return every value ``matrix.<key>`` can take, or None if it is not static."""
    matrix = (job.get("strategy") or {}).get("matrix")
    if not isinstance(matrix, dict):
        return None
    values: list[Any] = []
    base = matrix.get(key)
    if isinstance(base, list):
        values.extend(base)
    elif base is not None:
        return None
    for entry in matrix.get("include") or []:
        if isinstance(entry, dict) and key in entry:
            values.append(entry[key])
    return values or None


def _runner_labels(job: dict[str, Any]) -> list[Any] | None:
    """Expand ``runs-on`` into concrete labels, or None when it cannot be resolved."""
    runs_on = job.get("runs-on")
    if isinstance(runs_on, str):
        match = MATRIX_REF.match(runs_on.strip())
        return _matrix_values(job, match.group(1)) if match else [runs_on]
    if isinstance(runs_on, list):
        return list(runs_on)
    return None  # missing, a runner group mapping, or another expression


def check_workflow(path: Path) -> list[str]:
    """Return one message per violation found in a workflow file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, dict):
        return [f"{path.name}: no jobs mapping"]
    problems: list[str] = []
    for name, job in jobs.items():
        if not isinstance(job, dict) or "uses" in job:
            continue  # reusable workflow call: its own file is checked
        where = f"{path.name}:{name}"
        labels = _runner_labels(job)
        if labels is None:
            problems.append(f"{where}: runs-on cannot be resolved statically: {job.get('runs-on')!r}")
        else:
            problems += [
                f"{where}: runner {label!r} is not a free standard runner"
                for label in labels
                if label not in FREE_RUNNERS
            ]
        if "timeout-minutes" not in job:
            problems.append(f"{where}: missing timeout-minutes")
    return problems


def main(argv: list[str]) -> int:
    paths = [Path(arg) for arg in argv] or sorted(WORKFLOWS_DIR.glob("*.y*ml"))
    problems = [problem for path in paths for problem in check_workflow(path)]
    for problem in problems:
        print(f"[FAIL] {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"[OK] {len(paths)} workflow(s): free standard runners only, every job has timeout-minutes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
