"""Cost guard (scripts/check_runner_cost.py): free runners only, every job time-capped."""

from __future__ import annotations

from pathlib import Path

from scripts.check_runner_cost import WORKFLOWS_DIR, check_workflow, main


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "wf.yml"
    path.write_text(body, encoding="utf-8")
    return path


def test_given_free_runner_with_timeout_when_checked_then_no_problem(tmp_path: Path) -> None:
    path = _write(tmp_path, "on: push\njobs:\n  a:\n    runs-on: ubuntu-latest\n    timeout-minutes: 5\n")
    assert check_workflow(path) == []


def test_given_larger_runner_when_checked_then_flagged(tmp_path: Path) -> None:
    path = _write(tmp_path, "jobs:\n  a:\n    runs-on: ubuntu-latest-4-cores\n    timeout-minutes: 5\n")
    assert check_workflow(path) == ["wf.yml:a: runner 'ubuntu-latest-4-cores' is not a free standard runner"]


def test_given_job_without_timeout_when_checked_then_flagged(tmp_path: Path) -> None:
    path = _write(tmp_path, "jobs:\n  a:\n    runs-on: ubuntu-latest\n")
    assert check_workflow(path) == ["wf.yml:a: missing timeout-minutes"]


def test_given_matrix_include_with_gpu_runner_when_checked_then_flagged(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "jobs:\n  t:\n    runs-on: ${{ matrix.os }}\n    timeout-minutes: 5\n"
        "    strategy:\n      matrix:\n        os: [ubuntu-latest, macos-15]\n"
        "        include:\n          - os: linux-gpu-t4\n",
    )
    assert check_workflow(path) == ["wf.yml:t: runner 'linux-gpu-t4' is not a free standard runner"]


def test_given_non_matrix_expression_when_checked_then_fails_closed(tmp_path: Path) -> None:
    path = _write(tmp_path, "jobs:\n  a:\n    runs-on: ${{ inputs.runner }}\n    timeout-minutes: 5\n")
    assert len(check_workflow(path)) == 1


def test_given_runner_group_when_checked_then_fails_closed(tmp_path: Path) -> None:
    path = _write(tmp_path, "jobs:\n  a:\n    runs-on:\n      group: big\n    timeout-minutes: 5\n")
    assert len(check_workflow(path)) == 1


def test_given_reusable_workflow_call_when_checked_then_skipped(tmp_path: Path) -> None:
    path = _write(tmp_path, "jobs:\n  a:\n    uses: ./.github/workflows/other.yml\n")
    assert check_workflow(path) == []


def test_given_repo_workflows_when_checked_then_all_pass() -> None:
    assert main([str(p) for p in sorted(WORKFLOWS_DIR.glob("*.yml"))]) == 0
