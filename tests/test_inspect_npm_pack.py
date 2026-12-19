"""npm pack inspection (scripts/inspect_npm_pack.py) run before npm publish."""

from __future__ import annotations

from typing import Any

from scripts.inspect_npm_pack import inspect_pack


def _pack(version: str = "5.2.0", extra: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    paths = ("package.json", "README.md", "LICENSE", "bin/cli.js", *extra)
    return [{"name": "knowledge-rag", "version": version, "files": [{"path": p} for p in paths]}]


def test_given_expected_pack_when_inspected_then_no_problem() -> None:
    assert inspect_pack(_pack(), "5.2.0") == []


def test_given_wrong_version_when_inspected_then_flagged() -> None:
    assert inspect_pack(_pack("5.1.0"), "5.2.0") == ["version is '5.1.0', expected '5.2.0'"]


def test_given_stray_file_when_inspected_then_flagged() -> None:
    assert inspect_pack(_pack(extra=(".env",)), "5.2.0") == ["unexpected file .env"]


def test_given_missing_launcher_when_inspected_then_flagged() -> None:
    pack = _pack()
    pack[0]["files"] = [f for f in pack[0]["files"] if f["path"] != "bin/cli.js"]
    assert inspect_pack(pack, "5.2.0") == ["missing file bin/cli.js"]
