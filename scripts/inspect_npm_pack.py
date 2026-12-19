"""Check the output of ``npm pack --dry-run --json`` before ``npm publish``.

The npm package is a thin launcher: it must carry the version being released
and exactly the files listed in ``npm/package.json`` (the launcher under
``bin/``, README.md, LICENSE). Anything else (a stray .env, a test fixture)
would be published to every user.

Exit codes:
    0  name, version and file list are as expected
    1  something differs

Run:
    npm pack --dry-run --json > pack.json   # inside npm/
    python scripts/inspect_npm_pack.py pack.json 5.2.0
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PACKAGE_NAME = "knowledge-rag"
REQUIRED_FILES = frozenset({"package.json", "README.md", "LICENSE", "bin/cli.js"})
ALLOWED_PREFIXES = ("bin/",)


def inspect_pack(pack: list[dict[str, Any]], version: str) -> list[str]:
    """Return one message per problem found in an ``npm pack --json`` report."""
    if len(pack) != 1:
        return [f"expected one package in the pack report, found {len(pack)}"]
    entry = pack[0]
    problems = []
    if entry.get("name") != PACKAGE_NAME:
        problems.append(f"name is {entry.get('name')!r}, expected {PACKAGE_NAME!r}")
    if entry.get("version") != version:
        problems.append(f"version is {entry.get('version')!r}, expected {version!r}")
    paths = {item["path"] for item in entry.get("files", [])}
    problems += [f"missing file {path}" for path in sorted(REQUIRED_FILES - paths)]
    unexpected = [p for p in sorted(paths - REQUIRED_FILES) if not p.startswith(ALLOWED_PREFIXES)]
    problems += [f"unexpected file {path}" for path in unexpected]
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: inspect_npm_pack.py PACK_JSON VERSION", file=sys.stderr)
        return 1
    pack = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    problems = inspect_pack(pack, argv[1])
    for problem in problems:
        print(f"[FAIL] {problem}", file=sys.stderr)
    if problems:
        return 1
    files = sorted(item["path"] for item in pack[0]["files"])
    print(f"[OK] {PACKAGE_NAME}@{argv[1]}: {len(files)} files: {', '.join(files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
