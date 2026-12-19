"""Smoke-test an installed knowledge-rag wheel before it is published.

Imports the installed ``mcp_server`` (never a checkout: the release job runs
this from a clean venv, and ``scripts/`` rather than the repo root is first on
``sys.path``), checks its version against the release tag and lists the MCP
tools through the SDK. The console script is not run: it starts preflight.

Run:
    EXPECTED_VERSION=5.2.0 python scripts/smoke_installed_wheel.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# The 13 tools documented in the README. A release may add tools; the MCP
# contract gate already blocks removals on every PR.
MIN_TOOL_COUNT = 13


async def list_tool_names(server: Any) -> list[str]:
    """Return the names of every tool ``server`` lists over MCP, across pages."""
    from mcp.client import Client

    names: list[str] = []
    cursor: str | None = None
    async with Client(server) as client:
        while True:
            page = await client.list_tools(cursor=cursor)
            names += [tool.name for tool in page.tools]
            cursor = page.next_cursor
            if cursor is None:
                return names


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="kr-smoke-", ignore_cleanup_errors=True) as base_dir:
        # config.py reads its base directory when imported: keep it away from any real index.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", KNOWLEDGE_RAG_DIR=base_dir)
        import mcp_server
        from mcp_server import server

        location = Path(server.__file__).resolve()
        if "site-packages" not in location.parts:
            print(f"[FAIL] imported {location}, not an installed wheel", file=sys.stderr)
            return 1
        expected = os.environ.get("EXPECTED_VERSION")
        if expected and mcp_server.__version__ != expected:
            print(f"[FAIL] installed version {mcp_server.__version__} != expected {expected}", file=sys.stderr)
            return 1
        tools = sorted(asyncio.run(list_tool_names(server.mcp)))
    print(f"knowledge-rag {mcp_server.__version__} from {location.parent}")
    print(f"{len(tools)} MCP tools: {', '.join(tools)}")
    if len(tools) < MIN_TOOL_COUNT:
        print(f"[FAIL] expected at least {MIN_TOOL_COUNT} tools", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
