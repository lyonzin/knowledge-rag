"""Let every session use the index: followers forward tool calls to the owner.

Only the owner of data_dir opens the index (see _writer_role): even reads touch
Chroma's compactor (#216, #330). A stdio owner therefore also serves the same
tools on 127.0.0.1 at an ephemeral port, behind a random bearer token, and
publishes the URL and token in ``owner-endpoint.json`` in data_dir. A follower
sends each tool call there with the official MCP client and returns the owner's
answer, so several sessions share one index through one process.

The file is written owner-only (0600) on POSIX; on Windows data_dir sits in the
user's profile, whose ACL already keeps other users out. ``KNOWLEDGE_RAG_FOLLOWER_MODE=refuse``
restores the refusal of earlier releases.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import secrets
import socket
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from mcp.server.mcpserver.exceptions import ToolError

if TYPE_CHECKING:
    from mcp.server import MCPServer
    from mcp_types import CallToolResult

FOLLOWER_MODE_ENV = "KNOWLEDGE_RAG_FOLLOWER_MODE"
REFUSE = "refuse"
ENDPOINT_FILE = "owner-endpoint.json"
LOOPBACK = "127.0.0.1"
_URL_PREFIX = f"http://{LOOPBACK}:"
_MCP_PATH = "/mcp"
_OWNER_ONLY = 0o600
STARTUP_TIMEOUT_SECONDS = 10.0
CONNECT_TIMEOUT_SECONDS = 5.0
# A forwarded call waits as long as the owner works on it: a first search may load models.
CALL_TIMEOUT_SECONDS = 300.0
_POLL_SECONDS = 0.05
# The SDK answers a failing tool "Error executing tool <name>[: <detail>]", in the owner and again here.
_SDK_ERROR_PREFIX = "Error executing tool"
_OWNER_CRASHED = "the knowledge-rag process that owns this data directory failed on this call (see its stderr)"
_VERSION_SKEW = (
    "Another knowledge-rag process (pid {pid}) owns this data directory, but it runs version {owner} and this "
    "session runs {mine}, so this session does not forward calls to it. Restart your MCP clients so every "
    "session runs the same version."
)


class OwnerError(ToolError):
    """The owner answered an error result: raised in a tool, this session answers the same text, as an error."""


@dataclass(frozen=True)
class Endpoint:
    """Where the owner of data_dir serves its tools, and the credential to call them."""

    url: str
    token: str
    pid: int
    version: str


def is_forwarding_enabled() -> bool:
    """False only when KNOWLEDGE_RAG_FOLLOWER_MODE is ``refuse``; forwarding is the default. By Lyon."""
    return os.environ.get(FOLLOWER_MODE_ENV, "").strip().lower() != REFUSE


def endpoint_path() -> Path:
    """The endpoint file of the current data_dir. By Lyon."""
    from .config import config

    return Path(config.data_dir) / ENDPOINT_FILE


def write_endpoint(endpoint: Endpoint, path: Path) -> None:
    """Publish ``endpoint`` atomically, readable by its owner only: a reader never sees half a file. By Lyon."""
    payload = {**asdict(endpoint), "started_at": datetime.now(timezone.utc).isoformat()}
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _OWNER_ONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream)
    os.replace(temp, path)


def read_endpoint(path: Path) -> Optional[Endpoint]:
    """The published endpoint, or None when absent, unreadable, malformed or not on loopback. By Lyon."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        endpoint = Endpoint(str(raw["url"]), str(raw["token"]), int(raw["pid"]), str(raw["version"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # The token and every query go to this URL: never anywhere but this machine.
    return endpoint if endpoint.url.startswith(_URL_PREFIX) else None


def remove_endpoint_if_ours(path: Path) -> None:
    """Delete the endpoint file at exit, unless another process published its own since. By Lyon."""
    endpoint = read_endpoint(path)
    if endpoint is not None and endpoint.pid == os.getpid():
        path.unlink(missing_ok=True)


def publish_owner_endpoint(server: MCPServer, version: str) -> Optional[Endpoint]:
    """Serve the tools on loopback for followers and publish where; a failure is logged, never raised.

    Without the file, followers fall back to the refusal, so the owner keeps
    serving its own client either way. By Lyon.
    """
    path = endpoint_path()
    try:
        endpoint = _serve_on_loopback(server, version)
        write_endpoint(endpoint, path)
    except Exception as exc:
        print(f"[WRITER] Other sessions cannot forward calls to this one: {exc!r}", file=sys.stderr)
        return None
    atexit.register(remove_endpoint_if_ours, path)
    print(f"[WRITER] Other sessions on this data directory forward their calls to {endpoint.url}", file=sys.stderr)
    return endpoint


def _serve_on_loopback(server: MCPServer, version: str) -> Endpoint:
    """Run the tools' Streamable HTTP app on a daemon thread at 127.0.0.1:<ephemeral>. By Lyon."""
    import uvicorn

    from .security import BearerAuthMiddleware

    token = secrets.token_urlsafe(32)
    # Stateless: no session to expire between a follower's calls; each call stands alone.
    app = server.streamable_http_app(host=LOOPBACK, stateless_http=True, json_response=True)
    guarded = BearerAuthMiddleware(app, token, exempt_paths=())
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind((LOOPBACK, 0))
    # log_config=None and no access log: uvicorn's default access handler writes to stdout, the stdio stream.
    http = uvicorn.Server(uvicorn.Config(guarded, log_config=None, access_log=False, log_level="warning"))
    thread = threading.Thread(target=http.run, kwargs={"sockets": [listener]}, name="owner-endpoint", daemon=True)
    thread.start()
    _wait_until_started(http, thread)
    port = listener.getsockname()[1]
    return Endpoint(f"{_URL_PREFIX}{port}{_MCP_PATH}", token, os.getpid(), version)


def _wait_until_started(http: Any, thread: threading.Thread) -> None:
    """Return once uvicorn accepts connections; raise if it died or took too long. By Lyon."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while not http.started:
        if not thread.is_alive():
            raise RuntimeError("the loopback endpoint stopped during its startup")
        if time.monotonic() > deadline:
            raise TimeoutError(f"the loopback endpoint did not start within {STARTUP_TIMEOUT_SECONDS} s")
        time.sleep(_POLL_SECONDS)


def owner_endpoint(owner_pid: Optional[int]) -> Optional[Endpoint]:
    """The endpoint the current owner published; None when there is none or it is a previous owner's. By Lyon."""
    endpoint = read_endpoint(endpoint_path())
    if endpoint is None or owner_pid is None or endpoint.pid != owner_pid:
        return None
    return endpoint


def version_skew_refusal(endpoint: Endpoint, version: str, hint: str) -> Optional[str]:
    """The refusal when the owner runs another version, else None: never forward across versions. By Lyon."""
    if endpoint.version == version:
        return None
    message = _VERSION_SKEW.format(pid=endpoint.pid, owner=endpoint.version, mine=version)
    return json.dumps(
        {"status": "error", "message": message, "owner_pid": endpoint.pid, "owner_running": True, "hint": hint}
    )


def forward_call(endpoint: Endpoint, tool_name: str, arguments: dict[str, Any]) -> Optional[str]:
    """The owner's answer to this call; None when it could not be reached (gone, or not answering).

    Raises OwnerError with the owner's text when the owner answered an error
    result. Runs on a tool's worker thread, which has no event loop. By Lyon.
    """
    try:
        result = asyncio.run(_call_owner(endpoint, tool_name, arguments))
    except Exception as exc:
        print(f"[WRITER] Forwarding {tool_name} to pid {endpoint.pid} failed: {exc!r}", file=sys.stderr)
        return None
    text = "".join(getattr(block, "text", "") for block in result.content)
    if result.is_error:
        raise OwnerError(_error_detail(tool_name, text))
    return text


def _error_detail(tool_name: str, text: str) -> str:
    """The owner's error text without the SDK prefix, which this session's SDK adds back. By Lyon."""
    detail = text.removeprefix(f"{_SDK_ERROR_PREFIX} {tool_name}").removeprefix(": ")
    return detail or _OWNER_CRASHED


async def _call_owner(endpoint: Endpoint, tool_name: str, arguments: dict[str, Any]) -> CallToolResult:
    """One MCP session to the owner: initialize, call the tool, close. By Lyon."""
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    timeout = httpx2.Timeout(CALL_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
    headers = {"Authorization": f"Bearer {endpoint.token}"}
    async with httpx2.AsyncClient(headers=headers, timeout=timeout) as http_client:
        async with streamable_http_client(endpoint.url, http_client=http_client) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=CALL_TIMEOUT_SECONDS) as session:
                await session.initialize()
                return await session.call_tool(tool_name, arguments, read_timeout_seconds=CALL_TIMEOUT_SECONDS)
