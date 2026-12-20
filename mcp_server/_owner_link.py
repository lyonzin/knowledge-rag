"""Let every session use the index: followers forward tool calls to the owner.

Only the owner of data_dir opens the index (see _writer_role): even reads touch
Chroma's compactor (#216, #330). A stdio owner therefore also serves the same
tools on 127.0.0.1 at an ephemeral port, behind a random bearer token, and
publishes the URL and token in ``owner-endpoint.json`` in data_dir. A follower
sends each tool call there with the official MCP client and returns the owner's
answer, so several sessions share one index through one process.

The file is owner-only: 0600 on POSIX, a DACL for the current user alone on
Windows (data_dir may sit outside the profile). When that cannot be set, the
endpoint is not published. ``KNOWLEDGE_RAG_FOLLOWER_MODE=refuse`` restores the
refusal of earlier releases.
"""

from __future__ import annotations

import asyncio
import atexit
import dataclasses
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlsplit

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
ACL_TIMEOUT_SECONDS = 10.0
STOP_TIMEOUT_SECONDS = 5.0
STARTUP_TIMEOUT_SECONDS = 10.0
CONNECT_TIMEOUT_SECONDS = 5.0
# A forwarded call waits as long as the owner works on it: a first search may load models.
CALL_TIMEOUT_SECONDS = 300.0
_POLL_SECONDS = 0.05
# The SDK answers a failing tool "Error executing tool <name>[: <detail>]", in the owner and again here.
_SDK_ERROR_PREFIX = "Error executing tool"
_OWNER_CRASHED = "the knowledge-rag process that owns this data directory failed on this call (see its stderr)"
_MAY_HAVE_RUN = (
    "The call {tool} reached the knowledge-rag process that owns this data directory (pid {pid}), but its answer "
    "never came back ({cause!r}). The owner may have executed it: check its effect before retrying."
)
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
    # mkstemp: O_EXCL, unpredictable name, 0600 on POSIX; the Windows DACL is set before the token goes in.
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            _restrict_to_owner(temp)
            json.dump(payload, stream)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _restrict_to_owner(path: Path) -> None:
    """On Windows, replace the file's DACL by one entry: full control for the current user. By Lyon."""
    # A platform `if` (not an early return) so mypy on POSIX skips the block instead of flagging it.
    if sys.platform == "win32":
        user = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
        icacls = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "icacls.exe")
        # capture_output keeps icacls off stdout, the stdio MCP stream; check=True fails closed.
        subprocess.run(
            [icacls, str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=ACL_TIMEOUT_SECONDS,
        )


def read_endpoint(path: Path) -> Optional[Endpoint]:
    """The published endpoint, or None when absent, unreadable, malformed or not on loopback. By Lyon."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        endpoint = Endpoint(str(raw["url"]), str(raw["token"]), int(raw["pid"]), str(raw["version"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    url = _loopback_url(endpoint.url)
    return None if url is None else dataclasses.replace(endpoint, url=url)


def _loopback_url(url: str) -> Optional[str]:
    """``http://127.0.0.1:<port>/mcp`` rebuilt from ``url``, or None for anything else. By Lyon.

    The token and every query go to this URL: never anywhere but this machine,
    so no userinfo (``127.0.0.1:80@evil``), other host, path, query or fragment.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if not port or (parts.scheme, parts.netloc, parts.path) != ("http", f"{LOOPBACK}:{parts.port}", _MCP_PATH):
        return None
    if "?" in url or "#" in url:  # even an empty query or fragment
        return None
    return f"{_URL_PREFIX}{port}{_MCP_PATH}"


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
    stop: Optional[Callable[[], None]] = None
    try:
        endpoint, stop = _serve_on_loopback(server, version)
        write_endpoint(endpoint, path)
    except Exception as exc:
        if stop is not None:
            stop()  # no half-started server: unpublished, nobody could call it anyway
        print(f"[WRITER] Other sessions cannot forward calls to this one: {exc!r}", file=sys.stderr)
        return None
    atexit.register(remove_endpoint_if_ours, path)
    print(f"[WRITER] Other sessions on this data directory forward their calls to {endpoint.url}", file=sys.stderr)
    return endpoint


def _loopback_listener() -> socket.socket:
    """A socket bound to 127.0.0.1:<ephemeral>; on Windows no other socket may co-bind its port. By Lyon."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform == "win32":
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    listener.bind((LOOPBACK, 0))
    return listener


def _serve_on_loopback(server: MCPServer, version: str) -> tuple[Endpoint, Callable[[], None]]:
    """Serve the tools' Streamable HTTP app at 127.0.0.1:<ephemeral> on a daemon thread, and its stop. By Lyon."""
    import uvicorn

    from .security import BearerAuthMiddleware

    token = secrets.token_urlsafe(32)
    # Stateless: no session to expire between a follower's calls; each call stands alone.
    app = server.streamable_http_app(host=LOOPBACK, stateless_http=True, json_response=True)
    guarded = BearerAuthMiddleware(app, token, exempt_paths=())
    listener = _loopback_listener()
    # log_config=None and no access log: uvicorn's default access handler writes to stdout, the stdio stream.
    http = uvicorn.Server(uvicorn.Config(guarded, log_config=None, access_log=False, log_level="warning"))
    thread = threading.Thread(target=http.run, kwargs={"sockets": [listener]}, name="owner-endpoint", daemon=True)

    def stop() -> None:
        http.should_exit = True
        thread.join(STOP_TIMEOUT_SECONDS)
        listener.close()

    thread.start()
    try:
        _wait_until_started(http, thread)
    except BaseException:
        stop()
        raise
    port = listener.getsockname()[1]
    return Endpoint(f"{_URL_PREFIX}{port}{_MCP_PATH}", token, os.getpid(), version), stop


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
    """The owner's answer to this call; None only when no connection to the owner could be made.

    Raises OwnerError with the owner's text when the owner answered an error
    (result or protocol), and OwnerError warning not to retry blindly when the
    call was sent but its answer was lost. Runs on a tool's worker thread,
    which has no event loop. By Lyon.
    """
    try:
        result = asyncio.run(_call_owner(endpoint, tool_name, arguments))
    except Exception as exc:
        print(f"[WRITER] Forwarding {tool_name} to pid {endpoint.pid} failed: {exc!r}", file=sys.stderr)
        error = _forwarding_error(endpoint, tool_name, exc)
        if error is None:
            return None
        raise error from exc
    text = "".join(getattr(block, "text", "") for block in result.content)
    if result.is_error:
        raise OwnerError(_error_detail(tool_name, text))
    return text


def _forwarding_error(endpoint: Endpoint, tool_name: str, exc: Exception) -> Optional[OwnerError]:
    """None when the owner was never reached (take-over is safe), else the error to answer. By Lyon."""
    import httpx2
    from mcp import MCPError
    from mcp_types import REQUEST_TIMEOUT

    reached = [leaf for leaf in _leaves(exc) if not isinstance(leaf, (httpx2.ConnectError, httpx2.ConnectTimeout))]
    if not reached:
        return None
    answered = [leaf for leaf in reached if isinstance(leaf, MCPError) and leaf.code != REQUEST_TIMEOUT]
    if len(answered) == len(reached):
        return OwnerError(answered[0].message)
    return OwnerError(_MAY_HAVE_RUN.format(tool=tool_name, pid=endpoint.pid, cause=reached[0]))


def _leaves(exc: BaseException) -> list[BaseException]:
    """The exceptions inside nested exception groups (anyio task groups wrap the transport's). By Lyon."""
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for inner in exc.exceptions for leaf in _leaves(inner)]
    return [exc]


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
    # follow_redirects=False: the token never leaves for another URL (the SDK also keeps POSTs on the origin).
    async with httpx2.AsyncClient(headers=headers, timeout=timeout, follow_redirects=False) as http_client:
        async with streamable_http_client(endpoint.url, http_client=http_client) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=CALL_TIMEOUT_SECONDS) as session:
                await session.initialize()
                return await session.call_tool(tool_name, arguments, read_timeout_seconds=CALL_TIMEOUT_SECONDS)
