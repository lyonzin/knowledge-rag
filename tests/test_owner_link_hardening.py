"""The owner endpoint under attack or failure: URL pinning, port, file ACL, forwarding errors, half-started server.

Transport tests serve a tiny MCPServer on 127.0.0.1 in this process; no index,
model or network beyond loopback.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time

import pytest
from mcp.server import MCPServer

from mcp_server import __version__, _owner_link, server

SLOW_TOOL_SECONDS = 2.0
SHORT_CALL_TIMEOUT = 0.5


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(server.config, "data_dir", tmp_path)
    return tmp_path


def _write_raw(path, url):
    payload = {"url": url, "token": "t", "pid": os.getpid(), "version": __version__}
    path.write_text(json.dumps(payload), encoding="utf-8")


# H1: the token and every query go only to 127.0.0.1:<port>/mcp.


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:80@evil.example/mcp",
        "http://user:pw@127.0.0.1:80/mcp",
        "http://127.0.0.1.evil.com:80/mcp",
        "http://localhost:80/mcp",
        "https://127.0.0.1:80/mcp",
        "http://127.0.0.1:80/other",
        "http://127.0.0.1:80/mcp?x=1",
        "http://127.0.0.1:80/mcp#frag",
        "http://127.0.0.1:0/mcp",
        "http://127.0.0.1:70000/mcp",
        "http://127.0.0.1/mcp",
        "http://127.0.0.1:0080/mcp",
        "http://127.0.0.1:80/mcp?",
    ],
)
def test_given_an_endpoint_url_not_exactly_loopback_mcp_when_read_then_it_is_ignored(data_dir, url):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _write_raw(path, url)

    assert _owner_link.read_endpoint(path) is None


def test_given_a_userinfo_endpoint_when_a_follower_calls_then_no_request_is_sent(data_dir, monkeypatch):
    from mcp_server import _writer_role

    sent = []
    monkeypatch.setenv(_owner_link.FOLLOWER_MODE_ENV, "forward")
    monkeypatch.setattr(_owner_link, "forward_call", lambda *args: sent.append(args) or "sent")
    monkeypatch.setattr(_writer_role, "_owner_pid", os.getpid)
    _write_raw(data_dir / _owner_link.ENDPOINT_FILE, "http://127.0.0.1:80@evil.example/mcp")

    assert (_writer_role._forward_to_owner("list_categories", {}), sent) == (None, [])


def test_given_a_canonical_loopback_endpoint_when_read_then_it_is_kept(data_dir):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _write_raw(path, "http://127.0.0.1:8080/mcp")

    endpoint = _owner_link.read_endpoint(path)

    assert endpoint is not None and endpoint.url == "http://127.0.0.1:8080/mcp"


# M2 / L2: the temp file is hardened before the token goes in, and never left behind.


def test_given_a_new_endpoint_when_written_then_the_file_is_hardened_while_still_empty(data_dir, monkeypatch):
    seen = []
    monkeypatch.setattr(_owner_link, "_restrict_to_owner", lambda path: seen.append(path.read_text()))

    _owner_link.write_endpoint(_owner_link.Endpoint("http://127.0.0.1:1/mcp", "t", 1, "v"), data_dir / "ep.json")

    assert seen == [""]


def test_given_hardening_fails_when_an_endpoint_is_written_then_it_raises_and_leaves_no_file(data_dir, monkeypatch):
    def refuse(path):
        raise OSError("acl refused")

    monkeypatch.setattr(_owner_link, "_restrict_to_owner", refuse)

    with pytest.raises(OSError):
        _owner_link.write_endpoint(_owner_link.Endpoint("http://127.0.0.1:1/mcp", "t", 1, "v"), data_dir / "ep.json")
    assert list(data_dir.iterdir()) == []


_ICACLS = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "icacls.exe")
# SYSTEM, BUILTIN\Administrators, OWNER RIGHTS: can read any file anyway; a runner may add them explicitly.
_PRIVILEGED_SIDS = ("*S-1-5-18", "*S-1-5-32-544", "*S-1-3-4")


def _acl_entries(path):
    out = subprocess.run([_ICACLS, str(path)], capture_output=True, text=True, errors="replace", check=True).stdout
    lines = [line.replace(str(path), "").strip() for line in out.splitlines()]
    return [line for line in lines if ":(" in line]


def _principals(entries):
    return {entry.split(":(")[0].lower() for entry in entries}


def _privileged_names(scratch):
    """Locale-specific names icacls prints for the privileged SIDs on this machine."""
    scratch.touch()
    grants = [arg for sid in _PRIVILEGED_SIDS for arg in ("/grant:r", f"{sid}:F")]
    subprocess.run([_ICACLS, str(scratch), "/inheritance:r", *grants], capture_output=True, check=True)
    return _principals(_acl_entries(scratch))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DACL; POSIX uses 0600")
def test_given_a_written_endpoint_on_windows_when_its_acl_is_read_then_no_other_account_has_access(data_dir, tmp_path):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _owner_link.write_endpoint(_owner_link.Endpoint("http://127.0.0.1:1/mcp", "t", 1, "v"), path)
    user = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}".lower()
    privileged = _privileged_names(tmp_path / "scratch.acl")

    entries = _acl_entries(path)

    others = _principals(entries) - {user}
    observed = (user in _principals(entries), any("(I)" in e for e in entries), others <= privileged)
    assert observed == (True, False, True), entries


# M1, M3, M4: a real loopback endpoint.

_tiny = MCPServer("tiny-hardening")


@_tiny.tool()
def echo(text: str) -> str:
    """Answer the text it got."""
    return f"echo:{text}"


@_tiny.tool()
def slow() -> str:
    """Answer after the follower stopped waiting."""
    time.sleep(SLOW_TOOL_SECONDS)
    return "late"


@pytest.fixture(scope="module")
def live_endpoint(tmp_path_factory):
    original = server.config.data_dir
    server.config.data_dir = tmp_path_factory.mktemp("owner")
    try:
        endpoint = _owner_link.publish_owner_endpoint(_tiny, __version__)
    finally:
        server.config.data_dir = original
    assert endpoint is not None
    return endpoint


def _port(endpoint):
    return int(endpoint.url.rsplit(":", 1)[1].split("/")[0])


@pytest.mark.skipif(sys.platform != "win32", reason="SO_EXCLUSIVEADDRUSE is Windows-only")
def test_given_the_loopback_listener_on_windows_when_created_then_it_holds_its_port_exclusively():
    with _owner_link._loopback_listener() as listener:
        assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE) != 0


@pytest.mark.skipif(sys.platform != "win32", reason="SO_EXCLUSIVEADDRUSE is Windows-only")
def test_given_a_live_endpoint_when_another_socket_reuses_its_port_then_the_bind_fails(live_endpoint):
    intruder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    intruder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        with pytest.raises(OSError):
            intruder.bind((_owner_link.LOOPBACK, _port(live_endpoint)))
    finally:
        intruder.close()


def test_given_a_wrong_token_when_forwarded_then_the_owner_protocol_error_is_raised(live_endpoint):
    forged = _owner_link.Endpoint(live_endpoint.url, "wrong", live_endpoint.pid, live_endpoint.version)

    with pytest.raises(_owner_link.OwnerError) as raised:
        _owner_link.forward_call(forged, "echo", {"text": "hi"})

    assert "may have" not in str(raised.value)


def test_given_an_owner_slower_than_the_timeout_when_forwarded_then_it_warns_not_to_retry(live_endpoint, monkeypatch):
    monkeypatch.setattr(_owner_link, "CALL_TIMEOUT_SECONDS", SHORT_CALL_TIMEOUT)

    with pytest.raises(_owner_link.OwnerError) as raised:
        _owner_link.forward_call(live_endpoint, "slow", {})

    assert "may have" in str(raised.value)


@pytest.fixture
def dropping_server():
    """A loopback port that reads each request and closes the connection without answering."""
    listener = socket.create_server((_owner_link.LOOPBACK, 0))

    def serve():
        while True:
            try:
                conn, _addr = listener.accept()
            except OSError:
                return
            conn.recv(65536)
            conn.close()

    threading.Thread(target=serve, daemon=True).start()
    yield listener.getsockname()[1]
    listener.close()


def test_given_a_connection_dropped_after_sending_when_forwarded_then_it_warns_not_to_retry(dropping_server):
    endpoint = _owner_link.Endpoint(f"http://127.0.0.1:{dropping_server}/mcp", "t", 1, __version__)

    with pytest.raises(_owner_link.OwnerError) as raised:
        _owner_link.forward_call(endpoint, "echo", {"text": "hi"})

    assert "may have" in str(raised.value)


def test_given_publishing_fails_when_the_owner_starts_then_the_server_stops_and_no_file_is_left(data_dir, monkeypatch):
    published = []

    def fail_write(endpoint, path):
        published.append(endpoint)
        raise OSError("disk full")

    monkeypatch.setattr(_owner_link, "write_endpoint", fail_write)

    result = _owner_link.publish_owner_endpoint(MCPServer("tiny-half-started"), __version__)

    with socket.socket() as probe:
        refused = probe.connect_ex((_owner_link.LOOPBACK, _port(published[0]))) != 0
    assert (result, list(data_dir.iterdir()), refused) == (None, [], True)
