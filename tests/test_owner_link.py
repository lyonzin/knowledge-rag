"""The owner's loopback endpoint and a follower's forwarding: file, staleness, versions, opt-out, transport.

The transport tests serve a tiny MCPServer on 127.0.0.1 in this process; no
index, model or network beyond loopback.
"""

from __future__ import annotations

import json
import os
import sys

import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from support.tool_calls import TOOL_CALLS, is_refusal

from mcp_server import __version__, _owner_link, _writer_role, instance_lock, server

FORWARDED_TEXT = '{"status": "success", "forwarded": true}'


def _endpoint(pid=None, version=__version__, url="http://127.0.0.1:1/mcp"):
    return _owner_link.Endpoint(url, "token", os.getpid() if pid is None else pid, version)


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(server.config, "data_dir", tmp_path)
    return tmp_path


@pytest.fixture
def follower(monkeypatch, data_dir):
    """This process as a follower whose owner (writer_lock, this PID) published an endpoint."""
    monkeypatch.delenv(instance_lock.ENV_VAR, raising=False)
    monkeypatch.setenv(_owner_link.FOLLOWER_MODE_ENV, "forward")
    monkeypatch.setattr(server.config, "rate_limit_enabled", False)
    monkeypatch.setattr(_writer_role, "STATE", _writer_role.RoleState())
    _writer_role.become_follower(lambda: pytest.fail("the owner is alive: no take-over"))
    forwarded = []

    def fake_forward(endpoint, tool_name, arguments):
        forwarded.append((tool_name, arguments))
        return FORWARDED_TEXT

    monkeypatch.setattr(_owner_link, "forward_call", fake_forward)
    with instance_lock.writer_lock():
        yield forwarded


def test_given_a_written_endpoint_when_it_is_read_then_it_round_trips(data_dir):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _owner_link.write_endpoint(_endpoint(), path)

    assert (_owner_link.read_endpoint(path), "started_at" in json.loads(path.read_text())) == (_endpoint(), True)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits; Windows relies on the profile ACL")
def test_given_a_written_endpoint_when_its_mode_is_checked_then_only_the_owner_can_read_it(data_dir):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _owner_link.write_endpoint(_endpoint(), path)

    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("content", ["", "not json", "{}", '{"url": "http://127.0.0.1:1/mcp"}'])
def test_given_a_malformed_endpoint_file_when_it_is_read_then_there_is_none(data_dir, content):
    path = data_dir / _owner_link.ENDPOINT_FILE
    path.write_text(content, encoding="utf-8")

    assert _owner_link.read_endpoint(path) is None


def test_given_an_endpoint_off_loopback_when_it_is_read_then_it_is_ignored(data_dir):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _owner_link.write_endpoint(_endpoint(url="http://example.com:80/mcp"), path)

    assert _owner_link.read_endpoint(path) is None


def test_given_an_endpoint_of_a_previous_owner_when_the_current_one_is_looked_up_then_it_is_stale(data_dir):
    _owner_link.write_endpoint(_endpoint(pid=os.getpid() + 1), data_dir / _owner_link.ENDPOINT_FILE)

    assert _owner_link.owner_endpoint(os.getpid()) is None


def test_given_another_process_endpoint_when_this_one_exits_then_the_file_stays(data_dir):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _owner_link.write_endpoint(_endpoint(pid=os.getpid() + 1), path)

    _owner_link.remove_endpoint_if_ours(path)

    assert path.exists()


def test_given_its_own_endpoint_when_this_process_exits_then_the_file_is_removed(data_dir):
    path = data_dir / _owner_link.ENDPOINT_FILE
    _owner_link.write_endpoint(_endpoint(), path)

    _owner_link.remove_endpoint_if_ours(path)

    assert not path.exists()


@pytest.mark.parametrize(
    ("value", "enabled"), [(None, True), ("forward", True), ("refuse", False), (" REFUSE ", False)]
)
def test_given_the_follower_mode_variable_when_read_then_forward_is_the_default(monkeypatch, value, enabled):
    monkeypatch.delenv(_owner_link.FOLLOWER_MODE_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(_owner_link.FOLLOWER_MODE_ENV, value)

    assert _owner_link.is_forwarding_enabled() is enabled


@pytest.mark.parametrize("tool_name", sorted(TOOL_CALLS))
def test_given_a_follower_and_a_published_endpoint_when_a_tool_is_called_then_the_owner_answers(
    follower, data_dir, tool_name
):
    _owner_link.write_endpoint(_endpoint(), data_dir / _owner_link.ENDPOINT_FILE)

    answer = getattr(server, tool_name)(**TOOL_CALLS[tool_name])

    assert (answer, [name for name, _arguments in follower]) == (FORWARDED_TEXT, [tool_name])


def test_given_a_follower_when_a_tool_is_forwarded_then_its_arguments_go_by_name(follower, data_dir):
    _owner_link.write_endpoint(_endpoint(), data_dir / _owner_link.ENDPOINT_FILE)

    server.get_document("notes/a.md")

    assert follower == [("get_document", {"filepath": "notes/a.md"})]


def test_given_an_owner_of_another_version_when_a_follower_is_called_then_it_refuses_and_names_both(follower, data_dir):
    _owner_link.write_endpoint(_endpoint(version="0.0.1"), data_dir / _owner_link.ENDPOINT_FILE)

    answer = json.loads(server.list_categories())

    assert (is_refusal(answer), "0.0.1" in answer["message"], __version__ in answer["message"], follower) == (
        True,
        True,
        True,
        [],
    )


def test_given_the_refuse_mode_when_a_follower_is_called_then_it_refuses_as_before(follower, data_dir, monkeypatch):
    monkeypatch.setenv(_owner_link.FOLLOWER_MODE_ENV, "refuse")
    _owner_link.write_endpoint(_endpoint(), data_dir / _owner_link.ENDPOINT_FILE)

    answer = json.loads(server.list_categories())

    assert (is_refusal(answer), answer["owner_pid"], follower) == (True, os.getpid(), [])


def test_given_no_endpoint_file_when_a_follower_is_called_then_it_refuses_as_before(follower):
    answer = json.loads(server.list_categories())

    assert (is_refusal(answer), follower) == (True, [])


# Transport: a real loopback endpoint in this process.

_tiny = MCPServer("tiny-owner")


@_tiny.tool()
def echo(text: str) -> str:
    """Answer the text it got."""
    return f"echo:{text}"


@_tiny.tool()
def fail() -> str:
    """Answer an error result."""
    raise ToolError("owner-side failure")


@pytest.fixture(scope="module")
def live_endpoint(tmp_path_factory):
    """One loopback endpoint for the module: its daemon thread lives until the test process exits."""
    original = server.config.data_dir
    server.config.data_dir = tmp_path_factory.mktemp("owner")
    try:
        endpoint = _owner_link.publish_owner_endpoint(_tiny, __version__)
    finally:
        server.config.data_dir = original
    assert endpoint is not None
    return endpoint


def test_given_a_live_endpoint_when_a_call_is_forwarded_then_the_owner_text_comes_back(live_endpoint):
    assert _owner_link.forward_call(live_endpoint, "echo", {"text": "hi"}) == "echo:hi"


def test_given_an_owner_error_result_when_forwarded_then_it_is_raised_with_its_detail(live_endpoint):
    with pytest.raises(_owner_link.OwnerError) as raised:
        _owner_link.forward_call(live_endpoint, "fail", {})

    assert str(raised.value) == "owner-side failure"


@pytest.mark.parametrize(
    ("text", "detail"),
    [("Error executing tool fail: boom", "boom"), ("Error executing tool fail", _owner_link._OWNER_CRASHED)],
)
def test_given_an_owner_error_text_when_reduced_then_the_sdk_prefix_is_not_doubled(text, detail):
    assert _owner_link._error_detail("fail", text) == detail


def test_given_a_wrong_token_when_a_call_is_forwarded_then_the_owner_is_not_reached(live_endpoint):
    forged = _owner_link.Endpoint(live_endpoint.url, "wrong", live_endpoint.pid, live_endpoint.version)

    assert _owner_link.forward_call(forged, "echo", {"text": "hi"}) is None


def test_given_a_closed_port_when_a_call_is_forwarded_then_it_answers_none_for_the_take_over(live_endpoint):
    gone = _owner_link.Endpoint("http://127.0.0.1:9/mcp", live_endpoint.token, live_endpoint.pid, __version__)

    assert _owner_link.forward_call(gone, "echo", {"text": "hi"}) is None
