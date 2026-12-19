"""Behavior of the optional rate limiter (``server.rate_limit``) and its wiring into the MCP tools.

The limiter reads ``time.monotonic`` through the module's ``time`` attribute, so
the tests drive the sliding window with a fake clock instead of sleeping.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mcp_server import config as config_module
from mcp_server import ratelimit, server

WINDOW_SECONDS = 60
RATE_LIMIT_MESSAGE = "Rate limit exceeded. Retry after a short delay."


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(ratelimit, "time", SimpleNamespace(monotonic=fake.monotonic))
    return fake


@pytest.fixture
def limits(monkeypatch):
    """Enable the limiter with the given budget; the cached limiter is rebuilt and restored."""

    def configure(*, rpm: int, burst: int, enabled: bool = True) -> None:
        monkeypatch.setattr(server.config, "rate_limit_enabled", enabled)
        monkeypatch.setattr(server.config, "rate_limit_rpm", rpm)
        monkeypatch.setattr(server.config, "rate_limit_burst", burst)
        monkeypatch.setattr(ratelimit, "_limiter", None)

    return configure


def _allowed(counter: ratelimit.SlidingWindowCounter, calls: int, client_id: str = "default") -> list[bool]:
    return [counter.allow(client_id) for _ in range(calls)]


def test_given_calls_under_the_limit_when_allowed_then_every_call_passes(clock):
    counter = ratelimit.SlidingWindowCounter(window_seconds=WINDOW_SECONDS, max_requests=3, burst=0)

    assert _allowed(counter, 3) == [True, True, True]


def test_given_the_limit_is_reached_when_burst_remains_then_burst_calls_pass_and_the_next_is_rejected(clock):
    counter = ratelimit.SlidingWindowCounter(window_seconds=WINDOW_SECONDS, max_requests=2, burst=2)

    assert _allowed(counter, 5) == [True, True, True, True, False]


def test_given_a_full_window_when_the_oldest_call_ages_out_then_exactly_one_slot_frees(clock):
    counter = ratelimit.SlidingWindowCounter(window_seconds=WINDOW_SECONDS, max_requests=2, burst=0)
    counter.allow()
    clock.now += 30
    counter.allow()

    clock.now += WINDOW_SECONDS - 30  # first call is now exactly one window old
    observed = _allowed(counter, 2)

    assert observed == [True, False]


def test_given_a_full_window_when_a_whole_window_passes_then_the_budget_is_restored(clock):
    counter = ratelimit.SlidingWindowCounter(window_seconds=WINDOW_SECONDS, max_requests=1, burst=1)
    _allowed(counter, 3)

    clock.now += WINDOW_SECONDS + 0.001

    assert _allowed(counter, 3) == [True, True, False]


def test_given_one_client_is_exhausted_when_another_client_calls_then_it_has_its_own_budget(clock):
    counter = ratelimit.SlidingWindowCounter(window_seconds=WINDOW_SECONDS, max_requests=1, burst=0)
    counter.allow("a")

    assert (counter.allow("a"), counter.allow("b")) == (False, True)


def test_given_the_limit_is_exceeded_when_a_wrapped_call_arrives_then_it_returns_the_documented_error(clock, limits):
    limits(rpm=1, burst=0)
    calls = []
    tool = ratelimit.rate_limited(lambda: calls.append("ran") or "ok")
    tool()

    answer = json.loads(tool())

    expected = {"status": "error", "message": RATE_LIMIT_MESSAGE, "retry_after_seconds": 60}
    assert (answer, calls) == (expected, ["ran"])


def test_given_rate_limiting_is_disabled_when_calls_exceed_the_budget_then_none_is_limited(clock, limits):
    limits(rpm=1, burst=0, enabled=False)
    tool = ratelimit.rate_limited(lambda: "ok")

    assert [tool() for _ in range(5)] == ["ok"] * 5


def test_given_the_wrapper_when_called_then_it_keeps_the_function_name_and_arguments(clock, limits):
    limits(rpm=5, burst=0)

    def add(a, b=0):
        return a + b

    wrapped = ratelimit.rate_limited(add)

    assert (wrapped.__name__, wrapped(2, b=3)) == ("add", 5)


@pytest.fixture
def mock_orch(monkeypatch):
    orchestrator = MagicMock()
    orchestrator.list_categories.return_value = {"general": 1}
    orchestrator.get_stats.return_value = {"total_documents": 1, "total_chunks": 1}
    monkeypatch.setattr(server, "get_orchestrator", lambda: orchestrator)
    return orchestrator


def test_given_limiting_is_enabled_when_a_tool_is_called_past_the_budget_then_the_server_rejects_it(
    clock, limits, mock_orch
):
    limits(rpm=1, burst=1)

    answers = [json.loads(server.list_categories()) for _ in range(3)]

    observed = ([a.get("message") == RATE_LIMIT_MESSAGE for a in answers], mock_orch.list_categories.call_count)
    assert observed == ([False, False, True], 2)


def test_given_two_different_tools_when_the_budget_is_spent_then_they_share_one_default_bucket(
    clock, limits, mock_orch
):
    limits(rpm=1, burst=0)
    server.list_categories()

    answer = json.loads(server.get_index_stats())

    assert (answer["message"], mock_orch.get_stats.call_count) == (RATE_LIMIT_MESSAGE, 0)


def test_given_limiting_is_disabled_by_default_when_config_has_no_rate_limit_section_then_it_is_off(monkeypatch):
    monkeypatch.setattr(config_module, "_yaml", {})

    loaded = config_module.Config()

    assert (loaded.rate_limit_enabled, loaded.rate_limit_rpm, loaded.rate_limit_burst) == (False, 60, 10)


def test_given_a_rate_limit_section_when_config_loads_then_its_values_are_used(monkeypatch):
    section = {"enabled": True, "requests_per_minute": 30, "burst": 4}
    monkeypatch.setattr(config_module, "_yaml", {"server": {"rate_limit": section}})

    loaded = config_module.Config()

    assert (loaded.rate_limit_enabled, loaded.rate_limit_rpm, loaded.rate_limit_burst) == (True, 30, 4)


def test_given_invalid_rate_limit_values_when_config_loads_then_the_defaults_apply(monkeypatch):
    section = {"enabled": True, "requests_per_minute": 0, "burst": -1}
    monkeypatch.setattr(config_module, "_yaml", {"server": {"rate_limit": section}})

    loaded = config_module.Config()

    assert (loaded.rate_limit_rpm, loaded.rate_limit_burst) == (60, 10)
