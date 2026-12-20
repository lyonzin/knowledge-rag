"""Behavior of ``instrument(...)``, the exposition text and the ``/metrics`` HTTP endpoint.

Each test swaps in a fresh ``MetricsCollector`` so counts never leak between
tests, and the HTTP server is bound to an ephemeral loopback port and shut down.
"""

from __future__ import annotations

import http.server
import json
import re
import urllib.error
import urllib.request
from unittest.mock import MagicMock

import pytest

from mcp_server import config as config_module
from mcp_server import metrics, server

TOOL_LABEL = '{tool="list_categories"}'
# One Prometheus text-format sample: name, optional {label="value",...}, value.
_LABEL = r'[a-zA-Z_][a-zA-Z0-9_]*="[^"\\\n]*"'
SAMPLE_LINE = re.compile(
    rf"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{{{_LABEL}(,{_LABEL})*\}})? "
    r"([-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?|[-+]Inf|NaN)$"
)


@pytest.fixture
def collector(monkeypatch):
    fresh = metrics.MetricsCollector()
    monkeypatch.setattr(metrics, "_metrics", fresh)
    return fresh


@pytest.fixture
def metrics_on(monkeypatch, collector):
    monkeypatch.setattr(server.config, "metrics_enabled", True)
    monkeypatch.setattr(server.config, "rate_limit_enabled", False)
    return collector


def _sample(exposition: str, name: str) -> float | None:
    for line in exposition.splitlines():
        key, _, value = line.rpartition(" ")
        if key == name:
            return float(value)
    return None


def test_given_metrics_enabled_when_an_instrumented_call_succeeds_then_calls_and_duration_are_recorded(metrics_on):
    tool = metrics.instrument("list_categories")(lambda: "ok")

    tool()
    tool()
    text = metrics_on.exposition()

    observed = [
        _sample(text, f"knowledge_rag_tool_calls_total{TOOL_LABEL}"),
        _sample(text, f"knowledge_rag_tool_duration_seconds_count{TOOL_LABEL}"),
        _sample(text, f"knowledge_rag_tool_errors_total{TOOL_LABEL}"),
    ]
    assert observed == [2.0, 2.0, None]


def test_given_metrics_enabled_when_an_instrumented_call_raises_then_the_error_is_counted_and_reraised(metrics_on):
    def broken():
        raise ValueError("boom")

    tool = metrics.instrument("list_categories")(broken)

    with pytest.raises(ValueError, match="boom"):
        tool()

    text = metrics_on.exposition()
    observed = [
        _sample(text, f"knowledge_rag_tool_errors_total{TOOL_LABEL}"),
        _sample(text, f"knowledge_rag_tool_duration_seconds_count{TOOL_LABEL}"),
    ]
    assert observed == [1.0, 1.0]


def test_given_metrics_disabled_when_an_instrumented_call_runs_then_nothing_is_recorded(monkeypatch, collector):
    monkeypatch.setattr(server.config, "metrics_enabled", False)
    tool = metrics.instrument("list_categories")(lambda: "ok")

    tool()

    assert collector.exposition() == "\n"


def test_given_metrics_enabled_when_a_server_tool_is_called_then_its_counter_uses_the_tool_name(
    monkeypatch, metrics_on
):
    orchestrator = MagicMock()
    orchestrator.list_categories.return_value = {"general": 1}
    monkeypatch.setattr(server, "get_orchestrator", lambda: orchestrator)

    json.loads(server.list_categories())

    assert _sample(metrics_on.exposition(), f"knowledge_rag_tool_calls_total{TOOL_LABEL}") == 1.0


def test_given_counters_gauges_and_histograms_when_exposed_then_every_line_is_a_valid_sample(collector):
    collector.inc("knowledge_rag_tool_calls_total", TOOL_LABEL)
    collector.set_gauge("knowledge_rag_fast_path_migration_docs_total", 7)
    collector.observe("knowledge_rag_tool_duration_seconds", 0.25, TOOL_LABEL)
    collector.observe(metrics.FAST_PATH_LATENCY_SECONDS, 0.002)

    lines = collector.exposition().splitlines()

    assert [line for line in lines if not SAMPLE_LINE.match(line)] == []


def test_given_a_labelled_histogram_when_exposed_then_count_and_sum_keep_the_labels(collector):
    collector.observe("knowledge_rag_tool_duration_seconds", 0.25, TOOL_LABEL)
    collector.observe("knowledge_rag_tool_duration_seconds", 0.5, TOOL_LABEL)

    lines = collector.exposition().splitlines()

    assert lines == [
        f"knowledge_rag_tool_duration_seconds_count{TOOL_LABEL} 2",
        f"knowledge_rag_tool_duration_seconds_sum{TOOL_LABEL} 0.750000",
    ]


@pytest.fixture
def metrics_server(monkeypatch):
    """Run start_metrics_server on an ephemeral loopback port; yield its base URL, then shut it down."""
    started = []

    class LoopbackServer(http.server.HTTPServer):
        def __init__(self, _address, handler):
            super().__init__(("127.0.0.1", 0), handler)
            started.append(self)

    monkeypatch.setattr(http.server, "HTTPServer", LoopbackServer)
    metrics.start_metrics_server(0)
    host, port = started[0].server_address[:2]
    yield f"http://{host}:{port}"
    for running in started:
        running.shutdown()
        running.server_close()


def _get(url: str):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(url, timeout=5)


def test_given_the_metrics_server_when_metrics_is_requested_then_it_serves_the_exposition(metrics_server, collector):
    collector.inc("knowledge_rag_tool_calls_total", TOOL_LABEL)

    with _get(f"{metrics_server}/metrics") as response:
        observed = (response.status, response.headers["Content-Type"], response.read().decode("utf-8"))

    assert observed == (
        200,
        "text/plain; version=0.0.4; charset=utf-8",
        f"knowledge_rag_tool_calls_total{TOOL_LABEL} 1.0\n",
    )


def test_given_the_metrics_server_when_another_path_is_requested_then_it_answers_404(metrics_server):
    with pytest.raises(urllib.error.HTTPError) as caught:
        _get(f"{metrics_server}/other")

    assert caught.value.code == 404


def test_given_a_metrics_section_when_config_loads_then_enabled_and_port_are_used(monkeypatch):
    monkeypatch.setattr(config_module, "_yaml", {"server": {"metrics": {"enabled": True, "port": 9300}}})

    loaded = config_module.Config()

    assert (loaded.metrics_enabled, loaded.metrics_port) == (True, 9300)


def test_given_an_out_of_range_metrics_port_when_config_loads_then_the_default_port_applies(monkeypatch):
    monkeypatch.setattr(config_module, "_yaml", {"server": {"metrics": {"enabled": True, "port": 70000}}})

    loaded = config_module.Config()

    assert loaded.metrics_port == 9179


@pytest.mark.parametrize(("raw_port", "expected"), [(8200, 8200), (0, 8179), ("80", 8179)])
def test_given_a_server_port_when_config_loads_then_only_a_valid_int_is_kept(monkeypatch, raw_port, expected):
    monkeypatch.setattr(config_module, "_yaml", {"server": {"port": raw_port}})

    loaded = config_module.Config()

    assert loaded.server_port == expected
