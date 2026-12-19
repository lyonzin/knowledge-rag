"""The unauthenticated /metrics endpoint must bind where the MCP server binds.

It used to bind 0.0.0.0 unconditionally, so turning metrics on exposed it on
every interface even when the server itself was loopback-only.
"""

from __future__ import annotations

import http.server

from mcp_server import metrics, server


class _RecordingServer:
    """Stands in for HTTPServer: records the address, never opens a socket."""

    addresses: list = []

    def __init__(self, address, _handler) -> None:
        _RecordingServer.addresses.append(address)

    def serve_forever(self) -> None:
        return None


def _bound_address(monkeypatch, **kwargs) -> tuple:
    _RecordingServer.addresses = []
    monkeypatch.setattr(http.server, "HTTPServer", _RecordingServer)
    metrics.start_metrics_server(9179, **kwargs)
    return _RecordingServer.addresses[0]


def test_given_no_host_when_the_metrics_server_starts_then_it_binds_loopback(monkeypatch):
    assert _bound_address(monkeypatch) == ("127.0.0.1", 9179)


def test_given_a_host_when_the_metrics_server_starts_then_it_binds_that_host(monkeypatch):
    assert _bound_address(monkeypatch, host="0.0.0.0") == ("0.0.0.0", 9179)


def test_given_http_transport_when_serving_then_metrics_bind_the_server_host(monkeypatch):
    observed = []
    monkeypatch.setattr(metrics, "start_metrics_server", lambda port, host: observed.append((port, host)))
    monkeypatch.setattr(server, "_run_transport", lambda transport: None)
    monkeypatch.setattr(server.config, "transport", "streamable-http")
    monkeypatch.setattr(server.config, "metrics_enabled", True)
    monkeypatch.setattr(server.config, "server_host", "10.0.0.5")

    server._serve("streamable-http")

    assert observed == [(server.config.metrics_port, "10.0.0.5")]
