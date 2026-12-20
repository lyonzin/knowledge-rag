"""``add_from_url`` never fetches a non-public address (SSRF).

The tool fetches whatever URL a client, or an agent reading injected text, asks
for and indexes the body, where any search returns it. Before this guard it
fetched loopback, private networks and the cloud metadata endpoint
(169.254.169.254), and followed redirects to them. ``requests`` and DNS are
replaced by stubs, so no test touches the network.
"""

import sys
from unittest.mock import MagicMock

import pytest

from mcp_server import server, url_guard

PUBLIC = "93.184.215.14"
PAGE = "<html><head><title>Page</title></head><body><p>public text</p></body></html>"


def _response(status=200, location=None, peer=PUBLIC):
    response = MagicMock(text=PAGE, status_code=status)
    response.headers = {"location": location} if location else {}
    response.raw._connection.sock.getpeername.return_value = (peer, 443)
    return response


@pytest.fixture
def fetches(monkeypatch):
    """Record every GET; ``responses`` maps a URL to its reply (default: a 200 page)."""
    calls: list[str] = []
    responses: dict = {}

    def get(url, **_):
        calls.append(url)
        return responses.get(url, _response())

    monkeypatch.setitem(sys.modules, "requests", MagicMock(get=get))
    monkeypatch.setattr(url_guard, "resolve_host", lambda host: {"public.test": [PUBLIC]}.get(host, [host]))
    return calls, responses


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/x",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/wiki",
        "https://192.168.1.1/",
        "https://[::1]/x",
        "https://[::ffff:127.0.0.1]/x",
        "https://0.0.0.0/x",
    ],
)
def test_given_a_non_public_address_when_adding_from_url_then_it_is_refused_unfetched(
    isolated_orchestrator, fetches, url
):
    calls, _ = fetches

    result = isolated_orchestrator.add_from_url(url, "general", None)

    assert ("error" in result, calls) == (True, [])


def test_given_a_name_resolving_to_a_private_address_when_adding_then_it_is_refused(
    isolated_orchestrator, fetches, monkeypatch
):
    calls, _ = fetches
    monkeypatch.setattr(url_guard, "resolve_host", lambda host: ["10.1.2.3"])

    result = isolated_orchestrator.add_from_url("https://intranet.test/page", "general", None)

    assert ("error" in result, calls) == (True, [])


def test_given_a_public_page_redirecting_to_metadata_when_adding_then_the_redirect_is_not_followed(
    isolated_orchestrator, fetches
):
    calls, responses = fetches
    responses["https://public.test/go"] = _response(302, "http://169.254.169.254/latest/meta-data/")

    result = isolated_orchestrator.add_from_url("https://public.test/go", "general", None)

    assert ("error" in result, calls) == (True, ["https://public.test/go"])


def test_given_a_public_redirect_to_a_public_page_when_adding_then_it_is_followed(isolated_orchestrator, fetches):
    calls, responses = fetches
    responses["https://public.test/old"] = _response(301, "/new")

    result = isolated_orchestrator.add_from_url("https://public.test/old", "general", None)

    assert ("error" not in result, calls) == (True, ["https://public.test/old", "https://public.test/new"])


def test_given_endless_redirects_when_adding_then_it_stops_with_an_error(isolated_orchestrator, fetches):
    calls, responses = fetches
    responses["https://public.test/loop"] = _response(302, "https://public.test/loop")

    result = isolated_orchestrator.add_from_url("https://public.test/loop", "general", None)

    assert ("error" in result, len(calls)) == (True, url_guard.MAX_URL_REDIRECTS + 1)


def test_given_a_host_that_does_not_resolve_when_adding_then_it_is_refused(isolated_orchestrator, fetches, monkeypatch):
    calls, _ = fetches

    def unresolvable(host):
        raise OSError("name not known")

    monkeypatch.setattr(url_guard, "resolve_host", unresolvable)

    result = isolated_orchestrator.add_from_url("https://missing.test/", "general", None)

    assert ("error" in result, calls) == (True, [])


def test_given_private_urls_allowed_when_adding_an_intranet_page_then_it_is_fetched(
    isolated_orchestrator, fetches, monkeypatch
):
    calls, _ = fetches
    monkeypatch.setattr(server.config, "allow_private_urls", True)

    result = isolated_orchestrator.add_from_url("https://10.0.0.5/wiki", "general", None)

    assert ("error" not in result, calls) == (True, ["https://10.0.0.5/wiki"])


def test_given_dns_rebinding_to_a_private_address_when_connecting_then_the_page_is_refused(
    isolated_orchestrator, fetches
):
    calls, responses = fetches
    responses["https://public.test/rebind"] = _response(peer="10.0.0.7")

    result = isolated_orchestrator.add_from_url("https://public.test/rebind", "general", None)

    assert ("error" in result, "10.0.0.7" in result.get("error", "")) == (True, True)


def test_given_a_proxy_for_the_url_when_the_peer_is_the_private_proxy_then_the_page_is_fetched(
    isolated_orchestrator, fetches, monkeypatch
):
    _, responses = fetches
    responses["https://public.test/via-proxy"] = _response(peer="10.0.0.8")
    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.8:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    result = isolated_orchestrator.add_from_url("https://public.test/via-proxy", "general", None)

    assert "error" not in result, result
