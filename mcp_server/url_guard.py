"""Refuse URLs whose host is not on the public internet, before the fetch and at every redirect (SSRF).

``add_from_url`` fetches whatever URL a client, or an agent reading injected
text, asks for and indexes the body, where any search returns it. Without this
check it reached loopback services, private networks and the cloud metadata
endpoint (169.254.169.254), directly or through a redirect.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass

MAX_URL_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_SCHEMES = ("http", "https")
_ALLOW_HINT = "Set server.allow_private_urls: true to index pages on your own network."


class UrlRefused(ValueError):
    """The URL must not be fetched; the message says why."""


def resolve_host(host: str) -> list[str]:
    """Return every address ``host`` resolves to; a literal IP resolves to itself."""
    return [str(info[4][0]) for info in socket.getaddrinfo(host, None)]


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def check_url(url: str, allow_private: bool) -> None:
    """Raise ``UrlRefused`` unless ``url`` is http(s) and its host resolves only to public addresses."""
    parts = urlsplit(url)
    if parts.scheme not in _SCHEMES:
        raise UrlRefused("Only http:// and https:// URLs are supported")
    host = parts.hostname
    if not host:
        raise UrlRefused("The URL has no host")
    if allow_private:
        return
    try:
        addresses = resolve_host(host)
    except (OSError, UnicodeError) as exc:
        raise UrlRefused(f"Could not resolve {host}: {exc}") from exc
    blocked = [address for address in addresses if not _is_public(address)]
    if blocked or not addresses:
        shown = ", ".join(blocked) or "no address"
        raise UrlRefused(f"Refusing {host}: it resolves to {shown}, which is not a public address. {_ALLOW_HINT}")


def _connected_address(response: Any) -> str | None:
    """Return the IP the response's socket is connected to, or None when it cannot be read."""
    try:
        peer = response.raw._connection.sock.getpeername()[0]
    except (AttributeError, OSError, IndexError, TypeError):
        return None
    return peer if isinstance(peer, str) else None


def _check_connected_peer(url: str, response: Any) -> None:
    """Refuse a response whose socket reached a non-public address (DNS rebinding after check_url)."""
    host = urlsplit(url).hostname or ""
    # Through a proxy the socket reaches the proxy, often on a private address; the proxy resolves the host.
    if getproxies().get(urlsplit(url).scheme) and not proxy_bypass(host):
        return
    peer = _connected_address(response)
    if peer is not None and not _is_public(peer):
        response.close()
        raise UrlRefused(
            f"Refusing {host}: the connection reached {peer}, which is not a public address. {_ALLOW_HINT}"
        )


def fetch_public(url: str, get: Callable[..., Any], allow_private: bool, **request_args: Any) -> Any:
    """GET ``url`` with ``get``, following up to MAX_URL_REDIRECTS redirects and checking every hop.

    Each hop is checked twice: its host's addresses before the request, and the address the
    socket actually reached before the body is read (stream=True), which defeats DNS rebinding.
    """
    current = url
    for _ in range(MAX_URL_REDIRECTS + 1):
        check_url(current, allow_private)
        response = get(current, allow_redirects=False, stream=True, **request_args)
        if not allow_private:
            _check_connected_peer(current, response)
        location = response.headers.get("location") if response.status_code in _REDIRECT_STATUSES else None
        if not location:
            return response
        response.close()
        current = urljoin(current, location)
    raise UrlRefused(f"Stopped after {MAX_URL_REDIRECTS} redirects")
