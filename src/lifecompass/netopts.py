"""The network side of the Gemini connection: TCP keep-alive.

Why this exists (proved 2026-12-15, docs/tcp_keepalive_20261215.md): the network this machine sits on resets (RST, WinError 10054) any TCP
connection that stays silent for about 300 seconds. A Gemini call that thinks for more than 300 seconds before its first piece of text arrives
is exactly such a connection, so it was cut at 300 to 308 seconds and the whole stage started again, 22 times in a row on one video. An idle
connection to an unrelated server was reset the same way after 301 and 303 seconds, and the same connection with keep-alive probes every
30, 60 or 120 seconds stayed up for the whole 380 seconds of the test.

Keep-alive makes the operating system send a tiny probe on an idle connection (nothing is sent at the application level), which the network
counts as activity. Nothing about the request, the model or the answer changes.
"""
from __future__ import annotations

import socket

from . import tunables
from .logging_setup import get_logger

file_log = get_logger("netopts")


def keepalive_socket_options() -> list[tuple[int, int, int]]:
    """(level, option, value) triples for socket.setsockopt: keep-alive on, the first probe after `keepalive_idle_seconds` of silence, then one
    every `keepalive_interval_seconds` (config.toml [network]). Raises RuntimeError when this Python cannot set the idle time, because a
    keep-alive left at the operating system's default (two hours on Windows) would do nothing and look like it works."""
    idle = int(tunables.get("network", "keepalive_idle_seconds"))
    interval = int(tunables.get("network", "keepalive_interval_seconds"))
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", idle), ("TCP_KEEPINTVL", interval)):
        constant = getattr(socket, name, None)
        if constant is None:
            raise RuntimeError(f"this Python has no socket.{name}, so the idle time of a keep-alive cannot be set")
        options.append((socket.IPPROTO_TCP, constant, value))
    return options


def _http_library():
    """The HTTP library google-genai itself uses: httpx2 when the library knows it (google-genai 3.x), else httpx. The genai client builds its
    client class from the type of the transport it is given, so the transport has to come from the same family."""
    from google.genai import _api_client
    lib = getattr(_api_client, "httpx2", None)
    if lib is not None:
        return lib
    import httpx
    return httpx


def genai_http_options():
    """`types.HttpOptions` for genai.Client whose connections carry the keep-alive options, or None when it cannot be built (the client is then
    made the old way, without keep-alive, and the reason goes to the log: a broken keep-alive must never stop a call from being made)."""
    try:
        from google.genai import types
        transport = _http_library().HTTPTransport(socket_options=keepalive_socket_options())
        return types.HttpOptions(client_args={"transport": transport})
    except Exception as e:  # noqa: BLE001
        file_log.warning(f"TCP keep-alive is NOT active on the Gemini connection: {type(e).__name__}: {e}")
        return None
