"""TCP keep-alive on the Gemini connection (2026-12-15, docs/tcp_keepalive_20261215.md). No model is called, nothing leaves the machine.

The network this project runs on resets any connection that is silent for about 300 seconds (proved with an idle connection to an unrelated
server). A Gemini call that thinks for longer than that before its first piece of text is such a connection. Keep-alive probes every 60 s keep it up.
"""
import http.server
import socket
import threading
from pathlib import Path

import pytest

from lifecompass import llm, modelchain, netopts, tunables

SRC = Path(__file__).resolve().parents[1] / "src" / "lifecompass"


def test_the_options_turn_keepalive_on_and_probe_well_before_the_300_second_reset():
    options = netopts.keepalive_socket_options()
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
    idle = dict(((lvl, opt), val) for lvl, opt, val in options)[(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE)]
    interval = dict(((lvl, opt), val) for lvl, opt, val in options)[(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL)]
    assert (idle, interval) == (60, 20)
    assert idle + 3 * interval < 300                                            # the first probe and a few retries all land before the reset


def test_the_idle_time_cannot_be_configured_past_the_reset():
    default, low, high = tunables._TABLE["network"]["keepalive_idle_seconds"]
    assert default < 300 and high < 300                                         # even a config.toml typo cannot set a first probe later than the reset
    assert float(tunables.get("network", "keepalive_idle_seconds")) < 300


def test_a_python_that_cannot_set_the_idle_time_is_refused_not_silently_left_at_the_two_hour_default(monkeypatch):
    monkeypatch.delattr(socket, "TCP_KEEPIDLE", raising=False)
    with pytest.raises(RuntimeError, match="TCP_KEEPIDLE"):
        netopts.keepalive_socket_options()
    assert netopts.genai_http_options() is None                                 # the client is then built the old way and the log says so


def test_the_client_the_project_builds_carries_the_options_in_its_transport(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x" * 24)
    client = llm._client()
    transport = client._api_client._httpx_client._transport
    pool = getattr(transport, "_pool", None)
    assert getattr(pool, "_socket_options", None) == netopts.keepalive_socket_options()


def test_a_plain_genai_client_has_none_which_is_why_this_was_needed():
    from google import genai
    transport = genai.Client(api_key="x" * 24)._api_client._httpx_client._transport
    assert getattr(getattr(transport, "_pool", None), "_socket_options", None) in (None, [])


def test_every_place_that_makes_a_gemini_client_goes_through_the_options():
    for name in ("llm.py", "modelchain.py"):
        assert "http_options=netopts.genai_http_options()" in (SRC / name).read_text(encoding="utf-8"), name
    for path in SRC.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name not in ("llm.py", "modelchain.py", "deps_smoke.py"):
            assert "genai.Client(" not in text, path.name                       # a new client made elsewhere would be left without keep-alive


def test_a_real_connection_made_through_the_transport_gets_the_options_on_its_socket(monkeypatch):
    class Quiet(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen = []
    original = socket.socket.setsockopt

    def record(self, *args):
        seen.append(tuple(args[:3]))
        return original(self, *args)

    monkeypatch.setattr(socket.socket, "setsockopt", record)
    try:
        lib = netopts._http_library()
        with lib.Client(transport=lib.HTTPTransport(socket_options=netopts.keepalive_socket_options())) as client:
            assert client.get(f"http://127.0.0.1:{server.server_address[1]}/").text == "ok"
    finally:
        monkeypatch.undo()
        server.shutdown()
    for option in netopts.keepalive_socket_options():
        assert option in seen, option
