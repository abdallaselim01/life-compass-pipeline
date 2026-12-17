#!/usr/bin/env python3
"""
Local HTTP listener for the one-click bookmarklet trigger. Same pattern as
the language pipeline's listener.py: click a bookmark after finishing a
video, it POSTs the current URL here, a background thread runs the
ingest pipeline so the click returns instantly.
"""
from __future__ import annotations

import html
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

# The project's .env is read BEFORE the modules below are imported: llm.py reads GEMINI_USE_STRUCTURED_OUTPUT when it is imported, and
# override=True makes the project's own keys win over a same-named variable set elsewhere in Windows (audit 2026-11-21).
load_dotenv(override=True)

from .pipeline import process_video
from .audio import extract_video_id
from .logging_setup import get_logger

file_log = get_logger("listener")

PORT = 8935  # different port than the language pipeline's listener (8934)
             # so both can run simultaneously without conflict

# Why did the listener stop? A listener killed from outside (taskkill, a machine restart) cannot write anything as it dies, so each run leaves a
# small marker (data/listener_run.json): started at, pid, and -- when the listener ends by itself or by a catchable signal -- the reason. The NEXT
# start reads it and, if the previous run left no reason, says so in the master log (maintenance 2026-12-04: four "listener is down" events in one
# day with nothing recorded about why).
RUN_STATE_PATH = Path(__file__).resolve().parents[2] / "data" / "listener_run.json"


def _read_run(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_run(path: Path, state: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass                                                   # a diagnostic note must never stop the listener


def record_start(path: Path | None = None, now: float | None = None, pid: int | None = None) -> str | None:
    """Writes this run's marker and returns a sentence about the PREVIOUS run when it left no reason (None when it stopped with one, or
    when there was no previous run)."""
    path = Path(path) if path else RUN_STATE_PATH
    now = time.time() if now is None else now
    prev = _read_run(path)
    _write_run(path, {"pid": pid or os.getpid(), "started": now})
    if prev.get("pid") and not prev.get("stopped_reason"):
        began = prev.get("started")
        when = datetime.fromtimestamp(began).strftime("%Y-%m-%d %H:%M:%S") if isinstance(began, (int, float)) else "an unknown time"
        return (f"the previous listener (pid {prev['pid']}, started {when}) ended without recording a reason: it was stopped from outside "
                f"the process (taskkill, a restart of the machine) or the interpreter died; a restart on purpose with scripts\\restart_listener.py "
                f"records its reason")
    return None


def record_stop(reason: str, path: Path | None = None, now: float | None = None, pid: int | None = None) -> None:
    """Adds the reason to this run's marker (never to another run's: a newer listener may already have written its own)."""
    path = Path(path) if path else RUN_STATE_PATH
    state = _read_run(path)
    if state.get("pid") == (pid or os.getpid()):
        state.update(stopped_reason=reason, stopped=time.time() if now is None else now)
        _write_run(path, state)


def _stop_on_signal(signum, frame) -> None:
    name = signal.Signals(signum).name
    record_stop(f"signal {name}")
    file_log.info(f"listener stopped by signal {name}")
    raise SystemExit(0)


# In-memory guard against duplicate concurrent processing of the same video
# -- e.g. an accidental double-click on the bookmarklet before the first
# click's background thread has finished and recorded the video as done in
# store.processed_videos. Without this, both requests pass the
# is_video_processed check (neither has finished yet) and run a full,
# separate extraction -- silently doubling Gemini quota spend for nothing.
_in_progress: set[str] = set()
_in_progress_lock = threading.Lock()


# Who may start a video (audit 2026-11-21). The listener only answers this computer, but any web page the browser has open can still
# send it a request, and a page of another site could spend the quota on videos nobody chose. The bookmarklet runs inside a YouTube page,
# so a request that names an Origin or a Referer must name YouTube. A request that names neither (a plain call, or a browser that
# strips both) is let through only when the browser does not itself say the call comes from another site (the bookmarklet is a fetch, which
# always names its Origin; an <img> or a link with no referrer does not, but is marked Sec-Fetch-Site: cross-site). The Host must be a
# loopback name, so a page that points its own hostname at 127.0.0.1 (DNS rebinding) is refused too.
ALLOWED_SITES = ("youtube.com", "youtu.be")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _site_allowed(value: str) -> bool:
    host = (urlparse(value).hostname or "").lower()
    return any(host == site or host.endswith("." + site) for site in ALLOWED_SITES)


class Handler(BaseHTTPRequestHandler):
    def _foreign(self) -> str | None:
        """Why the request is refused (a foreign Host, Origin or Referer, or an unlabelled cross-site call), or None when it is fine."""
        host = (self.headers.get("Host") or "").strip()
        if (urlparse(f"//{host}").hostname or "") not in LOOPBACK_HOSTS:
            return f"Host={host}"
        for name in ("Origin", "Referer"):
            value = self.headers.get(name)
            if value is not None and (value.strip().lower() == "null" or not _site_allowed(value)):
                return f"{name}={value}"
        if self.headers.get("Origin") is None and self.headers.get("Referer") is None:
            site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if site in ("cross-site", "same-site"):
                return f"Sec-Fetch-Site={site} without Origin or Referer"
        return None

    def _cors_origin(self) -> str | None:
        """The calling page's own origin, when it is YouTube: the only origin that is told it may read the answer."""
        origin = self.headers.get("Origin")
        return origin if origin and origin.strip().lower() != "null" and _site_allowed(origin) else None

    def _send(self, status: int, body: str, content_type: str = "text/plain; charset=utf-8"):
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if (origin := self._cors_origin()):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _status_refused(self) -> str | None:
        """The live status page (status.py) is read-only and for this computer's own browser: the Host must be a loopback name (no DNS
        rebinding), an Origin or Referer, when sent, must be this same listener (its own page asking for its own JSON), and a call the browser
        itself marks cross-site is refused. A page of another site can neither read it nor use it."""
        host = (self.headers.get("Host") or "").strip()
        if (urlparse(f"//{host}").hostname or "") not in LOOPBACK_HOSTS:
            return f"Host={host}"
        for name in ("Origin", "Referer"):
            value = self.headers.get(name)
            if value is not None and (urlparse(value).hostname or "").lower() not in LOOPBACK_HOSTS:
                return f"{name}={value}"
        if (self.headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
            return "Sec-Fetch-Site=cross-site"
        return None

    def _status(self, path: str):
        refused = self._status_refused()
        if refused:
            file_log.warning(f"403: status page refused ({refused})")
            self._send(403, "forbidden")
            return
        from . import status
        if path == "/status":
            self._send(200, status.PAGE_HTML, "text/html; charset=utf-8")
        else:
            self._send(200, json.dumps(status.collect(), ensure_ascii=False), "application/json; charset=utf-8")

    def _stream(self):
        """/status/stream: the status page is PUSHED every change as a Server-Sent Event (status.stream_events) instead of asking every few seconds.
        Same access rules as the page; a closed tab only ends this connection's thread."""
        refused = self._status_refused()
        if refused:
            file_log.warning(f"403: status stream refused ({refused})")
            self._send(403, "forbidden")
            return
        from . import status
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def write(chunk: bytes) -> None:
            self.wfile.write(chunk)
            self.wfile.flush()

        try:
            status.stream_events(write)
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    def do_OPTIONS(self):
        self.send_response(204)
        if (origin := self._cors_origin()):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        file_log.debug(f"GET {self.path} from {self.client_address}")
        if parsed.path in ("/status", "/status.json"):
            self._status(parsed.path)
            return
        if parsed.path == "/status/stream":
            self._stream()
            return
        if parsed.path != "/process":
            file_log.warning(f"404 for path={parsed.path}")
            self._send(404, "not found")
            return

        foreign = self._foreign()
        if foreign:
            file_log.warning(f"403: request not from YouTube ({foreign}) for {self.path}")
            self._send(403, "forbidden")
            return

        qs = parse_qs(parsed.query)
        url = (qs.get("url") or [""])[0]
        if not url:
            file_log.warning("400: missing ?url=")
            self._send(400, "missing ?url=")
            return

        try:
            vid = extract_video_id(url)
        except ValueError:
            vid = None

        if vid:
            with _in_progress_lock:
                if vid in _in_progress:
                    file_log.warning(f"Rejected duplicate concurrent request for video_id={vid}")
                    self._send(200, f"Already processing this video (from an earlier click) -- ignoring duplicate.\n{url}")
                    return
                _in_progress.add(vid)

        file_log.info(f"Accepted request, dispatching background thread for url={url} "
                      f"(Origin={self.headers.get('Origin')}, Referer={self.headers.get('Referer')}, "
                      f"Sec-Fetch-Site={self.headers.get('Sec-Fetch-Site')})")
        trigger = f"GET {self.path} from {self.client_address} at {datetime.now().isoformat(timespec='milliseconds')}"
        self._send(200, f"Started processing:\n{url}\n\nCheck listener.log for progress.")

        def run():
            print(f"\n{'=' * 60}")
            print(f"Triggered via bookmarklet: {url}")
            print("=" * 60)
            try:
                result = process_video(url, trigger_info=trigger)
                print(f"\n[{'OK' if result.ok else 'FAILED'}] {result.message}\n")
            except Exception as e:
                file_log.exception(f"Unhandled exception while processing url={url}")
                print("\n[FAILED] Unhandled exception -- see logs/lifecompass.log\n")
                # Final safety net: this catches bugs the pipeline itself
                # never anticipated (e.g. a code-level error, not a model
                # failure) -- added 2026-09-11 after exactly that happened
                # silently (a str.format() crash in a prompt file, before
                # any of pipeline.py's own error handling could even run)
                # and produced no notification at all, for 25+ minutes.
                # Deliberately best-effort: if Telegram itself is also
                # down, this should not raise a SECOND unhandled exception
                # inside the exception handler.
                try:
                    from .publisher import send_message
                    send_message(
                        f"⚠️ <b>Unexpected system error</b>\nLink: {html.escape(url, quote=False)}\nReason: {html.escape(type(e).__name__ + ': ' + str(e), quote=False)}",
                        log=print,
                    )
                except Exception:
                    file_log.exception("Failed to send the unhandled-exception Telegram alert itself")
            finally:
                if vid:
                    with _in_progress_lock:
                        _in_progress.discard(vid)

        threading.Thread(target=run, daemon=True).start()

    def log_message(self, format, *args):
        pass


def main():
    load_dotenv(override=True)
    file_log.info(f"listener starting on port {PORT}")
    previous = record_start()
    if previous:
        file_log.warning(previous)
    for _name in ("SIGTERM", "SIGBREAK"):                       # SIGBREAK exists on Windows only
        if hasattr(signal, _name):
            signal.signal(getattr(signal, _name), _stop_on_signal)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Listening on http://127.0.0.1:{PORT} - click the bookmarklet on a finished video.")
    print("Leave this window open. Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        file_log.info("listener stopped via KeyboardInterrupt")
        record_stop("KeyboardInterrupt")
    except Exception as e:
        file_log.exception("listener crashed")
        record_stop(f"crashed: {type(e).__name__}")
        raise


if __name__ == "__main__":
    main()
