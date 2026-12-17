"""
The live event feed of the /status page (user request 2026-12-15: the page is a live mirror of reality, every event and every fault shown
literally and at once). It reads the run logs (logs/<YYYYMMDD_HHMMSS>.log, lines "[+ 12.3s] ...") and turns the lines that say that
something happened into events: {"ts", "at", "level", "kind", "ar", "raw"}.

  * level: "ok" (✓ went well) | "info" (• happened) | "attention" (⚠ abnormal) | "action" (✕, never set here: the page decides it from
    how many times the same fault came in a row, see status.REPEAT_ACTION_COUNT)
  * ar:    the event in one short Arabic sentence; raw: the log line itself, unchanged (cut at RAW_LIMIT), always shown under it
  * a line this module does not know is NOT dropped: it becomes an "info" event with its raw text. Only lines that are not events are
    left out: the environment dump at the top of a run, the prompt / transcript blocks, the fingerprints, the per-item extract lines
    (one "STORE" line per principle is folded into one event), and the lines that only repeat another one (the "x ..." failure lines
    repeat ATTEMPT FAILED / STAGE FAILED).
  * a multi-line traceback becomes ONE event: its size, and its last line (the exception itself) as the raw text.

READ ONLY. A log that cannot be read gives no events (never raises). A finished log never changes, so it is parsed once.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

EVENT_LIMIT = 60
EVENT_MAX_LOGS = 12
RAW_LIMIT = 400

_LINE = re.compile(r"^\[\+\s*([\d.]+)s\]\s+(.*)$")
_STARTED = re.compile(r"^=== run started (\S+) ===")
_FINISHED = re.compile(r"^=== run finished: (.*?)(?: \(total ([\d.]+)s\))? ===\s*$")
_NOISE = re.compile(r"^(RUN ENVIRONMENT|google-genai=|env |file |<<<<<< (?!TRACEBACK)|STAGE FINGERPRINT|chain=|MODELS \[|EXTRACT item|"
                    r"EXTRACT input|url=|\d+\. \[|--- |STORE: image_matches)")
_CACHE: dict = {}

_CTX_AR = {"extract": "extraction", "listen": "transcription", "domain": "domain classification", "match_principles_to_images": "image matching",
           "caption_standalone_image": "image captioning", "match": "image matching", "caption": "image captioning"}
_KIND_SHORT = {"google_busy": "Google is busy (503)", "model_empty": "the reply was cut off or empty", "timeout": "timed out",
               "network": "connection dropped", "quota": "quota used up", "youtube": "YouTube asked for sign-in", "telegram": "Telegram",
               "other": "cause unknown to the rules (text below)"}


def _i(text: str) -> str:
    """Isolate a foreign (Latin) fragment inside an Arabic sentence, so its punctuation and digits do not flip the sentence around it."""
    return "\u2068" + text + "\u2069"


def _ctx(ctx: str) -> str:
    return _CTX_AR.get(ctx.split("[")[0], ctx)


def _short(err: str) -> tuple:
    """(short Arabic label, kind) of an error text; the same kinds status.explain_error gives, so the feed and the cards agree."""
    from . import status
    if "10054" in err:
        return f"the network closed the connection ({_i('WinError 10054')})", "network"
    if "no models were attempted" in err:
        return "no model was tried in this attempt", "no_model"
    kind = status.explain_error(err)["kind"]
    return _KIND_SHORT.get(kind, kind), kind


def _event(ts: float, level: str, kind: str, ar: str, raw: str) -> dict:
    return {"ts": ts, "at": datetime.fromtimestamp(ts).isoformat(timespec="seconds"), "level": level, "kind": kind, "ar": ar,
            "raw": raw[:RAW_LIMIT]}


def _translate(body: str, line: str, ts: float) -> dict | None:
    """One log line (without its "[+ 1.2s]" prefix) as an event, or None when the line is not an event."""
    from . import status
    if _NOISE.match(body):
        return None
    m = re.match(r"MODEL CALL \[(.+)\] kind=(\S+)", body)
    if m:
        return _event(ts, "info", "call", f"model call started: {_ctx(m.group(1))}", line)
    m = re.match(r"ATTEMPT OK \[(.+)\] model=(\S+) took=([\d.]+)s", body)
    if m:
        return _event(ts, "ok", "attempt_ok", f"model {m.group(2)} replied successfully after {m.group(3)} s ({_ctx(m.group(1))})", line)
    m = re.match(r"ATTEMPT FAILED \[(.+)\] model=(\S+?): (.*)$", body)
    if m:
        short, kind = _short(m.group(3))
        return _event(ts, "attention", "attempt_failed:" + kind, f"{_ctx(m.group(1))} request on {m.group(2)} failed: {short}", line)
    m = re.match(r"ATTEMPT NOT COUNTED \[(.+)\] model=(\S+)", body)
    if m:
        return _event(ts, "attention", "attempt_not_counted", f"attempt failed and was not counted ({_ctx(m.group(1))} on {m.group(2)})", line)
    m = re.match(r"ATTEMPT SKIPPED \[(.+)\] model=(\S+?): ", body)
    if m:
        return _event(ts, "info", "attempt_skipped", f"skipped {m.group(2)} without sending a request ({_ctx(m.group(1))})", line)
    m = re.match(r"ATTEMPT \[(.+)\] model=(\S+) ", body)
    if m:
        return _event(ts, "info", "attempt", f"request sent to model {m.group(2)} ({_ctx(m.group(1))})", line)
    m = re.match(r"WAIT LIMIT \[(.+)\] kind=\S+ limit=(\d+)s", body)
    if m:
        return _event(ts, "info", "wait_limit", f"longest wait for the model reply: {m.group(2)} s ({_ctx(m.group(1))})", line)
    m = re.match(r"STAGE (\w+) FAILED after ([\d.]+)s: (.*)$", body)
    if m:
        short, kind = _short(m.group(3))
        return _event(ts, "attention", "stage_failed:" + kind, f"stage {_ctx(m.group(1))} failed after {m.group(2)} s: {short}", line)
    m = re.match(r"STAGE (\w+) finished in ([\d.]+)s", body)
    if m:
        return _event(ts, "ok", "stage_finished", f"stage {_ctx(m.group(1))} finished in {m.group(2)} s", line)
    m = re.match(r"STAGE (\w+) start", body)
    if m:
        return _event(ts, "info", "stage_start", f"stage started: {_ctx(m.group(1))}", line)
    m = re.match(r"THINKING LEVEL \[(\S+)\] (\w+)", body)
    if m:
        return _event(ts, "info", "thinking_level", f"thinking level for model {m.group(1)}: {m.group(2)}", line)
    m = re.match(r"-> Resuming video .* from stage '(\w+)' \(attempt (\d+)/(\d+)\)", body)
    if m:
        return _event(ts, "info", "resume", f"resuming the video from stage {_ctx(m.group(1))} (attempt {m.group(2)} of {m.group(3)})", line)
    m = re.search(r"quota hit on the (previous|main) key -- trying the whole chain once on key (.*?) \(", body)
    if m:
        which = "the previous key" if m.group(1) == "previous" else "the main key"
        return _event(ts, "attention", "quota_key", f"quota used up on {which}, trying {m.group(2)}", line)
    if "quota hit on the" in body:
        return _event(ts, "attention", "quota_key", "quota used up on a key, the system is trying another key", line)
    m = re.match(r"~ (.+?): no connection to Google \((\w+)\); trying again in (\d+)s", body)
    if m:
        return _event(ts, "attention", "no_connection", f"no connection to Google ({_i(m.group(2))}) during {_ctx(m.group(1))}, retrying after "
                      f"{m.group(3)} s (without spending quota)", line)
    if body.startswith("~ "):
        return _event(ts, "attention", "retry", "the system is retrying (text below)", line)
    m = re.match(r"<<<<<< TRACEBACK \[.+\].*\((\d+) chars\)", body)
    if m:
        ev = _event(ts, "info", "traceback", f"error traceback logged ({m.group(1)} characters). Its last line is below.", line)
        ev["tb"] = True
        return ev
    m = re.match(r"MODEL RESPONSE \[(.+)\] model=(\S+) first_piece_s=([\d.]+) pieces=(\d+) total_s=([\d.]+)", body)
    if m:
        return _event(ts, "info", "response", f"model {m.group(2)} replied: first part after {float(m.group(3)):.0f} s, full reply after "
                      f"{float(m.group(5)):.0f} s ({_ctx(m.group(1))})", line)
    m = re.match(r"PARSE \[(.+)\] model=(\S+) schema=\S+: (.*)$", body)
    if m:
        good = m.group(3).startswith("ok")
        return _event(ts, "info" if good else "attention", "parse" if good else "parse_failed",
                      f"reply understood ({_ctx(m.group(1))}): {_i(m.group(3))}" if good else f"reply not understood ({_ctx(m.group(1))})", line)
    m = re.match(r"Added (\d+) new principles, skipped (\d+) duplicates", body)
    if m:
        return _event(ts, "ok", "added", f"added {m.group(1)} new principles and skipped {m.group(2)} duplicates", line)
    m = re.match(r"STORE: video marked processed: added=(\d+)", body)
    if m:
        return _event(ts, "ok", "processed", f"video marked as processed ({m.group(1)} principles added)", line)
    if body.startswith("TELEGRAM"):
        return _event(ts, "info", "telegram", "sending to Telegram (text below)", line)
    if (re.match(r"x .* (failed on |could not run:)", body) or re.match(r"\(.*already known daily-exhausted", body)
            or re.match(r"trying \S+ \.\.\.$", body) or re.match(r"\S+: first piece after ", body)
            or re.match(r"STORE: (stage fingerprint|principle id=\d+ linked)", body)):
        return None            # repeats another line (ATTEMPT FAILED / STAGE FAILED / ATTEMPT SKIPPED / ATTEMPT / MODEL RESPONSE) or is bookkeeping
    m = re.match(r"\(.*?: (\S+) used its daily budget of (\d+) requests", body)
    if m:
        return _event(ts, "attention", "daily_budget", f"model {m.group(1)} used its daily budget ({m.group(2)} requests), skipping it until the quota resets "
                      f"(no request sent)", line)
    if body.startswith("x "):
        short, kind = _short(body[2:])
        return _event(ts, "attention", "x:" + kind, f"a step failed: {short}", line)
    if body.startswith("! "):
        w = status.explain_warning(body[2:])
        return _event(ts, "attention", "warning", w["ar"], line)
    return _event(ts, "info", "line", "a log line (text below)", line)


def parse_log(path: Path) -> list:
    """The events of one run log, oldest first. Cached by (mtime, size)."""
    try:
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        hit = _CACHE.get(str(path))
        if hit and hit[0] == sig:
            return hit[1]
        start_ts = datetime.strptime(path.stem[:15], "%Y%m%d_%H%M%S").timestamp()
        text = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return []
    events: list = []
    last_ts = start_ts
    tb = None                                                                       # the traceback event being read
    tb_last = ""
    for line in text.splitlines():
        if tb is not None:
            if "<<<<<< end of TRACEBACK" in line or _LINE.match(line):
                tb["raw"] = tb_last[:RAW_LIMIT] or tb["raw"]
                tb, tb_last = None, ""
                if "<<<<<< end of TRACEBACK" in line:
                    continue
            else:
                if line.strip():
                    tb_last = line.strip()
                continue
        m = _STARTED.match(line)
        if m:
            try:
                start_ts = last_ts = datetime.fromisoformat(m.group(1)).timestamp()
            except ValueError:
                pass
            events.append(_event(start_ts, "info", "run_started", "a new run started", line))
            continue
        m = _FINISHED.match(line)
        if m:
            ts = start_ts + float(m.group(2)) if m.group(2) else last_ts
            ok = m.group(1).startswith("ok")
            events.append(_event(ts, "ok" if ok else "attention", "run_finished_ok" if ok else "run_finished",
                                 "run finished: " + _i(m.group(1)), line))
            continue
        m = _LINE.match(line)
        if not m:
            continue
        ts = start_ts + float(m.group(1))
        last_ts = ts
        body = m.group(2)
        if body.startswith("STORE: item"):
            if events and events[-1].get("store_n"):
                events[-1].update(store_n=events[-1]["store_n"] + 1, raw=line[:RAW_LIMIT], ts=ts,
                                  at=datetime.fromtimestamp(ts).isoformat(timespec="seconds"))
            else:
                ev = _event(ts, "ok", "stored", "stored a principle", line)
                ev["store_n"] = 1
                events.append(ev)
            continue
        ev = _translate(body, line, ts)
        if ev is None:
            continue
        if ev.pop("tb", False):
            tb, tb_last = ev, ""
        events.append(ev)
    if tb is not None:
        tb["raw"] = tb_last[:RAW_LIMIT] or tb["raw"]
    for e in events:
        n = e.pop("store_n", None)
        if n:
            e["ar"] = "stored one principle in the database" if n == 1 else f"stored {n} principles in the database"
    _CACHE[str(path)] = (sig, events)
    return events


def recent_events(logs_dir: Path, limit: int = EVENT_LIMIT, max_logs: int = EVENT_MAX_LOGS) -> list:
    """The newest `limit` events of the newest run logs, newest first. Never raises."""
    try:
        paths = sorted(logs_dir.glob("2*.log"), key=lambda p: p.name, reverse=True)[:max_logs]
        out: list = []
        for p in paths:
            out += parse_log(p)
            if len(out) >= limit:
                break
        keep = {str(p) for p in paths}
        for stale in [k for k in _CACHE if k not in keep]:
            del _CACHE[stale]
        out.sort(key=lambda e: e["ts"], reverse=True)
        return out[:limit]
    except Exception:  # noqa: BLE001 -- the feed is a part of the page: whatever goes wrong, the page still gets its answer
        return []