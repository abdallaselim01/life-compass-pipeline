"""
The live status page of the pipeline (user request 2026-12-11): open http://127.0.0.1:8935/status in a browser and see, without asking
anyone, whether a video is in the pipeline, which stage it is at, and why it is waiting when it is stuck.

The page itself is one static HTML document (PAGE_HTML) that asks /status.json every few seconds; collect() builds that answer. The
listener serves both (listener.py), so there is nothing to run, regenerate or keep: the page is as live as the listener is.

READ ONLY, and it never raises: every part is collected on its own, and a part that cannot be read becomes a line in "errors" (shown
on the page) instead of a broken page. Nothing here calls a model, the network or Telegram, and no key or token is ever put in the
answer. Where each fact comes from:
  * the videos in the pipeline  <- store.pending_retries (a row = a video that is running now, or waits to be tried again)
  * the step a running video is at <- the newest run log (logs/*.log, the "MODEL CALL [stage[" lines), since the row only knows where
                                  the run STARTED
  * why it waits                <- the row's last_error, put into plain Arabic by explain_error()
  * the quota                   <- llm._read_usage() / llm.quota_blocked_until() (the same numbers the retry logic uses)
  * the last finished videos    <- store.processed_videos
  * the attempt history         <- the run logs (logs/*.log): one square per run of the video, read only (_history)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from . import heartbeat, runstate, status_events, store, tunables

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = PROJECT_ROOT / "logs"
DATA_DIR = PROJECT_ROOT / "data"

# the steps a video goes through, in order (the same stage names the fingerprints use, plus the Telegram delivery)
STEPS = (("listen", "Transcribe audio"), ("extract", "Extract principles"), ("domain", "Classify domain"),
         ("match", "Match images"), ("caption", "Caption images"), ("deliver", "Send to Telegram"))
_STEP_KEYS = [k for k, _ in STEPS]
LIVE_LOG_WINDOW_SECONDS = 30 * 60        # a run log not touched for this long is not a run in progress
HISTORY_RUNS = 60                        # how many of a video's latest runs the attempt strip shows
HISTORY_SCAN_FILES = 200                 # how many of the newest run logs are looked through to find them
HISTORY_GAP_SECONDS = 15 * 60            # no run at all for longer than this is shown as a gap (the computer was asleep or off)


# ---------------------------------------------------------------- the reason, in plain words
def explain_error(text: str | None) -> dict:
    """{"kind", "ar", "raw"}: what a queue row's last_error means, for the person who looks at the page. `kind` is one of
    running | google_busy | quota | model_empty | youtube | timeout | network | telegram | other, so the page can colour it. The raw text is
    kept (cut short) for anything the rules below do not know."""
    raw = (text or "").strip()
    low = raw.lower()
    cut = raw[:300]
    if not raw:
        return {"kind": "other", "ar": "No reason recorded.", "raw": ""}
    if raw == store.RUNNING:
        return {"kind": "running", "ar": "Running now.", "raw": ""}
    if "for the authentication" in low or "sign in to confirm" in low or "not a bot" in low or "--cookies" in low:
        return {"kind": "youtube", "raw": cut,
                "ar": "YouTube asked for sign-in (cookies) before giving the audio, so transcription did not start. Nothing reached Google. It retries by itself."}
    if "503" in low or "unavailable" in low or "high demand" in low:
        return {"kind": "google_busy", "raw": cut,
                "ar": "Google is busy (503): the model is overloaded on their side, not a fault here, and nothing was processed in this attempt. It retries about every minute."}
    if "429" in low or "resource_exhausted" in low or "quota" in low:
        return {"kind": "quota", "raw": cut,
                "ar": "The daily Google quota is used up. It continues by itself after the reset (midnight Pacific time)."}
    if "max_tokens" in low or "finish_reason" in low or "empty response" in low or "no text" in low:
        fr = re.search(r"finish_reason=([A-Za-z_]+)", raw)
        reason_name = fr.group(1).upper() if fr else ""
        if reason_name and reason_name not in ("MAX_TOKENS", "STOP"):           # Google stopped the reply for another reason (safety, policy ...)
            return {"kind": "model_empty", "raw": cut,
                    "ar": f"Google stopped the reply before it finished ({reason_name}). Not load or network. A partial reply is never stored or published; it is retried."}
        thought = re.search(r"thoughts_token_count=(\d+)", raw)
        if "max_tokens" not in low and not thought:                                 # nothing says the thinking used the space up
            return {"kind": "model_empty", "raw": cut,
                    "ar": "The model returned an empty reply. Not Google load or a network problem. This attempt used quota; it is retried."}
        used = f" ({int(thought.group(1)):,} tokens of {_output_limit():,})" if thought else ""
        received = re.search(r"\((\d+) characters? received", raw)
        got = int(received.group(1)) if received else 0
        if got:                                                                     # a part of the reply arrived before the cut
            body = (f"The model kept thinking{used} until its allowed space ran out, so it wrote only part of the reply ({got:,} characters) and was cut off. "
                    "A partial reply is never stored or published.")
        else:
            body = f"The model kept thinking until it used all its allowed space{used} before writing any reply, so nothing came out."
        return {"kind": "model_empty", "raw": cut,
                "ar": body + " This is not Google load or a network problem. This attempt used quota; it is retried."}
    if "timed out" in low or "timeout" in low or "deadline" in low:
        return {"kind": "timeout", "raw": cut, "ar": "The request exceeded the time limit and was cut off. It is retried."}
    if any(w in low for w in ("getaddrinfo", "connecterror", "connection", "network", "winerror", "ssl", "name resolution")):
        return {"kind": "network", "raw": cut,
                "ar": "Network connection problem. It does not count as an attempt and retries by itself."}
    if "telegram" in low:
        return {"kind": "telegram", "raw": cut, "ar": "Telegram did not receive the message. It is sent again later."}
    return {"kind": "other", "raw": cut, "ar": "A cause these rules do not know. The original text is below."}


# the quality notes a run writes into its log (lines marked "!"), said in plain Arabic. `level` is "handled" (the system dealt with it
# itself, the run went on) or "attention" (something was left out or worth a look); `show_raw` puts the original line under it, in its own
# left-to-right block, for what the rules do not fully explain. The raw English line is never mixed into the right-to-left text.
def _level_ar(word: str) -> str:
    return "at the same thinking level" if word == "the same level" else f"at thinking level {word}"


_WARNING_RULES = (
    (re.compile(r"Extract: the reply was cut at the token limit even at (\w+) \(cut #(\d+)\)"), "attention",
     lambda m: f"The reply hit the token limit even at thinking level {m.group(1)} (time {m.group(2)}). The video is waiting in the retry queue.", False),
    (re.compile(r"Extract: the reply was cut at the token limit \(cut #(\d+)\); asking again at (the same level|\w+)"), "handled",
     lambda m: f"The reply hit the token limit (time {m.group(1)}), so the system repeated the request {_level_ar(m.group(2))} and carried on.", False),
    (re.compile(r"Extract item (\d+) was left out"), "attention",
     lambda m: f"Principle {m.group(1)} was dropped because its words are not in the transcript verbatim.", False),
    (re.compile(r"far less speech than expected"), "attention",
     lambda m: "Far less text came back than the recording length suggests (logged only, not acted on).", False),
    (re.compile(r"only (\d+) words/min"), "attention",
     lambda m: f"Only {m.group(1)} words per minute came back; worth a look (logged only).", False),
    (re.compile(r"the reply had no text lines"), "handled",
     lambda m: "The transcript came back without text lines, so the system repeated the request.", False),
    (re.compile(r"caption the model wrote is not from the transcript"), "attention",
     lambda m: "The caption the model wrote is not from the transcript, so it was not stored.", False),
    (re.compile(r"Telegram", re.I), "attention", lambda m: "Problem sending to Telegram (details below).", True),
)


def explain_warning(line: str | None) -> dict:
    """{"ar", "level", "raw", "show_raw"} for one quality line of a run log (see _WARNING_RULES). A line no rule knows is an "attention" one
    shown with its original text, never hidden."""
    raw = (line or "").strip()
    for rx, level, build, show_raw in _WARNING_RULES:
        m = rx.search(raw)
        if m:
            return {"ar": build(m), "level": level, "raw": raw[:300], "show_raw": show_raw}
    return {"ar": "A warning from the log (original text below).", "level": "attention", "raw": raw[:300], "show_raw": True}


def _minute_iso(ts: float) -> str:
    """A time as local ISO text to the NEAREST minute. The quota card shows the reset time and the time a key is held until; both come
    through here so the two clocks on the page always agree (one used to cut the seconds, the other round them)."""
    return datetime.fromtimestamp(round(ts / 60) * 60).isoformat(timespec="minutes")


# ---------------------------------------------------------------- helpers
def _output_limit() -> int:
    """The model's output limit (thinking + reply), for the "x of y tokens" in a reason; 65,536 when llm cannot say."""
    try:
        from . import llm
        return int(llm._MAX_OUTPUT_TOKENS)
    except Exception:  # noqa: BLE001
        return 65536


def _retry_delay(stage: str, attempts: int) -> float:
    """How long a queued video waits after its last attempt before the retry task tries it again. Mirrors scripts/retry_pending.py
    (retry_delay_seconds for a video, the 5-minute rhythm for supplementary work and Telegram delivery); a test compares the two."""
    if stage in ("supplementary", "deliver"):
        return 300.0
    if attempts <= 0:
        return 0.0
    return float(min(float(tunables.get("retry", "base_delay_seconds")) * 2 ** (attempts - 1), float(tunables.get("retry", "max_delay_seconds"))))


def _age_seconds(stamp: str | None, now: datetime) -> float | None:
    try:
        return max(0.0, (now - datetime.fromisoformat(stamp)).total_seconds()) if stamp else None
    except (TypeError, ValueError):
        return None


def _queued_at(row) -> float | None:
    """When the video entered the queue (epoch seconds), or None when the row has no readable time."""
    try:
        return datetime.fromisoformat(row.created_at).timestamp()
    except (TypeError, ValueError):
        return None


# A real model request in a run log: "ATTEMPT [listen] model=key4:gemini-4-hydrogen call_number..." opens it, and one of "ATTEMPT OK|FAILED|NOT
# COUNTED [listen] model=..." closes it (llm._generate_with_fallback). "ATTEMPT SKIPPED [...]" made no call, so it is neither.
_ATTEMPT_START = re.compile(r"^\[\+\s*([\d.]+)s\]\s+ATTEMPT \[(.*?)\]+ model=", re.M)
_ATTEMPT_END = re.compile(r"^\[\+\s*[\d.]+s\]\s+ATTEMPT (?:OK|FAILED|NOT COUNTED) \[", re.M)


def _waiting_for_model(text: str, now: float) -> dict | None:
    """{"stage", "seconds"} when the run log ends with a model request that was sent and has no answer yet (the video itself is not being
    processed in that time: Google holds the request, then answers or refuses it), else None. `seconds` is how long ago the request
    was sent, None when the log does not say."""
    starts = list(_ATTEMPT_START.finditer(text))
    if not starts:
        return None
    last = starts[-1]
    if any(m.start() > last.start() for m in _ATTEMPT_END.finditer(text)):
        return None
    stage = re.match(r"\w+", last.group(2))
    seconds = None
    started = re.search(r"^=== run started (\S+) ===", text, re.M)
    try:
        seconds = max(0, int(now - (datetime.fromisoformat(started.group(1)).timestamp() + float(last.group(1)))))
    except (AttributeError, TypeError, ValueError):
        seconds = None
    return {"stage": stage.group(0) if stage else None, "seconds": seconds}


_WAIT_LIMIT = re.compile(r"^\[\+\s*[\d.]+s\]\s+WAIT LIMIT \[.*?\]+ kind=\S+ limit=(\d+)s", re.M)

# the page's step names -> the names llm.call_kind() records call times under (data/call_timings.json)
_TIMING_KIND = {"listen": "listen", "extract": "extract", "domain": "domain", "match": "match_principles_to_images",
                "caption": "caption_standalone_image"}


def _longest_seen(stage: str | None) -> float | None:
    """The slowest request of this kind that ever succeeded, in seconds (llm keeps only that per kind), or None when nothing is recorded.
    The page draws it on the waiting bar: past it, the request is slower than any that has worked before."""
    try:
        from . import llm
        entry = (llm._read_timings() or {}).get(_TIMING_KIND.get(stage or "", ""))
        return float(entry["max"]) if entry and entry.get("max") else None
    except Exception:  # noqa: BLE001
        return None


def _attempt_detail(text: str) -> dict:
    """Which key and model the run's last request went to, and how long the run waits for it before it counts it as stuck:
    {"model", "tag", "limit_seconds"} (empty when the log has no request yet)."""
    starts = list(re.finditer(r"^\[\+\s*[\d.]+s\]\s+ATTEMPT \[.*?\]+ model=(\S+)", text, re.M))
    if not starts:
        return {}
    last = starts[-1]
    tag, model = re.match(r"^((?:backup:|key\d+:)?)(.*)$", last.group(1)).groups()
    limit = None
    for m in _WAIT_LIMIT.finditer(text):
        if m.start() > last.start():
            limit = int(m.group(1))
    return {"model": model, "tag": tag, "limit_seconds": limit}


def _key_label(tag: str | None) -> str | None:
    """The page's name of the key a log tag belongs to ("" is the first key), None when no such key is set."""
    try:
        from . import keys
        for _env, slot_tag, label in keys.configured_slots():
            if slot_tag == (tag or ""):
                return label
    except Exception:  # noqa: BLE001
        pass
    return None


# the log names the image steps by the request they make; the page names them by the step
_STEP_OF_CONTEXT = {"match_principles_to_images": "match", "caption_standalone_image": "caption"}


def _live_stage(video_id: str, now: float) -> dict | None:
    """What the newest run log of this video says it is doing right now: {"stage", "log_age_seconds", "waiting"}, or None. The queue row
    only knows where the run started; the log knows which model call it is in, and whether that request is still waiting for Google."""
    try:
        logs = sorted(LOGS_DIR.glob("2*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]
    except OSError:
        return None
    for path in logs:
        try:
            age = now - path.stat().st_mtime
            if age > LIVE_LOG_WINDOW_SECONDS:
                break
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if f"video_id={video_id}" not in text and video_id not in text[:600]:     # a log of the extra steps names the video only in its url line
            continue
        found = [_STEP_OF_CONTEXT.get(f, f) for f in re.findall(
            r"MODEL CALL \[(listen|extract|domain|match_principles_to_images|caption_standalone_image|match|caption)[\[\]]", text)]   # the log writes "[listen]", older tests "[listen[1/5]]"
        waiting = _waiting_for_model(text, time.time())
        if waiting and waiting["stage"]:
            waiting = {**waiting, "stage": _STEP_OF_CONTEXT.get(waiting["stage"], waiting["stage"])}
        stage = waiting["stage"] if waiting and waiting["stage"] in _STEP_KEYS else (found[-1] if found else None)
        return {"stage": stage, "log_age_seconds": int(age), "waiting": waiting, "attempt": _attempt_detail(text) if waiting else {},
                "finished": "=== run finished" in text}
    return None


def _steps(stage: str, payload: dict, current: str | None) -> list:
    """The six steps of one video, each done | current | todo, from the queue row. `current` is the step the run is in (from the
    log) when known."""
    if stage == "supplementary":
        pending = {"domain": bool(payload.get("domain")), "match": bool(payload.get("match")), "caption": bool(payload.get("captions"))}
        out = []
        for key, ar in STEPS:
            if key in ("listen", "extract", "deliver"):
                st = "done"
            else:
                st = "current" if pending.get(key) else "done"
            out.append({"key": key, "ar": ar, "state": st})
        return out
    at = current if current in _STEP_KEYS else (stage if stage in _STEP_KEYS else None)
    if at is None:                                 # an old stage name the page does not know: nothing can be said about the others
        return [{"key": k, "ar": ar, "state": "todo"} for k, ar in STEPS]
    i = _STEP_KEYS.index(at)
    return [{"key": k, "ar": ar, "state": "done" if n < i else ("current" if n == i else "todo")}
            for n, (k, ar) in enumerate(STEPS)]


# ---------------------------------------------------------------- the attempt history (from the run logs, read only)
RUN_KINDS = {"ok": "success", "partial": "finished partially (retrying)", "busy": "Google busy (503)", "thinking": "over-thinking (MAX_TOKENS)",
             "net": "network or timeout", "youtube": "YouTube sign-in", "quota": "quota", "other": "other cause", "running": "running now",
             "stopped": "stopped before finishing"}
_KIND_OF_REASON = {"google_busy": "busy", "model_empty": "thinking", "network": "net", "timeout": "net", "youtube": "youtube",
                   "quota": "quota"}
_RUN_CACHE: dict = {}          # log path -> ((mtime, size), info): a finished log never changes, so it is read once, not every 5 seconds


def _run_info(path: Path) -> dict | None:
    """What one run log says, or None when it cannot be read: {"start", "mtime", "seconds", "finished", "ids", "kind"}. `kind` is one of
    RUN_KINDS (never "running": that depends on the clock, _history decides it). The kind of a failed run is the one explain_error()
    gives for its first failure line, so the strip and the reason line above it always agree."""
    try:
        st = path.stat()
        sig = (st.st_mtime, st.st_size)
        hit = _RUN_CACHE.get(str(path))
        if hit and hit[0] == sig:
            return hit[1]
        start = datetime.strptime(path.stem[:15], "%Y%m%d_%H%M%S")
        text = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    fin = re.search(r"^=== run finished: (.*?)(?: \(total ([\d.]+)s\))? ===\s*$", text, re.M)
    errs = re.findall(r"^\[\+\s*[\d.]+s\]\s+x\s+(.*)$", text, re.M)
    # the failure that ENDED the run is the last "could not run" line (the earlier ones are single models or keys that failed on the way, a
    # quota on the first key for one), the same error the queue row keeps as last_error: the strip and the reason line agree
    err_line = ([e for e in errs if "could not run" in e] or errs or [None])[-1]
    warnings = re.findall(r"^\[\+\s*[\d.]+s\]\s+!\s+(.*)$", text, re.M)[:5]
    ids = set(re.findall(r"video_id=([A-Za-z0-9_-]{11})", text))
    ids.update(re.findall(r"^url=.*?[?&]v=([A-Za-z0-9_-]{11})", text, re.M))
    kind = "other"
    if fin and fin.group(1).startswith("ok"):
        kind = "ok"
    elif fin and "still pending" in fin.group(1):
        kind = "partial"
    elif err_line:
        kind = _KIND_OF_REASON.get(explain_error(err_line)["kind"], "other")
    info = {"start": start, "mtime": st.st_mtime, "seconds": float(fin.group(2)) if fin and fin.group(2) else None,
            "finished": bool(fin), "ids": ids, "kind": kind, "warnings": warnings, "path": path,
            "produced": bool(fin and fin.group(1).startswith("ok (added"))}
    if not fin and (_attempts_of(info, False) or [{}])[-1].get("kind") == "ok":
        info["kind"] = "stopped"          # stopped midway after a request that succeeded: not a fault, and it breaks a row of faults
    _RUN_CACHE[str(path)] = (sig, info)
    return info


ATTEMPT_SHOW = 30          # the attempt strip shows the newest this many attempts (the counts next to it are over all of them)
_ATTEMPT_OF_KIND = {"model_empty": "cut", "google_busy": "busy", "network": "net", "timeout": "timeout", "quota": "quota", "youtube": "youtube"}


def _attempts_of(info: dict, open_run: bool) -> list:
    """The model attempts of one run log, oldest first: [{"at", "kind", "ar"}], kind one of ok | cut (the reply was cut at the token limit)
    | busy (503) | net | timeout | quota | youtube | other | running (sent, no answer yet) | none (the run stopped before it sent any
    request). The first one of a run has "run_start". Read from the run log through status_events (one event per log line that says something happened)."""
    try:
        events = status_events.parse_log(info["path"])
    except Exception:  # noqa: BLE001
        return []
    out, pending = [], None
    for e in events:
        k = e["kind"]
        if k == "attempt":
            pending = e
        elif k == "attempt_ok":
            out.append({"at": e["at"], "kind": "ok", "ar": e["ar"]})
            pending = None
        elif k.startswith("attempt_failed:"):
            out.append({"at": e["at"], "kind": _ATTEMPT_OF_KIND.get(k.split(":", 1)[1], "other"), "ar": e["ar"]})
            pending = None
        elif k == "attempt_not_counted":
            out.append({"at": e["at"], "kind": "other", "ar": e["ar"]})
            pending = None
        elif k == "attempt_skipped":
            pending = None
    if open_run and pending is not None:
        out.append({"at": pending["at"], "kind": "running", "ar": "request sent, no reply yet"})
    if not out and info["finished"] and info["kind"] not in ("ok", "partial"):
        out.append({"at": info["start"].isoformat(timespec="seconds"), "kind": "none", "ar": "the run stopped before sending any request to the model"})
    if out:
        out[0]["run_start"] = True
    return out


def _history(video_id: str, now_ts: float, since_ts: float | None = None) -> dict:
    """The latest runs of one video, oldest first, from the run logs: {"runs": [{"at", "kind", "ar", "seconds"} or {"kind": "gap",
    "minutes", "at"}], "counts": {kind: n}, "last_run_seconds", "last_run_kind", "last_run_ar"}. A stretch longer than
    HISTORY_GAP_SECONDS with no run at all is ONE "gap" entry between two runs. `since_ts` is when the video entered the queue: older
    logs of the same video belong to an earlier time it was processed, not to this stay. Never raises (empty history on failure)."""
    out = {"runs": [], "counts": {}, "last_run_seconds": None, "last_run_kind": None, "last_run_ar": None,
           "attempts": [], "attempt_counts": {}, "attempts_total": 0}
    try:
        paths = sorted(LOGS_DIR.glob("2*.log"), key=lambda p: p.name, reverse=True)[:HISTORY_SCAN_FILES]
        infos = []
        for p in paths:
            info = _run_info(p)
            if info and since_ts is not None and info["start"].timestamp() < since_ts - 300:
                break                                  # newest first: everything from here on is older than this stay in the queue
            if info and video_id in info["ids"]:
                infos.append(info)
                if len(infos) >= HISTORY_RUNS:
                    break
        keep = {str(p) for p in paths}
        for stale in [k for k in _RUN_CACHE if k not in keep]:
            del _RUN_CACHE[stale]
        infos.reverse()
        prev_end = None
        every = []                                     # every attempt of every run, with a "gap" entry where the runs stopped for a while
        for info in infos:
            start_ts = info["start"].timestamp()
            if prev_end is not None and start_ts - prev_end > HISTORY_GAP_SECONDS:
                gap = {"kind": "gap", "minutes": int((start_ts - prev_end) // 60),
                       "at": datetime.fromtimestamp(prev_end).isoformat(timespec="seconds")}
                out["runs"].append(gap)
                every.append(gap)
            kind = info["kind"]
            if not info["finished"] and now_ts - info["mtime"] < LIVE_LOG_WINDOW_SECONDS:
                kind = "running"
            out["runs"].append({"at": info["start"].isoformat(timespec="seconds"), "kind": kind, "ar": RUN_KINDS[kind],
                                "seconds": None if info["seconds"] is None else int(info["seconds"])})
            out["counts"][kind] = out["counts"].get(kind, 0) + 1
            every += _attempts_of(info, kind == "running")
            prev_end = start_ts + (info["seconds"] or 0.0)
        real = [a for a in every if a["kind"] != "gap"]
        for a in real:
            out["attempt_counts"][a["kind"]] = out["attempt_counts"].get(a["kind"], 0) + 1
        out["attempts_total"] = len(real)
        shown, left = [], ATTEMPT_SHOW
        for a in reversed(every):
            if a["kind"] != "gap":
                if left == 0:
                    break
                left -= 1
            shown.append(a)
        out["attempts"] = shown[::-1]
        if infos:
            out["last_run_seconds"] = max(0, int(now_ts - infos[-1]["start"].timestamp()))
            out["last_run_kind"] = out["runs"][-1]["kind"]
            out["last_run_ar"] = out["runs"][-1]["ar"]
    except Exception:  # noqa: BLE001 -- the history is a nicety: whatever goes wrong, the page still gets its answer
        return {"runs": [], "counts": {}, "last_run_seconds": None, "last_run_kind": None, "last_run_ar": None,
                "attempts": [], "attempt_counts": {}, "attempts_total": 0}
    return out


ACTIVE_LOG_SECONDS = 120         # a run log written this recently is a run that is working, whoever started it


def _retry_task_alive() -> bool:
    """True when the retry task's last start (its heartbeat) is a process that still exists: a run it started is then really going."""
    try:
        from . import pipeline
        mark = heartbeat.read("retry_pending")
        return bool(mark and mark["pid"] and time.time() - mark["at"] <= heartbeat.PID_TRUST_SECONDS and pipeline._pid_alive(mark["pid"]))
    except Exception:  # noqa: BLE001
        return False


def _run_is_backed(live: dict, video_id: str) -> bool:
    """An open run log alone is not proof of a run: a run that died with its process (restart, crash, power loss) leaves one behind for the
    whole LIVE_LOG_WINDOW. It counts when this very process is running the video (the listener's own runs), or the log was written a moment
    ago, or the retry task's process, which writes the logs of the retries, is alive (a request that waits for Google writes nothing for minutes)."""
    try:
        from . import pipeline
        if video_id in pipeline._ACTIVE_RUNS:
            return True
    except Exception:  # noqa: BLE001
        pass
    return live["log_age_seconds"] < ACTIVE_LOG_SECONDS or _retry_task_alive()


_BACKGROUND_AR = {"domain stage refresh": "refreshing domain classification of old videos"}


def _background(now_ts: float, busy_ids: set) -> dict | None:
    """Work that no queue row explains (the domain refresh of old videos): the newest open, backed run log that names none of the videos
    in the queue. {"label", "seconds"} or None. Never raises."""
    try:
        rec = runstate.read("refresh-domains")
        if rec:
            from . import pipeline
            if pipeline._pid_alive(int(rec["pid"])):
                return {"label": _BACKGROUND_AR["domain stage refresh"], "seconds": max(0, int(now_ts - float(rec["started_at"])))}
    except Exception:  # noqa: BLE001
        pass
    try:
        for path in sorted(LOGS_DIR.glob("2*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[:6]:
            age = now_ts - path.stat().st_mtime
            if age > LIVE_LOG_WINDOW_SECONDS:
                break
            text = path.read_text(encoding="utf-8", errors="replace")
            if "=== run finished" in text or any(i in text[:600] for i in busy_ids):
                continue
            if not (age < ACTIVE_LOG_SECONDS or _retry_task_alive()):
                continue
            label = (re.search(r"^url=(.*)$", text, re.M) or [None, ""])[1].strip()
            started = datetime.strptime(path.stem[:15], "%Y%m%d_%H%M%S").timestamp()
            return {"label": _BACKGROUND_AR.get(label, label or "background work"), "seconds": max(0, int(now_ts - started))}
    except Exception:  # noqa: BLE001
        return None
    return None


_PAGE_STEPS = tuple(_STEP_KEYS)


def _live_from_record(rec: dict, now_ts: float) -> dict:
    """What _live_stage guesses from a log, read from the run's own record (runstate): the step it is at and, when it waits for a model, which
    model, on which key, for how long and with what limit. Nothing here is inferred."""
    call = rec.get("call") if isinstance(rec.get("call"), dict) else None
    step = rec.get("step") if rec.get("step") in _PAGE_STEPS else None
    waiting, attempt = None, {}
    if call:
        waiting = {"stage": runstate.step_of(call.get("context", "")), "seconds": int(max(0, now_ts - float(call.get("started_at") or now_ts)))}
        attempt = {"model": call.get("model"), "tag": call.get("tag", ""), "limit_seconds": int(float(call.get("limit_seconds") or 0)) or None}
    return {"stage": step, "log_age_seconds": int(max(0, now_ts - float(rec.get("updated_at") or now_ts))), "waiting": waiting,
            "attempt": attempt, "finished": False}


# ---------------------------------------------------------------- the same fault again and again
REPEAT_ACTION_COUNT = 5     # the same fault in this many runs in a row is said at the top (user's decision, 2026-12-15); red only when it needs the person (2026-12-16)


_REPEAT_TAIL = {
    "busy": "The fault is on Google’s side and nothing is needed from you: the system retries by itself.",
    "thinking": "The reply hits the token limit and the system retries; nothing is needed from you.",
    "net": "This is a network drop or timeout; just keep the internet connected.",
    "quota": "Quota used up: the video waits for the reset; nothing is needed from you.",
    "youtube": "YouTube wants a sign-in: check the failure reason on the video card.",
    "other": "Cause unknown to the rules: check the technical details on the video card.",
}
_REPEAT_NEEDS_YOU = ("youtube", "other")


def _repeat(history: dict) -> dict | None:
    """{"kind", "ar", "count"}: how many of a video's latest runs, counted back from the newest, ended with the SAME failure (a kind of
    RUN_KINDS other than ok / partial). None when the newest finished run went well or there is no run. A run still going and a gap (the
    computer was off) neither count nor break the row."""
    n, kind = 0, None
    for r in reversed((history or {}).get("runs") or []):
        k = r.get("kind")
        if k in ("gap", "running"):
            continue
        if k in ("ok", "partial", "stopped") or (kind is not None and k != kind):
            break
        kind = k
        n += 1
    return {"kind": kind, "ar": RUN_KINDS[kind], "count": n, "tail": _REPEAT_TAIL.get(kind, _REPEAT_TAIL["other"]),
            "needs_you": kind in _REPEAT_NEEDS_YOU} if n else None


# ---------------------------------------------------------------- the parts
def _videos(now: datetime, quota_until: float | None) -> list:
    from . import pipeline
    out = []
    for p in store.get_pending_retries():
        try:
            payload = json.loads(p.items_json or "{}")
            payload = payload if isinstance(payload, dict) else {}
        except ValueError:
            payload = {}
        record = runstate.read(p.video_id)
        if record:
            # The run wrote its own state, so nothing is guessed: its process exists = it is going, and the record says where it is and what
            # it waits for; the process is gone = it was cut off, known at once.
            truth = "recorded"
            running = (pipeline._pid_alive(int(record["pid"]))
                       and time.time() - float(record.get("updated_at") or 0) <= heartbeat.PID_TRUST_SECONDS)   # an old record may name a reused pid
            live = _live_from_record(record, time.time()) if running else None
            interrupted = not running
        else:
            # A run without a record (started by code that does not write one): the old inference. A retry runs under the queue row the
            # video already had (store.mark_run_started leaves such a row as it is), so the row keeps showing the LAST FAILURE while the new
            # run works; what says the run is going is its own log: recent, not finished, and backed by a process that writes it.
            truth = "inferred"
            row_running = pipeline.run_is_live(p, now)
            live = _live_stage(p.video_id, time.time())
            log_open = bool(live) and not live["finished"]
            running = row_running or (log_open and _run_is_backed(live, p.video_id))
            interrupted = p.last_error == store.RUNNING and not running
            if not running:
                live = None                                   # a finished log is history (the strip shows it), not what the video is doing now
        reason = explain_error(p.last_error)
        if interrupted:
            reason = {"kind": "other", "raw": "",
                      "ar": "The work was interrupted (restart or sleep). The retry task will finish it within minutes."}
        state = "running" if running else ("interrupted" if interrupted else "waiting")
        since_attempt = _age_seconds(p.last_attempt_at, now)
        delay = _retry_delay(p.stage, p.attempts)
        next_seconds = None
        if state == "running":
            next_ar = ""
        elif quota_until and quota_until > time.time():
            next_ar = "Continues after the quota reset at " + datetime.fromtimestamp(quota_until).strftime("%H:%M")
        elif since_attempt is None or since_attempt >= delay:
            next_ar = "Next attempt in under 2 minutes"
        else:
            next_seconds = int(delay - since_attempt)
            next_ar = f"Next attempt in about {next_seconds} s"
        attempt = (live or {}).get("attempt") or {}
        current = (live or {}).get("stage")
        hist = _history(p.video_id, time.time(), _queued_at(p))
        out.append({
            "video_id": p.video_id, "title": p.title, "url": p.url, "stage": p.stage,
            "state": state, "attempts": p.attempts, "truth": truth,
            "since_start_seconds": _age_seconds(p.created_at, now),
            "last_attempt_seconds": since_attempt,
            "live_log_seconds": (live or {}).get("log_age_seconds"),
            "waiting_for_model": bool((live or {}).get("waiting")),
            "waiting_seconds": ((live or {}).get("waiting") or {}).get("seconds"),
            "wait_model": attempt.get("model"), "wait_key": _key_label(attempt.get("tag")) if attempt else None,
            "wait_limit_seconds": attempt.get("limit_seconds"),
            "wait_longest_seconds": _longest_seen(((live or {}).get("waiting") or {}).get("stage")),
            "reason": reason, "next_ar": next_ar, "next_seconds": next_seconds, "next_total_seconds": delay if next_seconds is not None else None,
            "history": hist, "repeat": _repeat(hist),
            "steps": _steps(p.stage, payload, current),
        })
    return out


def _slot_of(state_key: str) -> str:
    """The key a daily-count entry belongs to: its tag ("backup:", "key3:" ...), "" for the first key (keys.py)."""
    m = re.match(r"^(backup:|key\d+:)", state_key)
    return m.group(1) if m else ""


def _chain_models() -> list:
    """The models a stage may use, read from files only (a pinned GEMINI_MODELS, or the cached model list + config.toml): the page must
    never ask Google, and never write into a run's log, so llm's own chain functions are not called."""
    from . import modelchain
    pinned = [m for m in re.split(r"[,\s]+", os.environ.get("GEMINI_MODELS") or "") if m]
    if pinned:
        models = pinned
    else:
        cache = modelchain._read(modelchain._CACHE_PATH)
        names = cache.get("names") if isinstance(cache.get("names"), list) else []
        found = sorted({n for n in names if modelchain._version(n)}, key=modelchain._version, reverse=True)
        found = found[: int(tunables.get("models", "chain_length"))] or [tunables.get_text("models", "last_resort")]
        models = found + [m for m in tunables.get_words("models", "after") if m not in found]
    only = tunables.get_words("models", "only_family_for")
    if "all" in only or "extract" in only:
        models = modelchain.family_only(models) or models
    return models


def _other_project(since: float) -> tuple[dict, dict, bool]:
    """What another project sharing these keys used and closed, as {(key id, model): value}. SHARED_USAGE_LOG names its call log;
    its cool-down file sits next to it. Display only; empty when unset. The third value is True when the log is set but cannot
    be read, so the page says the totals are short instead of showing them as the whole."""
    source = os.environ.get("SHARED_USAGE_LOG", "").strip()
    if not source:
        return {}, {}, False
    log = Path(__file__).resolve().parents[2] / source
    used, closed = {}, {}
    partial = not log.parent.is_dir()
    try:
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if row.get("kind") not in ("run", "net") and row.get("kid") and row["t"] >= since:
                    slot = (row["kid"], row["model"])
                    used[slot] = used.get(slot, 0) + 1
            except (ValueError, KeyError):
                continue
    except FileNotFoundError:
        pass   # nothing written yet
    except (OSError, ValueError):
        partial = True
    try:
        for name, until in json.loads((log.parent / "model_cooldowns.json").read_text(encoding="utf-8-sig")).items():
            model, _, kid = name.rpartition("|")
            closed[(kid, model)] = float(until)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError):
        partial = True
    return used, closed, partial


def _quota(now_ts: float) -> dict:
    """Per key AND per model: the budget (config.toml) is counted for every model of every key, so a key is full only when every model a
    stage may use is at its budget or flagged as exhausted by Google (the 429 flag the retry logic keeps), not when the sum of its models
    says so. `used` of a key is its busiest model's count."""
    from . import keys, llm
    usage = llm._read_usage().get("counts", {})
    flagged = {k: float(v) for k, v in (llm._read_exhausted_until() or {}).items() if float(v) > now_ts}
    budget = int(tunables.get("quota", "daily_request_budget"))
    chain = _chain_models()
    other_used, other_closed, partial = _other_project(now_ts + float(llm._seconds_until_quota_reset(now_ts)) - 86400)
    rows = []
    for env_name, tag, label in keys.configured_slots():          # the label counts the keys that are set, in order (keys.py)
        per_model = {k[len(tag):]: int(v) for k, v in usage.items() if _slot_of(k) == tag}
        kid = hashlib.sha256(os.environ.get(env_name, "").strip().encode("utf-8")).hexdigest()[:8]
        for (other_kid, model), count in other_used.items():
            if other_kid == kid:
                per_model[model] = per_model.get(model, 0) + count
        for (other_kid, model), until in other_closed.items():
            if other_kid == kid and until > now_ts:
                flagged[tag + model] = max(until, flagged.get(tag + model, 0))
        relevant = chain or sorted(per_model)
        counts = {m: per_model.get(m, 0) for m in relevant}
        holds = [flagged[tag + m] for m in relevant if tag + m in flagged]
        full = bool(relevant) and all(counts[m] >= budget or (tag + m) in flagged for m in relevant)
        used = max(counts.values()) if counts else 0
        rows.append({"label": label, "used": used, "budget": budget, "models": counts, "full": full,
                     "flagged_until": _minute_iso(min(holds)) if holds else None})
    until = llm.quota_blocked_until()
    per_key_models = max([len(r["models"]) for r in rows] + [1])
    return {"keys": rows, "used": sum(sum(r["models"].values()) for r in rows), "budget": budget * len(rows) * per_key_models,
            "models": chain,
            "shared": bool(os.environ.get("SHARED_USAGE_LOG", "").strip()), "partial": partial,
            "blocked_until": _minute_iso(until) if until and until > now_ts else None,
            "reset_in_seconds": int(llm._seconds_until_quota_reset(now_ts)),
            "reset_at": _minute_iso(now_ts + float(llm._seconds_until_quota_reset(now_ts)))}




def _recent(limit: int | None = None) -> list:
    limit = limit or int(tunables.get("status", "recent_show"))
    with store._connect() as conn:
        store._ensure_video_table(conn)           # the same call every store function makes first (a no-op on a database that has it)
        rows = conn.execute("SELECT video_id, title, principles_added, processed_at, model_used, ok FROM processed_videos "
                            "ORDER BY processed_at DESC LIMIT ?", (limit,)).fetchall()
    warnings = _warnings_by_video([r["video_id"] for r in rows])
    return [{"video_id": r["video_id"], "title": r["title"], "principles": r["principles_added"], "at": r["processed_at"],
             "model": r["model_used"], "ok": bool(r["ok"]), "warnings": warnings.get(r["video_id"], []),
             "warnings_info": [explain_warning(w) for w in warnings.get(r["video_id"], [])]} for r in rows]


def _warnings_by_video(video_ids: list) -> dict:
    """The quality warnings (lines the pipeline marks with "!": a principle left out by the literal-text guard, far less speech than the
    recording's length ...) of the run that produced each video, from the run logs. A later run of the same video without warnings
    clears them. Never raises."""
    out: dict = {}
    try:
        wanted, seen = set(video_ids), set()
        for path in sorted(LOGS_DIR.glob("2*.log"), key=lambda p: p.name, reverse=True)[:HISTORY_SCAN_FILES]:
            info = _run_info(path)
            if not info or not info["produced"]:
                continue
            for vid in (info["ids"] & wanted) - seen:
                seen.add(vid)
                if info["warnings"]:
                    out[vid] = info["warnings"]
            if seen == wanted:
                break
    except Exception:  # noqa: BLE001
        return {}
    return out


ABANDONED_SHOW_SECONDS = 14 * 24 * 3600


def _abandoned(now: datetime) -> list:
    """What the retry task gave up on (store.record_abandoned): a video cancelled for good, supplementary steps never finished, a Telegram
    delivery that never went through. A cancelled video that was processed or queued again since is no longer cancelled."""
    pending = {p.video_id for p in store.get_pending_retries()}
    with store._connect() as conn:
        store._ensure_video_table(conn)
        done = {r["video_id"] for r in conn.execute("SELECT video_id FROM processed_videos WHERE ok = 1")}
    out = []
    for r in reversed(store.get_abandoned()):                      # newest first
        age = _age_seconds(r.get("at"), now)
        if age is not None and age > ABANDONED_SHOW_SECONDS:
            continue
        if r.get("kind") == "video" and (r.get("video_id") in done or r.get("video_id") in pending):
            continue
        out.append({"video_id": r.get("video_id"), "title": r.get("title"), "kind": r.get("kind"), "attempts": r.get("attempts"),
                    "note": r.get("note") or "", "age_seconds": age, "at": r.get("at"), "reason": explain_error(r.get("last_error"))})
    return out


def _tasks(now_ts: float) -> list:
    """The scheduled tasks' liveness (heartbeat.py): never | running | ok | stale, with how long ago each last started."""
    from . import pipeline
    return heartbeat.snapshot(now_ts, alive=pipeline._pid_alive)


def _listener(now_ts: float) -> dict:
    try:
        run = json.loads((DATA_DIR / "listener_run.json").read_text(encoding="utf-8"))
        return {"pid": run.get("pid"), "since_seconds": int(now_ts - float(run.get("started", now_ts)))}
    except (OSError, ValueError, TypeError):
        return {"pid": None, "since_seconds": None}


def _health() -> list:
    """The open problems of the hourly health check, in the plain Arabic line the check itself wrote for each (the key when it has none)."""
    try:
        issues = json.loads((DATA_DIR / "health_state.json").read_text(encoding="utf-8")).get("issues") or {}
    except (OSError, ValueError):
        return []
    return [str((v.get("text") if isinstance(v, dict) else None) or k) for k, v in issues.items()]


# ---------------------------------------------------------------- the one sentence at the top of the page
def _dur_ar(seconds: float) -> str:
    n = int(seconds // 60)
    if n < 1:
        return "less than a minute"
    return "1 minute" if n == 1 else ("2 minutes" if n == 2 else f"{n} minutes")


def _waiting_now(videos: list) -> dict | None:
    """What is happening NOW when a running video waits for Google and that wait is worth the top line (slower than any request that has
    worked, or after the same fault again and again): {"level", "ar", "sub"}, else None. The earlier faults go in the smaller line."""
    for v in videos:
        if v.get("state") != "running" or not v.get("waiting_for_model") or v.get("waiting_seconds") is None:
            continue
        waited, longest = v["waiting_seconds"], v.get("wait_longest_seconds")
        rp = v.get("repeat") or {}
        slow = bool(longest) and waited > longest
        repeated = (rp.get("count") or 0) >= REPEAT_ACTION_COUNT and not rp.get("needs_you")
        if not (slow or repeated):
            continue
        return {"level": "attention", "ar": f"Waiting for Google for {_dur_ar(waited)}. Nothing is needed from you.",
                "sub": f"before that: {rp['ar']}, {rp['count']} times in a row" if repeated else ""}
    return None


def overall(answer: dict) -> dict:
    """{"level", "ar"}: the state of the whole system in one level and one sentence, for the circle at the top of the page.
    level is "action" (red: the system cannot fix it and needs the person: a health problem still open after the repair, work the system
    gave up on), "attention" (yellow: abnormal but the system recovers by itself: a video waiting for a retry, Google busy, the daily quota
    used up, a late task), "running" (neutral: a video is being processed, which is normal) or "ok" (green: nothing to report). The colour
    meanings follow IEC 60073 (red = immediate action, yellow = abnormal, green = normal, neutral = no meaning); see
    docs/status_visual_standard_20261213.md. Never raises."""
    try:
        health = answer.get("health") or []
        if health:
            more = "" if len(health) == 1 else (" (and 1 more problem)" if len(health) == 2 else f" (and {len(health) - 1} more problems)")
            return {"level": "action", "ar": "Needs your action: " + str(health[0]) + more}
        lost = answer.get("abandoned") or []
        if lost:
            return {"level": "action", "ar": f"Needs your action: the system gave up on {len(lost)} jobs (details below)."}
        videos = answer.get("videos") or []
        repeated = [v for v in videos if ((v.get("repeat") or {}).get("count") or 0) >= REPEAT_ACTION_COUNT]
        current = _waiting_now(videos)
        if current and not any((v.get("repeat") or {}).get("needs_you") for v in repeated):
            return current
        if repeated:
            rp = repeated[0]["repeat"]
            return {"level": "action" if rp.get("needs_you") else "attention", "ar": f"{'Needs your action: ' if rp.get('needs_you') else ''}Same fault: {rp['ar']} repeated {rp['count']} times in a row. {rp.get('tail', '')}"}
        quota = answer.get("quota") or {}
        keys = quota.get("keys") or []
        quota_shut = bool(quota.get("blocked_until")) or (bool(keys) and all(k.get("full") for k in keys))
        waiting = [v for v in videos if v.get("state") != "running"]
        if waiting:
            if quota_shut:
                return {"level": "attention", "ar": "Paused: daily quota used up; continues after the reset."}
            if (waiting[0].get("reason") or {}).get("kind") == "google_busy":
                return {"level": "attention", "ar": "Paused: Google is busy; retrying by itself."}
            return {"level": "attention", "ar": "A video is waiting to be retried; it continues by itself."}
        running = [v for v in videos if v.get("state") == "running"]
        if any(v.get("waiting_for_model") and v.get("wait_longest_seconds") and v.get("waiting_seconds")
               and v["waiting_seconds"] > v["wait_longest_seconds"] for v in running):
            return {"level": "attention", "ar": "Waiting for Google longer than ever before."}
        if quota_shut:
            return {"level": "attention", "ar": "All quota keys are stopped; any new video waits for the reset."}
        tasks = answer.get("tasks") or []
        late = [t for t in tasks if t.get("state") == "stale"]
        if late:
            if len(late) == len(tasks):
                return {"level": "attention", "ar": "All background tasks are late; the computer was probably asleep and they continue when it wakes."}
            return {"level": "attention", "ar": f"Task “{late[0].get('ar')}” is overdue."}
        if running:
            v = running[0]
            step = next((s.get("ar") for s in v.get("steps") or [] if s.get("state") == "current"), "")
            if v.get("waiting_for_model"):
                return {"level": "running", "ar": "Working on a video: waiting for Google" + (f" ({step})" if step else "")}
            return {"level": "running", "ar": "Working on a video now" + (f": {step}" if step else "")}
        bg = answer.get("background")
        if bg:
            return {"level": "running", "ar": "Background work running: " + str(bg.get("label") or "")}
        return {"level": "ok", "ar": "All good; no video is running."}
    except Exception:  # noqa: BLE001 -- the sentence is a summary: whatever goes wrong, the page still gets its answer
        return {"level": "ok", "ar": ""}


def collect() -> dict:
    """The whole answer of /status.json. Never raises."""
    now = datetime.now()
    now_ts = now.timestamp()
    answer = {"now": now.isoformat(timespec="seconds"), "videos": [], "recent": [], "quota": None, "health": [], "listener": {},
              "tasks": [], "abandoned": [], "background": None, "repeat_threshold": REPEAT_ACTION_COUNT, "errors": []}
    parts = (("listener", lambda: _listener(now_ts)), ("quota", lambda: _quota(now_ts)), ("health", _health), ("recent", _recent),
             ("tasks", lambda: _tasks(now_ts)), ("abandoned", lambda: _abandoned(now)))
    for name, fn in parts:
        try:
            answer[name] = fn()
        except Exception as e:  # noqa: BLE001 -- one part failing must not take the page down
            answer["errors"].append(f"{name}: {type(e).__name__}: {e}")
    try:
        until = None
        if answer["quota"] and answer["quota"]["blocked_until"]:
            until = datetime.fromisoformat(answer["quota"]["blocked_until"]).timestamp()
        answer["videos"] = _videos(now, until)
    except Exception as e:  # noqa: BLE001
        answer["errors"].append(f"videos: {type(e).__name__}: {e}")
    answer["background"] = _background(now_ts, {v["video_id"] for v in answer["videos"]})
    answer["overall"] = overall(answer)
    return answer


# ---------------------------------------------------------------- live push (Server-Sent Events)
_CACHE: dict = {"at": 0.0, "data": None}
_CACHE_LOCK = threading.Lock()


def collect_cached(max_age: float = 0.4) -> dict:
    """collect(), shared by every open page: one computation serves all of them within max_age seconds."""
    with _CACHE_LOCK:
        if _CACHE["data"] is None or time.time() - _CACHE["at"] > max_age:
            _CACHE["data"] = collect()
            _CACHE["at"] = time.time()
        return _CACHE["data"]


def change_signature() -> tuple:
    """A cheap fingerprint (names, sizes and change times of a few dozen small files; no content is read) of everything the page shows: the
    run records, the newest run logs, the state files of quota / heartbeats / health, the database. It changes the moment something a run
    does is written, which is what lets the page be PUSHED the news instead of asking for it. Never raises."""
    paths = []
    try:
        paths += sorted(DATA_DIR.glob("*.json"))
        paths += sorted(runstate._dir().glob("*.json"))
        paths += sorted(heartbeat.DATA_DIR.glob("heartbeat_*.json"))
        paths += sorted(LOGS_DIR.glob("2*.log"), key=lambda p: p.name, reverse=True)[:3]
        paths += [store.DB_PATH, Path(str(store.DB_PATH) + "-wal")]
    except OSError:
        pass
    sig = []
    for p in paths:
        try:
            s = p.stat()
            sig.append((str(p), s.st_mtime_ns, s.st_size))
        except OSError:
            continue
    return tuple(sig)


def stream_events(write, interval: float = 0.5, push_every: float = 5.0, stop=lambda: False, now=time.time, sleep=time.sleep) -> None:
    """The body of /status/stream: writes one Server-Sent Event (the whole /status.json answer) at once, again the moment change_signature()
    changes, and at least every push_every seconds (the figures that depend on the clock: quota reset, ages). Returns when stop() is true;
    a closed connection shows as an exception from write(), which the caller handles."""
    last_sig, last_sent = None, 0.0
    while not stop():
        sig, t = change_signature(), now()
        if sig != last_sig or t - last_sent >= push_every:
            write(("data: " + json.dumps(collect_cached(), ensure_ascii=False) + "\n\n").encode("utf-8"))
            last_sig, last_sent = sig, t
        sleep(interval)


# ---------------------------------------------------------------- the page
PAGE_HTML = """<!doctype html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Pipeline status</title>
<style>
:root{--bg:#f6f7f9;--card:#ffffff;--text:#1c2430;--mute:#4b5567;--line:#e3e7ee;--track:#e3e7ee;--ink:#475467;--ok:#17703f;--okbg:#e6f4ec;--warn:#9c5400;--warnbg:#fff1dc;--bad:#b42318;--badbg:#fde8e6}
@media(prefers-color-scheme:dark){:root{--bg:#12161c;--card:#1b212a;--text:#e8ecf2;--mute:#b3bdcb;--line:#2a323d;--track:#2a323d;--ink:#a9b4c4;--ok:#5fd195;--okbg:#17352a;--warn:#f0b35c;--warnbg:#3a2c14;--bad:#ff8a80;--badbg:#42201d}}
html{color-scheme:light dark}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.6 "Segoe UI",Tahoma,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0 12px}h2{font-size:15px;color:var(--mute);margin:22px 0 8px;font-weight:600}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:12px}
.row{display:flex;align-items:center;gap:12px}
.title{font-weight:600}.sub{color:var(--mute);font-size:14px}.hint{font-size:14px;color:var(--mute);margin-top:6px}
.num{direction:ltr;unicode-bidi:isolate;white-space:nowrap}
.hero{display:flex;align-items:center;gap:14px}
.dot{width:52px;height:52px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:26px;font-weight:700;flex:none;border:2px solid var(--ink);color:var(--ink);background:var(--track)}
.dot.lv-ok{border-color:var(--ok);color:var(--ok);background:var(--okbg)}.dot.lv-attention{border-color:var(--warn);color:var(--warn);background:var(--warnbg)}.dot.lv-action{border-color:var(--bad);color:var(--bad);background:var(--badbg)}
.hsent{font-size:18px;font-weight:600}
.note{border-radius:8px;padding:8px 10px;margin-top:10px;font-size:16px;border:1px solid var(--line);color:var(--text)}
.note.warn{background:var(--warnbg);color:var(--warn);border-color:transparent}.note.bad{background:var(--badbg);color:var(--bad);border-color:transparent}
.raw{direction:ltr;text-align:left;font:13px/1.4 Consolas,monospace;color:var(--mute);margin-top:6px;word-break:break-word}
.flow{display:flex;align-items:flex-start;gap:4px;margin:12px 0 4px}
.col{display:flex;flex-direction:column;align-items:center;gap:6px}
.node{border-radius:50%;display:flex;align-items:center;justify-content:center;border:2px solid var(--mute);color:var(--mute);font-size:16px;font-weight:700}
.n-done{background:var(--track);border-color:var(--ink);color:var(--ink)}
.n-cur{background:var(--card);border-color:var(--ink);color:var(--ink);border-width:3px}
.n-warn{background:var(--warnbg);border-color:var(--warn);color:var(--warn);border-width:3px}
.lb{font-size:13px;color:var(--mute);text-align:center;width:72px;line-height:1.3}
.ln{flex:1;min-width:10px;height:3px;border-radius:2px;background:var(--track);margin-top:18px}.ln.d{background:var(--ink)}
.par{display:flex;gap:6px;border:1px dashed var(--mute);border-radius:12px;padding:4px 8px}
.par .col{margin-top:2px}
.meter{margin-top:12px}.mh{display:flex;justify-content:space-between;gap:10px;font-size:16px;margin-bottom:6px}
.trk{position:relative;height:10px;border-radius:5px;background:var(--track)}
.trk>i{position:absolute;top:0;bottom:0;inset-inline-start:0;border-radius:5px;background:var(--ink)}
.trk>b{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--text)}
.meter.warn .trk>i{background:var(--warn)}
.hist{margin-top:12px}
.strip{display:flex;flex-wrap:wrap;gap:3px;align-items:center;margin:6px 0}
.sq{min-width:20px;height:20px;padding:0 3px;box-sizing:border-box;border-radius:4px;display:inline-flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;line-height:1}
.line1{font-size:14px;color:var(--mute);padding:4px 6px}
.rsep{width:2px;height:20px;background:var(--line);margin:0 3px;border-radius:1px}
.lgi.z{display:none}.lgi.z .sq{background:transparent;color:var(--mute);border:1px solid var(--line)}.lgi.nz{color:var(--ink);font-weight:600}
.lgd{display:flex;flex-wrap:wrap;gap:6px 14px;margin:8px 0;font-size:13px;color:var(--mute)}.lgi{display:inline-flex;gap:5px;align-items:center}
.h-ok,.h-part,.h-bad{color:var(--card)}.h-ok{background:var(--ink)}.h-part{background:var(--ink)}.h-run{border:2px dashed var(--ink);color:var(--ink)}.h-bad{background:var(--warn)}
.gap{font-size:13px;color:var(--mute);border:1px dashed var(--mute);border-radius:6px;padding:0 6px;margin:0 3px;white-space:nowrap}
.qhead{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 14px}.qbig{font-size:26px;font-weight:700}.qbig.w{color:var(--warn)}
.keys{display:grid;gap:6px;margin-top:12px}
.cell{position:relative;height:52px;border-radius:6px;background:var(--track);overflow:hidden}
.cell>b{position:absolute;bottom:0;left:0;right:0;background:var(--ink)}
.allshut .cell>b{background:var(--warn)}
.klb{font-size:13px;color:var(--mute);text-align:center;margin-top:4px}
details.more{margin-top:4px}details.more>summary{cursor:pointer;color:var(--mute);font-size:14px;padding:8px 0}
.tsum{display:inline-flex;align-items:center;gap:8px;font-size:16px}
.tdot{width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;border:2px solid var(--ink);color:var(--ink);background:var(--track);flex:none}
.tdot.w{border-color:var(--warn);color:var(--warn);background:var(--warnbg)}
.tsum.w{color:var(--warn);font-weight:600}
.trow{display:flex;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid var(--line);font-size:16px}.trow:last-child{border-bottom:0}
.item{padding:10px 0;border-bottom:1px solid var(--line)}.item:last-child{border-bottom:0;padding-bottom:2px}.item:first-child{padding-top:2px}.it{font-weight:600}
.hint.attention{color:var(--warn)}
.foot{color:var(--mute);font-size:13px;margin-top:18px}
.foot.stale{color:var(--bad);font-weight:700;font-size:14px}
main.old>*:not(#hero):not(.foot){opacity:.45}
.conn{display:inline-flex;align-items:center;font-size:14px;font-weight:600;border:1px solid var(--line);border-radius:14px;padding:2px 10px;margin-inline-start:10px;vertical-align:middle;color:var(--ink);background:var(--card)}
.conn.ok{color:var(--ok);border-color:var(--ok);background:var(--okbg)}.conn.attention{color:var(--warn);border-color:var(--warn);background:var(--warnbg)}.conn.action{color:var(--bad);border-color:var(--bad);background:var(--badbg)}
@media(max-width:600px){main{padding:10px}.flow{gap:2px}.col{min-width:0;flex:0 1 auto}.lb{width:auto;max-width:56px}
.flow .node{width:26px!important;height:26px!important;font-size:13px}.ln{min-width:2px;margin-top:12px}.par{gap:2px;padding:4px 2px}.keys{gap:3px}.klb{overflow-wrap:anywhere}}
</style>
</head>
<body><main>
<h1><bdi>Pipeline</bdi> status<span id="conn" class="conn attention">⚠ connecting...</span></h1>
<div id="hero" class="card hero">Loading...</div>
<div id="health"></div>
<div id="warns"></div>
<div id="videos"></div>
<div id="abandonedbox"><div id="abandoned"></div></div>
<h2>Today’s quota</h2><div id="quota" class="card"></div>
<div id="tasksbox"><h2>Background tasks</h2><div id="tasks" class="card"></div></div>
<div id="recentbox"><h2>Recent videos</h2><div id="recent" class="card"></div></div>
<div id="errors"></div>
<div class="foot" id="foot"></div>
</main>
<script>
const $=id=>document.getElementById(id);
const ISO=/[A-Za-z][A-Za-z0-9._-]*(?: [A-Za-z][A-Za-z0-9._-]*)*/g;
function iso(s){return String(s).replace(ISO,m=>"\\u2068"+m+"\\u2069")}
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=iso(text);return e}
function plural(n,one,two,few,many){if(n===1)return one;if(n===2)return two;if(n>=3&&n<=10)return n+" "+few;return n+" "+many}
function dur(s){
  if(s==null)return"-";s=Math.max(0,Math.round(s));
  if(s<60)return plural(s,"1 second","2 seconds","seconds","seconds");
  const m=Math.floor(s/60);
  if(m<60)return plural(m,"1 minute","2 minutes","minutes","minutes");
  const h=Math.floor(m/60),r=m%60,hs=plural(h,"1 hour","2 hours","hours","hours");
  if(h>=48){const days=Math.floor(h/24),rest=h%24,ds=plural(days,"1 day","2 days","days","days");return rest?ds+" "+plural(rest,"1 hour","2 hours","hours","hours"):ds}
  return r?hs+" "+plural(r,"1 minute","2 minutes","minutes","minutes"):hs
}
function ago(s){return s==null?"-":s<5?"just now":dur(s)+" ago"}
function clock(iso_){try{return new Date(iso_).toLocaleString("en-GB",{hour:"2-digit",minute:"2-digit",day:"numeric",month:"short"})}catch(e){return iso_||""}}
function hm(ms){try{return new Date(ms).toLocaleTimeString("en-GB",{hour:"2-digit",minute:"2-digit"})}catch(e){return""}}
const FLOW=[["listen"],["extract"],["domain","match","caption"],["deliver"]];
const STEPS_AR=[["listen","Transcribe audio"],["extract","Extract principles"],["domain","Classify domain"],["match","Match images"],["caption","Caption images"],["deliver","Send to Telegram"]];
const AT_GLYPH={ok:"✓",cut:"✂",busy:"503",net:"net",timeout:"⏱",quota:"cap",youtube:"YT",other:"?",none:"∅",running:"▶"};
const AT_NAME={ok:"succeeded",cut:"reply cut off at max tokens",busy:"Google busy (503)",net:"network drop",timeout:"timed out",quota:"quota",youtube:"YouTube sign-in",other:"other cause",none:"run stopped before a request",running:"running now"};
function atCls(k){return k==="ok"?"ok":(k==="running"?"run":"bad")}
const GL={ok:"✓",running:"▶",attention:"⚠",action:"✕"};
function paint(e){
  const base=Number(e.dataset.s),gone=(Date.now()-Number(e.dataset.t))/1000;
  if(e.dataset.mode==="down"){const left=base-gone;e.textContent=left>0?e.dataset.pre+dur(left):e.dataset.after}
  else e.textContent=e.dataset.pre+dur(base+gone)
}
function tick1(node,s,pre,mode,after){
  const e=el("span","tick");e.dataset.s=s;e.dataset.t=Date.now();e.dataset.pre=pre||"";e.dataset.mode=mode||"up";e.dataset.after=after||"";
  node.append(e);paint(e);return e
}
setInterval(()=>document.querySelectorAll(".tick").forEach(paint),1000);
function slowWait(v){return !!v.waiting_for_model&&v.wait_longest_seconds!=null&&v.waiting_seconds!=null&&v.waiting_seconds>v.wait_longest_seconds}
function nodeEl(v,s,sz){
  let cls="todo",g="";
  if(s.state==="done"){cls="done";g="✓"}
  else if(s.state==="current"){
    if(v.state!=="running"){cls="warn";g=v.state==="interrupted"?"⚠":"⏳"}
    else if(slowWait(v)){cls="warn";g="⏳"}
    else{cls="cur";g="▶"}
  }
  const n=el("div","node n-"+cls,g);n.style.width=sz+"px";n.style.height=sz+"px";
  const c=el("div","col");c.append(n,el("span","lb",s.ar));return c
}
function flow(v){
  const map={};v.steps.forEach(s=>{map[s.key]=s});
  const box=el("div","flow");
  FLOW.forEach((grp,i)=>{
    if(i){const last=FLOW[i-1][FLOW[i-1].length-1],prev=map[last];box.append(el("div","ln"+(prev&&prev.state==="done"?" d":"")))}
    if(grp.length===1){const s=map[grp[0]];if(s)box.append(nodeEl(v,s,40))}
    else{const par=el("div","par");grp.forEach(k=>{const s=map[k];if(s)par.append(nodeEl(v,s,32))});box.append(par)}
  });
  return box
}
function waitDetail(v){
  if(!v.waiting_for_model)return"";
  let s="";
  if(v.wait_model)s+=" · on "+(v.wait_key||"key")+" · "+v.wait_model;
  return s
}
function waitBox(v){
  if(!v.waiting_for_model||v.waiting_seconds==null||!v.wait_limit_seconds)return null;
  const lim=v.wait_limit_seconds,cur=Math.min(v.waiting_seconds,lim),lng=v.wait_longest_seconds,slow=slowWait(v);
  const box=el("div","meter"+(slow?" warn":""));
  const head=el("div","mh");head.append(el("span",null,"Waiting for Google"),el("span","sub","for "+dur(v.waiting_seconds)+" · limit "+dur(lim)));
  const bar=el("div","trk"),i=document.createElement("i");i.style.width=Math.min(100,100*cur/lim)+"%";bar.append(i);
  if(lng){const m=document.createElement("b");m.style.insetInlineStart=Math.min(100,100*lng/lim)+"%";bar.append(m)}
  box.append(head,bar);
  const cap=[];
  if(lng)cap.push("line = longest successful request so far ("+dur(lng)+")"+(slow?" · this one is slower":""));
  const wd=waitDetail(v).replace(/^ · /,"");if(wd)cap.push(wd);
  if(cap.length)box.append(el("div","sub",cap.join(" · ")));
  return box
}
function nextBox(v){
  if(v.state==="running")return null;
  const box=el("div","meter");
  if(v.next_seconds!=null&&v.next_total_seconds){
    const h=el("div","mh");h.append(el("span",null,"Next attempt"));
    const sp=el("span","sub");tick1(sp,v.next_seconds,"in ","down","in under 2 minutes");h.append(sp);
    const bar=el("div","trk"),i=document.createElement("i");i.style.width=Math.max(2,Math.min(100,100*(1-v.next_seconds/v.next_total_seconds)))+"%";bar.append(i);
    box.append(h,bar)
  }else if(v.next_ar)box.append(el("div","sub",v.next_ar));
  else return null;
  return box
}
function history(v){
  const h=v.history||{},at=h.attempts||[],shown=at.filter(a=>a.kind!=="gap").length;
  const box=fold("h:"+v.video_id,el("span",null,"Attempt history ("+(h.attempts_total||0)+")"));box.classList.add("hist");
  box.append(el("div","sub","Each square is one model attempt (oldest on the left)"+(h.attempts_total>shown?" · last "+shown+" of "+h.attempts_total:"")));
  const strip=el("div","strip");
  at.forEach(a=>{
    if(a.kind==="gap"){strip.append(el("span","gap","⏸ "+dur(a.minutes*60)+" with no run"));return}
    if(a.run_start&&strip.children.length)strip.append(el("span","rsep"));
    const q=el("span","sq h-"+atCls(a.kind),AT_GLYPH[a.kind]||"?");q.title=clock(a.at)+" · "+a.ar;strip.append(q)
  });
  box.append(strip);
  if(shown>1){const t0=at.find(a=>a.kind!=="gap").at,t1=[...at].reverse().find(a=>a.kind!=="gap").at,span=(Date.parse(t1)-Date.parse(t0))/1000;
    box.append(el("div","sub","This strip runs from "+clock(t0)+" to "+clock(t1)+(span>=60?" (span "+dur(span)+")":"")+". The counts below cover all attempts ("+h.attempts_total+").")) }
  if(!h.attempts_total)box.append(el("div","sub","No attempts recorded for this video yet."));
  const cnt=h.attempt_counts||{},lg=el("div","lgd");
  Object.keys(AT_NAME).forEach(k=>{const it=el("span","lgi "+(cnt[k]?"nz":"z"));it.append(el("span","sq h-"+atCls(k),AT_GLYPH[k]),el("span",null,AT_NAME[k]+": "+(cnt[k]||0)));lg.append(it)});
  box.append(lg);
  if(at.some(r=>r.kind==="gap"))box.append(el("div","hint","⏸ = no run during this period (the computer was probably asleep or off). A thin line between squares = a new run."));
  return box
}
let LAST_OK=0,LAST_D=null,INFLIGHT=false,ES_STATE="none";
function connUpdate(){
  const c=$("conn");if(!c)return;
  const age=(Date.now()-LAST_OK)/1000;let lv,txt;
  if(!LAST_OK){lv="attention";txt="⚠ connecting..."}
  else if(age<=12&&ES_STATE==="open"){lv="ok";txt="✓ live"}
  else if(age<=12){lv="attention";txt="⚠ not live: polling every few seconds"}
  else if(age<=30){lv="attention";txt="⚠ no message for "+dur(Math.floor(age))}
  else{lv="action";txt="✕ disconnected for "+dur(Math.floor(age))}
  c.className="conn "+lv;c.textContent=txt
}
setInterval(connUpdate,1000);
function foot(){
  if(!LAST_D)return;
  const f=$("foot"),age=(Date.now()-LAST_OK)/1000,l=LAST_D.listener||{},old=age>20;
  f.className="foot"+(old?" stale":"");
  document.querySelector("main").classList.toggle("old",old);
  f.textContent=(old?"⚠ the page is not updating: last successful update ":"last update ")+ago(Math.floor(age))+" ("+clock(LAST_D.now)+") · listener started"+(l.since_seconds!=null?" "+ago(l.since_seconds+age):"")+" · updates live";
}
setInterval(foot,1000);
const OPEN_RAW=new Set();
function fold(key,label,open){
  const d=document.createElement("details");d.className="more";d.open=OPEN_RAW.has(key)||!!open;
  const s=el("summary");s.append(label);
  s.addEventListener("click",()=>{if(d.open)OPEN_RAW.delete(key);else OPEN_RAW.add(key)});
  d.append(s);return d
}
function heroBox(level,text,sub){
  const b=$("hero");b.replaceChildren();
  b.append(el("div","dot lv-"+level,GL[level]||"•"));
  const t=el("div");t.append(el("div","hsent",text));if(sub)t.append(el("div","sub",sub));b.append(t)
}
function render(d){
  const vids=d.videos||[],o=d.overall||{level:"ok",ar:""},bg=d.background;
  const wait=vids.find(v=>v.state!=="running");
  heroBox(o.level,o.ar,o.sub?o.sub:bg&&vids.length?"Background work running: "+bg.label+" (for "+dur(bg.seconds)+")":((wait&&wait.next_ar)||""));
  const hb=$("health");hb.replaceChildren();
  const hl=d.health||[];hb.className=hl.length?"card":"";
  if(!hl.length)hb.append(el("div","line1","✓ Periodic check (hourly): no open problems."));
  else{hb.append(el("div","sub","Periodic check (hourly)"));hl.forEach(t=>hb.append(el("div","note bad","✕ needs your action: "+t)))}
  const tasks=d.tasks||[],retryLate=tasks.some(t=>t.key==="retry_pending"&&t.state==="stale");
  $("warns").replaceChildren();
  const box=$("videos");box.replaceChildren();
  vids.forEach(v=>{
    const c=el("div","card"),h=v.history||{},r=v.reason||{};
    const ttl=el("div","title",v.title||v.video_id);ttl.title=v.video_id;c.append(ttl);
    const sub=el("div","sub",(v.attempts?"failed attempts: "+v.attempts+" · ":"")+"in the pipeline ");
    tick1(sub,v.since_start_seconds,"for ");
    c.append(sub);
    c.append(flow(v));
    if(v.steps.some(s=>["domain","match","caption"].includes(s.key)&&s.state!=="done"))c.append(el("div","sub","The three steps in the dotted box are independent: if they fail they are retried after delivery."));
    const hs=history(v);if(hs)c.append(hs);
    const wbx=waitBox(v);if(wbx)c.append(wbx);
    if(v.state!=="running"&&!(vids.length===1&&r.kind==="google_busy"))c.append(el("div","note warn","⚠ "+(r.ar||"")));
    const nb=nextBox(v);if(nb)c.append(nb);
    if(v.state==="running"&&!v.waiting_for_model&&v.live_log_seconds!=null)c.append(el("div","sub","last activity "+ago(v.live_log_seconds)));
    if(v.truth==="inferred")c.append(el("div","hint","This state is inferred from the log, not recorded by the run itself."));
    const cur=(v.steps.find(s=>s.state==="current")||{}).key;
    if(v.state==="running"&&v.attempts>0&&r.ar&&r.kind!=="running"&&!(r.kind==="google_busy"&&v.repeat&&v.repeat.count>=2)&&(!cur||cur===v.stage))c.append(el("div","hint","The previous attempt stopped because: "+r.ar.split(/[:.]/)[0]));
    const rp=v.repeat;
    if(rp&&rp.count>=2&&rp.count<(d.repeat_threshold||5))c.append(el("div","note warn","⚠ same fault: "+rp.ar+" repeated "+rp.count+" times in a row. Each attempt uses one request of today’s quota."));
    const idleRun=v.state==="waiting"&&h.last_run_seconds>600&&!(d.quota&&d.quota.blocked_until);
    if(h.last_run_seconds!=null&&!idleRun&&!v.waiting_for_model){const lv=el("div","sub","last run, ");tick1(lv,h.last_run_seconds,"age ");lv.append(document.createTextNode(" ("+(h.last_run_ar||"")+")"));c.append(lv)}
    if(v.state!=="running"&&retryLate)c.append(el("div","note warn","⚠ The retry task is stopped, so the next attempt will not happen until it runs again."));
    if(idleRun)c.append(el("div","hint","No new run for "+dur(h.last_run_seconds)+". If the computer was asleep this is normal; retries resume when it wakes."));
    if(r.raw){
      const dt=document.createElement("details");dt.className="more";dt.open=OPEN_RAW.has(v.video_id);
      dt.addEventListener("toggle",()=>{if(dt.open)OPEN_RAW.add(v.video_id);else OPEN_RAW.delete(v.video_id)});
      dt.append(el("summary",null,"Technical details (for reference)"),el("div","raw",r.raw));c.append(dt)
    }
    box.append(c)
  });
  if(!vids.length){
    const c=el("div","card");c.append(el("div","title","No video in the pipeline right now"));
    c.append(flow({state:"idle",steps:STEPS_AR.map(s=>({key:s[0],ar:s[1],state:"todo"}))}));
    c.append(el("div","sub","These are the stages every video goes through. They are grey because no video is running."));box.append(c)
  }
  const q=d.quota,qb=$("quota");qb.replaceChildren();qb.className="card";
  if(q){
    const keys=q.keys||[],open=keys.filter(k=>!k.full),shut=keys.filter(k=>k.full);
    const name=k=>String(k.label||"").split(" (")[0];
    const budget=keys[0]?keys[0].budget:0,total=keys.length*budget;
    const left=open.reduce((a,k)=>a+Math.max(0,k.budget-k.used),0);
    const none=!open.length||!!q.blocked_until,low=!none&&open.length<=2;
    const hold=shut.map(k=>k.flagged_until).filter(Boolean).sort()[0];
    if(none)qb.className="card allshut";
    const head=el("div","qhead");
    head.append(el("div","qbig"+(none||low?" w":""),String(left)),el("div",null,"of "+total+" requests left · "+open.length+" of "+keys.length+" keys available"));
    head.title="The daily limit per key ("+budget+") comes from the system settings, not from Google. A key Google blocks is marked stopped even under the limit.";
    qb.append(head);
    const grid=el("div","keys");grid.style.gridTemplateColumns="repeat("+Math.max(1,keys.length)+",minmax(0,1fr))";
    keys.forEach((k,i)=>{
      const col=el("div"),cell=el("div","cell"),fill=document.createElement("b");
      fill.style.height=(k.full?100:Math.min(100,100*k.used/(k.budget||1)))+"%";cell.append(fill);
      cell.title=Object.keys(k.models||{}).map(m=>m+": "+k.models[m]+" / "+k.budget).join(" · ")+(k.flagged_until?" · blocked by Google until "+clock(k.flagged_until):"");
      col.append(cell,el("div","klb",k.full?"off":String(i+1)));grid.append(col)
    });
    const total_bar=el("div","trk"),ti=document.createElement("i");ti.style.width=Math.max(0,Math.min(100,100*left/(total||1)))+"%";total_bar.append(ti);qb.append(total_bar);
    const kd=fold("keys",el("span",null,"Key details"),none||low||shut.length>0);qb.append(kd);
    kd.append(grid);
    kd.append(el("div","hint","The filled part of each square = used share of that key’s daily limit; an empty square = no requests used. A full square labelled “off” = the key is stopped."));
    if(none)qb.append(el("div","note warn","⚠ all keys are stopped"+(q.blocked_until?" until "+clock(q.blocked_until):(hold?" until "+clock(hold):""))+". Any new video waits for the reset."));
    else{
      if(low)qb.append(el("div","note warn","⚠ only "+(open.length===1?"one key":open.length+" keys")+" left"));
      if(shut.length)qb.append(el("div","sub","stopped"+(hold?" until "+clock(hold):"")+": "+shut.map(name).join(", ")))
    }
    if((q.models||[]).length>1)kd.append(el("div","hint","Quota is counted per model on each key ("+q.models.join(", ")+")"));
    qb.append(el("div","sub",q.shared?"estimated from the logs of both projects":"estimated from this project's log"));
    if(q.partial)qb.append(el("div","note warn","⚠ The other project's log cannot be read: the used count shown is short"));
    qb.append(el("div","sub","quota resets in "+dur(q.reset_in_seconds)+" · at "+(q.reset_at?hm(new Date(q.reset_at).getTime()):hm(Date.now()+q.reset_in_seconds*1000))))
  }else qb.append(el("div","sub","unavailable"));
  const rc=$("recent");rc.replaceChildren();
  const rec=d.recent||[];
  if(!rec.length)rc.append(el("div","sub","No finished videos yet."));
  const primary=((q&&q.models)||[])[0];
  const recentItem=x=>{
    const zero=x.ok&&!x.principles,bad=!x.ok;
    const item=el("div","item");
    item.append(el("div","it",x.title||""));
    item.append(el("div","sub",(bad?"⚠ failed":(zero?"⚠ zero principles":x.principles+" principles"))+" · "+clock(x.at)+(x.model&&x.model!==primary?" · "+x.model:"")));
    (x.warnings_info||[]).forEach(w=>{
      item.append(el("div","hint "+(w.level==="handled"?"handled":"attention"),(w.level==="handled"?"↻ handled automatically: ":"⚠ ")+w.ar));
      if(w.show_raw&&w.raw)item.append(el("div","raw",w.raw))
    });
    return item
  };
  rec.forEach(x=>rc.append(recentItem(x)));
  const TASK_ST={ok:"running well",running:"running now",stale:"overdue",never:"no run recorded yet"};
  const tb=$("tasks");tb.replaceChildren();
  if(!tasks.length)tb.append(el("div","sub","No background tasks recorded."));
  const grid2=el("div");
  tasks.forEach(t=>{
    const w=t.state==="stale",g=w?"⚠":(t.state==="never"?"⏳":"✓");
    const txt=t.state==="never"?"not recorded yet · first record within about "+dur(t.period_seconds):(TASK_ST[t.state]||t.state)+" · last run "+ago(t.age_seconds)+" · every "+dur(t.period_seconds);
    const row=el("div","trow");row.append(el("div","tdot"+(w?" w":""),g),el("div",w?"tsum w":null,t.ar),el("div","sub",txt));grid2.append(row)
  });
  const badTasks=tasks.filter(t=>t.state==="stale"||t.state==="never").length;
  if(tasks.length){
    const sm=el("div","tsum"+(badTasks?" w":""));
    sm.append(el("span","tdot"+(badTasks?" w":""),badTasks?"⚠":"✓"),el("span",null,badTasks?badTasks+" of "+tasks.length+" tasks need a look":"all background tasks are running ("+tasks.length+" of "+tasks.length+")"));
    if(badTasks)tb.append(sm,grid2);
    else{const td=fold("tasks",sm);td.append(grid2);tb.append(td)}
  }
  const lostList=d.abandoned||[],AB={video:"video dropped for good",supplementary:"extra steps not completed",deliver:"Telegram delivery stopped"};
  const ab=$("abandoned");ab.replaceChildren();
  if(!lostList.length)ab.append(el("div","line1","✓ Dropped or incomplete (the system gave up): nothing."));
  else ab.append(el("div","sub","Dropped or incomplete (the system gave up)"));
  lostList.forEach(x=>{
    const c=el("div","note bad");
    c.append(el("div","title","✕ "+(x.title||x.video_id||"")));
    c.append(el("div",null,(AB[x.kind]||x.kind)+(x.note&&x.kind!=="video"?": "+x.note:"")+" · after "+x.attempts+" attempts · "+ago(x.age_seconds)));
    if(x.reason&&x.reason.ar)c.append(el("div","sub","last reason: "+x.reason.ar));
    if(x.kind==="video")c.append(el("div","hint","If you still want it, send it again from the bookmarklet."));
    ab.append(c)
  });
  const er=$("errors");er.replaceChildren();
  (d.errors||[]).forEach(e=>er.append(el("div","note warn","⚠ part of the page could not be read: "+e)));
  LAST_D=d;LAST_OK=Date.now();foot();connUpdate();
}
async function tick(){
  if(INFLIGHT)return;
  INFLIGHT=true;
  const ctl=new AbortController(),to=setTimeout(()=>ctl.abort(),8000);
  try{const r=await fetch("/status.json",{cache:"no-store",signal:ctl.signal});if(!r.ok)throw new Error(r.status);render(await r.json())}
  catch(e){heroBox("attention","The listener is not responding. Run start_listener.bat or wait for the watchdog (every 5 minutes).")}
  finally{clearTimeout(to);INFLIGHT=false}
}
document.addEventListener("visibilitychange",()=>{if(!document.hidden)tick()});
window.addEventListener("focus",tick);
tick();
function live(){
  if(!window.EventSource)return;
  const es=new EventSource("/status/stream");
  es.onopen=()=>{ES_STATE="open"};
  es.onmessage=e=>{ES_STATE="open";try{render(JSON.parse(e.data))}catch(err){}};
  es.onerror=()=>{ES_STATE="retry";if(es.readyState===2)setTimeout(live,5000)};
}
live();
setInterval(()=>{if(Date.now()-LAST_OK>7000)tick()},3000);
</script>
</body></html>
"""

# the page's stage names come from STEPS: one list for the server and the page
PAGE_HTML = re.sub(r"const STEPS_AR=\[.*?\];", lambda _: "const STEPS_AR=" + json.dumps([list(s) for s in STEPS], ensure_ascii=False, separators=(",", ":")) + ";", PAGE_HTML)
