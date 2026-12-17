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

_CTX_AR = {"extract": "الاستخراج", "listen": "التفريغ", "domain": "تصنيف المجال", "match_principles_to_images": "ربط الصور",
           "caption_standalone_image": "وصف الصور", "match": "ربط الصور", "caption": "وصف الصور"}
_KIND_SHORT = {"google_busy": "جوجل مشغولة (503)", "model_empty": "الرد اتقطع أو جه فاضي", "timeout": "المهلة خلصت",
               "network": "انقطاع في الاتصال", "quota": "الحصة خلصت", "youtube": "يوتيوب طلب تسجيل دخول", "telegram": "تيليجرام",
               "other": "سبب غير معروف للقواعد (نصه تحت)"}


def _i(text: str) -> str:
    """Isolate a foreign (Latin) fragment inside an Arabic sentence, so its punctuation and digits do not flip the sentence around it."""
    return "\u2068" + text + "\u2069"


def _ctx(ctx: str) -> str:
    return _CTX_AR.get(ctx.split("[")[0], ctx)


def _short(err: str) -> tuple:
    """(short Arabic label, kind) of an error text; the same kinds status.explain_error gives, so the feed and the cards agree."""
    from . import status
    if "10054" in err:
        return f"الشبكة قفلت الاتصال ({_i('WinError 10054')})", "network"
    if "no models were attempted" in err:
        return "ولا موديل اتجرّب في المحاولة دي", "no_model"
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
        return _event(ts, "info", "call", f"بدأ نداء للموديل: {_ctx(m.group(1))}", line)
    m = re.match(r"ATTEMPT OK \[(.+)\] model=(\S+) took=([\d.]+)s", body)
    if m:
        return _event(ts, "ok", "attempt_ok", f"رد الموديل {m.group(2)} نجح بعد {m.group(3)} ثانية ({_ctx(m.group(1))})", line)
    m = re.match(r"ATTEMPT FAILED \[(.+)\] model=(\S+?): (.*)$", body)
    if m:
        short, kind = _short(m.group(3))
        return _event(ts, "attention", "attempt_failed:" + kind, f"فشل طلب {_ctx(m.group(1))} على {m.group(2)}: {short}", line)
    m = re.match(r"ATTEMPT NOT COUNTED \[(.+)\] model=(\S+)", body)
    if m:
        return _event(ts, "attention", "attempt_not_counted", f"محاولة فشلت وما اتحسبتش ({_ctx(m.group(1))} على {m.group(2)})", line)
    m = re.match(r"ATTEMPT SKIPPED \[(.+)\] model=(\S+?): ", body)
    if m:
        return _event(ts, "info", "attempt_skipped", f"اتخطّى {m.group(2)} من غير ما يبعت طلب ({_ctx(m.group(1))})", line)
    m = re.match(r"ATTEMPT \[(.+)\] model=(\S+) ", body)
    if m:
        return _event(ts, "info", "attempt", f"الطلب اتبعت للموديل {m.group(2)} ({_ctx(m.group(1))})", line)
    m = re.match(r"WAIT LIMIT \[(.+)\] kind=\S+ limit=(\d+)s", body)
    if m:
        return _event(ts, "info", "wait_limit", f"أقصى انتظار لرد الموديل: {m.group(2)} ثانية ({_ctx(m.group(1))})", line)
    m = re.match(r"STAGE (\w+) FAILED after ([\d.]+)s: (.*)$", body)
    if m:
        short, kind = _short(m.group(3))
        return _event(ts, "attention", "stage_failed:" + kind, f"مرحلة {_ctx(m.group(1))} فشلت بعد {m.group(2)} ثانية: {short}", line)
    m = re.match(r"STAGE (\w+) finished in ([\d.]+)s", body)
    if m:
        return _event(ts, "ok", "stage_finished", f"مرحلة {_ctx(m.group(1))} خلصت في {m.group(2)} ثانية", line)
    m = re.match(r"STAGE (\w+) start", body)
    if m:
        return _event(ts, "info", "stage_start", f"بدأت مرحلة {_ctx(m.group(1))}", line)
    m = re.match(r"THINKING LEVEL \[(\S+)\] (\w+)", body)
    if m:
        return _event(ts, "info", "thinking_level", f"مستوى التفكير للموديل {m.group(1)}: {m.group(2)}", line)
    m = re.match(r"-> Resuming video .* from stage '(\w+)' \(attempt (\d+)/(\d+)\)", body)
    if m:
        return _event(ts, "info", "resume", f"بيكمّل الفيديو من مرحلة {_ctx(m.group(1))} (المحاولة {m.group(2)} من {m.group(3)})", line)
    m = re.search(r"quota hit on the (previous|main) key -- trying the whole chain once on key (.*?) \(", body)
    if m:
        which = "المفتاح اللي قبله" if m.group(1) == "previous" else "المفتاح الأساسي"
        return _event(ts, "attention", "quota_key", f"الحصة خلصت على {which}، بيجرّب {m.group(2)}", line)
    if "quota hit on the" in body:
        return _event(ts, "attention", "quota_key", "الحصة خلصت على مفتاح، السيستم بيجرّب مفتاح تاني", line)
    m = re.match(r"~ (.+?): no connection to Google \((\w+)\); trying again in (\d+)s", body)
    if m:
        return _event(ts, "attention", "no_connection", f"مفيش اتصال بجوجل ({_i(m.group(2))}) أثناء {_ctx(m.group(1))}، هيعيد بعد "
                      f"{m.group(3)} ثانية (من غير ما يصرف حصة)", line)
    if body.startswith("~ "):
        return _event(ts, "attention", "retry", "السيستم بيعيد محاولة (نصها تحت)", line)
    m = re.match(r"<<<<<< TRACEBACK \[.+\].*\((\d+) chars\)", body)
    if m:
        ev = _event(ts, "info", "traceback", f"تتبّع الخطأ اتسجّل ({m.group(1)} حرف). آخر سطر فيه تحت.", line)
        ev["tb"] = True
        return ev
    m = re.match(r"MODEL RESPONSE \[(.+)\] model=(\S+) first_piece_s=([\d.]+) pieces=(\d+) total_s=([\d.]+)", body)
    if m:
        return _event(ts, "info", "response", f"الموديل {m.group(2)} رد: أول جزء بعد {float(m.group(3)):.0f} ثانية، والرد كله بعد "
                      f"{float(m.group(5)):.0f} ثانية ({_ctx(m.group(1))})", line)
    m = re.match(r"PARSE \[(.+)\] model=(\S+) schema=\S+: (.*)$", body)
    if m:
        good = m.group(3).startswith("ok")
        return _event(ts, "info" if good else "attention", "parse" if good else "parse_failed",
                      f"الرد اتفهم ({_ctx(m.group(1))}): {_i(m.group(3))}" if good else f"الرد ما اتفهمش ({_ctx(m.group(1))})", line)
    m = re.match(r"Added (\d+) new principles, skipped (\d+) duplicates", body)
    if m:
        return _event(ts, "ok", "added", f"أضاف {m.group(1)} مبدأ جديد وتخطّى {m.group(2)} مكرر", line)
    m = re.match(r"STORE: video marked processed: added=(\d+)", body)
    if m:
        return _event(ts, "ok", "processed", f"الفيديو اتعلّم إنه اتعالج (اتضاف {m.group(1)} مبدأ)", line)
    if body.startswith("TELEGRAM"):
        return _event(ts, "info", "telegram", "إرسال لتيليجرام (نصه تحت)", line)
    if (re.match(r"x .* (failed on |could not run:)", body) or re.match(r"\(.*already known daily-exhausted", body)
            or re.match(r"trying \S+ \.\.\.$", body) or re.match(r"\S+: first piece after ", body)
            or re.match(r"STORE: (stage fingerprint|principle id=\d+ linked)", body)):
        return None            # repeats another line (ATTEMPT FAILED / STAGE FAILED / ATTEMPT SKIPPED / ATTEMPT / MODEL RESPONSE) or is bookkeeping
    m = re.match(r"\(.*?: (\S+) used its daily budget of (\d+) requests", body)
    if m:
        return _event(ts, "attention", "daily_budget", f"الموديل {m.group(1)} خلّص ميزانيته اليومية ({m.group(2)} طلب)، بيتخطّاه لحد تصفير الحصة "
                      f"(من غير طلب)", line)
    if body.startswith("x "):
        short, kind = _short(body[2:])
        return _event(ts, "attention", "x:" + kind, f"خطوة فشلت: {short}", line)
    if body.startswith("! "):
        w = status.explain_warning(body[2:])
        return _event(ts, "attention", "warning", w["ar"], line)
    return _event(ts, "info", "line", "سطر من اللوج (نصه تحت)", line)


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
            events.append(_event(start_ts, "info", "run_started", "تشغيلة جديدة بدأت", line))
            continue
        m = _FINISHED.match(line)
        if m:
            ts = start_ts + float(m.group(2)) if m.group(2) else last_ts
            ok = m.group(1).startswith("ok")
            events.append(_event(ts, "ok" if ok else "attention", "run_finished_ok" if ok else "run_finished",
                                 "التشغيلة خلّصت: " + _i(m.group(1)), line))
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
                ev = _event(ts, "ok", "stored", "خزّن مبدأ", line)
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
            e["ar"] = "خزّن مبدأ واحد في قاعدة البيانات" if n == 1 else f"خزّن {n} مبدأ في قاعدة البيانات"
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