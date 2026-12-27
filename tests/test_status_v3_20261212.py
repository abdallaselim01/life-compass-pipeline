"""Status page v3 (2026-12-12): the fixes and additions of the review of the page. No model is called, nothing outside tmp_path is touched.

  * the attempt kinds all have different colours (youtube and quota used to share one)
  * the kind of a failed run is the failure that ENDED it (the row's last_error), not the first one on the way
  * a cut reply is described as it was (a part arrived, or nothing; another finish reason; an empty reply)
  * which key / model a waiting request went to, and the limit it is allowed to wait
  * scheduled tasks leave a liveness mark; the page tells a stopped task from an idle one; the marks match the task schedules
  * what the retry task gave up on stays visible
  * the quota counts per key AND per model, and a key Google flagged as exhausted is full
  * the retry delay the page promises is the one retry_pending applies
  * the last videos show failures, zero-principle runs and the quality warnings of the run
"""
import importlib.util
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from lifecompass import heartbeat, keys, llm, status, store, tunables

ROOT = Path(__file__).resolve().parents[1]
VID = "vidAAAAAAAA"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(status, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(llm, "quota_blocked_until", lambda: None)
    status._RUN_CACHE.clear()
    (tmp_path / "logs").mkdir()
    (tmp_path / "data").mkdir()
    return tmp_path


def _raw_log(db, hhmmss, lines, finish=None, vid=VID, day="20261211"):
    head = [f"=== run started 2026-12-11T{hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:]} ===",
            f"url=https://www.youtube.com/watch?v={vid}&t=5s",
            f"[+   0.2s] RUN STAGES start: video_id={vid} title='t' url=u start_stage='extract'"]
    tail = [f"=== run finished: {finish} (total 5.0s) ==="] if finish is not None else []
    path = db / "logs" / f"{day}_{hhmmss}.log"
    path.write_text("\n".join(head + lines + tail) + "\n", encoding="utf-8")
    return path


# ---- the colours -------------------------------------------------------------------------------------------------------
def _palettes():
    light, dark = {}, {}
    for line in status.PAGE_HTML.splitlines():
        target = dark if line.startswith("@media(prefers-color-scheme:dark)") else (light if line.startswith(":root{") else None)
        if target is not None:
            target.update(re.findall(r"--(\w+):(#[0-9a-fA-F]{6})", line))
    return light, dark


def _luminance(hex_):
    r, g, b = (int(hex_.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4    # noqa: E731 -- the WCAG relative-luminance formula
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_the_palette_is_neutral_plus_three_meanings_and_passes_the_wcag_contrast_in_both_themes():
    # docs/status_visual_standard_20261213.md: colour only where something needs a look. neutral (text, mute, ink, track, line), green =
    # all is well, yellow = abnormal but the system recovers, red = the person must act (IEC 60073). No blue, no purple, no extra hues.
    allowed = {"bg", "card", "text", "mute", "line", "track", "ink", "ok", "okbg", "warn", "warnbg", "bad", "badbg"}
    for palette in _palettes():
        assert set(palette) == allowed, set(palette) ^ allowed
        assert len({palette["ok"], palette["warn"], palette["bad"]}) == 3
        for text in ("text", "mute"):
            assert _contrast(palette[text], palette["card"]) >= 4.5, text           # WCAG 1.4.3, text
        assert _contrast(palette["mute"], palette["bg"]) >= 4.5                    # the footer sits on the page background
        for shape in ("ink", "ok", "warn", "bad"):
            assert _contrast(palette[shape], palette["card"]) >= 3, shape           # WCAG 1.4.11, graphics
        assert _contrast(palette["ink"], palette["track"]) >= 3                     # a bar against its own track
        for tone in ("ok", "warn", "bad"):
            assert _contrast(palette[tone], palette[tone + "bg"]) >= 4.5, tone      # the text of a note on its tinted box


# ---- the kind of a failed run ------------------------------------------------------------------------------------------
QUOTA_FIRST = "listen[1] failed on gemini-4-hydrogen: 429 RESOURCE_EXHAUSTED quota exceeded"
CUT_LAST = ("Extract principles (extract) could not run: extract[1]: all models failed: the reply was cut short, "
            "finish_reason=MAX_TOKENS (0 characters received before the cut) [thoughts_token_count=65536]")


def test_the_kind_of_a_failed_run_is_the_failure_that_ended_it(db):
    path = _raw_log(db, "100000", [f"[+   1.0s] x {QUOTA_FIRST}", f"[+   9.0s] x {CUT_LAST}"], finish="queued for retry (extract)")
    assert status._run_info(path)["kind"] == "thinking"                         # the first line alone would have said "quota"


def test_without_a_could_not_run_line_the_last_failure_line_counts(db):
    path = _raw_log(db, "100100", ["[+   1.0s] x listen failed: Failed to resolve 'www.youtube.com' (getaddrinfo failed)",
                                   "[+   2.0s] x listen failed: 503 UNAVAILABLE high demand"], finish="queued for retry (listen)")
    assert status._run_info(path)["kind"] == "busy"


# ---- the words of a cut reply ------------------------------------------------------------------------------------------
def test_a_cut_reply_with_nothing_written_says_so():
    e = status.explain_error("extract[1]: all models failed: the reply was cut short, finish_reason=MAX_TOKENS "
                             "(0 characters received before the cut) [thoughts_token_count=65536]")
    assert e["kind"] == "model_empty" and "nothing came out" in e["ar"] and "65,536 tokens of 65,536" in e["ar"]


def test_a_cut_reply_with_a_part_written_does_not_claim_nothing_was_written():
    e = status.explain_error("extract: finish_reason=MAX_TOKENS (230 characters received before the cut) [thoughts_token_count=65451]")
    assert e["kind"] == "model_empty" and "230" in e["ar"] and "nothing came out" not in e["ar"] and "never stored" in e["ar"]


def test_another_finish_reason_is_named_and_an_empty_reply_is_its_own_text():
    blocked = status.explain_error("extract: finish_reason=PROHIBITED_CONTENT")
    assert blocked["kind"] == "model_empty" and "PROHIBITED_CONTENT" in blocked["ar"] and "kept thinking" not in blocked["ar"]
    empty = status.explain_error("domain: empty response from the model")
    assert empty["kind"] == "model_empty" and "empty reply" in empty["ar"] and "kept thinking" not in empty["ar"]


# ---- which key and model a waiting request went to ---------------------------------------------------------------------
LOG_WAIT = """[+  50.0s] ATTEMPT SKIPPED [extract[1]] model=gemini-4-hydrogen: already known daily-exhausted this run (no call made)
[+  51.3s] ATTEMPT [extract[1]] model=key3:gemini-4-hydrogen call_number_in_process=2 at 2026-12-12T13:13:25.890
[+  51.3s] WAIT LIMIT [extract[1]] kind=extract limit=736s (ceiling 900s, 213s from the length of the recording)
"""


def test_the_wait_detail_names_the_key_the_model_and_the_limit():
    d = status._attempt_detail(LOG_WAIT)
    assert d == {"model": "gemini-4-hydrogen", "tag": "key3:", "limit_seconds": 736}
    first_key = status._attempt_detail(LOG_WAIT.replace("model=key3:", "model="))
    assert first_key["tag"] == "" and first_key["model"] == "gemini-4-hydrogen"
    assert status._attempt_detail("nothing here") == {}


def test_the_key_label_follows_the_configured_keys(monkeypatch):
    monkeypatch.setattr(keys, "configured_slots", lambda: [("A", "", "مفتاح 1"), ("B", "key3:", "مفتاح 2")])
    assert status._key_label("key3:") == "مفتاح 2" and status._key_label("") == "مفتاح 1" and status._key_label("key9:") is None


# ---- the scheduled tasks -----------------------------------------------------------------------------------------------
TASK_FILES = {"retry_pending": "task_LifeCompass_Retry_Pending.xml", "watchdog": "task_LifeCompass_Listener_Watchdog.xml",
              "resurface": "task_LifeCompass_Random_Resurface.xml", "health_check": "task_LifeCompass_Health_Check.xml"}


def _xml_text(path):
    raw = path.read_bytes()
    return raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")


def _iso_seconds(text):
    h, m, s = (int(x or 0) for x in re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", text).groups())
    return h * 3600 + m * 60 + s


def test_the_expected_periods_are_the_schedules_of_the_registered_tasks():
    assert set(heartbeat.TASKS) == set(TASK_FILES)
    for key, name in TASK_FILES.items():
        interval = re.search(r"<Interval>(PT[^<]+)</Interval>", _xml_text(ROOT / "windows_config" / "scheduled_tasks" / name)).group(1)
        assert heartbeat.TASKS[key][1] == _iso_seconds(interval), key


def test_every_scheduled_script_leaves_its_mark():
    for key, script in (("retry_pending", "retry_pending.py"), ("watchdog", "watchdog.py"), ("resurface", "send_daily.py"),
                        ("health_check", "health_check.py")):
        assert f'heartbeat.beat("{key}")' in (ROOT / "scripts" / script).read_text(encoding="utf-8"), script


def test_a_task_is_ok_late_running_or_not_seen_yet(tmp_path):
    heartbeat.beat("retry_pending", tmp_path)
    mark = heartbeat.read("retry_pending", tmp_path)
    assert mark and mark["pid"] > 0
    rows = {r["key"]: r for r in heartbeat.snapshot(mark["at"] + 30, directory=tmp_path)}
    assert rows["retry_pending"]["state"] == "ok" and rows["retry_pending"]["age_seconds"] == 30
    assert rows["watchdog"]["state"] == "never" and rows["watchdog"]["age_seconds"] is None
    late = mark["at"] + heartbeat.limit_seconds(60) + 5
    assert {r["key"]: r for r in heartbeat.snapshot(late, directory=tmp_path)}["retry_pending"]["state"] == "stale"
    busy = {r["key"]: r for r in heartbeat.snapshot(late, alive=lambda pid: True, directory=tmp_path)}
    assert busy["retry_pending"]["state"] == "running"                          # a long run holds the next start back: not late
    old = mark["at"] + heartbeat.PID_TRUST_SECONDS + 10
    assert {r["key"]: r for r in heartbeat.snapshot(old, alive=lambda pid: True, directory=tmp_path)}["retry_pending"]["state"] == "stale"


def test_a_mark_that_cannot_be_written_or_read_never_raises(tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    heartbeat.beat("retry_pending", blocker / "sub")                           # the folder cannot be made: silent
    (tmp_path / "heartbeat_watchdog.json").write_text("{not json", encoding="utf-8")
    assert heartbeat.read("watchdog", tmp_path) is None and heartbeat.read("resurface", tmp_path) is None


# ---- what the retry task gave up on ------------------------------------------------------------------------------------
def test_what_was_given_up_on_is_kept_once_per_video_and_kind_and_capped(db):
    store.record_abandoned(VID, "t", "video", 36, "503 UNAVAILABLE", "extract")
    store.record_abandoned(VID, "t", "video", 40, "503 UNAVAILABLE", "extract")
    assert [r["attempts"] for r in store.get_abandoned()] == [40]
    for n in range(30):
        store.record_abandoned(f"vid{n:08d}", "t", "deliver", 288, "telegram could not be reached")
    assert len(store.get_abandoned()) == 20
    store.set_setting("abandoned_work", "not json")
    assert store.get_abandoned() == []


def test_the_page_lists_what_was_given_up_unless_it_was_done_since(db):
    now = datetime.now()
    store.record_abandoned("vidCANCELLED", "ملغي", "video", 36, "503 UNAVAILABLE", "extract")
    store.record_abandoned("vidREDONE000", "اتعمل تاني", "video", 36, "503 UNAVAILABLE", "extract")
    store.record_abandoned("vidREQUEUED0", "رجع الطابور", "video", 36, "503 UNAVAILABLE", "extract")
    store.record_abandoned("vidSUPPL0000", "ناقص خطوات", "supplementary", 36, "supplementary: models still failing", "image matching بالمبادئ")
    store.mark_video_processed("vidREDONE000", "u", "اتعمل تاني", 3, True)
    store.mark_video_processed("vidSUPPL0000", "u", "ناقص خطوات", 3, True)       # processed, but its extra steps were never done: still shown
    store.save_pending_retry("vidREQUEUED0", "u", "رجع الطابور", "extract", "{}", "", "503 UNAVAILABLE")
    shown = {r["video_id"]: r for r in status._abandoned(now)}
    assert set(shown) == {"vidCANCELLED", "vidSUPPL0000"}
    assert shown["vidCANCELLED"]["reason"]["kind"] == "google_busy" and shown["vidSUPPL0000"]["note"] == "image matching بالمبادئ"
    rows = store.get_abandoned()
    rows[0]["at"] = (now - timedelta(days=15)).isoformat(timespec="seconds")
    store.set_setting("abandoned_work", json.dumps(rows, ensure_ascii=False))
    assert "vidCANCELLED" not in {r["video_id"] for r in status._abandoned(now)}          # older than two weeks: gone from the page


# ---- the quota, per key and per model ----------------------------------------------------------------------------------
def _quota_setup(monkeypatch, usage, flagged=None, chain=("m1", "m2")):
    monkeypatch.setattr(keys, "configured_slots", lambda: [("A", "", "مفتاح 1"), ("B", "key2:", "مفتاح 2")])
    monkeypatch.setattr(llm, "_read_usage", lambda: {"counts": usage})
    monkeypatch.setattr(llm, "_read_exhausted_until", lambda: flagged or {})
    monkeypatch.setattr(status, "_chain_models", lambda: list(chain))
    return int(tunables.get("quota", "daily_request_budget"))


def test_a_key_is_full_only_when_every_model_of_the_chain_is_full(db, monkeypatch):
    budget = _quota_setup(monkeypatch, {"m1": 0, "key2:m1": 0})
    usage = {"m1": budget, "m2": 3, "key2:m1": budget, "key2:m2": budget}
    _quota_setup(monkeypatch, usage)
    q = status._quota(time.time())
    first, second = q["keys"]
    assert first["used"] == budget and first["full"] is False and first["models"] == {"m1": budget, "m2": 3}
    assert second["full"] is True
    assert q["used"] == budget + 3 + 2 * budget and q["budget"] == budget * 2 * 2 and q["models"] == ["m1", "m2"]


def test_a_model_flagged_exhausted_by_google_counts_as_full_even_below_the_budget(db, monkeypatch):
    budget = _quota_setup(monkeypatch, {})
    until = time.time() + 3600
    _quota_setup(monkeypatch, {"m1": budget, "m2": 1}, flagged={"m2": until})
    first = status._quota(time.time())["keys"][0]
    assert first["full"] is True and first["flagged_until"] is not None and first["used"] == budget


def test_a_flag_that_has_already_expired_does_not_count(db, monkeypatch):
    _quota_setup(monkeypatch, {"m1": 1}, flagged={"m1": time.time() - 10}, chain=("m1",))
    first = status._quota(time.time())["keys"][0]
    assert first["full"] is False and first["flagged_until"] is None


def test_the_chain_is_read_from_files_only_and_never_asks_google(monkeypatch, tmp_path):
    from lifecompass import modelchain
    monkeypatch.setattr(modelchain, "_CACHE_PATH", tmp_path / "models_cache.json")
    monkeypatch.setattr(modelchain, "_list_remote", lambda: (_ for _ in ()).throw(AssertionError("the page asked Google")))
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    (tmp_path / "models_cache.json").write_text(json.dumps({"fetched_at": 0, "names": ["gemini-4-helium", "gemini-3-helium", "x"]}),
                                                encoding="utf-8")
    assert status._chain_models()[0] == "gemini-4-helium"                    # a stale cache is used as it is
    monkeypatch.setenv("GEMINI_MODELS", "pinned-a, pinned-b")
    monkeypatch.setattr(tunables, "get_words", lambda section, key: [])
    assert status._chain_models() == ["pinned-a", "pinned-b"]


# ---- the retry delay the page promises ---------------------------------------------------------------------------------
def test_the_page_promises_the_delay_retry_pending_applies():
    spec = importlib.util.spec_from_file_location("retry_pending_for_status", ROOT / "scripts" / "retry_pending.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    for attempts in (0, 1, 2, 3, 6, 40, 500):
        assert status._retry_delay("extract", attempts) == rp.retry_delay_seconds(attempts), attempts
    assert status._retry_delay("supplementary", 3) == rp.SLOW_CYCLE_SECONDS == status._retry_delay("deliver", 99)


# ---- health, the last videos, the page ---------------------------------------------------------------------------------
def test_a_video_with_no_counted_attempt_is_due_at_once_and_one_with_attempts_waits_its_delay(db):
    store.save_pending_retry(VID, "https://youtu.be/" + VID, "t", "extract", "{}", "", "503 UNAVAILABLE")
    with store._connect() as conn:
        conn.execute("UPDATE pending_retries SET last_attempt_at = ?", (datetime.now().isoformat(),))
    (v,) = status._videos(datetime.now(), None)
    assert v["next_seconds"] is None and "under 2 minutes" in v["next_ar"]          # retry_pending retries a row with 0 attempts immediately
    with store._connect() as conn:
        conn.execute("UPDATE pending_retries SET attempts = 1, stage = 'supplementary'")
    (v,) = status._videos(datetime.now(), None)
    assert 0 < v["next_seconds"] <= 300                                            # supplementary work keeps the 5-minute rhythm


def test_the_health_part_shows_the_plain_line_the_check_wrote(db):
    (db / "data" / "health_state.json").write_text(json.dumps({"issues": {"disk_low": {"text": "المساحة الفاضية قربت تخلص"}, "x": {}}}),
                                                   encoding="utf-8")
    assert status._health() == ["المساحة الفاضية قربت تخلص", "x"]


def test_the_last_videos_part_holds_only_the_latest_three(db):
    for n in range(5):
        store.mark_video_processed(f"vid{n:08d}", "u", f"فيديو {n}", 1, True, "gemini-4-hydrogen")
    assert status.tunables.get("status", "recent_show") == 3 and len(status._recent()) == 3


def test_the_last_videos_carry_the_failures_and_the_quality_warnings_of_the_run_that_made_them(db):
    store.mark_video_processed(VID, "u", "فيديو", 2, True, "gemini-4-hydrogen")
    store.mark_video_processed("vidBBBBBBBB", "u", "فاشل", 0, False, "")
    _raw_log(db, "100000", ["[+   3.0s]   ! Extract item 3 was left out: not a literal quote"], finish="ok (added 2, skipped 0)")
    recent = {r["video_id"]: r for r in status._recent()}
    assert recent[VID]["warnings"] == ["Extract item 3 was left out: not a literal quote"] and recent[VID]["model"] == "gemini-4-hydrogen"
    assert recent["vidBBBBBBBB"]["ok"] is False and recent["vidBBBBBBBB"]["principles"] == 0 and recent["vidBBBBBBBB"]["warnings"] == []
    _raw_log(db, "110000", [], finish="ok (added 2, skipped 0)")                  # reprocessed later, no warning now
    status._RUN_CACHE.clear()
    assert {r["video_id"]: r for r in status._recent()}[VID]["warnings"] == []
    _raw_log(db, "120000", ["[+   3.0s]   ! another warning"], finish="ok (supplementary steps done)")   # an extra-steps run never replaces them
    status._RUN_CACHE.clear()
    assert {r["video_id"]: r for r in status._recent()}[VID]["warnings"] == []


# ---- a retry works under the row of the last failure (found on the screenshot of 2026-12-12 22:06) ------------------------
def _queued_row(stage="extract", attempts=1, error="extract[1]: all models failed: finish_reason=MAX_TOKENS (0 characters received) [thoughts_token_count=65536]"):
    store.save_pending_retry(VID, "https://youtu.be/" + VID, "t", stage, "{}", "", error)
    with store._connect() as conn:
        conn.execute("UPDATE pending_retries SET attempts = ?, last_attempt_at = ?", (attempts, (datetime.now() - timedelta(minutes=3)).isoformat()))


def test_a_retry_that_is_working_shows_as_running_even_though_its_row_still_holds_the_last_failure(db):
    _queued_row()
    now = datetime.now()
    _raw_log(db, now.strftime("%H%M%S"), LOG_WAIT.strip().splitlines(), day=now.strftime("%Y%m%d"))        # open: no "run finished" line
    (v,) = status._videos(now, None)
    assert v["state"] == "running" and v["waiting_for_model"] is True
    assert v["wait_model"] == "gemini-4-hydrogen" and v["wait_limit_seconds"] == 736 and v["reason"]["kind"] == "model_empty"   # the last failure stays as context
    assert v["next_ar"] == ""                                                                                 # no "next attempt" promise while one is going


def test_a_run_that_has_just_finished_is_history_not_a_running_video(db):
    _queued_row()
    now = datetime.now()
    _raw_log(db, now.strftime("%H%M%S"), LOG_WAIT.strip().splitlines(), finish="queued for retry (extract)", day=now.strftime("%Y%m%d"))
    (v,) = status._videos(now, None)
    assert v["state"] == "waiting" and v["waiting_for_model"] is False and v["wait_model"] is None


def test_an_image_matching_request_is_the_match_step_not_the_domain_step_before_it(db):
    _queued_row()
    llm._TIMINGS_PATH.write_text(json.dumps({"kinds": {"match_principles_to_images": {"max": 150.7, "n": 16}}}), encoding="utf-8")
    now = datetime.now()
    lines = ["[+   1.0s] MODEL CALL [domain] ok",
             "[+   9.0s] ATTEMPT [match_principles_to_images] model=key5:gemini-4-hydrogen call_number_in_process=3 at 2026-12-12T22:05:24.077",
             "[+   9.0s] WAIT LIMIT [match_principles_to_images] kind=match_principles_to_images limit=301s (ceiling 900s)"]
    _raw_log(db, now.strftime("%H%M%S"), lines, day=now.strftime("%Y%m%d"))
    live = status._live_stage(VID, time.time())
    assert live["stage"] == "match" and live["waiting"]["stage"] == "match" and live["attempt"]["limit_seconds"] == 301
    (v,) = status._videos(now, None)
    assert v["wait_longest_seconds"] == 150.7
    assert [s["state"] for s in v["steps"]] == ["done", "done", "done", "current", "todo", "todo"]


def test_the_page_explains_the_failure_before_a_retry_and_collapses_the_technical_text():
    for needle in ("The previous attempt stopped because", "OPEN_RAW", "times in a row", "(!cur||cur===v.stage)"):
        assert needle in status.PAGE_HTML, needle


# ---- the second round of the review (dark theme, waiting bar, quieter history, shorter recent list) ----------------------
def test_the_slowest_success_of_a_step_is_read_from_the_recorded_call_times(db):
    llm._TIMINGS_PATH.write_text(json.dumps({"kinds": {"extract": {"max": 368.2, "n": 27}, "match_principles_to_images": {"max": 150.7, "n": 16}}}),
                                 encoding="utf-8")
    assert status._longest_seen("extract") == 368.2 and status._longest_seen("match") == 150.7
    assert status._longest_seen("deliver") is None and status._longest_seen(None) is None and status._longest_seen("listen") is None
    llm._TIMINGS_PATH.write_text("not json", encoding="utf-8")
    assert status._longest_seen("extract") is None                              # an unreadable record is "no data", never an error


def test_the_page_declares_that_it_handles_the_dark_theme_itself():
    assert '<meta name="color-scheme" content="light dark">' in status.PAGE_HTML and "html{color-scheme:light dark}" in status.PAGE_HTML


def test_the_page_has_the_waiting_bar_the_history_and_the_whole_recent_list():
    # 2026-12-15: the page is a live mirror, nothing normal is folded away: the history shows even with no run yet, the recent list is whole
    html = status.PAGE_HTML
    for needle in ("function waitBox", "wait_longest_seconds", "function nextBox"):
        assert needle in html, needle
    for gone in ("real.length<2", "const SHOWN=4", "RECENT_OPEN"):
        assert gone not in html, gone
    assert "محاولات محسوبة" not in html                                         # the confusing "counted attempts" wording is gone


# ---- the page must show what is happening now: runs of every kind, dead runs, background work, a frozen page --------------
import os

from lifecompass import pipeline


def _plain_log(db, hhmmss, lines, finish=None, age_seconds=0, day=None):
    """A run log like the one of the extra steps: no 'video_id=' line, the video is named only by the url line."""
    day = day or datetime.now().strftime("%Y%m%d")
    head = ["=== run started now ===", f"url=https://www.youtube.com/watch?v={VID}"]
    tail = [f"=== run finished: {finish} (total 5.0s) ==="] if finish else []
    path = db / "logs" / f"{day}_{hhmmss}.log"
    path.write_text("\n".join(head + lines + tail) + "\n", encoding="utf-8")
    if age_seconds:
        stamp = time.time() - age_seconds
        os.utime(path, (stamp, stamp))
    return path


DOMAIN_WAIT = ["[+   0.2s] MODEL CALL [domain[1]] kind=json at 2026-12-12T22:18:22.658",
               "[+   0.2s] ATTEMPT [domain[1]] model=key5:gemini-4-hydrogen call_number_in_process=1 at 2026-12-12T22:18:22.700",
               "[+   0.2s] WAIT LIMIT [domain[1]] kind=domain limit=301s (ceiling 900s)"]


def test_a_run_of_the_extra_steps_is_seen_even_though_its_log_has_no_video_id_line(db):
    _queued_row(stage="supplementary")
    _plain_log(db, "221822", DOMAIN_WAIT)
    (v,) = status._videos(datetime.now(), None)
    assert v["state"] == "running" and v["waiting_for_model"] is True and v["wait_model"] == "gemini-4-hydrogen"
    assert v["stage"] == "supplementary" and v["wait_limit_seconds"] == 301


def test_an_open_log_of_a_dead_run_is_not_a_running_video(db, monkeypatch):
    _queued_row()
    _plain_log(db, "221800", DOMAIN_WAIT, age_seconds=600)                # open, but nothing was written for ten minutes
    monkeypatch.setattr(pipeline, "_pid_alive", lambda pid: False)
    (v,) = status._videos(datetime.now(), None)
    assert v["state"] == "waiting" and v["waiting_for_model"] is False


def test_a_quiet_open_log_counts_when_the_process_that_writes_it_is_alive(db, monkeypatch):
    _queued_row()
    _plain_log(db, "221800", DOMAIN_WAIT, age_seconds=600)                # a request that waits for Google writes nothing for minutes
    heartbeat.beat("retry_pending")
    monkeypatch.setattr(pipeline, "_pid_alive", lambda pid: True)
    (v,) = status._videos(datetime.now(), None)
    assert v["state"] == "running" and v["waiting_for_model"] is True


def test_a_run_of_this_very_process_counts_whatever_its_log_looks_like(db, monkeypatch):
    _queued_row()
    _plain_log(db, "221800", DOMAIN_WAIT, age_seconds=600)
    monkeypatch.setattr(pipeline, "_pid_alive", lambda pid: False)
    monkeypatch.setitem(pipeline._ACTIVE_RUNS, VID, time.time())
    (v,) = status._videos(datetime.now(), None)
    assert v["state"] == "running"


def test_run_stages_registers_the_video_while_it_works_and_always_removes_it(db, monkeypatch):
    seen = []

    def fake(video_id, *a, **k):
        seen.append(video_id in pipeline._ACTIVE_RUNS)
        if len(seen) == 2:
            raise RuntimeError("boom")
        return "done"

    monkeypatch.setattr(pipeline, "_run_stages", fake)
    assert pipeline.run_stages(VID, "t", "https://youtu.be/" + VID, lambda *a: None) == "done"
    with pytest.raises(RuntimeError):
        pipeline.run_stages(VID, "t", "https://youtu.be/" + VID, lambda *a: None)
    assert seen == [True, True] and VID not in pipeline._ACTIVE_RUNS


def test_work_that_no_queue_row_explains_is_shown_as_background_work(db, monkeypatch):
    now = time.time()
    monkeypatch.setattr(pipeline, "_pid_alive", lambda pid: False)
    path = db / "logs" / f"{datetime.now().strftime('%Y%m%d')}_221800.log"
    path.write_text("=== run started now ===\nurl=domain stage refresh\n[+ 1.0s] MODEL CALL [domain[1]] kind=json\n", encoding="utf-8")
    got = status._background(now, set())
    assert got and got["label"] == "refreshing domain classification of old videos"
    assert status._background(now, {"zzzzzzzzzzz"}) is not None                # an id that is not in the log does not hide it
    path.write_text(path.read_text(encoding="utf-8") + "=== run finished: ok (x) (total 1.0s) ===\n", encoding="utf-8")
    assert status._background(now, set()) is None                               # finished: history
    path.write_text("=== run started now ===\nurl=domain stage refresh\n", encoding="utf-8")
    stamp = now - 600
    os.utime(path, (stamp, stamp))
    assert status._background(now, set()) is None                               # open but dead: nothing writes it and no process is alive
    _plain_log(db, "221900", ["[+ 1.0s] x"])                                    # a log that names a queued video is that video's, not background
    assert status._background(time.time(), {VID}) is None


def test_the_page_notices_that_it_stopped_updating(db):
    html = status.PAGE_HTML
    for needle in ("visibilitychange", "AbortController", "main.old", "the page is not updating", "LAST_OK", "INFLIGHT"):
        assert needle in html, needle
    assert "background" in status.collect()


def test_the_page_has_its_new_blocks_and_the_health_line_no_longer_replaces_the_banner(db):
    html = status.PAGE_HTML
    for needle in ('id="health"', 'id="warns"', 'id="tasks"', 'id="abandoned"', "waitDetail", "k.full"):
        assert needle in html, needle
    assert 'b.textContent="تنبيه صحة' not in html
    answer = status.collect()
    assert "tasks" in answer and "abandoned" in answer
    assert not [e for e in answer["errors"] if e.startswith(("tasks", "abandoned", "quota", "recent", "health"))], answer["errors"]
    assert len(answer["tasks"]) == len(heartbeat.TASKS)
