"""Status page v2 (2026-12-11): the attempt history read from the run logs, the YouTube-sign-in reason, the flow's order, and that the
page still answers when the history cannot be read. No model is called, nothing outside tmp_path is touched."""
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from lifecompass import llm, status, store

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


def _log(db, hhmmss, vid=VID, finish=None, err=None, total="5.0", day="20261211"):
    """One run log shaped like the real ones: header, the video's id, an optional failure line, an optional 'run finished' line."""
    lines = [f"=== run started 2026-12-11T{hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:]} ===",
             f"url=https://www.youtube.com/watch?v={vid}&t=5s",
             f"[+   0.2s] RUN STAGES start: video_id={vid} title='t' url=u start_stage='listen'"]
    if err:
        lines.append(f"[+   1.0s] x {err}")
    if finish is not None:
        lines.append(f"=== run finished: {finish} (total {total}s) ===")
    path = db / "logs" / f"{day}_{hhmmss}.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _at(hhmmss):
    return datetime(2026, 12, 11, int(hhmmss[:2]), int(hhmmss[2:4]), int(hhmmss[4:])).timestamp()


BUSY = "listen failed on gemini-4-hydrogen: 503 UNAVAILABLE. This model is currently experiencing high demand"
THINK = "listen: all models failed: finish_reason=MAX_TOKENS (0 characters received) [thoughts_token_count=65537]"
COOKIES = "audio: could not read video duration: ERROR: [youtube] x: Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies for the authentication."
DNS = "audio: could not read video duration: Unable to download API page: Failed to resolve 'www.youtube.com' ([Errno 11001] getaddrinfo failed)"
RETRY = "queued for retry (listen)"


# ---- the reason --------------------------------------------------------------------------------------------------------
def test_youtube_asking_for_a_sign_in_is_its_own_reason_and_a_dns_failure_stays_a_network_one():
    e = status.explain_error(COOKIES)
    assert e["kind"] == "youtube" and "Nothing reached Google" in e["ar"] and "do not know" not in e["ar"]
    assert status.explain_error(DNS)["kind"] == "network"
    assert status.explain_error("503 UNAVAILABLE")["kind"] == "google_busy"          # the old rules keep their order and meaning


# ---- the attempt history ---------------------------------------------------------------------------------------------
def test_each_run_is_sorted_into_its_kind_oldest_first(db):
    _log(db, "100000", finish=RETRY, err=BUSY)
    _log(db, "100200", finish=RETRY, err=THINK)
    _log(db, "100400", finish=RETRY, err=COOKIES)
    _log(db, "100600", finish=RETRY, err=DNS)
    _log(db, "100800", finish="ok (added 3, skipped 0)")
    _log(db, "101000", finish="supplementary retry: still pending {'match': True}")
    h = status._history(VID, _at("101100"))
    assert [r["kind"] for r in h["runs"]] == ["busy", "thinking", "youtube", "net", "ok", "partial"]
    assert h["counts"] == {"busy": 1, "thinking": 1, "youtube": 1, "net": 1, "ok": 1, "partial": 1}
    assert h["runs"][0]["ar"] == status.RUN_KINDS["busy"] and h["runs"][0]["seconds"] == 5
    assert h["last_run_kind"] == "partial" and h["last_run_seconds"] == 60


def test_a_long_stretch_with_no_run_is_one_gap_between_two_runs(db):
    _log(db, "100000", finish=RETRY, err=BUSY)
    _log(db, "100200", finish=RETRY, err=BUSY)
    _log(db, "130000", finish=RETRY, err=BUSY)
    runs = status._history(VID, _at("130500"))["runs"]
    assert [r["kind"] for r in runs] == ["busy", "busy", "gap", "busy"]
    assert runs[2]["minutes"] == 177                      # from the end of the 10:02 run (10:02:05) to 13:00:00
    quick = status._history(VID, _at("130500"), since_ts=_at("125000"))["runs"]
    assert [r["kind"] for r in quick] == ["busy"]


def test_a_normal_retry_spacing_is_not_a_gap(db):
    for t in ("100000", "100200", "100500", "101200"):                      # up to 7 minutes apart: long model calls, not sleep
        _log(db, t, finish=RETRY, err=BUSY)
    assert "gap" not in [r["kind"] for r in status._history(VID, _at("101300"))["runs"]]


def test_other_videos_and_the_time_before_the_video_was_queued_are_left_out(db):
    _log(db, "100000", vid="vidZZZZZZZZ", finish=RETRY, err=BUSY)
    _log(db, "100200", finish=RETRY, err=BUSY)                             # before the queue
    _log(db, "100400", finish=RETRY, err=THINK)
    runs = status._history(VID, _at("101000"), since_ts=_at("100730"))["runs"]
    assert [r["at"][11:] for r in runs] == ["10:04:00"]                    # the 10:02 run is older than the stay (minus the 5 minutes of slack)
    assert [r["kind"] for r in status._history(VID, _at("101000"))["runs"]] == ["busy", "thinking"]


def test_a_log_still_being_written_is_running_and_a_stale_unfinished_one_is_not(db):
    live = _log(db, "100000", err=BUSY)                                    # no "run finished" line
    stale = _log(db, "095500", err=BUSY)
    os.utime(stale, (time.time() - 7200, time.time() - 7200))
    h = status._history(VID, time.time())
    assert [r["kind"] for r in h["runs"]] == ["busy", "running"] and live.exists()      # the stale one keeps its own kind (busy)


def test_a_finished_log_is_read_once_not_every_poll(db, monkeypatch):
    _log(db, "100000", finish=RETRY, err=BUSY)
    reads = []
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (reads.append(self.name), real(self, *a, **k))[1])
    for _ in range(3):
        status._history(VID, _at("101000"))
    assert reads.count("20261211_100000.log") == 2          # once for the run summary (status._run_info) and once for the attempts (status_events), then cached


def test_the_history_never_raises(db, monkeypatch):
    monkeypatch.setattr(status, "LOGS_DIR", db / "no-such-folder")
    assert status._history(VID, time.time())["runs"] == []
    monkeypatch.setattr(status, "LOGS_DIR", db / "logs")
    _log(db, "100000", finish=RETRY, err=BUSY)

    def boom(path):
        raise RuntimeError("no way")
    monkeypatch.setattr(status, "_run_info", boom)
    h = status._history(VID, time.time())
    assert h["runs"] == [] and h["last_run_seconds"] is None


def test_a_queued_video_carries_its_history_and_a_countdown(db):
    store.save_pending_retry(VID, "https://youtu.be/" + VID, "عنوان", "listen", "{}", "", "503 UNAVAILABLE high demand")
    queued = datetime.now() - timedelta(hours=1)
    with store._connect() as conn:
        conn.execute("UPDATE pending_retries SET created_at = ?, last_attempt_at = ?, attempts = 1", (queued.isoformat(), datetime.now().isoformat()))
    ran = datetime.now() - timedelta(minutes=10)
    _log(db, ran.strftime("%H%M%S"), finish=RETRY, err=BUSY, day=ran.strftime("%Y%m%d"))
    answer = status.collect()
    (v,) = answer["videos"]
    assert answer["errors"] == []
    assert [r["kind"] for r in v["history"]["runs"]] == ["busy"] and v["history"]["last_run_kind"] == "busy"
    assert v["next_seconds"] is not None and 0 <= v["next_seconds"] <= 60            # a retry just happened: the next one is close
    assert "history" in json.dumps(answer, ensure_ascii=False)


# ---- the page --------------------------------------------------------------------------------------------------------
def test_the_flow_in_the_page_is_the_six_steps_in_the_pipelines_order():
    flow = json.loads(re.search(r"const FLOW=(\[.*?\]);", status.PAGE_HTML).group(1))
    assert [k for group in flow for k in group] == ["listen", "extract", "domain", "match", "caption", "deliver"] == status._STEP_KEYS
    assert flow[2] == ["domain", "match", "caption"]                          # the three independent ones are one branch


def test_every_kind_the_server_can_send_has_a_word_in_the_page():
    # the page says a failure in words (the history counts line); colour no longer tells one kind from another (docs/status_visual_standard_20261213.md)
    for kind in {"ok", "other", "running", "none"} | set(status._ATTEMPT_OF_KIND.values()):          # the kinds of the attempt strip
        assert f'{kind}:"' in status.PAGE_HTML, kind
    assert 'id="recentbox"' in status.PAGE_HTML and "function flow(" in status.PAGE_HTML and "function history(" in status.PAGE_HTML
