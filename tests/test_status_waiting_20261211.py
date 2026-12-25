"""The status page tells a model request that was SENT and has no answer yet ("waiting for Google") from a video that is really being
processed (design decision 2026-12-11: a run showed "running" for two minutes and then turned into 503). The log lines below are copied from a
real run log (logs/20261211_223724.log). No model is called."""
import os
import time
from datetime import datetime

import pytest

from lifecompass import llm, status, store

RUN_HEAD = "=== run started {start} ===\n"
LINES = {
    "start": "[+   5.8s] ATTEMPT [listen] model=key4:gemini-4-hydrogen call_number_in_process=1 at 2026-12-11T22:37:30.110\n",
    "skipped": "[+   5.7s] ATTEMPT SKIPPED [listen] model=gemini-4-hydrogen: already known daily-exhausted this run (no call made)\n",
    "failed": "[+ 126.2s] ATTEMPT FAILED [listen] model=key4:gemini-4-hydrogen: ServerError: 503 UNAVAILABLE.\n",
    "ok": "[+  90.0s] ATTEMPT OK [listen] model=key4:gemini-4-hydrogen took=84.2s\n",
    "refunded": "[+  30.0s] ATTEMPT NOT COUNTED [listen] model=key4:gemini-4-hydrogen: no answer from Google (network), refunded\n",
    "call": "[+   5.3s] MODEL CALL [listen] kind=audio at 2026-12-11T22:37:29.569\n",
}


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(status, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(llm, "quota_blocked_until", lambda: None)
    (tmp_path / "logs").mkdir()
    (tmp_path / "data").mkdir()
    return tmp_path


def _head():
    return RUN_HEAD.format(start=datetime.now().isoformat())


def test_a_sent_request_with_no_answer_is_waiting_for_google():
    text = _head() + LINES["call"] + LINES["skipped"] + LINES["start"]
    w = status._waiting_for_model(text, time.time() + 40)
    assert w["stage"] == "listen" and 30 <= w["seconds"] <= 60


@pytest.mark.parametrize("end", ["failed", "ok", "refunded"])
def test_an_answered_refused_or_refunded_request_is_not_waiting(end):
    assert status._waiting_for_model(_head() + LINES["start"] + LINES[end], time.time()) is None


def test_a_skipped_attempt_made_no_call_so_it_is_not_waiting():
    assert status._waiting_for_model(_head() + LINES["call"] + LINES["skipped"], time.time()) is None
    assert status._waiting_for_model("", time.time()) is None


def test_a_new_request_after_a_failed_one_is_waiting_again():
    text = _head() + LINES["start"] + LINES["failed"] + LINES["start"].replace("key4", "key5")
    assert status._waiting_for_model(text, time.time()) is not None


def test_the_page_answer_marks_a_running_video_that_waits_for_google(db):
    store.mark_run_started("vidWWWWWWWW", "u", "t", "listen", os.getpid())
    (db / "logs" / "20261211_100000.log").write_text(
        _head() + "RUN STAGES start: video_id=vidWWWWWWWW title='x'\n" + LINES["call"] + LINES["start"], encoding="utf-8")
    (v,) = status.collect()["videos"]
    assert v["state"] == "running" and v["waiting_for_model"] is True and v["waiting_seconds"] is not None
    assert [s["state"] for s in v["steps"]][:2] == ["current", "todo"]


def test_a_running_video_with_no_pending_request_is_not_marked_waiting(db):
    store.mark_run_started("vidXXXXXXXX", "u", "t", "listen", os.getpid())
    (db / "logs" / "20261211_100000.log").write_text(
        _head() + "RUN STAGES start: video_id=vidXXXXXXXX title='x'\n" + LINES["call"] + LINES["start"] + LINES["ok"], encoding="utf-8")
    (v,) = status.collect()["videos"]
    assert v["state"] == "running" and v["waiting_for_model"] is False


def test_the_stage_comes_from_the_real_log_format(db):
    store.mark_run_started("vidYYYYYYYY", "u", "t", "listen", os.getpid())
    (db / "logs" / "20261211_100000.log").write_text(
        _head() + "RUN STAGES start: video_id=vidYYYYYYYY title='x'\n" + "[+   1.0s] MODEL CALL [extract] kind=json at x\n", encoding="utf-8")
    (v,) = status.collect()["videos"]
    assert [s["state"] for s in v["steps"]][:3] == ["done", "current", "todo"]


def test_the_503_reason_says_nothing_was_processed():
    ar = status.explain_error("503 UNAVAILABLE")["ar"]
    assert ar.startswith("Google is busy") and "nothing was processed" in ar
