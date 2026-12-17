import time
from datetime import datetime

import pytest

from lifecompass import llm, pipeline, store


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    yield


def test_blocked_until_is_set_only_when_every_key_is_out_of_quota(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_BACKUP", "x")
    llm._mark_gemini_exhausted_on_disk("m")                       # main key only
    llm._note_all_blocked(["m"])
    assert llm.quota_blocked_until() is None                      # the backup key could still be tried
    llm._mark_gemini_exhausted_on_disk("backup:m")
    llm._note_all_blocked(["m"])
    assert llm.quota_blocked_until() > time.time()                # both blocked
    monkeypatch.delenv("GEMINI_API_KEY_BACKUP")
    llm._note_all_blocked(["m", "other"])
    assert llm.quota_blocked_until() is None                      # "other" was never flagged


def test_without_a_backup_key_the_main_key_alone_decides(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY_BACKUP", raising=False)
    llm._mark_gemini_exhausted_on_disk("m")
    llm._note_all_blocked(["m"])
    assert llm.quota_blocked_until() > time.time()


def test_the_user_is_told_once_per_quota_day_and_a_failed_send_is_tried_again(db, monkeypatch):
    sent, outcome = [], {"ok": False}
    monkeypatch.setattr(pipeline, "send_message", lambda text, log=print: (sent.append(text), outcome["ok"])[1])
    until = datetime(2026, 12, 10, 10, 2).timestamp()
    pipeline._tell_quota_wait("v1", "عنوان", "Extract principles (extract)", until, print)
    pipeline._tell_quota_wait("v1", "عنوان", "Extract principles (extract)", until, print)
    assert len(sent) == 2                                         # the first send failed, so the second call tried again
    outcome["ok"] = True
    pipeline._tell_quota_wait("v1", "عنوان", "Extract principles (extract)", until, print)
    pipeline._tell_quota_wait("v1", "عنوان", "Extract principles (extract)", until, print)
    assert len(sent) == 3                                         # told, then not again the same quota day
    assert "10:02" in sent[-1] and "all keys" in sent[-1] and "automatically" in sent[-1] and "عنوان" in sent[-1]
    pipeline._tell_quota_wait("v1", "عنوان", "Extract principles (extract)", until + 86400, print)
    assert len(sent) == 4                                         # the next quota day is a new notice


def test_the_retry_task_skips_a_video_that_waits_for_the_reset_only_after_the_user_was_told(db):
    until = time.time() + 3600
    llm._mark_gemini_exhausted_on_disk("m")
    store.set_setting("retry_blocked_until:v1", str(until))
    assert pipeline.quota_wait_active("v1") is False             # not told yet: the next run must still try to tell
    store.set_setting("quota_notice:v1", datetime.fromtimestamp(until).strftime("%Y-%m-%d"))
    assert pipeline.quota_wait_active("v1") is True
    llm._GEMINI_STATE_PATH.unlink()                              # the flags were cleared by hand: stop waiting at once
    assert pipeline.quota_wait_active("v1") is False
    llm._mark_gemini_exhausted_on_disk("m")
    store.set_setting("retry_blocked_until:v1", str(time.time() - 1))
    assert pipeline.quota_wait_active("v1") is False             # the reset has passed
