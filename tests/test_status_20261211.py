"""The live status page (status.py, served by the listener at /status and /status.json): what it says about the queue, the plain-Arabic
reasons, that it never raises, and that the listener answers only this computer's own browser. No model is called."""
import http.client
import json
import os
import threading
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer

import pytest

from lifecompass import listener, llm, status, store


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(status, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(llm, "quota_blocked_until", lambda: None)        # other tests leave a quota wait in the process; this one has none
    (tmp_path / "logs").mkdir()
    (tmp_path / "data").mkdir()
    return tmp_path


def test_the_reasons_are_put_into_plain_arabic():
    kinds = {
        "503 UNAVAILABLE. This model is currently experiencing high demand": "google_busy",
        "429 RESOURCE_EXHAUSTED daily quota": "quota",
        "stopped with MAX_TOKENS and no text": "model_empty",
        "the request timed out": "timeout",
        "getaddrinfo failed": "network",
        "Telegram did not take the album": "telegram",
        "something nobody has seen": "other",
        store.RUNNING: "running",
        "": "other",
    }
    for text, kind in kinds.items():
        assert status.explain_error(text)["kind"] == kind, text
    assert status.explain_error("503 UNAVAILABLE")["ar"].startswith("Google is busy")
    assert len(status.explain_error("x" * 5000)["raw"]) <= 300                       # the raw text is cut short


def test_an_empty_queue_says_so(db):
    answer = status.collect()
    assert answer["videos"] == [] and answer["recent"] == [] and answer["errors"] == []


def test_a_video_waiting_on_googles_503_shows_the_stage_the_reason_and_the_next_try(db):
    store.save_pending_retry("vidAAAAAAAA", "https://youtu.be/vidAAAAAAAA", "عنوان", "extract", "{}", "", "503 UNAVAILABLE high demand")
    (v,) = status.collect()["videos"]
    assert v["state"] == "waiting" and v["stage"] == "extract" and v["attempts"] == 0
    assert v["reason"]["kind"] == "google_busy" and "Next attempt" in v["next_ar"]
    assert [s["state"] for s in v["steps"]] == ["done", "current", "todo", "todo", "todo", "todo"]


def test_a_live_run_is_running_and_a_dead_old_one_is_interrupted(db, monkeypatch):
    store.mark_run_started("vidBBBBBBBB", "u", "t", "listen", os.getpid())
    (v,) = status.collect()["videos"]
    assert v["state"] == "running" and v["next_ar"] == "" and v["steps"][0]["state"] == "current"
    old = (datetime.now() - timedelta(hours=3)).isoformat()
    with store._connect() as conn:
        conn.execute("UPDATE pending_retries SET last_attempt_at = ?, created_at = ?, items_json = ?", (old, old, json.dumps({"pid": 4})))
    monkeypatch.setattr("lifecompass.pipeline._pid_alive", lambda pid: False)
    (v,) = status.collect()["videos"]
    assert v["state"] == "interrupted" and "interrupted" in v["reason"]["ar"]


def test_the_step_a_running_video_is_at_comes_from_its_run_log(db):
    store.mark_run_started("vidCCCCCCCC", "u", "t", "listen", os.getpid())
    (db / "logs" / "20261211_100000.log").write_text(
        "RUN STAGES start: video_id=vidCCCCCCCC title='x'\nMODEL CALL [listen[1/5]] kind=audio\nMODEL CALL [extract[1]] kind=json\n", encoding="utf-8")
    (v,) = status.collect()["videos"]
    assert [s["state"] for s in v["steps"]][:3] == ["done", "current", "todo"] and v["live_log_seconds"] is not None


def test_the_after_publish_row_marks_only_what_is_still_pending(db):
    store.save_pending_retry("vidDDDDDDDD", "u", "t", "supplementary", json.dumps({"domain": True, "match": False, "captions": []}), "", "503 UNAVAILABLE")
    (v,) = status.collect()["videos"]
    assert {s["key"]: s["state"] for s in v["steps"]} == {"listen": "done", "extract": "done", "domain": "current", "match": "done",
                                                          "caption": "done", "deliver": "done"}


def test_a_part_that_cannot_be_read_becomes_an_error_line_not_a_broken_page(db, monkeypatch):
    def broken():
        raise RuntimeError("no way")
    monkeypatch.setattr(status, "_recent", broken)
    answer = status.collect()
    assert any(e.startswith("recent: RuntimeError") for e in answer["errors"]) and "videos" in answer


def test_the_answer_never_carries_a_key_or_a_token(db, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSECRETSECRETSECRETSECRETSECRET1234")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:TOKENTOKENTOKEN")
    text = json.dumps(status.collect(), ensure_ascii=False)
    assert "SECRET" not in text and "TOKENTOKEN" not in text


# ---- the listener serves it only to this computer's own browser ----------------------------------------------------
@pytest.fixture
def server(db):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), listener.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _get(port, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path, headers=headers or {})
    r = conn.getresponse()
    return r.status, r.getheader("Content-Type"), r.read().decode("utf-8")


def test_the_page_and_its_json_are_served_to_the_own_browser(server):
    code, ctype, body = _get(server, "/status")
    assert code == 200 and ctype.startswith("text/html") and "Pipeline status" in body
    code, ctype, body = _get(server, "/status.json", {"Referer": f"http://127.0.0.1:{server}/status"})
    assert code == 200 and ctype.startswith("application/json") and "videos" in json.loads(body)


def test_another_site_or_a_foreign_host_is_refused(server):
    assert _get(server, "/status.json", {"Origin": "https://evil.example"})[0] == 403
    assert _get(server, "/status.json", {"Referer": "https://evil.example/x"})[0] == 403
    assert _get(server, "/status.json", {"Host": "evil.example"})[0] == 403
    assert _get(server, "/status.json", {"Sec-Fetch-Site": "cross-site"})[0] == 403
    assert _get(server, "/other")[0] == 404                                            # the old behaviour is untouched

def test_the_keys_are_counted_in_order_not_by_the_number_in_their_env_name(db, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "a")
    for n in range(3, 12):                                    # the user's setup: the first key and _3 .. _11 (slot 2, the backup, is retired)
        monkeypatch.setenv(f"GEMINI_API_KEY_{n}", "x")
    labels = [k["label"] for k in status.collect()["quota"]["keys"]]
    assert labels == ["Key 1 (main)"] + [f"Key {n}" for n in range(2, 11)] and len(labels) == 10

def test_the_ran_out_of_thinking_reason_gives_the_numbers_in_plain_words():
    e = status.explain_error("listen: all models failed: the reply was cut short, finish_reason=MAX_TOKENS (0 characters received) "
                             "[finish_reason=MAX_TOKENS, prompt_token_count=37658, thoughts_token_count=65537]")
    assert e["kind"] == "model_empty" and "65,537" in e["ar"] and "65,536" in e["ar"] and "nothing came out" in e["ar"]
