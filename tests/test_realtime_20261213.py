"""Real-time truth of the status page (2026-12-13): the run writes its own state, the page reads it and is PUSHED every change.

  * runstate: a run records its process, its step and the model request it waits for, and removes its record when it ends
  * the model layer records the request it sends and clears it however the request ends
  * the page reads the record: a live process = running and exactly where it waits; a dead process = cut off, known at once
  * the change fingerprint, the shared answer and the stream's push rules
  * /status/stream end to end on a real server: the page data at once, a change within a moment
"""
import http.client
import json
import os
import threading
import time
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer

import pytest

from lifecompass import heartbeat, listener, llm, pipeline, runstate, status, store

VID = "vidAAAAAAAA"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(status, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(llm, "quota_blocked_until", lambda: None)
    monkeypatch.setitem(status._CACHE, "data", None)
    status._RUN_CACHE.clear()
    (tmp_path / "logs").mkdir()
    (tmp_path / "data").mkdir()
    return tmp_path


def _queued_row(stage="extract", attempts=1):
    store.save_pending_retry(VID, "https://youtu.be/" + VID, "t", stage, "{}", "", "extract[1]: all models failed: finish_reason=MAX_TOKENS")
    with store._connect() as conn:
        conn.execute("UPDATE pending_retries SET attempts = ?, last_attempt_at = ?", (attempts, (datetime.now() - timedelta(minutes=3)).isoformat()))


# ---- runstate ----------------------------------------------------------------------------------------------------------
def test_a_run_records_its_step_and_request_and_removes_its_record_when_it_ends():
    runstate.begin("vidX", "video", video_id="vidX", title="t", step="extract")
    rec = runstate.read("vidX")
    assert rec["pid"] == os.getpid() and rec["step"] == "extract" and rec["call"] is None and rec["kind"] == "video"
    runstate.call_start("match_principles_to_images", "gemini-4-hydrogen", "key3:", 301)
    rec = runstate.read("vidX")
    assert rec["step"] == "match" and rec["call"]["model"] == "gemini-4-hydrogen" and rec["call"]["tag"] == "key3:"
    assert rec["call"]["limit_seconds"] == 301 and rec["call"]["started_at"] <= time.time()
    runstate.call_end()
    assert runstate.read("vidX")["call"] is None
    runstate.end()
    assert runstate.read("vidX") is None


def test_the_step_names_of_the_model_layer_are_the_pages_step_names():
    assert runstate.step_of("extract[1]") == "extract" and runstate.step_of("listen") == "listen"
    assert runstate.step_of("match_principles_to_images") == "match" and runstate.step_of("caption_standalone_image") == "caption"
    assert runstate.step_of("") == ""


def test_runs_nest_and_the_inner_one_ending_leaves_the_outer_one_recorded():
    runstate.begin("outer", "video", step="extract")
    runstate.begin("inner", "supplementary", step="supplementary")
    runstate.call_start("domain[1]", "m", "", 5)
    assert runstate.read("inner")["call"] and runstate.read("outer")["call"] is None      # the request belongs to the innermost run
    runstate.end()
    assert runstate.read("inner") is None and runstate.read("outer") is not None
    runstate.call_start("extract[1]", "m", "", 5)
    assert runstate.read("outer")["call"]["context"] == "extract[1]"
    runstate.end()
    assert runstate.read("outer") is None


def test_two_threads_keep_two_separate_records():
    ready, done = threading.Event(), threading.Event()

    def other():
        runstate.begin("t-other", "video", step="listen")
        runstate.call_start("listen", "model-other", "", 9)
        ready.set()
        done.wait(5)
        runstate.end()

    th = threading.Thread(target=other)
    th.start()
    ready.wait(5)
    runstate.begin("t-main", "video", step="extract")
    runstate.call_start("extract[1]", "model-main", "", 9)
    assert runstate.read("t-other")["call"]["model"] == "model-other" and runstate.read("t-main")["call"]["model"] == "model-main"
    runstate.end()
    done.set()
    th.join(5)
    assert runstate.read("t-other") is None and runstate.read("t-main") is None


def test_recording_never_raises_and_without_a_run_it_does_nothing(tmp_path):
    runstate.call_start("extract[1]", "m", "", 1)                  # no run in this thread
    runstate.call_end()
    runstate.step("x")
    runstate.end()
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    runstate.begin("k", "video", directory=blocker / "sub")        # the folder cannot be made: silent
    runstate.end()
    (tmp_path / "runstate" / "runs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runstate" / "runs" / "bad.json").write_text("{not json", encoding="utf-8")
    assert runstate.read("bad") is None and runstate.read("missing") is None and runstate.read_all() == []


def test_old_records_of_dead_processes_are_pruned_and_live_or_recent_ones_are_kept():
    old = time.time() - 3 * 24 * 3600
    for key, pid, at in (("dead-old", 111, old), ("alive-old", os.getpid(), old), ("dead-new", 111, time.time())):
        runstate._write({"key": key, "kind": "video", "video_id": key, "pid": pid, "started_at": at, "updated_at": at, "step": "", "call": None})
    assert runstate.prune(alive=lambda pid: pid == os.getpid()) == 1
    assert {r["key"] for r in runstate.read_all()} == {"alive-old", "dead-new"}


# ---- the model layer ---------------------------------------------------------------------------------------------------
def test_the_model_layer_records_the_request_a_run_waits_for_and_clears_it_however_it_ends(monkeypatch):
    seen = {}

    def fake(build_call, model_name, limit, log, context):
        seen["rec"] = runstate.read("vidQ")
        return "resp"

    monkeypatch.setattr(llm, "_call_waiting_for_network", fake)
    runstate.begin("vidQ", "video", video_id="vidQ", step="extract")
    response, model = llm._generate_with_fallback(["gemini-x"], lambda m: None, log=lambda *a: None, context="extract[1]", key_tag="key3:")
    call = seen["rec"]["call"]
    assert response == "resp" and call["model"] == "gemini-x" and call["tag"] == "key3:" and call["context"] == "extract[1]" and call["limit_seconds"] > 0
    assert runstate.read("vidQ")["call"] is None                 # answered: nothing is waited for any more

    def boom(*a):
        raise ValueError("boom")

    monkeypatch.setattr(llm, "_call_waiting_for_network", boom)
    with pytest.raises(Exception):
        llm._generate_with_fallback(["gemini-x"], lambda m: None, log=lambda *a: None, context="extract[1]", key_tag="key3:")
    assert runstate.read("vidQ")["call"] is None                 # failed: cleared as well
    runstate.end()


def test_a_run_of_the_pipeline_is_recorded_while_it_works_and_removed_when_it_ends(db, monkeypatch):
    inside = []

    def fake(video_id, *a, **k):
        inside.append(runstate.read(video_id))
        return "done"

    monkeypatch.setattr(pipeline, "_run_stages", fake)
    assert pipeline.run_stages(VID, "t", "https://youtu.be/" + VID, lambda *a: None, stage="extract") == "done"
    assert inside[0]["kind"] == "video" and inside[0]["step"] == "extract" and inside[0]["title"] == "t"
    assert runstate.read(VID) is None
    monkeypatch.setattr(pipeline, "_run_stages", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        pipeline.run_stages(VID, "t", "https://youtu.be/" + VID, lambda *a: None)
    assert runstate.read(VID) is None


# ---- the page reads the record ------------------------------------------------------------------------------------------
def test_a_video_whose_run_wrote_its_state_is_read_not_guessed(db):
    _queued_row()                                                   # the row still holds the last failure, as it does during a retry
    runstate.begin(VID, "video", video_id=VID, step="extract")
    runstate.call_start("extract[1]", "gemini-4-hydrogen", "key3:", 736)
    (v,) = status._videos(datetime.now(), None)
    assert v["truth"] == "recorded" and v["state"] == "running" and v["waiting_for_model"] is True
    assert v["wait_model"] == "gemini-4-hydrogen" and v["wait_limit_seconds"] == 736 and 0 <= v["waiting_seconds"] <= 3
    assert {s["key"]: s["state"] for s in v["steps"]}["extract"] == "current" and v["next_ar"] == ""
    runstate.end()


def test_a_run_record_of_a_dead_process_is_a_run_that_was_cut_off_and_it_is_known_at_once(db, monkeypatch):
    _queued_row()
    runstate.begin(VID, "video", video_id=VID, step="extract")
    monkeypatch.setattr(pipeline, "_pid_alive", lambda pid: False)
    (v,) = status._videos(datetime.now(), None)
    assert v["truth"] == "recorded" and v["state"] == "interrupted" and v["waiting_for_model"] is False and "interrupted" in v["reason"]["ar"]
    runstate.end()


def test_an_old_record_does_not_count_even_if_its_pid_was_reused(db, monkeypatch):
    _queued_row()
    old = time.time() - heartbeat.PID_TRUST_SECONDS - 60
    runstate._write({"key": VID, "kind": "video", "video_id": VID, "pid": os.getpid(), "started_at": old, "updated_at": old, "step": "extract", "call": None})
    (v,) = status._videos(datetime.now(), None)
    assert v["state"] == "interrupted"


def test_without_a_record_the_page_still_infers_and_says_so(db):
    _queued_row()
    (v,) = status._videos(datetime.now(), None)
    assert v["truth"] == "inferred" and v["state"] == "waiting"


def test_the_domain_refresh_is_known_from_its_own_record(db):
    assert status._background(time.time(), set()) is None
    runstate.begin("refresh-domains", "refresh", step="domain")
    got = status._background(time.time(), set())
    assert got and got["label"].startswith("refreshing domain")
    runstate.end()
    assert status._background(time.time(), set()) is None


# ---- the push ----------------------------------------------------------------------------------------------------------
def test_the_change_fingerprint_moves_when_a_run_writes_and_stays_still_otherwise(db):
    first = status.change_signature()
    assert status.change_signature() == first
    runstate.begin(VID, "video", video_id=VID, step="extract")
    second = status.change_signature()
    assert second != first
    runstate.call_start("extract[1]", "m", "", 5)
    assert status.change_signature() != second
    runstate.end()


def test_one_computation_serves_every_open_page_within_a_moment(db, monkeypatch):
    calls = []
    monkeypatch.setattr(status, "collect", lambda: calls.append(1) or {"n": len(calls)})
    a, b = status.collect_cached(), status.collect_cached()
    assert a is b and len(calls) == 1
    status._CACHE["at"] -= 5
    assert status.collect_cached()["n"] == 2


def test_the_stream_pushes_at_once_on_a_change_and_on_the_clock_and_is_quiet_between(db, monkeypatch):
    monkeypatch.setattr(status, "collect_cached", lambda max_age=0.4: {"videos": [], "n": 1})
    sigs = iter([("a",), ("a",), ("a",), ("b",), ("b",)])
    monkeypatch.setattr(status, "change_signature", lambda: next(sigs))
    clock, out, count = [0.0], [], [0]

    def stop():
        count[0] += 1
        return count[0] > 5

    def sleep(seconds):
        clock[0] += seconds

    status.stream_events(out.append, interval=1.0, push_every=10.0, stop=stop, now=lambda: clock[0], sleep=sleep)
    assert len(out) == 2                                              # at the start, and when the fingerprint changed (t=3); nothing between
    assert out[0].startswith(b"data: ") and out[0].endswith(b"\n\n") and json.loads(out[0][6:].decode("utf-8")) == {"videos": [], "n": 1}
    out.clear()
    count[0], clock[0] = 0, 0.0
    monkeypatch.setattr(status, "change_signature", lambda: ("same",))
    status.stream_events(out.append, interval=1.0, push_every=3.0, stop=stop, now=lambda: clock[0], sleep=sleep)
    assert len(out) == 2                                              # t=0 and t=3: the clock-dependent figures are refreshed even if nothing changed


def test_the_stream_endpoint_sends_the_page_data_at_once_and_a_change_within_a_moment(db):
    server = ThreadingHTTPServer(("127.0.0.1", 0), listener.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=15)
    try:
        conn.request("GET", "/status/stream")
        resp = conn.getresponse()
        assert resp.status == 200 and resp.getheader("Content-Type").startswith("text/event-stream")

        def next_event():
            lines = []
            while True:
                line = resp.fp.readline().decode("utf-8")
                if line in ("\n", ""):
                    break
                lines.append(line)
            return json.loads("".join(line[6:] for line in lines if line.startswith("data: ")))

        first = next_event()
        assert first["videos"] == [] and "quota" in first and "tasks" in first
        _queued_row()
        runstate.begin(VID, "video", video_id=VID, step="extract")      # a video starts working: the next push must show it, long before the 5 s clock push
        started, got = time.time(), None
        while time.time() - started < 4:
            event = next_event()
            if event["videos"] and event["videos"][0]["truth"] == "recorded":
                got = event
                break
        assert got is not None and time.time() - started < 4 and got["videos"][0]["state"] == "running"
        runstate.end()
    finally:
        conn.close()
        server.shutdown()
        server.server_close()


def test_the_stream_refuses_a_foreign_host(db):
    server = ThreadingHTTPServer(("127.0.0.1", 0), listener.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    try:
        conn.request("GET", "/status/stream", headers={"Host": "evil.example.com"})
        assert conn.getresponse().status == 403
    finally:
        conn.close()
        server.shutdown()
        server.server_close()


def test_the_page_listens_to_the_stream_and_polls_only_as_a_fallback():
    html = status.PAGE_HTML
    for needle in ("new EventSource(\"/status/stream\")", "function live()", "Date.now()-LAST_OK>7000", "updates live", "v.truth===\"inferred\""):
        assert needle in html, needle
    assert "setInterval(tick,5000)" not in html
