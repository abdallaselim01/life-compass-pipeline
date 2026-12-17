"""The live mirror of /status (2026-12-15): the event feed read from the run logs, the "same fault 5 times in a row" red rule, the connection
indicator, and the page parts that must always be visible. The feed is READ ONLY: these tests write only to tmp_path."""
import os
import time
from datetime import datetime

from lifecompass import status, status_events


def _log(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


RUN = [
    "=== run started 2026-12-15T13:00:00.000000 ===",
    "[+  0.1s] RUN ENVIRONMENT",
    "[+  0.1s]   google-genai=3.9.0",
    "[+  0.2s] MODEL CALL [extract[1]] kind=json at 2026-12-15T13:00:00.2",
    "[+  0.2s] ATTEMPT [extract[1]] model=key6:gemini-4-hydrogen call_number_in_process=1 at 2026-12-15T13:00:00.2",
    "[+  0.2s] WAIT LIMIT [extract[1]] kind=extract limit=736s (ceiling 900s)",
    "[+  0.2s]   trying key6:gemini-4-hydrogen ...",
    "[+ 305.0s] ATTEMPT FAILED [extract[1]] model=key6:gemini-4-hydrogen: ConnectionError: [WinError 10054] connection reset",
    "[+ 305.0s] <<<<<< TRACEBACK [extract[1]] model=key6:gemini-4-hydrogen (60 chars) >>>>>>",
    "Traceback (most recent call last):",
    '  File "x.py", line 1, in <module>',
    "ConnectionResetError: [WinError 10054] connection reset",
    "<<<<<< end of TRACEBACK [extract[1]] model=key6:gemini-4-hydrogen >>>>>>",
    "[+ 305.1s] x extract[1] failed on key6:gemini-4-hydrogen: ConnectionError",
    "[+ 306.0s] STORE: item 1 stored as principle id=1 domain=Self",
    "[+ 306.0s] STORE: principle id=1 linked to image id=3",
    "[+ 306.1s] STORE: item 2 stored as principle id=2 domain=Self",
    "[+ 306.2s] SOMETHING NEW THE MODULE DOES NOT KNOW",
    "=== run finished: queued for retry (extract) (total 306.3s) ===",
]


def test_the_log_becomes_events_and_nothing_unknown_is_dropped(tmp_path):
    ev = status_events.parse_log(_log(tmp_path, "20261215_130000.log", RUN))
    kinds = [e["kind"] for e in ev]
    assert kinds[0] == "run_started" and kinds[-1] == "run_finished"
    assert not any("RUN ENVIRONMENT" in e["raw"] or "google-genai" in e["raw"] for e in ev)       # the environment dump is not an event
    assert not any(e["raw"].startswith("[+  0.2s]   trying") for e in ev)                         # repeats ATTEMPT
    assert not any(e["kind"] == "x" for e in ev)                                                  # repeats ATTEMPT FAILED
    fail = next(e for e in ev if e["kind"].startswith("attempt_failed"))
    assert fail["level"] == "attention" and "10054" in fail["ar"] and "WinError 10054" in fail["raw"]
    unknown = [e for e in ev if e["kind"] == "line"]
    assert len(unknown) == 1 and "SOMETHING NEW" in unknown[0]["raw"]                            # shown raw, never dropped


def test_a_traceback_is_one_event_whose_raw_text_is_the_exception_and_the_store_lines_fold(tmp_path):
    ev = status_events.parse_log(_log(tmp_path, "20261215_130001.log", RUN))
    tbs = [e for e in ev if e["kind"] == "traceback"]
    assert len(tbs) == 1 and "60 characters" in tbs[0]["ar"] and tbs[0]["raw"] == "ConnectionResetError: [WinError 10054] connection reset"
    stored = [e for e in ev if e["kind"] == "stored"]
    assert len(stored) == 1 and "2 principles" in stored[0]["ar"]                                      # two STORE lines (and the link line) = one event


def test_times_come_from_the_run_start_and_the_finished_line_uses_its_total(tmp_path):
    ev = status_events.parse_log(_log(tmp_path, "20261215_130002.log", RUN))
    t0 = datetime.fromisoformat("2026-12-15T13:00:00").timestamp()
    fail = next(e for e in ev if e["kind"].startswith("attempt_failed"))
    assert abs(fail["ts"] - (t0 + 305.0)) < 0.01
    assert abs(ev[-1]["ts"] - (t0 + 306.3)) < 0.01 and ev[-1]["level"] == "attention"


def test_recent_events_are_newest_first_a_missing_folder_gives_nothing_and_a_finished_log_is_parsed_once(tmp_path):
    _log(tmp_path, "20261215_130000.log", RUN)
    _log(tmp_path, "20261215_140000.log", ["=== run started 2026-12-15T14:00:00.000000 ===",
                                           "=== run finished: ok (added 3, skipped 0) (total 1.0s) ==="])
    ev = status_events.recent_events(tmp_path, limit=100)
    assert ev[0]["ts"] > ev[-1]["ts"] and ev[0]["level"] == "ok"
    assert status_events.recent_events(tmp_path / "missing") == []
    p = tmp_path / "20261215_130000.log"
    assert status_events.parse_log(p) is status_events.parse_log(p)                                # the cached list itself


def _hist(*kinds):
    return {"runs": [{"kind": k} for k in kinds]}


def test_the_repeat_counts_the_same_failure_in_a_row_and_a_gap_or_a_running_run_does_not_break_it():
    assert status._repeat(_hist("ok", "busy", "busy", "gap", "busy", "running"))["count"] == 3
    assert status._repeat(_hist("busy", "busy", "thinking"))["count"] == 1                          # a different fault starts a new row
    assert status._repeat(_hist("busy", "busy", "ok")) is None and status._repeat(_hist()) is None
    assert status._repeat(_hist("busy", "partial")) is None


def test_the_same_fault_five_times_in_a_row_is_said_at_the_top_and_red_only_when_it_needs_the_user():
    def answer(kind, n):
        return {"videos": [{"video_id": "v", "state": "waiting", "repeat": status._repeat(_hist(*[kind] * n))}]}
    assert status.REPEAT_ACTION_COUNT == 5
    red = status.overall(answer("busy", 5))
    assert red["level"] == "attention" and "5 times in a row" in red["ar"]
    assert "((" not in red["ar"] and "))" not in red["ar"]                      # no bracket inside a bracket
    assert "nothing is needed from you" in red["ar"] and "Needs your action" not in red["ar"]   # a 503 heals itself: the page does not ask the user to act
    assert status.overall(answer("youtube", 5))["level"] == "action"
    assert "Needs your action" in status.overall(answer("youtube", 5))["ar"]       # a fault only the user can fix does
    assert "times in a row" not in status.overall(answer("busy", 4))["ar"]


def test_collect_carries_the_threshold_and_no_event_feed_any_more():
    # the live event feed section was removed from the page at the user's request (2026-12-15): nothing computes or sends it
    got = status.collect()
    assert got["repeat_threshold"] == 5 and "events" not in got and not hasattr(status, "_events")


def test_every_part_is_always_on_the_page_nothing_is_hidden_when_it_is_normal():
    html = status.PAGE_HTML
    for needle in ('id="conn"', 'id="health"', "function connUpdate", "ES_STATE", "no open problems",
                   "(the system gave up): nothing", "No background tasks", "No finished videos", "No video in the pipeline right now", "STEPS_AR"):
        assert needle in html, needle
    for hidden in ('$("tasksbox").style.display', '$("recentbox").style.display', '$("abandonedbox").style.display'):
        assert hidden not in html, hidden


def test_the_history_legend_counts_every_kind_zeros_included_and_the_event_feed_is_not_on_the_page():
    html = status.PAGE_HTML
    assert "Object.keys(AT_NAME).forEach" in html and "(cnt[k]||0)" in html
    assert 'id="events"' not in html and "EVG" not in html and "الأحداث الحية" not in html

# ---- the attempt history: one square per attempt on the model, each kind with its own mark (2026-12-15) --------------------------
def _video_log(tmp_path, name, body):
    head = "=== run started " + name[:4] + "-" + name[4:6] + "-" + name[6:8] + "T" + name[9:11] + ":" + name[11:13] + ":00.000000 ==="
    (tmp_path / name).write_text("\n".join([head, "[+ 0.1s] RUN STAGES start: video_id=abcdefghijk title='x'"] + body) + "\n", encoding="utf-8")
    return tmp_path / name


CUT = ("[+ 261.3s] ATTEMPT FAILED [extract[1]] model=gemini-4-hydrogen: ReplyCutByTokenLimit: the reply was cut short, "
       "finish_reason=MAX_TOKENS (2581 characters)")
BUSY = "[+ 30.0s] ATTEMPT FAILED [extract[1]] model=gemini-4-hydrogen: ServerError: 503 UNAVAILABLE. {'error': {'code': 503}}"
OK_ = "[+ 90.0s] ATTEMPT OK [extract[1]] model=gemini-4-hydrogen took=89.0s"
SENT = "[+ 0.2s] ATTEMPT [extract[1]] model=gemini-4-hydrogen call_number_in_process=1 at 2026-12-15T10:00:00"


def test_the_history_has_one_entry_per_attempt_with_its_kind_and_the_first_of_each_run_is_marked(tmp_path, monkeypatch):
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path)
    _video_log(tmp_path, "20261215_100000.log", [SENT, CUT, SENT, BUSY, "=== run finished: queued for retry (extract) (total 40.0s) ==="])
    _video_log(tmp_path, "20261215_101000.log", [SENT, OK_, "=== run finished: ok (added 3, skipped 0) (total 91.0s) ==="])
    h = status._history("abcdefghijk", time.mktime(datetime(2026, 12, 15, 11, 0).timetuple()))
    assert [a["kind"] for a in h["attempts"] if a["kind"] != "gap"] == ["cut", "busy", "ok"]
    assert [bool(a.get("run_start")) for a in h["attempts"] if a["kind"] != "gap"] == [True, False, True]
    assert h["attempt_counts"] == {"cut": 1, "busy": 1, "ok": 1} and h["attempts_total"] == 3
    assert "cut off" in h["attempts"][0]["ar"]


def test_a_sent_request_with_no_answer_is_running_and_a_run_that_sent_nothing_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path)
    _video_log(tmp_path, "20261215_100000.log", ["[+ 0.2s] x extract[1] could not run: all models failed: no models were attempted",
                                                 "=== run finished: queued for retry (extract) (total 1.0s) ==="])
    open_log = _video_log(tmp_path, "20261215_101000.log", [SENT])
    now = time.time()
    os.utime(open_log, (now, now))
    h = status._history("abcdefghijk", now)
    assert [a["kind"] for a in h["attempts"] if a["kind"] != "gap"] == ["none", "running"]


def test_the_strip_shows_only_the_newest_attempts_but_the_counts_are_over_all_of_them(tmp_path, monkeypatch):
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(status, "ATTEMPT_SHOW", 5)
    _video_log(tmp_path, "20261215_100000.log", [SENT, BUSY] * 9 + ["=== run finished: queued for retry (extract) (total 40.0s) ==="])
    h = status._history("abcdefghijk", time.mktime(datetime(2026, 12, 15, 11, 0).timetuple()))
    assert len([a for a in h["attempts"] if a["kind"] != "gap"]) == 5 and h["attempts_total"] == 9 and h["attempt_counts"] == {"busy": 9}

# ---- the card clarity round (2026-12-15) ----------------------------------------------------------------------------------------------
def test_the_token_cut_warning_says_the_level_the_log_really_says():
    same = status.explain_warning("Extract: the reply was cut at the token limit (cut #1); asking again at the same level.")["ar"]
    high = status.explain_warning("Extract: the reply was cut at the token limit (cut #2); asking again at HIGH.")["ar"]
    assert "at the same thinking level" in same and "at thinking level" not in same
    assert "at thinking level HIGH" in high


def test_the_card_puts_the_attempt_history_first_and_says_each_thing_once():
    html = status.PAGE_HTML
    card = html.split("vids.forEach(v=>{", 1)[1].split("box.append(c)", 1)[0]
    assert card.index("history(v)") < card.index("waitBox(v)")                       # the history is right under the stage chart
    assert card.count("history(v)") == 1
    assert "rp.count<(d.repeat_threshold||5)" in card                                # the hero carries the red sentence, the card does not repeat it
    assert "idleRun" in card and card.count("last run, ") == 1                        # one line about the last run, not two


def test_the_legend_draws_a_zero_hollow_and_the_quota_squares_say_what_the_fill_means():
    html = status.PAGE_HTML
    assert '"lgi "+(cnt[k]?"nz":"z")' in html and ".lgi.z .sq{background:transparent" in html and ".lgi.nz{" in html
    assert "The filled part of each square = used share" in html

def test_the_healthy_sections_are_one_line_each_and_open_into_their_card_only_with_something_to_say():
    html = status.PAGE_HTML
    assert '<h2>Periodic check' not in html and '<h2>Dropped or incomplete' not in html                  # no heading + card for "nothing here"
    assert 'el("div","line1","✓ Periodic check (hourly): no open problems.")' in html
    assert 'el("div","line1","✓ Dropped or incomplete (the system gave up): nothing.")' in html
    assert 'hb.className=hl.length?"card":""' in html and ".line1{font-size:14px" in html          # 13px is the floor of the standard


def test_the_attempt_strip_is_short_and_says_the_time_it_covers():
    assert status.ATTEMPT_SHOW == 30
    html = status.PAGE_HTML
    assert "This strip runs from " in html and "The counts below cover all attempts" in html