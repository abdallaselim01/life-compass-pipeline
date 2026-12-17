"""Status page v4 (2026-12-13): the page review fixes. No model is called, nothing outside tmp_path is touched.

  * a quality line of a run log is said in Arabic, split into "handled by the system" and "needs a look"; the English original is shown
    (left to right, in its own block) only for what the rules do not explain
  * the quota card shows ONE clock: the reset time and the time a key is held until agree
  * the page itself: a partly used quota is not an alarm (red only when no key is left), the healthy background tasks are one line, the
    model name is shown only when it is not the chain's first
"""
import time
from datetime import datetime

import pytest

from lifecompass import keys, llm, status, store, tunables

VID = "vidAAAAAAAA"

CUT_HANDLED = "Extract: the reply was cut at the token limit (cut #2); asking again at HIGH."
CUT_GAVE_UP = "Extract: the reply was cut at the token limit even at HIGH (cut #3); the video waits in the retry queue."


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


# ---- the words of a quality line ---------------------------------------------------------------------------------------
def test_a_cut_that_the_system_retried_is_handled_and_the_english_stays_out_of_the_arabic():
    w = status.explain_warning(CUT_HANDLED)
    assert w["level"] == "handled" and w["show_raw"] is False
    assert "2" in w["ar"] and "HIGH" in w["ar"] and "Extract" not in w["ar"] and "token limit" not in w["ar"]


def test_a_cut_that_even_the_highest_level_could_not_finish_needs_a_look():
    w = status.explain_warning(CUT_GAVE_UP)
    assert w["level"] == "attention" and "3" in w["ar"] and "طابور" in w["ar"]


@pytest.mark.parametrize("line", [
    "Extract item 3 was left out: its words are not in the transcript (the full text is in the run log).",
    "Extract item 3 was left out: not a literal quote",
    "far less speech than expected came back for this recording (reported, not acted on).",
    "only 41 words/min came back -- worth a look (reported, not acted on).",
    "The caption the model wrote is not from the transcript, so it is not stored (its full text is in the run log).",
])
def test_what_was_left_out_or_is_worth_a_look_is_attention(line):
    w = status.explain_warning(line)
    assert w["level"] == "attention" and w["show_raw"] is False and w["ar"] and not w["ar"].isascii()


def test_a_transcription_reply_without_text_that_was_asked_again_is_handled():
    assert status.explain_warning("the reply had no text lines -- asking again")["level"] == "handled"


def test_telegram_and_unknown_lines_keep_their_original_text_under_the_arabic():
    tg = status.explain_warning("Telegram send failed after 3 attempts: timeout")
    assert tg["level"] == "attention" and tg["show_raw"] is True and tg["raw"].startswith("Telegram")
    unknown = status.explain_warning("something nobody wrote a rule for")
    assert unknown["level"] == "attention" and unknown["show_raw"] is True and unknown["raw"] == "something nobody wrote a rule for"
    assert status.explain_warning(None)["raw"] == ""                                # never raises


def test_the_recent_videos_carry_the_explained_lines_beside_the_raw_ones(db):
    store.mark_video_processed(VID, "u", "t", 18, True)
    (db / "logs" / "20261213_164000.log").write_text(
        "=== run started 2026-12-13T16:40:00 ===\n"
        f"url=https://www.youtube.com/watch?v={VID}\n"
        f"[+   0.2s] RUN STAGES start: video_id={VID} title='t' url=u start_stage='extract'\n"
        f"[+   9.0s]   ! {CUT_HANDLED}\n"
        "=== run finished: ok (added 18, skipped 0) (total 60.0s) ===\n", encoding="utf-8")
    row = {r["video_id"]: r for r in status._recent()}[VID]
    assert row["warnings"] == [CUT_HANDLED]                                          # the old field is unchanged
    assert [(w["level"], w["show_raw"]) for w in row["warnings_info"]] == [("handled", False)]


# ---- one clock for the quota -------------------------------------------------------------------------------------------
def test_a_time_is_rounded_to_the_nearest_minute_not_cut():
    base = datetime(2026, 12, 14, 10, 2, 0).timestamp()
    assert status._minute_iso(base - 1) == status._minute_iso(base) == status._minute_iso(base + 29) == "2026-12-14T10:02"
    assert status._minute_iso(base + 31) == "2026-12-14T10:03"


def test_the_reset_time_and_the_time_a_key_is_held_until_agree(db, monkeypatch):
    now = datetime(2026, 12, 13, 22, 21, 36).timestamp()
    reset_in = 42023                                                                 # the real figure of 22:21:36 on 2026-12-13
    monkeypatch.setattr(keys, "configured_slots", lambda: [("A", "", "مفتاح 1")])
    budget = int(tunables.get("quota", "daily_request_budget"))
    monkeypatch.setattr(llm, "_read_usage", lambda: {"counts": {"m1": budget}})
    monkeypatch.setattr(llm, "_read_exhausted_until", lambda: {"m1": now + reset_in})
    monkeypatch.setattr(llm, "_seconds_until_quota_reset", lambda ts: reset_in)
    monkeypatch.setattr(status, "_chain_models", lambda: ["m1"])
    q = status._quota(now)
    assert q["reset_at"] == q["keys"][0]["flagged_until"] == "2026-12-14T10:02"


# ---- the page ----------------------------------------------------------------------------------------------------------
def test_a_partly_used_quota_is_never_red_and_red_is_only_for_what_the_person_must_do():
    html = status.PAGE_HTML
    quota_js = html.split("const q=d.quota,qb=", 1)[1].split("const rc=", 1)[0]
    assert "bad" not in quota_js                                                   # the quota recovers by itself at the reset: yellow at worst
    assert "open.length<=2" in quota_js and 'qb.className="card allshut"' in quota_js
    assert html.count('"note bad"') == 2                                           # only the health problems and the abandoned work are red
    assert "--run" not in html and "--think" not in html and "--net" not in html   # no blue (IEC 60073: blue = a mandatory action) and no extra hues


def test_the_warnings_of_a_video_are_drawn_from_the_explained_field_with_the_original_in_its_own_block():
    html = status.PAGE_HTML
    assert "x.warnings_info" in html and "x.warnings||[]" not in html
    assert 'el("div","raw",w.raw)' in html and "direction:ltr" in html.split(".raw{", 1)[1].split("}", 1)[0]


def test_background_tasks_are_a_summary_line_and_all_the_rows_always_visible():
    # 2026-12-15: nothing normal is folded away any more (no <details> for the tasks, no TASKS_OPEN state)
    html = status.PAGE_HTML
    assert "Task Scheduler" not in html
    assert 'id="tasks"' in html and 'class="tsum' not in html and "tdet" not in html and "TASKS_OPEN" not in html
    assert 'sm=el("div","tsum"' in html and "tb.append(sm,grid2)" in html


def test_the_model_name_is_shown_only_when_it_is_not_the_first_of_the_chain():
    assert "x.model&&x.model!==primary" in status.PAGE_HTML
