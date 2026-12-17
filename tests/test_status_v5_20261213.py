"""Status page v5 (2026-12-13): the page built on docs/status_visual_standard_20261213.md. No model is called.

The sentence at the top (status.overall) and the rules the page keeps: colour only for what needs a look (IEC 60073: green = normal, yellow =
abnormal, red = immediate action, no meaning for neutral), a shape beside every colour (WCAG 1.4.1), a name beside every drawing (NN/g).
"""
import re

import pytest

from lifecompass import llm, status, store

KEYS_OPEN = [{"full": False}, {"full": False}, {"full": True}]
KEYS_SHUT = [{"full": True}, {"full": True}]


def _video(state="running", **kw):
    return {"state": state, "reason": {"kind": "running"}, "steps": [{"key": "extract", "ar": "Extract principles", "state": "current"}], **kw}


# ---- the sentence at the top -------------------------------------------------------------------------------------------
def test_nothing_going_on_is_green():
    assert status.overall({"quota": {"keys": KEYS_OPEN}, "tasks": [{"state": "ok"}]})["level"] == "ok"


def test_a_video_being_processed_is_neutral_not_a_colour_because_it_is_normal():
    o = status.overall({"videos": [_video()], "quota": {"keys": KEYS_OPEN}})
    assert o["level"] == "running" and "Extract principles" in o["ar"]


def test_background_work_alone_is_running_too():
    assert status.overall({"background": {"label": "تحديث yt-dlp"}})["level"] == "running"


def test_a_video_waiting_for_a_retry_is_yellow_because_the_system_recovers_by_itself():
    o = status.overall({"videos": [_video("waiting", reason={"kind": "google_busy"})], "quota": {"keys": KEYS_OPEN}})
    assert o["level"] == "attention" and "Google is busy" in o["ar"]
    assert status.overall({"videos": [_video("interrupted")]})["level"] == "attention"


def test_the_quota_used_up_is_yellow_never_red():
    waiting = status.overall({"videos": [_video("waiting")], "quota": {"keys": KEYS_SHUT}})
    assert waiting["level"] == "attention" and "quota" in waiting["ar"]
    idle = status.overall({"quota": {"keys": KEYS_SHUT}})
    assert idle["level"] == "attention" and "quota" in idle["ar"]
    assert status.overall({"quota": {"keys": KEYS_OPEN, "blocked_until": "2026-12-14T10:02"}})["level"] == "attention"


def test_a_running_video_that_waits_longer_than_ever_before_is_yellow():
    slow = _video(waiting_for_model=True, waiting_seconds=500, wait_longest_seconds=410)
    assert status.overall({"videos": [slow]})["level"] == "attention"
    assert status.overall({"videos": [{**slow, "waiting_seconds": 200}]})["level"] == "running"


def test_a_late_task_is_yellow_and_all_of_them_late_says_the_machine_was_asleep():
    one = status.overall({"tasks": [{"state": "ok", "ar": "أ"}, {"state": "stale", "ar": "listener watchdog"}]})
    assert one["level"] == "attention" and "listener watchdog" in one["ar"]
    every = status.overall({"tasks": [{"state": "stale", "ar": "أ"}, {"state": "stale", "ar": "ب"}]})
    assert every["level"] == "attention" and "asleep" in every["ar"]


def test_red_is_only_for_what_the_system_cannot_fix_itself():
    health = status.overall({"health": ["مفتاح Telegram اتقفل: لازم تجدّده."], "videos": [_video("waiting")]})
    assert health["level"] == "action" and "مفتاح Telegram" in health["ar"]
    assert "more problem" in status.overall({"health": ["أ", "ب"]})["ar"]
    lost = status.overall({"abandoned": [{"kind": "video"}, {"kind": "deliver"}]})
    assert lost["level"] == "action" and "2" in lost["ar"]


def test_the_sentence_never_raises_whatever_it_is_given():
    for junk in (None, {}, {"health": 5}, {"videos": "x"}, {"quota": []}):
        o = status.overall(junk)
        assert o["level"] in {"ok", "running", "attention", "action"} and isinstance(o["ar"], str)


def test_the_answer_of_the_server_carries_the_sentence(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    monkeypatch.setattr(status, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(status, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(llm, "quota_blocked_until", lambda: None)
    status._RUN_CACHE.clear()
    (tmp_path / "logs").mkdir()
    (tmp_path / "data").mkdir()
    answer = status.collect()
    assert answer["overall"]["level"] in {"ok", "running", "attention", "action"} and answer["overall"]["ar"]


# ---- the rules the page keeps ------------------------------------------------------------------------------------------
def test_every_level_has_its_own_shape_beside_its_colour():
    glyphs = dict(re.findall(r"(\w+):\"(.)\"", re.search(r"const GL=\{(.*?)\};", status.PAGE_HTML).group(1)))
    assert set(glyphs) == {"ok", "running", "attention", "action"} and len(set(glyphs.values())) == 4


def test_a_waiting_video_shows_a_countdown_bar_and_the_name_of_what_it_waits_for():
    html = status.PAGE_HTML
    assert "next_total_seconds" in html and "Next attempt" in html and "Waiting for Google" in html
    assert "line = longest successful request so far" in html                                     # the marker on the bar is named, not left to guess


def test_nothing_is_only_in_a_tooltip_except_extras():
    html = status.PAGE_HTML
    assert "The daily limit per key" in html and html.count(".title=") <= 4           # the four tooltips are extras (video id, per-key detail, the budget's origin, a square's time)
    assert 'class="foot"' in html


def test_the_recent_videos_show_their_count_as_text_with_no_bar():
    # 2026-12-16: the count bars were removed from the recent videos (they took much room for one number)
    js = status.PAGE_HTML.split("const recentItem=", 1)[1].split("rec.forEach", 1)[0]
    assert "x.principles+" in js and "trk" not in js and "bar2" not in status.PAGE_HTML


def test_every_bar_of_time_fills_up_as_the_time_passes():
    # ISO 9241-112 consistency: the wait, the next attempt and the quota reset all grow towards their end; none of them drains
    html = status.PAGE_HTML
    assert "100*(1-v.next_seconds/v.next_total_seconds)" in html and "100*v.next_seconds/v.next_total_seconds" not in html
    assert "100*cur/lim" in html


def test_a_failed_attempt_is_told_from_a_good_one_by_a_shape_not_by_colour_alone():
    # WCAG 1.4.1 for the attempt strip: every kind of attempt has its own mark, a failure is never only a colour
    for mark in ('const AT_GLYPH={ok:"✓",', 'cut:"✂"', 'busy:"503"', 'net:"net"', 'timeout:"⏱"', 'quota:"cap"', 'running:"▶"'):
        assert mark in status.PAGE_HTML, mark


def test_no_text_of_the_page_is_smaller_than_13_pixels():
    # ISO 9241-303 (as summarised): a character height of 16 minutes of arc at least, 20-22 preferred. At 50 cm that is about a 13 px font as the
    # minimum and 16 px for what matters (the viewing distance and the cap-height ratio are this project's assumption, not the standard's)
    css = status.PAGE_HTML.split("<style>", 1)[1].split("</style>", 1)[0]
    sizes = [int(n) for n in re.findall(r"font-size:(\d+)px", css)] + [int(n) for n in re.findall(r"font:(\d+)px", css)]
    assert sizes and min(sizes) >= 13, sorted(set(sizes))
    for needle in (".note{", ".mh{", ".trow{", ".tsum{"):
        assert "font-size:16px" in css.split(needle, 1)[1].split("}", 1)[0], needle  # what the person reads to decide is at the preferred size
