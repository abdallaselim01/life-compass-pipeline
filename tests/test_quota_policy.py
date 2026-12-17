"""Daily quota policy: wait for the real reset, a daily request budget, spaced retries."""
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from lifecompass import llm

ROOT = Path(__file__).resolve().parents[1]


def _utc(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc).timestamp()


def test_the_reset_is_the_next_midnight_in_pacific_time_in_winter_summer_and_on_clock_change_days():
    margin = llm._QUOTA_RESET_MARGIN_SECONDS
    assert llm._seconds_until_quota_reset(_utc(2026, 12, 9, 7)) == 3600 + margin     # 23:00 PST
    assert llm._seconds_until_quota_reset(_utc(2026, 7, 1, 6)) == 3600 + margin      # 23:00 PDT
    assert llm._seconds_until_quota_reset(_utc(2026, 11, 1, 7)) == 25 * 3600 + margin  # the day the clocks go back is 25 hours
    assert llm._seconds_until_quota_reset(_utc(2026, 3, 8, 8)) == 23 * 3600 + margin   # the day they go forward is 23 hours


def test_a_daily_flag_without_a_hint_or_with_a_longer_hint_lasts_until_the_reset(monkeypatch):
    monkeypatch.setattr(llm, "_seconds_until_quota_reset", lambda now=None: 40000.0)
    path = llm._GEMINI_STATE_PATH
    llm._mark_gemini_exhausted_on_disk("m", None)
    assert 39990 <= json.loads(path.read_text())["until"]["m"] - __import__("time").time() <= 40005
    llm._mark_gemini_exhausted_on_disk("m", 100.0)       # a shorter hint is honoured
    assert json.loads(path.read_text())["until"]["m"] - __import__("time").time() <= 105


def _setup_budget(monkeypatch, budget):
    monkeypatch.setattr(llm, "_DAILY_REQUEST_BUDGET", budget)
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())
    monkeypatch.setattr(llm, "_seconds_until_quota_reset", lambda now=None: 5000.0)
    monkeypatch.setattr(llm, "_call_with_timeout", lambda build_call, model, timeout: "x")


def test_the_daily_budget_stops_calls_without_sending_anything(monkeypatch):
    _setup_budget(monkeypatch, 2)
    before = llm.api_calls_made()
    for _ in range(2):
        assert llm._generate_with_fallback(["m"], lambda m: "x", log=lambda *_: None, context="t") == ("x", "m")
    with pytest.raises(RuntimeError):
        llm._generate_with_fallback(["m"], lambda m: "x", log=lambda *_: None, context="t")
    assert llm.api_calls_made() == before + 2          # the third was never sent
    assert llm._usage_count("m") == 2
    assert llm._load_gemini_exhausted_today() == {"m"}   # and it stays skipped (in later processes too) until the reset


def test_a_new_pacific_day_starts_from_zero(monkeypatch):
    llm._GEMINI_USAGE_PATH.write_text(json.dumps({"day": "2000-01-01", "counts": {"m": 99}}))
    assert llm._usage_count("m") == 0


def test_a_request_that_never_reached_google_is_not_in_the_daily_count(monkeypatch):
    ConnectError = type("ConnectError", (Exception,), {})
    monkeypatch.setattr(llm, "_NET_WAIT_MAX_SECONDS", 0)
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())

    def down(build_call, model, timeout):
        raise ConnectError("[Errno 11001] getaddrinfo failed")

    monkeypatch.setattr(llm, "_call_with_timeout", down)
    with pytest.raises(ConnectError):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")
    assert llm._usage_count("m") == 0


def test_a_503_counts_in_the_daily_count(monkeypatch):
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())

    def overloaded(build_call, model, timeout):
        raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(llm, "_call_with_timeout", overloaded)
    with pytest.raises(RuntimeError):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")
    assert llm._usage_count("m") == 1


def _retry_module():
    spec = importlib.util.spec_from_file_location("retry_pending_quota_policy", ROOT / "scripts" / "retry_pending.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retries_are_spaced_and_the_spacing_is_capped():
    rp = _retry_module()
    assert [rp.retry_delay_seconds(n) for n in (0, 1, 2, 3, 12, 30)] == [0, 60, 60, 60, 60, 60]       # one minute, whatever the attempt number


def test_a_video_is_due_only_after_its_spacing():
    rp = _retry_module()
    ago = lambda s: (datetime.now() - timedelta(seconds=s)).isoformat()
    assert rp._due(SimpleNamespace(attempts=0, last_attempt_at=ago(1)))
    assert not rp._due(SimpleNamespace(attempts=3, last_attempt_at=ago(30)))      # needs a minute
    assert rp._due(SimpleNamespace(attempts=3, last_attempt_at=ago(70)))
    assert rp._due(SimpleNamespace(attempts=3, last_attempt_at="not a time"))
    # delivery and supplementary rows keep the 5-minute rhythm although the task now runs every minute
    assert not rp._due_after(SimpleNamespace(last_attempt_at=ago(90)), rp.SLOW_CYCLE_SECONDS)
    assert rp._due_after(SimpleNamespace(last_attempt_at=ago(310)), rp.SLOW_CYCLE_SECONDS)


def test_the_domain_refresh_runs_at_most_once_per_five_minutes(tmp_path, monkeypatch):
    from lifecompass import store
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")          # never the real database
    store._prepared.clear()
    rp = _retry_module()
    assert rp._slow_cycle_elapsed("test.domain_refresh") is True
    assert rp._slow_cycle_elapsed("test.domain_refresh") is False


def test_the_built_in_pacific_rule_matches_the_time_zone_database():
    zoneinfo = pytest.importorskip("zoneinfo")
    try:
        real = zoneinfo.ZoneInfo("America/Los_Angeles")
    except Exception:
        pytest.skip("no tz database here")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for hours in range(0, 24 * 365 * 3, 5):                      # three years, every 5 hours
        instant = (start + timedelta(hours=hours)).timestamp()
        mine = datetime.fromtimestamp(instant, llm._FALLBACK_PACIFIC)
        theirs = datetime.fromtimestamp(instant, real)
        assert mine.utcoffset() == theirs.utcoffset() and mine.replace(tzinfo=None) == theirs.replace(tzinfo=None), instant


def test_the_quota_reset_works_on_a_python_without_a_time_zone_database(monkeypatch):
    import zoneinfo

    def missing(key):
        raise zoneinfo.ZoneInfoNotFoundError(f"No time zone found with key {key}")

    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    margin = llm._QUOTA_RESET_MARGIN_SECONDS
    assert llm._seconds_until_quota_reset(_utc(2026, 12, 9, 7)) == 3600 + margin
    assert llm._seconds_until_quota_reset(_utc(2026, 7, 1, 6)) == 3600 + margin
    assert llm._seconds_until_quota_reset(_utc(2026, 11, 1, 7)) == 25 * 3600 + margin
    assert llm._seconds_until_quota_reset(_utc(2026, 3, 8, 8)) == 23 * 3600 + margin
    assert llm._usage_count("m") == 0                            # the daily counter works too
