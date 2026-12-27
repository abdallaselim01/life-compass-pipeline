"""Status page totals with shared keys: calls that never reached Google are not counted, and an unreadable log of the other project
is reported as partial instead of being shown as the whole."""
import hashlib
import json
import time

import pytest

from lifecompass import llm, status

KEY = "test-primary-key"
KID = hashlib.sha256(KEY.encode("utf-8")).hexdigest()[:8]


class ConnectError(Exception):
    pass


@pytest.fixture(autouse=True)
def _one_key_one_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("GEMINI_MODELS", "m")
    monkeypatch.delenv("SHARED_USAGE_LOG", raising=False)
    monkeypatch.setattr(llm.modelchain, "record", lambda *_: None)
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())


def _shared_log(tmp_path, monkeypatch):
    folder = tmp_path / "other" / "data"
    folder.mkdir(parents=True)
    log = folder / "status_calls.jsonl"
    monkeypatch.setenv("SHARED_USAGE_LOG", str(log))
    return log


def _used():
    return status._quota(time.time())


def _call_failing_with(monkeypatch, error):
    def call(build_call, model, timeout):
        raise error

    monkeypatch.setattr(llm, "_NET_WAIT_MAX_SECONDS", 0)
    monkeypatch.setattr(llm, "_call_with_timeout", call)
    with pytest.raises(type(error)):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")


def test_own_call_that_never_reached_google_is_not_counted(monkeypatch):
    _call_failing_with(monkeypatch, ConnectError("refused"))
    assert _used()["used"] == 0


def test_own_call_google_answered_with_an_error_is_counted(monkeypatch):
    _call_failing_with(monkeypatch, RuntimeError("503 UNAVAILABLE"))
    assert _used()["used"] == 1


def test_net_and_run_rows_of_the_other_project_are_not_counted(tmp_path, monkeypatch):
    log = _shared_log(tmp_path, monkeypatch)
    rows = [{"t": time.time(), "kid": KID, "model": "m", "kind": kind} for kind in ("ok", "busy", "net", "net", "run")]
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    quota = _used()
    assert (quota["used"], quota["partial"]) == (2, False)


def test_without_a_shared_log_the_totals_are_not_partial():
    assert _used()["partial"] is False


def test_a_shared_log_not_written_yet_is_not_partial(tmp_path, monkeypatch):
    _shared_log(tmp_path, monkeypatch)
    assert _used()["partial"] is False


def test_a_missing_log_folder_is_partial(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_USAGE_LOG", str(tmp_path / "gone" / "status_calls.jsonl"))
    assert _used()["partial"] is True


@pytest.mark.parametrize("name, content", [("status_calls.jsonl", b"\xff\xfe\x00bad"), ("model_cooldowns.json", b"{not json")])
def test_a_damaged_record_of_the_other_project_is_partial(tmp_path, monkeypatch, name, content):
    log = _shared_log(tmp_path, monkeypatch)
    (log.parent / name).write_bytes(content)
    assert _used()["partial"] is True
