import pytest
from lifecompass import llm


class _Down(Exception):
    pass


def _quiet(monkeypatch):
    seen = []
    monkeypatch.setattr(llm.modelchain, "record", lambda model, outcome: seen.append((model, outcome)))
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())
    return seen


def _raising(exc):
    def call(build_call, model, timeout):
        raise exc
    return call


def test_detects_requests_that_never_reached_google():
    ConnectError = type("ConnectError", (Exception,), {})
    assert llm._no_response_from_model(ConnectError("[Errno 11001] getaddrinfo failed"))
    assert llm._no_response_from_model(OSError("[Errno 10013] blocked"))
    assert llm._no_response_from_model(RuntimeError("getaddrinfo failed"))
    assert not llm._no_response_from_model(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert not llm._no_response_from_model(RuntimeError("503 UNAVAILABLE"))
    assert not llm._no_response_from_model(TimeoutError("no answer in 600s"))


def test_a_network_failure_is_not_a_counted_attempt_and_not_a_model_failure(monkeypatch):
    seen = _quiet(monkeypatch)
    ConnectError = type("ConnectError", (Exception,), {})
    monkeypatch.setattr(llm, "_NET_WAIT_MAX_SECONDS", 0)
    monkeypatch.setattr(llm, "_call_with_timeout", _raising(ConnectError("[Errno 11001] getaddrinfo failed")))
    before = llm.api_calls_made()
    with pytest.raises(ConnectError):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")
    assert llm.api_calls_made() == before      # refunded: the retry queue sees no real attempt
    assert seen == []                          # and the model's health is untouched


def test_a_real_model_error_still_counts(monkeypatch):
    seen = _quiet(monkeypatch)
    monkeypatch.setattr(llm, "_call_with_timeout", _raising(RuntimeError("503 UNAVAILABLE")))
    before = llm.api_calls_made()
    with pytest.raises(RuntimeError):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")
    assert llm.api_calls_made() == before + 1
    assert seen == [("m", "fail")]


def test_a_dropped_connection_is_retried_at_once_until_it_comes_back(monkeypatch):
    seen = _quiet(monkeypatch)
    ConnectError = type("ConnectError", (Exception,), {})
    pauses, calls = [], []
    monkeypatch.setattr(llm.time, "sleep", lambda s: pauses.append(s))

    def flaky(build_call, model, timeout):
        calls.append(1)
        if len(calls) <= 3:
            raise ConnectError("[Errno 11001] getaddrinfo failed")
        return "answer"

    monkeypatch.setattr(llm, "_call_with_timeout", flaky)
    before = llm.api_calls_made()
    assert llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t") == ("answer", "m")
    assert len(calls) == 4 and pauses == [5, 10, 20]
    assert llm.api_calls_made() == before + 1          # one real request in the end
    assert seen == [("m", "ok")]


def test_a_503_is_not_retried_in_a_loop(monkeypatch):
    seen = _quiet(monkeypatch)
    calls = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("must not wait and retry a 503 here"))

    def overloaded(build_call, model, timeout):
        calls.append(1)
        raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(llm, "_call_with_timeout", overloaded)
    with pytest.raises(RuntimeError):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")
    assert len(calls) == 1
