"""A 503 or 429 is an expected answer: its message is logged, its traceback is not. Any other failure keeps the traceback."""
import pytest

from lifecompass import llm


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


@pytest.mark.parametrize("code, traced", [(503, False), (429, False), (500, True)])
def test_traceback_only_for_unexpected_errors(monkeypatch, code, traced):
    blocks, details = [], []
    monkeypatch.setattr(llm, "_block", lambda name, text: blocks.append(name))
    monkeypatch.setattr(llm, "_detail", details.append)
    monkeypatch.setattr(llm.modelchain, "record", lambda *_: None)
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())

    def call(build_call, model, timeout):
        raise ApiError(code)

    monkeypatch.setattr(llm, "_call_with_timeout", call)
    with pytest.raises(ApiError):
        llm._generate_with_fallback(["m"], lambda m: None, log=lambda *_: None, context="t")
    assert any(f"{code} error" in line for line in details)
    assert any(name.startswith("TRACEBACK") for name in blocks) is traced
