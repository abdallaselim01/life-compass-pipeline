"""The thinking level follows the model (design decision 2026-12-08: every setting at the highest level possible): Hydrogen is sent XHIGH
(live probe 2026-12-08: it accepted it; gemini-3.8-flash answered HTTP 400 "not supported"), every other model HIGH. A model that
refuses the level it is given is sent the same call again at HIGH and is remembered; any other error goes on up untouched."""
import types as pytypes

import pytest
from google.genai import types

from lifecompass import enrichment, llm

REFUSAL = ("400 INVALID_ARGUMENT. Thinking level XHIGH is not supported for this model. Please retry with other thinking level.")


@pytest.fixture(autouse=True)
def _fresh_memory_of_refusals(monkeypatch):
    monkeypatch.setattr(llm, "_thinking_refused", set())


def _chunk(text="ok"):
    return pytypes.SimpleNamespace(text=text, candidates=[], usage_metadata=None, prompt_feedback=None)


def _client(seen, refuse=(), fail_with=None):
    def stream(model, **kw):
        level = kw["config"].thinking_config.thinking_level
        seen.append((model, level))
        if fail_with is not None:
            raise RuntimeError(fail_with)
        if level == types.ThinkingLevel.XHIGH and model in refuse:
            raise RuntimeError(REFUSAL)
        return iter([_chunk()])

    def once(model, **kw):
        seen.append((model, kw["config"].thinking_config.thinking_level))
        return _chunk('{"items": []}')

    return pytypes.SimpleNamespace(models=pytypes.SimpleNamespace(generate_content_stream=stream, generate_content=once))


def _config():
    return types.GenerateContentConfig(**llm.max_quality_config_kwargs())


def test_the_level_of_each_family():
    assert llm.thinking_level_for("gemini-4-hydrogen") == "XHIGH"
    assert llm.thinking_level_for("gemini-3.8-flash") == "HIGH"
    assert llm.thinking_level_for("gemini-3.6-flash") == "HIGH"
    assert llm.thinking_level_for("m") == "HIGH"


def test_a_level_the_installed_library_does_not_know_falls_back_to_high(monkeypatch):
    monkeypatch.setattr(llm, "_THINKING_LEVEL_BY_FAMILY", {"hydrogen": "NOT_A_LEVEL"})
    assert llm.thinking_level_for("gemini-4-hydrogen") == "HIGH"


def test_the_shared_default_stays_high_and_the_family_table_is_in_the_settings():
    s = llm.request_settings()
    assert s["thinking_level"] == "HIGH" and s["thinking_level_by_family"] == {"hydrogen": "XHIGH", "helium": "XHIGH"}
    assert llm.max_quality_config_kwargs()["thinking_config"].thinking_level == types.ThinkingLevel.HIGH


def test_the_family_table_is_part_of_every_stage_fingerprint_except_listen(monkeypatch):
    # listen has its own level since 2026-12-11 (tests/test_listen_thinking_20261211.py), so the family's table is not what it is sent
    before = {s: llm.settings_fp(s) for s in llm.STAGES}
    monkeypatch.setattr(llm, "_THINKING_LEVEL_BY_FAMILY", {})
    assert all(llm.settings_fp(s) != before[s] for s in llm.STAGES if s != "listen")
    assert llm.settings_fp("listen") == before["listen"]


def test_the_stream_sends_each_model_its_own_level_and_leaves_the_shared_config_alone():
    seen, config = [], _config()
    client = _client(seen)
    llm._stream_response(client, "gemini-4-hydrogen", "x", config)
    llm._stream_response(client, "gemini-3.8-flash", "x", config)
    assert seen == [("gemini-4-hydrogen", types.ThinkingLevel.XHIGH), ("gemini-3.8-flash", types.ThinkingLevel.HIGH)]
    assert config.thinking_config.thinking_level == types.ThinkingLevel.HIGH
    assert config.max_output_tokens == 65536


def test_a_refused_level_is_sent_again_at_high_and_remembered():
    seen = []
    client = _client(seen, refuse=("gemini-4-hydrogen",))
    first = llm._stream_response(client, "gemini-4-hydrogen", "x", _config())
    assert first.text == "ok"
    assert seen == [("gemini-4-hydrogen", types.ThinkingLevel.XHIGH), ("gemini-4-hydrogen", types.ThinkingLevel.HIGH)]
    llm._stream_response(client, "gemini-4-hydrogen", "x", _config())
    assert seen[2:] == [("gemini-4-hydrogen", types.ThinkingLevel.HIGH)]            # remembered: no second refusal
    assert llm.thinking_level_for("gemini-4-hydrogen") == "HIGH"


def test_any_other_error_is_not_swallowed_and_not_retried():
    seen = []
    with pytest.raises(RuntimeError, match="503"):
        llm._stream_response(_client(seen, fail_with="503 UNAVAILABLE"), "gemini-4-hydrogen", "x", _config())
    assert seen == [("gemini-4-hydrogen", types.ThinkingLevel.XHIGH)]


def test_json_and_audio_calls_go_through_the_same_level_choice(monkeypatch):
    from lifecompass.principle_extractor import ExtractionResult
    seen = []
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())
    monkeypatch.setattr(llm, "_mark_gemini_exhausted_on_disk", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_MODELS_LISTEN", raising=False)
    monkeypatch.setenv("GEMINI_MODELS", "gemini-4-hydrogen")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    client = _client(seen)
    monkeypatch.setattr(llm, "_client", lambda backup=False: client)
    llm.generate_audio_text(b"audio", "prompt", context="listen[1/1]")
    try:
        llm.generate_json("prompt", ExtractionResult, context="extract[1]")
    except Exception:           # the fake reply may not fit the schema; only the request matters here
        pass
    assert len(seen) >= 2 and seen[0][1] == types.ThinkingLevel.HIGH and all(level == types.ThinkingLevel.XHIGH for _, level in seen[1:])   # listen at HIGH (its own level), the JSON call at XHIGH


def test_match_and_caption_send_hydrogen_the_higher_level_too(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())
    monkeypatch.setattr(llm, "_mark_gemini_exhausted_on_disk", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_MODELS_LISTEN", raising=False)
    monkeypatch.setenv("GEMINI_MODELS", "gemini-4-hydrogen")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setattr(llm, "_client", lambda backup=False: _client(seen))
    quiet = lambda *a, **k: None
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    for call in (lambda: enrichment.match_principles_to_images(["x"], [(png, "image/png")], log=quiet),
                 lambda: enrichment.caption_standalone_image((png, "image/png"), "x", log=quiet)):
        try:
            call()
        except Exception:       # only the request matters here
            pass
    assert len(seen) >= 2 and all(level == types.ThinkingLevel.XHIGH for _, level in seen)