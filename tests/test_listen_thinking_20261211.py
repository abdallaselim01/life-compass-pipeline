"""Listen asks Hydrogen at HIGH, the other stages keep the family's XHIGH (design decision 2026-12-11). Evidence: logs/20261211_*.log, every
listen reply that reached us at XHIGH was cut with no text (thoughts_token_count 65,537-65,540 of the 65,536 limit). No model is called."""
from google.genai import types

from lifecompass import llm


def test_listen_is_sent_at_high_and_the_other_stages_keep_the_family_level():
    assert llm.thinking_level_for("gemini-4-hydrogen", "listen") == "HIGH"
    for stage in ("extract", "domain", "match", "caption"):
        assert llm.thinking_level_for("gemini-4-hydrogen", stage) == "XHIGH", stage
    assert llm.thinking_level_for("gemini-4-hydrogen") == "XHIGH"                    # no stage: the family's level, as before
    assert llm.thinking_level_for("gemini-3.8-flash", "listen") == "HIGH"


def test_the_listen_settings_say_so_and_so_the_fingerprint_follows(monkeypatch):
    s = llm.request_settings("listen")
    assert s["thinking_level"] == "HIGH" and s["thinking_level_by_family"] == {}
    assert llm.request_settings("extract")["thinking_level_by_family"] == {"hydrogen": "XHIGH", "helium": "XHIGH"}
    with_override = llm.settings_fp("listen")
    monkeypatch.setattr(llm, "_THINKING_LEVEL_BY_STAGE", {})
    assert llm.request_settings("listen")["thinking_level_by_family"] == {"hydrogen": "XHIGH", "helium": "XHIGH"}
    assert llm.settings_fp("listen") != with_override                                # the level that is sent is part of the stage's fingerprint


def _config(level):
    return types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, level)))


def test_the_call_for_listen_goes_out_with_the_config_it_was_given_and_extract_gets_xhigh():
    seen = {}

    def send_for(name):
        def send(cfg):
            seen[name] = cfg.thinking_config.thinking_level
            return "ok"
        return send

    llm.call_with_model_thinking(send_for("listen"), "gemini-4-hydrogen", _config("HIGH"), "listen")
    llm.call_with_model_thinking(send_for("extract"), "gemini-4-hydrogen", _config("HIGH"), "extract")
    assert seen["listen"] == types.ThinkingLevel.HIGH and seen["extract"] == types.ThinkingLevel.XHIGH


def test_a_call_context_is_mapped_to_its_stage():
    assert llm._stage_of("listen") == "listen"
    assert llm._stage_of("extract[1]") == "extract"
    assert llm._stage_of("domain[1]") == "domain"
    assert llm._stage_of("match_principles_to_images") is None and llm._stage_of("") is None and llm._stage_of(None) is None
