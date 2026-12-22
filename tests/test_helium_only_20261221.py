"""All work runs on gemini-4-helium only (design decision 2026-12-21): no Hydrogen and no Flash behind it. No model is called."""
import tomllib
from pathlib import Path

import pytest

from lifecompass import llm, modelchain, tunables

pytestmark = pytest.mark.real_model_policy

GOOGLE_LIST = ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-helium", "gemini-helium", "gemini-4-neon"]


def test_the_real_config_is_helium_only():
    cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text(encoding="utf-8"))["models"]
    assert cfg["family"] == "helium" and cfg["last_resort"] == "gemini-4-helium" and cfg["after"] == []
    assert cfg["only_family_for"] == ["all"]


def test_the_chain_holds_helium_and_nothing_else_even_when_google_lists_hydrogen_and_flash(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    monkeypatch.setattr(modelchain, "_CACHE_PATH", tmp_path / "cache.json")
    monkeypatch.setattr(modelchain, "_refresh_failed_at", 0.0)
    monkeypatch.setattr(modelchain, "_list_remote", lambda: list(GOOGLE_LIST))
    assert modelchain.chain() == ["gemini-4-helium"]                      # the alias gemini-helium is not a stable family name either
    for context in ("extract[1]", "domain[1]", "match_principles_to_images[1]", "caption_standalone_image[1]", "listen[1/5]", None):
        assert llm._get_models(context) == ["gemini-4-helium"]


def test_helium_is_sent_the_highest_thinking_level_except_where_a_stage_overrides_it():
    assert llm.thinking_level_for("gemini-4-helium") == "XHIGH"
    assert llm.thinking_level_for("gemini-4-helium", stage="listen") == "HIGH"
