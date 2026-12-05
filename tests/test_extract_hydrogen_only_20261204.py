"""Extraction runs on the Hydrogen family only (2026-12-04, the user's order). No model is called: the model list is checked where it is made."""
import pytest

from lifecompass import llm, modelchain, tunables
from lifecompass.domains import DomainResult

pytestmark = pytest.mark.real_model_policy       # these tests are about the policy itself (see conftest)

CHAIN = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    monkeypatch.delenv("GEMINI_MODELS_LISTEN", raising=False)
    monkeypatch.setattr(modelchain, "chain", lambda: list(CHAIN))


def test_the_extraction_gets_the_hydrogen_models_only(chain):
    assert llm._get_models("extract[1]") == ["gemini-4-hydrogen"]


def test_every_other_stage_keeps_the_whole_chain(chain):
    for context in ("domain[1]", "match[1]", "caption[1]", "listen[1/5]", None):
        assert llm._get_models(context) == CHAIN


def test_a_newer_hydrogen_is_still_hydrogen_and_comes_first(chain, monkeypatch):
    monkeypatch.setattr(modelchain, "chain", lambda: ["gemini-5-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"])
    assert llm._get_models("extract[1]") == ["gemini-5-hydrogen", "gemini-4-hydrogen"]


def test_a_pin_in_env_cannot_put_another_model_in_the_extraction(chain, monkeypatch):
    monkeypatch.setenv("GEMINI_MODELS", "gemini-3.8-flash,gemini-4-hydrogen,gemini-3.6-flash")
    assert llm._get_models("extract[1]") == ["gemini-4-hydrogen"]
    assert llm._get_models("domain[1]") == ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"]


def test_emptying_the_setting_gives_back_the_old_behaviour(chain, monkeypatch):
    real = tunables.get_words
    monkeypatch.setattr(tunables, "get_words",
                        lambda section, key: [] if (section, key) == ("models", "only_family_for") else real(section, key))
    assert llm._get_models("extract[1]") == CHAIN


def test_with_no_hydrogen_available_the_stage_waits_it_never_falls_back(chain, monkeypatch):
    monkeypatch.setattr(modelchain, "chain", lambda: ["gemini-3.8-flash", "gemini-3.6-flash"])
    llm.set_test_backend()                                              # the real path, but no model can be reached from here
    with pytest.raises(llm.StageSkippedError, match="never runs on any other model"):
        llm.generate_json("prompt", DomainResult, context="extract[1]", log=lambda *a: None)


def test_the_models_the_chain_walker_receives_for_the_extraction_are_hydrogen_only(chain, monkeypatch):
    seen = []

    def spy(make_build_call, models, **kwargs):
        seen.append(list(models))
        raise llm.StageSkippedError("hydrogen is down")
    monkeypatch.setattr(llm, "_chain_with_key_failover", spy)
    llm.set_test_backend()
    with pytest.raises(llm.StageSkippedError, match="hydrogen is down"):
        llm.generate_json("prompt", DomainResult, context="extract[1]", log=lambda *a: None)
    assert seen == [["gemini-4-hydrogen"]]                              # the 3.8 and 3.6 models are never offered to the walker


def test_the_setting_is_in_config_toml_with_extract_in_it():
    assert tunables.get_words("models", "only_family_for") == ["extract"]
