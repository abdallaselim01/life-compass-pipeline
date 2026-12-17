"""Up to 20 Gemini keys, each its own Google project: the next key is tried when one is out of quota."""
import pytest

from lifecompass import keys, llm


@pytest.fixture
def keyed(monkeypatch):
    for name, _tag, _label in keys.all_slots():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())
    monkeypatch.setattr(llm, "_seconds_until_quota_reset", lambda now=None: 5000.0)

    def make(*names):
        for n in names:
            monkeypatch.setenv(n, "k-" + n)
    return make


def test_the_slots_are_ordered_and_only_the_set_ones_are_used(keyed):
    keyed("GEMINI_API_KEY", "GEMINI_API_KEY_BACKUP", "GEMINI_API_KEY_4", "GEMINI_API_KEY_12")
    assert [(e, t) for e, t, _ in keys.configured_slots()] == [
        ("GEMINI_API_KEY", ""), ("GEMINI_API_KEY_BACKUP", "backup:"), ("GEMINI_API_KEY_4", "key4:"), ("GEMINI_API_KEY_12", "key12:")]
    assert keys.count() == 4


def _chain(monkeypatch, behaviour):
    """behaviour(tag) -> answer text, or raises. The walker is replaced so no model is ever called."""
    used = []

    def walker(models, build_call, *, log, context, timeout, key_tag=""):
        used.append(key_tag)
        return behaviour(key_tag)

    monkeypatch.setattr(llm, "_generate_with_fallback", walker)
    monkeypatch.setattr(llm, "_client", lambda backup=False, env_name=None: env_name or ("backup" if backup else "main"))
    return used


def test_a_quota_failure_moves_on_to_the_next_key_until_one_answers(keyed, monkeypatch):
    keyed("GEMINI_API_KEY", "GEMINI_API_KEY_BACKUP", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4")

    def behaviour(tag):
        if tag != "key3:":
            llm._quota_seen[0] = True
            raise RuntimeError("429 quota")
        return ("answer", "m")

    used = _chain(monkeypatch, behaviour)
    result = llm._chain_with_key_failover(lambda client: None, ["m"], log=lambda *_: None, context="t", timeout=1)
    assert result == ("answer", "m") and used == ["", "backup:", "key3:"]      # key 4 was never touched


def test_a_failure_that_is_not_about_quota_does_not_burn_the_other_keys(keyed, monkeypatch):
    keyed("GEMINI_API_KEY", "GEMINI_API_KEY_BACKUP", "GEMINI_API_KEY_3")

    def behaviour(tag):
        raise RuntimeError("503 UNAVAILABLE")            # Google's overload, the same on every project

    used = _chain(monkeypatch, behaviour)
    with pytest.raises(RuntimeError, match="503"):
        llm._chain_with_key_failover(lambda client: None, ["m"], log=lambda *_: None, context="t", timeout=1)
    assert used == [""]


def test_when_every_key_is_out_of_quota_the_reset_time_is_known(keyed, monkeypatch):
    keyed("GEMINI_API_KEY", "GEMINI_API_KEY_BACKUP", "GEMINI_API_KEY_3")
    for tag in ("", "backup:", "key3:"):
        llm._mark_gemini_exhausted_on_disk(tag + "m")

    def behaviour(tag):
        llm._quota_seen[0] = True
        raise RuntimeError("all models of this key are flagged")

    _chain(monkeypatch, behaviour)
    with pytest.raises(RuntimeError):
        llm._chain_with_key_failover(lambda client: None, ["m"], log=lambda *_: None, context="t", timeout=1)
    assert llm.quota_blocked_until() is not None
