"""The keys are named for the person by their order among the keys that are set (keys.py): ten keys read "1 ... 10", not "الأساسي, 3 ... 11"."""
from lifecompass import keys


def _set(monkeypatch, names):
    for env_name, _tag, _label in keys.all_slots():
        monkeypatch.delenv(env_name, raising=False)
    for name in names:
        monkeypatch.setenv(name, "x")


def test_ten_keys_without_the_retired_backup_are_numbered_one_to_ten(monkeypatch):
    _set(monkeypatch, ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{n}" for n in range(3, 12)])
    configured = keys.configured_slots()
    assert [label for _e, _t, label in configured] == ["مفتاح 1 (الأساسي)"] + [f"مفتاح {n}" for n in range(2, 11)]
    assert [t for _e, t, _l in configured] == [""] + [f"key{n}:" for n in range(3, 12)]          # the tags (quota state) are not renamed
    assert keys.count() == 10


def test_a_backup_that_is_set_is_the_second_key_and_the_numbers_stay_in_order(monkeypatch):
    _set(monkeypatch, ["GEMINI_API_KEY", "GEMINI_API_KEY_BACKUP", "GEMINI_API_KEY_5"])
    assert [(e, l) for e, _t, l in keys.configured_slots()] == [
        ("GEMINI_API_KEY", "مفتاح 1 (الأساسي)"), ("GEMINI_API_KEY_BACKUP", "مفتاح 2"), ("GEMINI_API_KEY_5", "مفتاح 3")]


def test_only_the_first_key_is_always_configured_and_a_key_that_is_not_set_is_named_by_its_variable(monkeypatch):
    _set(monkeypatch, [])
    assert [e for e, _t, _l in keys.configured_slots()] == ["GEMINI_API_KEY"]
    labels = {e: l for e, _t, l in keys.all_slots()}
    assert labels["GEMINI_API_KEY_7"] == "GEMINI_API_KEY_7 (مش متضاف)"