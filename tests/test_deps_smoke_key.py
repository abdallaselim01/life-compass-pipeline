"""The live library check uses a key Google has not closed, so a used-up first key does not make it inconclusive."""
from lifecompass import deps_smoke


def test_the_first_open_key_is_used(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "first")
    monkeypatch.setenv("GEMINI_API_KEY_3", "third")
    assert deps_smoke._open_key(["m"], {}, 100) == "first"
    assert deps_smoke._open_key(["m"], {"m": 200}, 100) == "third"
    assert deps_smoke._open_key(["m"], {"m": 50}, 100) == "first"
    assert deps_smoke._open_key(["m"], {"m": 200, "key3:m": 200}, 100) == "first"
