"""deps_smoke.py: what this system needs from its libraries. Everything here is offline (no Gemini call, no network); it runs against the
libraries in use, so the full suite that deps_update.py runs against a NEW set doubles as the contract check of that set."""
from lifecompass import deps_smoke


def test_the_installed_libraries_offer_everything_the_system_uses():
    assert deps_smoke.contract() == []


def test_the_contract_notices_a_missing_piece(monkeypatch):
    from google.genai import types
    monkeypatch.delattr(types, "UploadFileConfig")                      # what a library version that renamed a class would look like
    problems = deps_smoke.contract()
    assert any("audio parts" in p and "UploadFileConfig" in p for p in problems)


def test_the_contract_notices_a_changed_signature(monkeypatch):
    from google import genai
    from google.genai import files
    monkeypatch.setattr(files.Files, "upload", lambda self, file: None)     # `config` is gone from the signature
    problems = deps_smoke.contract()
    assert any("client surface" in p and "files.upload" in p for p in problems)
    assert genai is not None


def test_the_test_audio_round_trips_through_the_librarys_ffmpeg_and_the_projects_duration_reader():
    audio = deps_smoke.make_test_audio()
    assert 1000 < len(audio) < 20_000                                          # about 4 KB: all the live checks send


def test_the_test_image_is_a_real_png_of_a_sensible_size():
    png = deps_smoke._png()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and png.endswith(b"IEND\xaeB`\x82") and len(png) < 1000


def test_a_busy_google_is_not_a_verdict_on_the_library():
    assert deps_smoke.TRANSIENT.search("text-stream (m): ServerError: 503 UNAVAILABLE")
    assert not deps_smoke.TRANSIENT.search("image (m): TypeError: Part.from_bytes() got an unexpected keyword argument 'media_resolution'")

def test_a_call_that_never_answers_is_a_timeout_not_a_hang():
    import time
    import pytest
    started = time.time()
    with pytest.raises(TimeoutError):
        deps_smoke._with_timeout(lambda: time.sleep(5), 0.2)
    assert time.time() - started < 2                                           # it gave up, it did not wait for the call
    assert deps_smoke.TRANSIENT.search("TimeoutError: no answer within 240s")   # and that counts as a busy Google
    assert deps_smoke._with_timeout(lambda: 42, 5) == 42
    with pytest.raises(ValueError):
        deps_smoke._with_timeout(lambda: (_ for _ in ()).throw(ValueError("x")), 5)


def test_the_live_checks_use_the_pipelines_settings_with_time_and_quota_turned_down():
    from google.genai import types
    from lifecompass import llm
    config = deps_smoke._light_config(types, llm, "caption")
    assert config.max_output_tokens == 4096                                    # the pipeline's own is 65,536
    assert config.thinking_config is not None and config.thinking_config.thinking_level == types.ThinkingLevel.LOW
