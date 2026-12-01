"""config.toml [language] unclear_marker: the marker is a setting, and the shipped one is the one the shipped prompts name."""
from lifecompass import tunables


def _config(tmp_path, monkeypatch, text):
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("LIFECOMPASS_CONFIG", str(path))


def test_the_default_marker_is_the_one_in_the_prompts():
    for name in ("transcribe_prompt.txt", "extract_prompt.txt", "standalone_image_caption_prompt.txt"):
        text = (tunables.PROJECT_ROOT / "prompts" / name).read_text(encoding="utf-8")
        assert tunables.DEFAULT_UNCLEAR_MARKER in text


def test_a_marker_from_config_is_used(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[language]\nunclear_marker = "[unclear]"\n')
    assert tunables.get_unclear_marker() == "[unclear]"


def test_a_value_that_is_not_a_bracketed_text_is_ignored(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[language]\nunclear_marker = ""\n')
    assert tunables.get_unclear_marker() == tunables.DEFAULT_UNCLEAR_MARKER
