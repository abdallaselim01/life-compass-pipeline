"""The accepted library versions are written back to requirements.txt, so CI and a fresh install test what runs."""
from lifecompass import deps_update


def test_exact_pins_follow_the_accepted_versions_and_the_rest_is_kept(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_bytes(b"# note: a==0.1 stays\r\nyt-dlp>=2026.11.23\r\ngoogle-genai==3.7.0   # floor\r\npytest>=9.2.0\r\n")
    assert deps_update.record_pins({"google-genai": "3.12.0", "pytest": "9.3.0"}, req)
    assert req.read_bytes() == (b"# note: a==0.1 stays\r\nyt-dlp>=2026.11.23\r\ngoogle-genai==3.12.0   # floor\r\n"
                                b"pytest>=9.2.0\r\n")
    assert not deps_update.record_pins({"google-genai": "3.12.0"}, req)
