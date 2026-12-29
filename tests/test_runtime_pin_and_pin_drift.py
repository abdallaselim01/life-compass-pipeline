from lifecompass import deps_update, runtime


def test_a_pin_newer_than_what_runs_is_drift_and_an_equal_or_older_one_is_not(monkeypatch, tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("python-dotenv==1.2.5\nrequests==2.0.0\n", encoding="utf-8")
    monkeypatch.setattr(deps_update, "_REQUIREMENTS", requirements)
    monkeypatch.setattr(deps_update, "current_versions", lambda: {"python-dotenv": "1.2.4", "requests": "2.1.0"})
    assert deps_update.pin_drift() == "python-dotenv==1.2.5"


def test_a_venv_that_follows_the_moving_folder_is_pinned_to_the_newest_patch(tmp_path):
    for name in ("cpython-3.15-windows-x86_64-none", "cpython-3.15.3-windows-x86_64-none"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "python.exe").write_bytes(b"")
    venv = tmp_path / "venv"
    venv.mkdir()
    runtime.write_cfg(venv, f"home = {tmp_path / 'cpython-3.15-windows-x86_64-none'}\nversion_info = 3.15\n")
    assert runtime.newer_patch(venv) == tmp_path / "cpython-3.15.3-windows-x86_64-none"
