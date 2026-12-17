"""The updater's checks run in python.exe, never pythonw.exe: under pythonw the test run cannot start ffmpeg.exe, and
imageio-ffmpeg then reports "No ffmpeg exe could be found" (reproduced 2026-12-14; it had wrongly rejected a library release)."""
import sys

from lifecompass import deps_update


def _fake_folder(tmp_path, names):
    for name in names:
        (tmp_path / name).write_bytes(b"")
    return tmp_path


def test_pythonw_is_replaced_by_python_exe(tmp_path, monkeypatch):
    _fake_folder(tmp_path, ["python.exe", "pythonw.exe"])
    monkeypatch.setattr(sys, "executable", str(tmp_path / "pythonw.exe"))
    assert deps_update._console_python() == str(tmp_path / "python.exe")


def test_python_exe_is_kept(tmp_path, monkeypatch):
    _fake_folder(tmp_path, ["python.exe", "pythonw.exe"])
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    assert deps_update._console_python() == str(tmp_path / "python.exe")


def test_pythonw_without_a_twin_is_kept(tmp_path, monkeypatch):
    _fake_folder(tmp_path, ["pythonw.exe"])
    monkeypatch.setattr(sys, "executable", str(tmp_path / "pythonw.exe"))
    assert deps_update._console_python() == str(tmp_path / "pythonw.exe")


# ---- library sets built for another Python are retired by themselves (moved, never deleted)
import os
import time


def _make_set(root, name, tag, age_seconds=7200):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "lib.py").write_text("x = 1", encoding="utf-8")
    if tag is not None:
        (folder / "PYTHON_TAG").write_text(tag, encoding="utf-8")
    old = time.time() - age_seconds
    os.utime(folder, (old, old))
    return folder


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(deps_update, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(deps_update, "ROOT", tmp_path / "vendor_deps")
    (tmp_path / "vendor_deps").mkdir()
    return tmp_path / "vendor_deps"


def test_stale_set_is_moved_and_pointer_cleared(tmp_path, monkeypatch):
    root = _isolate(tmp_path, monkeypatch)
    _make_set(root, "set_old", "cp0")
    (root / "ACTIVE").write_text("set_old", encoding="utf-8")
    assert deps_update.retire_stale_sets() == ["set_old"]
    assert not (root / "set_old").exists()
    assert (tmp_path / "backups" / "deps_vendor_set_old" / "lib.py").is_file()       # moved, not deleted
    assert (root / "ACTIVE").read_text(encoding="utf-8") == ""


def test_matching_set_stays(tmp_path, monkeypatch):
    root = _isolate(tmp_path, monkeypatch)
    _make_set(root, "set_now", deps_update.python_tag())
    (root / "ACTIVE").write_text("set_now", encoding="utf-8")
    assert deps_update.retire_stale_sets() == []
    assert (root / "set_now").is_dir() and (root / "ACTIVE").read_text(encoding="utf-8") == "set_now"


def test_set_without_tag_is_stale_but_a_young_one_is_left_alone(tmp_path, monkeypatch):
    root = _isolate(tmp_path, monkeypatch)
    _make_set(root, "set_notag", None)
    _make_set(root, "set_building", None, age_seconds=60)          # a running update may still be writing this one
    assert deps_update.retire_stale_sets() == ["set_notag"]
    assert (root / "set_building").is_dir()
