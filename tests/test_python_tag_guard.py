"""A library set built for another Python is never put on the path (the compiled libraries would not load): upgrading Python is safe."""
from lifecompass import _active_deps_dir, deps_update as du, python_tag


def _set(base, name, tag):
    (base / name).mkdir(parents=True)
    if tag is not None:
        (base / name / "PYTHON_TAG").write_text(tag, encoding="utf-8")
    (base / "ACTIVE").write_text(name, encoding="utf-8")


def test_a_set_of_this_python_is_used(tmp_path):
    _set(tmp_path, "set_1", python_tag())
    assert _active_deps_dir(root=tmp_path, override="") == tmp_path / "set_1"


def test_a_set_of_another_python_is_ignored(tmp_path):
    _set(tmp_path, "set_1", "cp2")
    assert _active_deps_dir(root=tmp_path, override="") is None


def test_a_set_that_does_not_say_which_python_is_ignored(tmp_path):
    _set(tmp_path, "set_1", None)
    assert _active_deps_dir(root=tmp_path, override="") is None


def test_the_checks_own_override_still_wins(tmp_path):
    assert _active_deps_dir(root=tmp_path, override=str(tmp_path / "x")) == tmp_path / "x"


def test_a_new_set_is_stamped_with_this_python(monkeypatch, tmp_path):
    class R:
        returncode, stdout, stderr = 0, "", ""
    monkeypatch.setattr(du, "ROOT", tmp_path / "vendor_deps")
    monkeypatch.setattr(du.subprocess, "run", lambda *a, **k: R())
    ok, _ = du._install(tmp_path / "set_x", {"foo": "1.2.3"})
    assert ok and (tmp_path / "set_x" / "PYTHON_TAG").read_text(encoding="utf-8") == python_tag()


def test_a_failed_install_leaves_no_stamp(monkeypatch, tmp_path):
    class R:
        returncode, stdout, stderr = 1, "", "boom"
    monkeypatch.setattr(du, "ROOT", tmp_path / "vendor_deps")
    monkeypatch.setattr(du.subprocess, "run", lambda *a, **k: R())
    ok, _ = du._install(tmp_path / "set_x", {"foo": "1.2.3"})
    assert not ok and not (tmp_path / "set_x" / "PYTHON_TAG").exists()