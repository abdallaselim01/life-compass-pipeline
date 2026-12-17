import os
import subprocess

from lifecompass import health


def _git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_DATE="2020-01-01T00:00:00", GIT_COMMITTER_DATE="2020-01-01T00:00:00",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=env)


def _project(tmp_path):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("one\n", encoding="utf-8")
    mirror = root / "github_public"
    (mirror / "src").mkdir(parents=True)
    (mirror / "src" / "a.py").write_text("one\n", encoding="utf-8")
    _git(mirror, "init", "-q")
    _git(mirror, "add", "-A")
    _git(mirror, "commit", "-q", "-m", "m")
    return root, mirror


def test_no_mirror_means_no_report(tmp_path):
    assert health.mirror_drift(root=tmp_path, mirror=tmp_path / "none") == ""


def test_a_file_changed_after_the_last_public_commit_is_reported_and_nothing_is_touched(tmp_path):
    root, mirror = _project(tmp_path)
    assert health.mirror_drift(root, mirror) == ""                 # same content: touched files that still match are not behind
    (root / "src" / "a.py").write_text("two\n", encoding="utf-8")
    (root / "src" / "b.py").write_text("new\n", encoding="utf-8")  # not in the mirror at all
    text = health.mirror_drift(root, mirror)
    assert "2 file(s)" in text and "src/a.py" in text and "report only" in text
    assert (mirror / "src" / "a.py").read_text(encoding="utf-8") == "one\n"   # the mirror was not changed
    assert not (mirror / "src" / "b.py").exists()