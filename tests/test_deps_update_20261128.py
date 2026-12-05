"""Library updater (2026-11-28): choosing a version, the switch, the rejection memory, the path set-up, the wiring, and the
data-saving behaviour (conditional PyPI requests, the wheel cache).

No test here reaches PyPI, pip or Google, and none restarts a listener: every outside call is replaced."""
import ast
import json
import time
from pathlib import Path

import pytest

from lifecompass import _active_deps_dir, deps_update as du, python_tag

ROOT = Path(__file__).resolve().parents[1]
_REAL_MAYBE_UPDATE = du.maybe_update          # conftest replaces these on the module for every test; the originals are kept here
_REAL_RESTART_IF_PENDING = du.restart_if_pending

DAY = 86400.0


# ---------------------------------------------------------------- choosing a version
def test_same_line_rules():
    assert du.same_line("2.13.4", "2.14.3")
    assert not du.same_line("2.13.4", "3.0.0")
    assert du.same_line("0.6.0", "0.6.3")
    assert not du.same_line("0.6.0", "0.7.0")          # for 0.x a minor version is what a major one is elsewhere
    assert not du.same_line("2.13.4", "2.14.0rc1")


def test_pick_version_takes_newest_old_enough_release_in_the_same_line():
    now = 100 * DAY
    releases = {"2.13.4": 10 * DAY, "2.14.1": 50 * DAY, "2.14.3": 80 * DAY, "2.14.4": 95 * DAY, "3.0.0": 1 * DAY, "2.15.0rc1": 1 * DAY}
    assert du.pick_version("2.13.4", releases, now, 14) == "2.14.3"        # 2.14.4 is 5 days old; 3.0.0 is another major; rc is a pre-release
    assert du.pick_version("2.14.3", releases, now, 14) is None            # nothing newer that is old enough
    assert du.pick_version("2.13.4", releases, now, 0) == "2.14.4"


def test_pick_version_never_goes_backwards_or_crosses_a_zero_minor():
    now = 100 * DAY
    assert du.pick_version("0.6.0", {"0.5.9": DAY, "0.6.0": DAY, "0.7.0": DAY, "0.8.2": DAY}, now, 14) is None
    assert du.pick_version("0.6.0", {"0.6.2": DAY, "0.7.0": DAY}, now, 14) == "0.6.2"


def test_allow_major_follows_the_newest_release_but_still_waits_for_its_age_and_skips_pre_releases():
    now = 100 * DAY
    releases = {"2.34.0": 50 * DAY, "3.6.1": 40 * DAY, "3.7.0": 99 * DAY, "4.0.0rc1": 10 * DAY}
    assert du.pick_version("2.34.0", releases, now, 3, allow_major=True) == "3.6.1"      # 3.7.0 is a day old; the rc is no release
    assert du.pick_version("2.34.0", releases, now, 3, allow_major=False) is None
    assert du.pick_version("0.6.0", {"0.8.2": 10 * DAY}, now, 3, allow_major=True) == "0.8.2"


def test_managed_packages_skips_comments_and_the_self_updating_yt_dlp(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("# a note\nyt-dlp>=2026.7.4   # own updater\ngoogle-genai==2.16.0\nPython_Dotenv==1.2.2\nrequests>=2\n", encoding="utf-8")
    assert du.managed_packages(req) == ["google-genai", "python-dotenv", "requests"]


def test_the_real_requirements_file_is_readable():
    names = du.managed_packages()
    assert "google-genai" in names and "yt-dlp" not in names


# ---------------------------------------------------------------- the path set-up
def test_active_deps_dir_follows_the_pointer(tmp_path):
    base = tmp_path / "vendor_deps"
    (base / "set_1").mkdir(parents=True)
    (base / "set_1" / "PYTHON_TAG").write_text(python_tag(), encoding="utf-8")
    assert _active_deps_dir(root=base, override="") is None                      # no pointer: the machine's libraries
    (base / "ACTIVE").write_text("set_1", encoding="utf-8")
    assert _active_deps_dir(root=base, override="") == base / "set_1"
    (base / "ACTIVE").write_text("set_gone", encoding="utf-8")
    assert _active_deps_dir(root=base, override="") is None                      # points at nothing: ignored, never an import error
    (base / "ACTIVE").write_text("..\\evil", encoding="utf-8")
    assert _active_deps_dir(root=base, override="") is None                      # a pointer cannot leave vendor_deps
    assert _active_deps_dir(root=base, override=str(tmp_path / "x")) == tmp_path / "x"   # the checks' own override wins


def test_every_script_imports_the_package_before_its_first_library():
    libraries = ("dotenv", "pydantic", "requests", "google", "imageio_ffmpeg")
    for script in (ROOT / "scripts").glob("*.py"):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        first_library = first_package = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for name in names:
                    top = name.split(".")[0]
                    if top in libraries:
                        first_library = node.lineno if first_library is None else min(first_library, node.lineno)
                    if top == "lifecompass" and isinstance(node, ast.Import) and node.col_offset == 0:
                        first_package = node.lineno if first_package is None else min(first_package, node.lineno)
        if first_library is not None:
            assert first_package is not None and first_package < first_library, f"{script.name}: `import lifecompass` must come before the first library"


# ---------------------------------------------------------------- the switch
@pytest.fixture
def world(tmp_path, monkeypatch):
    """A tmp project: one library 'foo' at 1.0.0 in use, PyPI offering 1.1.0, every outside call replaced."""
    monkeypatch.setattr(du, "ROOT", tmp_path / "vendor_deps")
    monkeypatch.setattr(du, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(du, "_STATE_PATH", tmp_path / "data" / "deps_state.json")
    monkeypatch.setattr(du, "current_versions", lambda: {"foo": "1.0.0"})
    monkeypatch.setattr(du, "fetch_releases", lambda name, cache=None: {"1.0.0": time.time() - 90 * DAY, "1.1.0": time.time() - 40 * DAY})
    calls = {"install": [], "gate": 0}

    def fake_install(folder, targets):
        folder.mkdir(parents=True)
        (folder / "marker.txt").write_text("x", encoding="utf-8")
        calls["install"].append(dict(targets))
        return True, ""

    monkeypatch.setattr(du, "_install", fake_install)
    monkeypatch.setattr(du, "gate", lambda folder, targets: (calls.__setitem__("gate", calls["gate"] + 1) or calls.get("verdict", ("pass", "ok"))))
    return calls


def test_a_passing_update_switches_the_pointer_and_asks_for_a_restart(world, tmp_path):
    note = du.update()
    assert "foo 1.0.0 -> 1.1.0" in note
    name = (tmp_path / "vendor_deps" / "ACTIVE").read_text(encoding="utf-8")
    assert (tmp_path / "vendor_deps" / name / "marker.txt").is_file()
    state = json.loads((tmp_path / "data" / "deps_state.json").read_text(encoding="utf-8"))
    assert state["restart_pending"] is True and state["versions"] == {"foo": "1.1.0"}
    assert world["install"] == [{"foo": "1.1.0"}]


def test_a_bad_set_is_not_used_and_is_remembered(world, tmp_path):
    world["verdict"] = ("bad", "tests: 3 failed")
    assert du.update() == ""
    assert not (tmp_path / "vendor_deps" / "ACTIVE").exists()
    assert list((tmp_path / "vendor_deps").glob("set_*")) == []              # the failed folder is gone
    assert "foo==1.1.0" in json.loads((tmp_path / "data" / "deps_state.json").read_text(encoding="utf-8"))["rejected"]
    world["verdict"] = ("pass", "ok")
    assert du.update() == ""                                                  # the same set is not tried again
    assert world["gate"] == 1


def test_an_inconclusive_check_changes_nothing_and_is_tried_again(world, tmp_path):
    world["verdict"] = ("inconclusive", "live calls: 503")
    assert du.update() == ""
    assert not (tmp_path / "vendor_deps" / "ACTIVE").exists()
    state = json.loads((tmp_path / "data" / "deps_state.json").read_text(encoding="utf-8"))
    assert "rejected" not in state or not state["rejected"]
    world["verdict"] = ("pass", "ok")
    assert "foo 1.0.0 -> 1.1.0" in du.update()


def test_a_new_major_version_is_followed_by_default(world, monkeypatch):
    monkeypatch.setattr(du, "fetch_releases", lambda name, cache=None: {"1.0.0": time.time() - 90 * DAY, "2.0.0": time.time() - 40 * DAY})
    assert "foo 1.0.0 -> 2.0.0" in du.update()                                # the default is "everything on the latest" (deps_allow_major = 1)


def test_nothing_newer_installs_nothing(world, monkeypatch):
    monkeypatch.setattr(du, "fetch_releases", lambda name, cache=None: {"1.0.0": time.time() - 90 * DAY, "1.0.1rc1": time.time() - 90 * DAY})
    assert du.update() == ""
    assert world["install"] == []


def test_a_release_younger_than_the_minimum_age_waits(world, monkeypatch):
    monkeypatch.setattr(du, "fetch_releases", lambda name, cache=None: {"1.0.0": time.time() - 90 * DAY, "1.1.0": time.time() - 1 * DAY})
    assert du.update() == "" and world["install"] == []                       # deps_min_age_days = 3


def test_a_failed_install_changes_nothing(world, monkeypatch, tmp_path):
    monkeypatch.setattr(du, "_install", lambda folder, targets: (False, "no network"))
    assert du.update() == ""
    assert not (tmp_path / "vendor_deps" / "ACTIVE").exists()


def test_a_lookup_that_fails_keeps_the_current_version(world, monkeypatch):
    def boom(name, cache=None):
        raise OSError("PyPI unreachable")
    monkeypatch.setattr(du, "fetch_releases", boom)
    assert du.update() == "" and world["install"] == []


def test_old_sets_are_moved_not_deleted(world, tmp_path):
    base = tmp_path / "vendor_deps"
    for name in ("set_old1", "set_old2", "set_keep"):
        (base / name).mkdir(parents=True)
    du.prune({"set_keep"})
    assert (base / "set_keep").is_dir() and not (base / "set_old1").exists()
    assert (tmp_path / "backups" / "deps_vendor_set_old1").is_dir() and (tmp_path / "backups" / "deps_vendor_set_old2").is_dir()


def test_weekly_gate(world, monkeypatch):
    du._write_state({"last_check": time.time() - 2 * DAY})
    assert _REAL_MAYBE_UPDATE() == "" and world["install"] == []             # checked 2 days ago: not due
    du._write_state({"last_check": time.time() - 8 * DAY})
    assert "foo 1.0.0 -> 1.1.0" in _REAL_MAYBE_UPDATE()


def test_restart_waits_while_a_run_is_queued_and_happens_once_when_idle(world, monkeypatch):
    from lifecompass import liveness, store
    restarts = []
    monkeypatch.setattr(liveness, "restart", lambda: restarts.append(1) or "restarted")
    du._write_state({"restart_pending": True})
    monkeypatch.setattr(store, "get_pending_retries", lambda: [object()])
    assert _REAL_RESTART_IF_PENDING() == "" and restarts == []
    monkeypatch.setattr(store, "get_pending_retries", lambda: [])
    assert _REAL_RESTART_IF_PENDING() == "listener restarted" and restarts == [1]
    assert _REAL_RESTART_IF_PENDING() == "" and restarts == [1]             # the flag is cleared: no second restart


# ---------------------------------------------------------------- data saving
class _Response:
    def __init__(self, status, payload=None, etag=""):
        self.status_code, self._payload, self.headers = status, payload, {"ETag": etag} if etag else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._payload


def _pypi_payload():
    return {"releases": {"1.0.0": [{"upload_time_iso_8601": "2026-01-01T00:00:00.000000Z"}],
                         "1.1.0": [{"upload_time_iso_8601": "2026-02-01T00:00:00.000000Z", "yanked": False}],
                         "9.9.9": [{"upload_time_iso_8601": "2026-03-01T00:00:00.000000Z", "yanked": True}],     # withdrawn
                         "2.0.0": []}}                                                                          # no files


def test_pypi_is_asked_whether_anything_changed_and_a_304_costs_nothing(monkeypatch):
    import requests
    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append(dict(headers or {}))
        return _Response(304) if (headers or {}).get("If-None-Match") == '"abc"' else _Response(200, _pypi_payload(), etag='"abc"')

    monkeypatch.setattr(requests, "get", fake_get)
    cache = {}
    first = du.fetch_releases("foo", cache)
    assert set(first) == {"1.0.0", "1.1.0"} and cache["foo"]["etag"] == '"abc"'          # withdrawn and file-less releases are left out
    second = du.fetch_releases("foo", cache)                                                # the 304: the cached releases answer
    assert set(second) == {"1.0.0", "1.1.0"} and abs(second["1.1.0"] - first["1.1.0"]) < 1
    assert seen[0] == {} and seen[1] == {"If-None-Match": '"abc"'}


def test_a_304_without_a_cached_answer_is_not_trusted(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda url, headers=None, timeout=None: _Response(200, _pypi_payload(), etag='"x"'))
    assert set(du.fetch_releases("foo", {"foo": {"etag": '"x"', "releases": {}}})) == {"1.0.0", "1.1.0"}   # an etag with no releases: asked in full


def test_the_wheel_cache_lives_in_the_project_and_installs_without_compiling(monkeypatch, tmp_path):
    monkeypatch.setattr(du, "ROOT", tmp_path / "vendor_deps")
    seen = {}

    def fake_run(args, **kw):
        seen["args"] = args

        class R:
            returncode, stdout, stderr = 0, "", ""
        return R()

    monkeypatch.setattr(du.subprocess, "run", fake_run)
    ok, _ = du._install(tmp_path / "set_x", {"foo": "1.2.3", "bar": "4.5.6"})
    args = seen["args"]
    assert ok and "--no-cache-dir" not in args and "--no-compile" in args
    assert args[args.index("--cache-dir") + 1] == str(tmp_path / "vendor_deps" / "_pipcache")
    assert "foo==1.2.3" in args and "bar==4.5.6" in args


def test_the_wheel_cache_is_moved_not_deleted_when_it_passes_its_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(du, "ROOT", tmp_path / "vendor_deps")
    monkeypatch.setattr(du, "PROJECT_ROOT", tmp_path)
    cache = tmp_path / "vendor_deps" / "_pipcache"
    cache.mkdir(parents=True)
    (cache / "wheel.whl").write_bytes(b"x" * 2_000_000)
    from lifecompass import tunables
    monkeypatch.setattr(tunables, "get", lambda section, key: 1.0 if key == "deps_cache_limit_mb" else 7.0)
    du.trim_cache()
    assert not cache.exists() and len(list((tmp_path / "backups").glob("deps_pipcache_*/wheel.whl"))) == 1
    cache.mkdir(parents=True)
    (cache / "small.whl").write_bytes(b"x")
    du.trim_cache()
    assert (cache / "small.whl").exists()                                     # under the limit: kept


def test_yt_dlp_asks_pypi_the_same_conditional_question(monkeypatch):
    import requests
    from lifecompass import ytdlp_update
    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append(dict(headers or {}))
        return _Response(304) if (headers or {}).get("If-None-Match") == '"y1"' else _Response(200, {"info": {"version": "2026.11.23"}}, etag='"y1"')

    monkeypatch.setattr(requests, "get", fake_get)
    state = {}
    assert ytdlp_update.latest_version(state) == "2026.11.23" and state["etag"] == '"y1"'
    assert ytdlp_update.latest_version(state) == "2026.11.23" and seen[1] == {"If-None-Match": '"y1"'}


# ---------------------------------------------------------------- the checks and the wiring
def test_the_import_script_is_valid_python():
    ast.parse(du._IMPORT_SCRIPT)


def test_the_checks_run_in_the_new_set_with_the_project_src_after_it(tmp_path):
    environment = du._env(tmp_path / "set_x")
    assert environment["LIFECOMPASS_DEPS_DIR"] == str(tmp_path / "set_x")
    parts = environment["PYTHONPATH"].split(";") if ";" in environment["PYTHONPATH"] else environment["PYTHONPATH"].split(":")
    assert parts[0] == str(tmp_path / "set_x") and str(du.PROJECT_ROOT / "src") in parts


def test_the_live_verdict_is_read_from_the_last_line_and_a_crash_is_not_a_pass(monkeypatch, tmp_path):
    class R:
        def __init__(self, out, err="", code=0):
            self.stdout, self.stderr, self.returncode = out, err, code

    for out, expected in (("OK text-stream m\nVERDICT pass", "pass"), ("image (m): TypeError: nope\nVERDICT bad", "bad"),
                          ("text-stream (m): ServerError: 503 UNAVAILABLE\nVERDICT inconclusive", "inconclusive")):
        monkeypatch.setattr(du, "_run", lambda args, env, timeout, _o=out: R(_o))
        assert du.check_live_call(tmp_path)[0] == expected
    monkeypatch.setattr(du, "_run", lambda args, env, timeout: R("", "Traceback ...\nImportError: boom", 1))
    assert du.check_live_call(tmp_path)[0] == "bad"                            # no verdict at all: it crashed
    monkeypatch.setattr(du, "_run", lambda args, env, timeout: R("", "ConnectionError: getaddrinfo failed", 1))
    assert du.check_live_call(tmp_path)[0] == "inconclusive"
    import subprocess

    def slow(args, env, timeout):
        raise subprocess.TimeoutExpired("x", timeout)
    monkeypatch.setattr(du, "_run", slow)
    assert du.check_live_call(tmp_path)[0] == "inconclusive"


def test_a_test_failure_is_retried_once_before_the_set_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(du, "_RETRY_PAUSE_SECONDS", 0)
    outcomes = iter([1, 0])
    runs = []

    class R:
        def __init__(self, code):
            self.returncode, self.stdout, self.stderr = code, "", "boom"

    monkeypatch.setattr(du, "_run", lambda args, env, timeout: runs.append(1) or R(next(outcomes)))
    assert du.check_tests(tmp_path) == (True, "")                              # failed once, passed on the second try: usable
    assert len(runs) == 2
    monkeypatch.setattr(du, "_run", lambda args, env, timeout: R(1))
    ok, text = du.check_tests(tmp_path)
    assert ok is False and "boom" in text                                       # failed both times: rejected


def test_transient_failures_are_told_apart_from_real_ones():
    assert du._TRANSIENT.search("gemini-4-hydrogen: ServerError: 503 UNAVAILABLE high demand")
    assert du._TRANSIENT.search("gemini-3.8-flash: ClientError: 429 RESOURCE_EXHAUSTED")
    assert not du._TRANSIENT.search("gemini-4-hydrogen: TypeError: generate_content() got an unexpected keyword argument")


def test_the_health_run_calls_the_updater_and_the_defaults_exist():
    text = (ROOT / "src" / "lifecompass" / "health.py").read_text(encoding="utf-8")
    assert "deps_update.maybe_update()" in text and "deps_update.restart_if_pending()" in text
    from lifecompass import tunables
    assert tunables.get("maintenance", "deps_check_days") == 7.0 and tunables.get("maintenance", "deps_min_age_days") == 3.0
    assert tunables.get("maintenance", "deps_allow_major") == 1.0 and tunables.get("maintenance", "deps_cache_limit_mb") == 400.0

def test_an_inconclusive_check_is_retried_in_hours_a_few_times_not_in_a_week(world, tmp_path):
    state_path = tmp_path / "data" / "deps_state.json"
    world["verdict"] = ("inconclusive", "live calls: 503")
    for attempt in (1, 2, 3):
        assert du.update() == ""
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert state["inconclusive_tries"] == attempt and state["retry_after"] > time.time() + 5 * 3600     # deps_retry_hours = 6
    assert du.update() == ""
    assert "retry_after" not in json.loads(state_path.read_text(encoding="utf-8"))                          # 4 tries (deps_retry_max): back to the weekly check


def test_the_retry_time_makes_the_check_due_before_the_week_is_over(world):
    du._write_state({"last_check": time.time() - 2 * DAY, "retry_after": time.time() - 60})
    assert "foo 1.0.0 -> 1.1.0" in _REAL_MAYBE_UPDATE()                       # not a week since the last check, but the retry time has come
    du._write_state({"last_check": time.time() - 2 * DAY, "retry_after": time.time() + 3600})
    assert _REAL_MAYBE_UPDATE() == ""                                         # retry time not yet


def test_a_pass_clears_the_retry_memory(world, tmp_path):
    du._write_state({"retry_after": time.time() - 1, "inconclusive_tries": 2})
    assert "foo 1.0.0 -> 1.1.0" in du.update()
    state = json.loads((tmp_path / "data" / "deps_state.json").read_text(encoding="utf-8"))
    assert "retry_after" not in state and state["inconclusive_tries"] == 0
