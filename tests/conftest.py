import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Tests write to logs/tests.log, never to the real logs/lifecompass.log.
os.environ["LIFECOMPASS_LOG_NAME"] = "tests.log"
# Tests never read the real config.toml: every tunable is its built-in default (a file that does not exist).
os.environ["LIFECOMPASS_CONFIG"] = str(ROOT / "tests" / "_no_config.toml")
# The test log is moved (never deleted) to logs/archive once it is over 1 MB, at the start of a session (every run adds about 260 KB).
from lifecompass import logging_setup  # noqa: E402  (after the two settings above, which it reads)
logging_setup.rotate_if_large(logging_setup.MASTER_LOG_PATH, max_bytes=1024 * 1024)


@pytest.fixture(autouse=True)
def _dispose_for_real(monkeypatch):
    """Test files are deleted outright: a test run must not fill the Recycle Bin."""
    monkeypatch.setenv("LIFECOMPASS_DISPOSAL", "delete")


@pytest.fixture(autouse=True)
def _isolated_call_timings(tmp_path, monkeypatch):
    """The recorded call times of the tests never touch (or read) the real data/call_timings.json."""
    from lifecompass import llm
    monkeypatch.setattr(llm, "_TIMINGS_PATH", tmp_path / "call_timings.json")
    yield


@pytest.fixture(autouse=True)
def _isolated_model_chain(tmp_path, monkeypatch):
    """The model list, its cache and the models' health never touch the real data/ files, and Google is never asked."""
    from lifecompass import modelchain
    monkeypatch.setattr(modelchain, "_CACHE_PATH", tmp_path / "models_cache.json")
    monkeypatch.setattr(modelchain, "_HEALTH_PATH", tmp_path / "model_health.json")
    monkeypatch.setattr(modelchain, "_list_remote", lambda: [])
    yield


@pytest.fixture(autouse=True)
def _isolated_log_archive(tmp_path, monkeypatch):
    """A test that rotates the log (the health run does) moves it into a temporary archive, never into the real logs/archive."""
    from lifecompass import logging_setup
    monkeypatch.setattr(logging_setup, "ARCHIVE_DIR", tmp_path / "log_archive")
    yield


@pytest.fixture(autouse=True)
def _isolated_maintenance(tmp_path, monkeypatch):
    """Health and yt-dlp state never touch the real data/ files, and a test never reaches PyPI or installs anything."""
    from lifecompass import health, ytdlp_update
    monkeypatch.setattr(health, "_STATE_PATH", tmp_path / "health_state.json")
    monkeypatch.setattr(ytdlp_update, "_STATE_PATH", tmp_path / "ytdlp_state.json")
    monkeypatch.setattr(ytdlp_update, "update_after_failure", lambda: False)
    monkeypatch.setattr(ytdlp_update, "maybe_update", lambda: "")
    from lifecompass import deps_update          # the library updater: no PyPI, no pip, no listener restart from any test of the health run
    monkeypatch.setattr(deps_update, "_STATE_PATH", tmp_path / "deps_state.json")
    monkeypatch.setattr(deps_update, "maybe_update", lambda: "")
    monkeypatch.setattr(deps_update, "restart_if_pending", lambda: "")
    from lifecompass import runtime_update       # no real uv and no change to .venv from any test of the health run
    monkeypatch.setattr(runtime_update, "maybe_update", lambda: "")
    yield


@pytest.fixture(autouse=True)
def _isolated_housekeeping(tmp_path, monkeypatch):
    """The daily DB snapshot and the retention sweep of a health run work in a temporary folder, never on the real data/ and backups/; the
    credential check never reaches Telegram or Google; the yt-dlp info memory starts empty in every test."""
    from lifecompass import audio, health, retention, snapshots
    monkeypatch.setattr(snapshots, "_DB_PATH", tmp_path / "hk" / "principles.db")
    monkeypatch.setattr(snapshots, "_SNAP_DIR", tmp_path / "hk" / "backups" / "db_daily")
    monkeypatch.setattr(retention, "PROJECT_ROOT", tmp_path / "hk")
    monkeypatch.setattr(health, "check_credentials", lambda: [])
    audio._info_cache.clear()
    yield
    audio._info_cache.clear()


@pytest.fixture(autouse=True)
def _isolated_heartbeats(tmp_path, monkeypatch):
    """The scheduled tasks' liveness marks of a test go to a temporary folder, never to the real data/heartbeat_*.json."""
    from lifecompass import heartbeat
    monkeypatch.setattr(heartbeat, "DATA_DIR", tmp_path / "heartbeats")
    yield


@pytest.fixture(autouse=True)
def _isolated_run_records(tmp_path, monkeypatch):
    """The run records (runstate) of a test go to a temporary folder, and no run of an earlier test is still "current" in this thread."""
    from lifecompass import runstate
    monkeypatch.setattr(runstate, "DATA_DIR", tmp_path / "runstate")
    runstate._local.stack = []
    yield
    runstate._local.stack = []


@pytest.fixture(autouse=True)
def _restore_real_model_backend():
    """Every test starts and ends with the real model backend restored."""
    from lifecompass import llm
    llm.set_test_backend()
    yield
    llm.set_test_backend()


def pytest_configure(config):
    config.addinivalue_line("markers", "own_domain_backend: the test supplies its own answers for the domain stage (no default answer is added)")
    config.addinivalue_line("markers", "real_model_policy: the test checks which models a stage may run on (config.toml [models] only_family_for stays on)")


@pytest.fixture(autouse=True)
def _domain_stage_default_answer(request, monkeypatch):
    """Most tests fake the model for extract only. The domain stage (domains.py) is another model call: unless a test says it has its
    own backend for it (marker own_domain_backend), every principle of the request gets the domain "Self", so those tests need not
    know that the stage exists."""
    if request.node.get_closest_marker("own_domain_backend"):
        yield
        return
    import re as _re
    from lifecompass import domains, llm
    original = llm.set_test_backend

    def wrapped(json=None, audio=None):
        if json is not None:
            inner = json

            def with_domain(prompt, schema, system, context):
                if schema is domains.DomainResult:
                    count = len(_re.findall(r"^\d+\. ", prompt.split("=== PRINCIPLES ===")[-1], flags=_re.M))
                    return domains.DomainResult(items=[domains.DomainItem(n=i, domain="Self") for i in range(1, count + 1)])
                return inner(prompt, schema, system, context)
            json = with_domain
        original(json=json, audio=audio)

    monkeypatch.setattr(llm, "set_test_backend", wrapped)
    yield


@pytest.fixture(autouse=True)
def _no_model_policy_unless_asked(request, monkeypatch):
    """config.toml [models] only_family_for keeps the extraction on the Hydrogen family. The many tests that fake a model chain with made-up
    model names are about the chain, not about that policy, so it is switched off for them; marker real_model_policy leaves it on."""
    if request.node.get_closest_marker("real_model_policy"):
        yield
        return
    from lifecompass import tunables
    real = tunables.get_words
    monkeypatch.setattr(tunables, "get_words",
                        lambda section, key: [] if (section, key) == ("models", "only_family_for") else real(section, key))
    yield


@pytest.fixture(autouse=True)
def _isolated_gemini_quota_state(tmp_path, monkeypatch):
    """The exhausted-model flags and the daily request counter of the tests never touch the real data/ files."""
    from lifecompass import llm
    monkeypatch.setattr(llm, "_GEMINI_STATE_PATH", tmp_path / "gemini_exhausted_state.json")
    monkeypatch.setattr(llm, "_GEMINI_USAGE_PATH", tmp_path / "gemini_usage_state.json")
    yield


@pytest.fixture(autouse=True)
def _no_real_credentials(monkeypatch):
    """The real keys and bot token that listener.py / cli.py load from .env into the process never reach a test: a test sees only the
    keys it sets itself (so the key-count assumptions hold on any machine), and none can send a real Telegram message or call Google."""
    from lifecompass import keys
    for env_name, _tag, _label in keys.all_slots():
        monkeypatch.delenv(env_name, raising=False)
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        monkeypatch.delenv(name, raising=False)
    yield


def pytest_sessionfinish(session, exitstatus):
    session.config._all_passed = exitstatus == 0


def pytest_unconfigure(config):
    """After a fully passing run nothing of the scratch folder is kept. Pytest removes a passed test's own folder while files in it
    can still be open (a log handler, a database) or read-only (git objects), which Windows refuses, so the rest goes here, once
    everything is closed. A failed run keeps its folders for debugging."""
    import gc
    import logging
    import os
    import shutil
    import stat
    from pathlib import Path

    if not getattr(config, "_all_passed", False) or not config.option.basetemp:
        return
    root, base = Path(config.rootpath).resolve(), Path(config.option.basetemp).resolve()
    if root not in base.parents or not base.is_dir():
        return
    logging.shutdown()
    gc.collect()
    for path in base.rglob("*"):
        if path.is_file() and not path.is_symlink():
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    shutil.rmtree(base, ignore_errors=True)
    if base.exists():
        print(f"\ntest scratch folder could not be removed completely: {base}")


@pytest.fixture(autouse=True)
def _close_run_logs_left_open():
    """A test that opens a run log and does not close it would keep its file open (and later tests writing into it)."""
    from lifecompass import runlog
    before = len(runlog._sinks)
    yield
    for sink in runlog._sinks[before:]:
        owner = getattr(sink, "__self__", None)
        if hasattr(owner, "close"):
            owner.close("closed at the end of the test")
        else:
            runlog.clear_sink(sink)
