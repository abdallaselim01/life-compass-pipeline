from types import SimpleNamespace

from lifecompass import health


def _run(monkeypatch, value):
    monkeypatch.setattr(health, "task_files", lambda: {"LifeCompass Retry Pending": None, "LifeCompass Health Check": None})
    monkeypatch.setattr(health, "_powershell", lambda *a, **k: SimpleNamespace(returncode=0, stdout=value))
    return health.check_task_results()


def test_a_failed_last_run_is_reported_once_and_not_for_the_health_task_itself(monkeypatch):
    assert len(_run(monkeypatch, "1")) == 1


def test_success_and_still_running_are_not_failures(monkeypatch):
    assert _run(monkeypatch, "0") == [] and _run(monkeypatch, "267009") == []
