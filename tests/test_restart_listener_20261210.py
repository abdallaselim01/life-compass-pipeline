from pathlib import Path

from lifecompass import liveness

ROOT = Path(__file__).resolve().parents[1]


def test_restart_script_restarts_through_liveness_and_so_records_a_reason(monkeypatch, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("restart_listener", ROOT / "scripts" / "restart_listener.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []
    monkeypatch.setattr(liveness, "restart", lambda: calls.append(1) or "restarted")
    mod.main()
    assert calls == [1]
    assert "restarted" in capsys.readouterr().out


def test_deliberate_stop_leaves_a_reason_in_the_run_marker(tmp_path):
    import json
    marker = tmp_path / "listener_run.json"
    marker.write_text(json.dumps({"pid": 77, "started": 1.0}), encoding="utf-8")
    liveness._note_stop(77, "stopped on purpose by liveness (a restart, or a listener that did not answer)", path=marker)
    assert "on purpose" in json.loads(marker.read_text(encoding="utf-8"))["stopped_reason"]