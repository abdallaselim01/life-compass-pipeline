from lifecompass import status


def test_a_run_stopped_after_a_good_request_is_not_a_fault(tmp_path, monkeypatch):
    log = tmp_path / "20261228_100000_a.log"
    log.write_text("url=x\n", encoding="utf-8")
    monkeypatch.setattr(status, "_attempts_of", lambda info, open_run: [{"kind": "ok"}])
    assert status._run_info(log)["kind"] == "stopped"
    assert status._repeat({"runs": [{"kind": "other"}, {"kind": "stopped"}]}) is None
