"""Maintenance 2026-12-04: the listener leaves a marker so the next start can say why the previous one is gone."""
from lifecompass import listener


def test_first_start_has_nothing_to_report(tmp_path):
    assert listener.record_start(tmp_path / "run.json", now=1000.0, pid=11) is None


def test_a_listener_that_left_no_reason_is_reported_by_the_next_start(tmp_path):
    path = tmp_path / "run.json"
    listener.record_start(path, now=1000.0, pid=11)
    note = listener.record_start(path, now=2000.0, pid=22)
    assert note and "pid 11" in note and "without recording a reason" in note


def test_a_listener_that_recorded_its_reason_is_not_reported(tmp_path):
    path = tmp_path / "run.json"
    listener.record_start(path, now=1000.0, pid=11)
    listener.record_stop("KeyboardInterrupt", path, now=1500.0, pid=11)
    assert listener.record_start(path, now=2000.0, pid=22) is None


def test_a_stop_never_writes_into_a_newer_listeners_marker(tmp_path):
    path = tmp_path / "run.json"
    listener.record_start(path, now=1000.0, pid=11)
    listener.record_start(path, now=2000.0, pid=22)           # the newer listener has its own marker now
    listener.record_stop("late stop of the old one", path, now=2100.0, pid=11)
    assert "pid 22" in (listener.record_start(path, now=3000.0, pid=33) or "")


def test_an_unreadable_marker_never_stops_the_listener(tmp_path):
    path = tmp_path / "run.json"
    path.write_text("{ not json", encoding="utf-8")
    assert listener.record_start(path, now=1.0, pid=5) is None
    bad = tmp_path / "no_such_dir" / "x"
    bad.parent.write_text("a file where a folder is needed", encoding="utf-8")
    listener.record_stop("x", bad, pid=5)                     # must not raise

def test_a_deliberate_stop_by_liveness_is_recorded_so_the_next_start_does_not_report_it(tmp_path):
    from lifecompass import liveness
    path = tmp_path / "run.json"
    listener.record_start(path, now=1000.0, pid=11)
    liveness._note_stop(11, "stopped on purpose", path)
    assert listener.record_start(path, now=2000.0, pid=22) is None


def test_liveness_only_touches_the_marker_of_the_process_it_stops(tmp_path):
    from lifecompass import liveness
    path = tmp_path / "run.json"
    listener.record_start(path, now=1000.0, pid=22)
    liveness._note_stop(11, "stopped on purpose", path)          # another pid: the marker stays as it was
    assert listener.record_start(path, now=2000.0, pid=33) is not None
    liveness._note_stop(11, "x", tmp_path / "missing.json")      # no marker at all: no error