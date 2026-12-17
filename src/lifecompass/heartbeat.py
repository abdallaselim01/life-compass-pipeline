"""
Liveness marks of the scheduled tasks (user request 2026-12-12, from the review of the status page).

The status page used to know only whether the listener is up. A task that Task Scheduler no longer starts (disabled, broken action, a
machine that slept) looked exactly like a task with nothing to do, so the page kept promising "the next attempt is in a minute" for a
retry task that was not running. Each task now writes one small file, data/heartbeat_<task>.json = {"at": epoch, "pid": pid}, the moment
it starts, and the page compares its age with how often Task Scheduler starts that task.

One file per task, written by that task only (no shared file, so two processes can never overwrite each other), replaced atomically.
Nothing here touches the database: a mark every minute would otherwise make the daily database copy think the data changed.
Standard library only; every function here is silent about errors: a mark that cannot be written never stops the task that writes it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# task -> (name shown on the page, how often Task Scheduler starts it, in seconds). Mirrors windows_config/scheduled_tasks/*.xml
# (<Interval>); tests/test_status_v3_20261212.py compares the two, so a changed schedule cannot silently leave the page wrong.
TASKS = {
    "retry_pending": ("retry pending", 60),
    "watchdog": ("listener watchdog", 300),
    "resurface": ("random resurfacing", 3600),
    "health_check": ("health check", 3600),
}

STALE_AFTER_PERIODS = 3          # a task is late once it has not started for this many periods ...
STALE_EXTRA_SECONDS = 60         # ... plus this much, for Task Scheduler's own jitter
PID_TRUST_SECONDS = 6 * 3600     # a mark older than this is never "still running": a process number can be reused by another program


def _file(name: str, directory: Path | None = None) -> Path:
    return Path(directory or DATA_DIR) / f"heartbeat_{name}.json"


def beat(name: str, directory: Path | None = None) -> None:
    """The task `name` has just started. Never raises."""
    try:
        target = _file(name, directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"at": time.time(), "pid": os.getpid()}), encoding="utf-8")
        os.replace(tmp, target)
    except Exception:  # noqa: BLE001 -- a mark must never stop the task
        pass


def read(name: str, directory: Path | None = None) -> dict | None:
    """{"at", "pid"} of the last start of `name`, or None when it never wrote one (or the file cannot be read)."""
    try:
        data = json.loads(_file(name, directory).read_text(encoding="utf-8"))
        return {"at": float(data["at"]), "pid": int(data.get("pid") or 0)} if isinstance(data, dict) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def limit_seconds(period: float) -> float:
    """How long a task may go without starting before it counts as late."""
    return STALE_AFTER_PERIODS * period + STALE_EXTRA_SECONDS


def snapshot(now: float | None = None, alive=None, directory: Path | None = None) -> list:
    """One row per task: {"key", "ar", "period_seconds", "age_seconds", "state"} with state
         never   -- no mark yet (new install, or the task has not started since this file was added): nothing to worry about
         running -- its process is still alive (a long run holds Task Scheduler's next start back, so a long run is not "late")
         ok      -- it started within its limit
         stale   -- it has not started for longer than its limit: Task Scheduler is not starting it
    `alive(pid) -> bool` tells whether a process still exists (the page passes pipeline._pid_alive); without it only the age counts."""
    now = time.time() if now is None else now
    rows = []
    for key, (ar, period) in TASKS.items():
        mark = read(key, directory)
        if mark is None:
            state, age = "never", None
        else:
            age = max(0.0, now - mark["at"])
            if alive is not None and mark["pid"] and age <= PID_TRUST_SECONDS and alive(mark["pid"]):
                state = "running"
            elif age > limit_seconds(period):
                state = "stale"
            else:
                state = "ok"
        rows.append({"key": key, "ar": ar, "period_seconds": period, "age_seconds": None if age is None else int(age), "state": state})
    return rows
