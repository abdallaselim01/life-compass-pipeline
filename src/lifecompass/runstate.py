"""
Recorded state of every run that is working right now (user request 2026-12-13: the status page must show what is happening, not guess it).

Until now the page INFERRED a run: from a queue row (which keeps the last failure while a retry works), from a run log that is still open
(which a crashed run leaves behind), from the heartbeat of a task. Each run now WRITES its own state: data/runs/<key>.json, replaced
atomically at every change, holding the process number, when the run started, the step it is at and the model request it waits for
(model, key, the wait limit, when the request was sent). The file is deleted when the run ends, so

    a file whose process is alive  = a run that is going, and exactly where it is
    a file whose process is dead   = a run that was cut off (restart, crash, power loss), known at once, not after a guess

Nothing here touches the database, and every function is silent about errors: recording must never stop the run it records.
Standard library only (the retry task, the listener and the model layer all import it).

A run belongs to the thread that began it (the model layer asks "which run am I in?" without being told), so two videos working in two
threads of the listener keep two separate records.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RUNS_DIR_NAME = "runs"

# the model layer names a request by what it is for; the page names the step
STEP_OF_CONTEXT = {"match_principles_to_images": "match", "caption_standalone_image": "caption"}

_local = threading.local()


def _dir(directory: Path | None = None) -> Path:
    return Path(directory or DATA_DIR) / RUNS_DIR_NAME


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", key)


def _write(rec: dict, directory: Path | None = None) -> None:
    folder = _dir(directory)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{_safe(rec['key'])}.json"
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    for _ in range(5):                       # a reader that has the file open can hold the replace for a moment on Windows
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            time.sleep(0.02)
    tmp.unlink(missing_ok=True)


def step_of(context: str) -> str:
    """The page's step name of a model request context such as "extract[1]" or "match_principles_to_images"."""
    name = (re.match(r"[A-Za-z_]+", context or "") or [""])[0]
    return STEP_OF_CONTEXT.get(name, name)


def _current() -> dict | None:
    stack = getattr(_local, "stack", None)
    return stack[-1] if stack else None


def begin(key: str, kind: str, video_id: str = "", title: str = "", step: str = "", directory: Path | None = None) -> None:
    """The calling thread starts a run. kind: "video" | "supplementary" | "refresh". key names the file (the video id, or a fixed name).
    Runs nest (a run that starts another one inside itself): end() closes the innermost, the outer one goes on being recorded."""
    try:
        now = time.time()
        rec = {"key": key, "kind": kind, "video_id": video_id, "title": title, "pid": os.getpid(), "started_at": now,
               "updated_at": now, "step": step, "call": None, "_dir": str(directory) if directory else None}
        if not hasattr(_local, "stack"):
            _local.stack = []
        _local.stack.append(rec)
        _write(rec, directory)
    except Exception:  # noqa: BLE001
        pass


def _update(**changes) -> None:
    try:
        rec = _current()
        if not rec:
            return
        rec.update(changes)
        rec["updated_at"] = time.time()
        _write(rec, Path(rec["_dir"]) if rec.get("_dir") else None)
    except Exception:  # noqa: BLE001
        pass


def step(name: str) -> None:
    """The run moved to another step (a step that makes no model request, such as sending to Telegram, says so here)."""
    _update(step=name)


def call_start(context: str, model: str, tag: str, limit_seconds: float) -> None:
    """A model request was just sent and the run now waits for it."""
    _update(step=step_of(context) or (_current() or {}).get("step", ""),
            call={"context": context, "model": model, "tag": tag or "", "limit_seconds": float(limit_seconds), "started_at": time.time()})


def call_end() -> None:
    """The request ended (answered, failed or timed out)."""
    if (_current() or {}).get("call"):
        _update(call=None)


def end() -> None:
    """The innermost run ended, whatever the outcome: its file is removed (history lives in the run log and the database)."""
    try:
        stack = getattr(_local, "stack", None)
        rec = stack.pop() if stack else None
        if rec:
            (_dir(Path(rec["_dir"]) if rec.get("_dir") else None) / f"{_safe(rec['key'])}.json").unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass


def read(key: str, directory: Path | None = None) -> dict | None:
    """The record of a run, or None (no record, or one that cannot be read at this moment)."""
    path = _dir(directory) / f"{_safe(key)}.json"
    for attempt in range(2):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            return rec if isinstance(rec, dict) and rec.get("pid") else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            if attempt == 0:
                time.sleep(0.02)
    return None


def read_all(directory: Path | None = None) -> list:
    """Every record on disk (alive or dead: the caller asks whether the process still exists)."""
    out = []
    try:
        for path in sorted(_dir(directory).glob("*.json")):
            rec = read(path.stem, directory)
            if rec:
                out.append(rec)
    except OSError:
        pass
    return out


def prune(max_age_seconds: float = 24 * 3600, alive=None, directory: Path | None = None) -> int:
    """Removes the records of runs whose process is gone and that nobody has touched for a day. Returns how many. Never raises."""
    removed = 0
    try:
        for rec in read_all(directory):
            if time.time() - float(rec.get("updated_at") or 0) < max_age_seconds:
                continue
            if alive is not None and alive(int(rec["pid"])):
                continue
            (_dir(directory) / f"{_safe(rec['key'])}.json").unlink(missing_ok=True)
            removed += 1
    except Exception:  # noqa: BLE001
        pass
    return removed
