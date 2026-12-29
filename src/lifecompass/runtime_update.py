"""Moves this project's .venv to a newer Python patch release, only after the full tests and the live calls pass on it
(see runtime.py). Run by the health run, weekly like the library updater; any failure puts the previous pin back."""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

from . import deps_update, runtime, tunables
from .logging_setup import get_logger

file_log = get_logger("runtime_update")

VENV = deps_update.PROJECT_ROOT / ".venv"


def maybe_update() -> str:
    """One note when the runtime moved, "" otherwise. Never raises."""
    try:
        state = deps_update._read_state()
        if time.time() - float(state.get("runtime_check", 0) or 0) < tunables.get("maintenance", "deps_check_days") * 86400:
            return ""
        state["runtime_check"] = time.time()
        uv = shutil.which("uv")
        if uv:
            subprocess.run([uv, "python", "upgrade", f"{sys.version_info.major}.{sys.version_info.minor}"], capture_output=True,
                           creationflags=deps_update._NO_WINDOW, timeout=900)
        target = runtime.newer_patch(VENV) if VENV.is_dir() else None
        if not target:
            deps_update._write_state(state)
            return ""
        previous = runtime.pin(VENV, target)
        active = deps_update._active_name()
        folder = deps_update.ROOT / active if active else deps_update.PROJECT_ROOT / "src"
        wanted = ".".join(map(str, runtime.version_of(target)))
        if runtime.running_version(VENV) != wanted:
            runtime.write_cfg(VENV, previous)
            file_log.warning(f"runtime pin to {wanted} did not take effect (launcher ignores pyvenv.cfg): put back")
            deps_update._write_state(state)
            return ""
        try:
            ok, why = deps_update.check_tests(folder)
            if ok:
                verdict, why = deps_update.check_live_call(folder)
                ok = verdict == "pass"
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"{type(e).__name__}: {e}"
        if not ok:
            runtime.write_cfg(VENV, previous)
            file_log.warning(f"Python {target.name} not used, the previous pin is back: {why[:300]}")
            deps_update._write_state(state)
            return ""
        state["restart_pending"] = True                 # deps_update.restart_if_pending() restarts the listener when idle
        deps_update._write_state(state)
        note = "python runtime updated: " + ".".join(map(str, runtime.version_of(target)))
        file_log.info(note)
        return note
    except Exception as e:  # noqa: BLE001 -- never raises into the health run
        file_log.warning(f"runtime update did not run: {type(e).__name__}: {e}")
        return ""
