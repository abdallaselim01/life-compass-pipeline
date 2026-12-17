"""
Restarts the listener ON PURPOSE (for example after a code change) and records why, so its next start does not report the stop as an
unexplained one ("ended without recording a reason"). A plain `taskkill` leaves no reason; this does (liveness.restart -> _note_stop).

Usage:  .venv/Scripts/python.exe scripts/restart_listener.py
"""
import sys
sys.dont_write_bytecode = True   # BEFORE the package is imported: its own __init__ cannot stop the first .pyc being written (audit 2026-11-22)
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lifecompass import liveness   # standard library only inside


def main() -> None:
    print(liveness.restart())


if __name__ == "__main__":
    main()
