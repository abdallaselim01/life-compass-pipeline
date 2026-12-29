"""This project's own Python patch release.

The folder a new venv points at ("cpython-X.Y-...") is shared and moves whenever anything upgrades it. So .venv is pinned to an exact
patch folder ("cpython-X.Y.Z-...") and only this project moves it, after its own tests pass; a failure puts the previous pyvenv.cfg
back. Needs CPython's own venv launchers (python -m venv), which read pyvenv.cfg at every start.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

_EXACT = re.compile(r"cpython-(\d+)\.(\d+)\.(\d+)-windows-.+")   # stable releases only: 3.15.0rc1 does not match


def version_of(folder: Path) -> tuple | None:
    match = _EXACT.fullmatch(folder.name)
    return tuple(int(part) for part in match.groups()) if match else None


def read_cfg(venv: Path) -> str:
    return (venv / "pyvenv.cfg").read_bytes().decode("utf-8")


def write_cfg(venv: Path, text: str) -> None:
    tmp = venv / "pyvenv.cfg.tmp"
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, venv / "pyvenv.cfg")


def home_of(text: str) -> Path:
    return Path(re.search(r"(?m)^home\s*=\s*(.+?)\s*$", text).group(1))


def running_version(venv: Path) -> str:
    """The version the venv's interpreter really reports ("" when it cannot run)."""
    try:
        r = subprocess.run([str(venv / "Scripts" / "python.exe"), "-c", "import platform; print(platform.python_version())"],
                           capture_output=True, text=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip()


def newer_patch(venv: Path) -> Path | None:
    """The newest installed patch folder of the venv's own X.Y that is newer than the one it runs on (any patch, when the venv still
    follows the moving X.Y folder: it must be pinned)."""
    home = home_of(read_cfg(venv))
    current = version_of(home)
    moving = re.fullmatch(r"cpython-(\d+)\.(\d+)-windows-.+", home.name)
    if not current and not moving:
        return None
    minor = current[:2] if current else (int(moving.group(1)), int(moving.group(2)))
    found = [(version_of(d), d) for d in home.parent.iterdir() if version_of(d) and (d / "python.exe").is_file()]
    found = [(v, d) for v, d in found if v[:2] == minor and (not current or v > current)]
    return max(found)[1] if found else None


def pin(venv: Path, folder: Path) -> str:
    """Points the venv at `folder`; returns the previous pyvenv.cfg, for write_cfg() to put back."""
    old = read_cfg(venv)
    version = ".".join(map(str, version_of(folder)))
    values = {"home": str(folder), "version": version, "version_info": version, "executable": str(folder / "python.exe")}
    write_cfg(venv, re.sub(r"(?m)^(home|version|version_info|executable)(\s*=\s*)[^\r\n]*",
                           lambda m: m.group(1) + m.group(2) + values[m.group(1)], old))
    return old
