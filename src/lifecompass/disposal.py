"""Nothing this project removes is deleted for good: it goes to the Windows Recycle Bin.

LIFECOMPASS_DISPOSAL=delete (set by the tests only) removes for real, so a test run does not fill the Recycle Bin."""
from __future__ import annotations

import ctypes
import os
import shutil
from ctypes import wintypes
from pathlib import Path

from .logging_setup import get_logger

class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL), ("hNameMappings", ctypes.c_void_p),
                ("lpszProgressTitle", wintypes.LPCWSTR)]


_FO_DELETE = 3
_FLAGS = 0x0040 | 0x0010 | 0x0004 | 0x0400   # allow undo (Recycle Bin), no confirmation, silent, no error dialog


def recycle(path: Path | str) -> None:
    """Moves a file or folder to the Recycle Bin. A path that does not exist is fine; any other failure raises OSError."""
    target = Path(path).resolve()
    if not target.exists():
        return
    if os.environ.get("LIFECOMPASS_DISPOSAL") == "delete":
        shutil.rmtree(target) if target.is_dir() else target.unlink()
        return
    op = _SHFILEOPSTRUCTW(None, _FO_DELETE, str(target) + "\0", None, _FLAGS, False, None, None)
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if code or op.fAnyOperationsAborted or target.exists():
        raise OSError(f"could not move to the Recycle Bin (code {code}): {target}")


def discard(path: Path | str) -> None:
    """recycle() for clean-up paths: a failure is reported, never raised (the item stays and the weekly retention pass picks it up)."""
    try:
        recycle(path)
    except OSError as e:
        get_logger("disposal").warning(str(e))
