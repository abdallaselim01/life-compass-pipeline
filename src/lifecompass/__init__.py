import os
import sys
from pathlib import Path

# No __pycache__ is written by any entry point of the system (the listener, the scheduled tasks, the scripts): the bytecode is
# compiled in memory at each start, which costs milliseconds, and no generated files appear in the project (design decision 2026-11-19).
sys.dont_write_bytecode = True


def _active_deps_dir(root=None, override=None):
    """The folder of the library set in use (vendor_deps/<name in vendor_deps/ACTIVE>), or None when there is none (the libraries
    installed for Python are used). LIFECOMPASS_DEPS_DIR names a folder directly: the checks of deps_update.py use it to try a new set
    before it is switched on. See deps_update.py (2026-11-28)."""
    if override is None:
        override = os.environ.get("LIFECOMPASS_DEPS_DIR")
    if override:
        return Path(override)
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2] / "vendor_deps"
    try:
        name = (base / "ACTIVE").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not name or name != Path(name).name:
        return None
    folder = base / name
    return folder if folder.is_dir() else None


# BEFORE any library is imported: the entry points import this package first (scripts: `import lifecompass` ahead of dotenv).
_deps = _active_deps_dir()
if _deps is not None and str(_deps) not in sys.path:
    sys.path.insert(0, str(_deps))
