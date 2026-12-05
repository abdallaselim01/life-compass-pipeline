import os
import sys
from pathlib import Path

# No __pycache__ is written by any entry point of the system (the listener, the scheduled tasks, the scripts): the bytecode is
# compiled in memory at each start, which costs milliseconds, and no generated files appear in the project (design decision 2026-11-19).
sys.dont_write_bytecode = True


def python_tag() -> str:
    """The Python the running interpreter is, as in a wheel's name: cp314, cp315 ..."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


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
    if not folder.is_dir():
        return None
    # Compiled libraries (cryptography, pydantic-core ...) only load in the Python they were built for: a set that does not say it
    # was built for THIS Python (PYTHON_TAG, written when the set is made) is left alone, so upgrading Python can never put a set of
    # the old one first on the path and break every import (the machine's / the project's own libraries are used until a new set is made).
    try:
        tag = (folder / "PYTHON_TAG").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return folder if tag == python_tag() else None


# BEFORE any library is imported: the entry points import this package first (scripts: `import lifecompass` ahead of dotenv).
_deps = _active_deps_dir()
if _deps is not None and str(_deps) not in sys.path:
    sys.path.insert(0, str(_deps))
