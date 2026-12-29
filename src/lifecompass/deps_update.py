"""The libraries keep themselves on the latest version, the safe way and with the least data (2026-11-28: automatic updates,
then "everything on the latest version" and "as little internet as possible, I am on mobile data").

yt-dlp has its own updater (ytdlp_update.py). This one looks after the other libraries named in requirements.txt (google-genai,
pydantic, python-dotenv, requests, imageio-ffmpeg). Nothing is installed into the Python the whole machine shares (the flashcards
project uses it too): a new set of libraries goes into vendor_deps/set_<time>/ inside the project, and vendor_deps/ACTIVE names the
set in use. lifecompass/__init__.py puts that set first on the import path of every process, before any library is imported.

WHICH VERSION. Weekly (maintenance.deps_check_days), from the hourly health run, each library moves to the newest release there is:
not a pre-release, and at least maintenance.deps_min_age_days old (a brand-new release is the one most likely to be pulled again).
maintenance.deps_allow_major = 1 lets a new major version in (0 keeps the same line: same major, for 0.x the same 0.minor).

WHEN IT IS USED. A set is only switched on after every check passes (deps_smoke.py says what each one covers):
  1. every library imports from the new folder at the pinned version;
  2. the full test suite passes against it, which includes the contract test (everything this system takes from google-genai still
     exists with the same signatures; an ffmpeg round trip) -- one retry after a pause, because the first run of a freshly written
     binary can be held up by the antivirus (the very first run of this updater showed that);
  3. real Gemini calls shaped like the pipeline's own, with tiny inputs: streamed text, an image, audio inline, audio through the Files
     API. A call that fails only because Google is busy or out of quota is "inconclusive": nothing is switched and the next weekly run
     tries again. A real failure is remembered, so the same set is not tried again until a newer release changes it.
Only then ACTIVE is pointed at the new folder (one atomic file replace). Any failure leaves the working set exactly as it was.

DATA (the machine is often on mobile data). Looking for news costs nothing when there is none: PyPI is asked with If-None-Match and
answers 304 with no body (the last answer is kept in data/deps_state.json). Downloads happen only when a library of ours has a newer
release, and the wheels go through a cache inside the project (vendor_deps/_pipcache), so a library whose version did not change is
never downloaded again (imageio-ffmpeg alone is 25-30 MB); the cache is moved to backups/ when it passes maintenance.deps_cache_limit_mb.
The checks send about 20 KB.

AFTER A SWITCH the listener loads libraries once, so it is restarted when nothing is running (pending_retries is empty); if a video is
being processed the restart waits for the next hourly run. The scheduled tasks pick the new set up on their own at their next start.
Old sets are moved (never deleted) to backups/deps_vendor_<set>; one that is still in use is moved at a later run. A set that failed
(created minutes earlier, nothing points to it) goes to the Recycle Bin.
Quiet by design: everything goes to the log, nothing is sent to Telegram."""
from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .disposal import discard
from . import deps_smoke, python_tag, tunables
from .logging_setup import get_logger

file_log = get_logger("deps_update")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = PROJECT_ROOT / "vendor_deps"
POINTER = "ACTIVE"
_CACHE = "_pipcache"                                         # pip's wheel cache, inside vendor_deps (never next to the machine's)
_STATE_PATH = PROJECT_ROOT / "data" / "deps_state.json"
_REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SELF_UPDATING = {"yt-dlp"}                                   # has its own updater (ytdlp_update.py)
_MODULES = {"google-genai": "google.genai", "python-dotenv": "dotenv"}   # the others import under their own name (- becomes _)
_TRANSIENT = deps_smoke.TRANSIENT
_NEWEST_KEPT = 60                                            # releases kept per library in the PyPI answer cache


# ---------------------------------------------------------------- choosing a version (pure functions)
def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_version(version: str) -> tuple | None:
    """'2.14.3' -> (2, 14, 3). Anything with letters (a pre-release, a dev or post release) is None: never a candidate."""
    return tuple(int(part) for part in version.split(".")) if re.fullmatch(r"\d+(?:\.\d+)*", version or "") else None


def same_line(current: str, candidate: str) -> bool:
    """Same major version; for a 0.x library the same 0.minor (there, a minor version is what a major one is elsewhere)."""
    a, b = parse_version(current), parse_version(candidate)
    if not a or not b:
        return False
    width = 2 if a[0] == 0 else 1
    return a[:width] == b[:width]


def pick_version(current: str, releases: dict, now: float, min_age_days: float, allow_major: bool = False) -> str | None:
    """The newest release newer than `current` and old enough (and, unless `allow_major`, in the same line as it). `releases` is
    {version: first upload, epoch seconds}. None when there is no such release."""
    best, have = None, parse_version(current)
    for version, uploaded in releases.items():
        parsed = parse_version(version)
        if parsed is None or have is None or parsed <= have or (not allow_major and not same_line(current, version)):
            continue
        if now - uploaded < min_age_days * 86400:
            continue
        if best is None or parsed > parse_version(best):
            best = version
    return best


def managed_packages(path: Path | None = None) -> list[str]:
    """The libraries named in requirements.txt, except the ones with their own updater."""
    names: list[str] = []
    for line in (path or _REQUIREMENTS).read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
        if match and not line.lstrip().startswith("#"):
            name = _normalize(match.group(1))
            if name not in SELF_UPDATING and name not in names:
                names.append(name)
    return names


def record_pins(targets: dict, path: Path | None = None) -> bool:
    """Writes the accepted versions back into the `name==version` lines of requirements.txt, so that a fresh install and CI test
    what actually runs. Ranges (>=) and comments are left alone. True when the file changed."""
    path = path or _REQUIREMENTS
    old = path.read_bytes().decode("utf-8")

    def pin(match: re.Match) -> str:
        return match.group(1) + match.group(2) + targets.get(_normalize(match.group(1)), match.group(3))

    new = re.sub(r"(?m)^([A-Za-z0-9][A-Za-z0-9._-]*)(==)([0-9][0-9.]*)", pin, old)
    if new == old:
        return False
    path.write_bytes(new.encode("utf-8"))
    return True


def pinned_versions(path: Path | None = None) -> dict:
    """{name: version} of the `name==version` lines of requirements.txt."""
    text = (path or _REQUIREMENTS).read_text(encoding="utf-8")
    return {_normalize(n): v for n, v in re.findall(r"(?m)^([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][0-9.]*)", text)}


def pin_drift() -> str:
    """The managed libraries in use that are OLDER than their pin (a pin raised outside this updater), "" when none."""
    pins, late = pinned_versions(), []
    for name, have in current_versions().items():
        a, b = parse_version(have), parse_version(pins.get(name, ""))
        if a and b and a < b:
            late.append(f"{name}=={pins[name]}")
    return ",".join(sorted(late))


def current_versions() -> dict:
    """The version of each managed library that THIS process would import (the active set first, then the machine's)."""
    found = {}
    for name in managed_packages():
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            file_log.warning(f"{name} is in requirements.txt but not installed: left out of the update")
    return found


def fetch_releases(name: str, cache: dict | None = None) -> dict:
    """{version: first upload time (epoch seconds)} of the releases of `name` on PyPI that have files and are not withdrawn.
    With `cache` (a dict kept in the state file) PyPI is asked "has it changed?" (If-None-Match): when not, the answer is a 304 with
    no body and the cached releases are used, so a week without news costs a few hundred bytes instead of 20-330 KB per library."""
    import requests
    entry = (cache or {}).get(name) or {}
    headers = {"If-None-Match": entry["etag"]} if entry.get("etag") and entry.get("releases") else {}
    response = requests.get(f"https://pypi.org/pypi/{name}/json", headers=headers, timeout=20)
    if response.status_code == 304 and entry.get("releases"):
        return {version: float(uploaded) for version, uploaded in entry["releases"].items()}
    response.raise_for_status()
    releases = {}
    for version, files in response.json()["releases"].items():
        times = [datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00")).timestamp() for f in files if not f.get("yanked")]
        if times:
            releases[version] = min(times)
    if cache is not None:
        newest = sorted((v for v in releases if parse_version(v)), key=parse_version, reverse=True)[:_NEWEST_KEPT]
        cache[name] = {"etag": response.headers.get("ETag", ""), "releases": {v: releases[v] for v in newest}}
    return releases


# ---------------------------------------------------------------- state
def _read_state() -> dict:
    try:
        data = json.loads(_STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 -- no usable state is an empty state
        return {}


def _write_state(state: dict) -> None:
    _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _STATE_PATH.with_name(_STATE_PATH.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, _STATE_PATH)


# ---------------------------------------------------------------- the checks
def _env(folder: Path) -> dict:
    """The environment a check runs in: the new set first on the path, in the process itself and for the package's own __init__
    (the project's src comes after it, so `python -m lifecompass.deps_smoke` works)."""
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", LIFECOMPASS_DEPS_DIR=str(folder))
    paths = [str(folder), str(PROJECT_ROOT / "src")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


_IMPORT_SCRIPT = """
import importlib, importlib.metadata as md, json, sys
folder, pins = sys.argv[1].lower(), json.loads(sys.argv[2])
bad = []
for name, (module, version) in pins.items():
    loaded = importlib.import_module(module)
    path = str(getattr(loaded, '__file__', '') or '')
    if md.version(name) != version:
        bad.append(f'{name}: version {md.version(name)} is not the pinned {version}')
    if not path.lower().startswith(folder):
        bad.append(f'{name}: imported from {path}, not from the new set')
print(json.dumps(bad))
sys.exit(1 if bad else 0)
"""


def _console_python() -> str:
    """The Python the checks run in. The hourly health run is a scheduled task started with pythonw.exe (no console), and a test run
    under pythonw cannot start ffmpeg.exe (a console program): imageio-ffmpeg then says "No ffmpeg exe could be found" although the file
    is intact. Reproduced 2026-12-14: the same test file passes under python.exe and fails under pythonw.exe, and that false failure was
    what rejected google-genai 3.9.0. python.exe from the same folder is used instead; CREATE_NO_WINDOW keeps it invisible."""
    exe = Path(sys.executable)
    twin = exe.with_name("python.exe")
    return str(twin) if exe.name.lower() == "pythonw.exe" and twin.is_file() else sys.executable


def _run(args: list, env: dict, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run([_console_python(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          creationflags=_NO_WINDOW, env=env, cwd=str(PROJECT_ROOT), timeout=timeout)


def check_imports(folder: Path, targets: dict) -> tuple[bool, str]:
    pins = {name: [_MODULES.get(name, name.replace("-", "_")), version] for name, version in targets.items()}
    r = _run(["-B", "-c", _IMPORT_SCRIPT, str(folder), json.dumps(pins)], _env(folder), 180)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-400:]


_RETRY_PAUSE_SECONDS = 60


def check_tests(folder: Path) -> tuple[bool, str]:
    """The full test suite against the new set. A failure gets ONE more try after a pause: the first run of a freshly written binary
    (imageio-ffmpeg's ffmpeg.exe is run once to prove it works) can be held up by the antivirus scanning it, which showed up as
    "No ffmpeg exe could be found" in the very first run of this updater (2026-11-28) although the same set passed minutes later.
    The failure of 2026-12-14 was a different cause, found and fixed in _console_python (tests cannot start ffmpeg under pythonw)."""
    for attempt in (1, 2):
        r = _run(["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "--no-header"], _env(folder), 1500)
        if r.returncode == 0:
            return True, ""
        if attempt == 1:
            file_log.info("library update: the tests failed once against the new set; trying once more after a pause")
            time.sleep(_RETRY_PAUSE_SECONDS)
    return False, (r.stdout + r.stderr).strip()[-400:]


def check_live_call(folder: Path) -> tuple[str, str]:
    """('pass' | 'bad' | 'inconclusive', text): deps_smoke.live() in a process that uses the new set."""
    try:
        r = _run(["-B", "-m", "lifecompass.deps_smoke"], _env(folder), 900)
    except subprocess.TimeoutExpired:
        return "inconclusive", "the live calls took more than 15 minutes"
    text = (r.stdout + r.stderr).strip()
    verdict = re.findall(r"VERDICT (pass|bad|inconclusive)", text)
    if verdict:
        return verdict[-1], text[-500:]
    return ("inconclusive" if _TRANSIENT.search(text) else "bad"), text[-500:]       # no verdict: it crashed


def gate(folder: Path, targets: dict) -> tuple[str, str]:
    """('pass' | 'bad' | 'inconclusive', why). The offline checks first: they cost no data and no quota."""
    ok, text = check_imports(folder, targets)
    if not ok:
        return "bad", "imports: " + text
    ok, text = check_tests(folder)
    if not ok:
        return "bad", "tests: " + text
    verdict, text = check_live_call(folder)
    return verdict, "live calls: " + text


# ---------------------------------------------------------------- switching
def _install(folder: Path, targets: dict) -> tuple[bool, str]:
    r = subprocess.run([_console_python(), "-m", "pip", "install", "--target", str(folder), "--cache-dir", str(ROOT / _CACHE), "--no-compile",
                        "--disable-pip-version-check", *[f"{name}=={version}" for name, version in targets.items()]],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW, timeout=900)
    if r.returncode == 0:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "PYTHON_TAG").write_text(python_tag(), encoding="utf-8")      # which Python built it (see _active_deps_dir)
    return r.returncode == 0, (r.stderr or r.stdout).strip()[-300:]


def _active_name() -> str:
    try:
        return (ROOT / POINTER).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _activate(name: str) -> None:
    """The switch: one atomic file replace. Processes that start after it use the new set."""
    tmp = ROOT / (POINTER + ".tmp")
    tmp.write_text(name, encoding="utf-8")
    os.replace(tmp, ROOT / POINTER)


def prune(keep: set[str]) -> None:
    """Moves (never deletes) every set that is not in `keep` to backups/. A set a running process still holds cannot be moved on
    Windows: it stays and is moved by a later run."""
    for folder in sorted(ROOT.glob("set_*")):
        if folder.name in keep:
            continue
        target = PROJECT_ROOT / "backups" / f"deps_vendor_{folder.name}"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(target))
            file_log.info(f"old library set {folder.name} moved to backups\\{target.name}")
        except OSError as e:
            file_log.info(f"old library set {folder.name} is still in use ({type(e).__name__}): moved at a later run")


_STALE_SET_MIN_AGE_SECONDS = 3600                            # a set younger than this may be one that is still being built


def retire_stale_sets() -> list[str]:
    """Moves (never deletes) every library set that was built for another Python than the running one to backups/ (design decision 2026-12-14:
    fully automatic). Such a set is never imported (lifecompass/__init__.py ignores it, so a Python upgrade cannot break the imports): it is
    dead weight, about 130 MB each. An ACTIVE pointer that names one is cleared, so the project's own libraries are used until a fresh
    set is made. A set younger than an hour is left alone (it may be one a running update is still building). Returns the names moved."""
    retired: list[str] = []
    for folder in sorted(ROOT.glob("set_*")):
        try:
            tag = (folder / "PYTHON_TAG").read_text(encoding="utf-8").strip()
        except OSError:
            tag = ""
        if tag == python_tag():
            continue
        try:
            if time.time() - folder.stat().st_mtime < _STALE_SET_MIN_AGE_SECONDS:
                continue
        except OSError:
            continue
        target = PROJECT_ROOT / "backups" / f"deps_vendor_{folder.name}"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(target))
        except OSError as e:
            file_log.info(f"library set {folder.name} (built for {tag or 'an unknown Python'}) could not be moved now ({type(e).__name__}): later run")
            continue
        retired.append(folder.name)
        file_log.info(f"library set {folder.name} was built for {tag or 'an unknown Python'}, not for {python_tag()}: moved to backups\\{target.name}")
    if _active_name() in retired:
        _activate("")
    return retired


def trim_cache() -> None:
    """The wheel cache keeps what saves downloads; past maintenance.deps_cache_limit_mb it is moved (never deleted) to backups/ and starts over."""
    cache = ROOT / _CACHE
    if not cache.is_dir():
        return
    size_mb = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e6
    if size_mb <= tunables.get("maintenance", "deps_cache_limit_mb"):
        return
    target = PROJECT_ROOT / "backups" / f"deps_pipcache_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cache), str(target))
        file_log.info(f"the wheel cache ({size_mb:.0f} MB) moved to backups\\{target.name}")
    except OSError as e:
        file_log.info(f"the wheel cache ({size_mb:.0f} MB) could not be moved now ({type(e).__name__})")


def update() -> str:
    """One update attempt. Returns a one-line note when the active set changed, "" otherwise (nothing newer, not proven, or it could not run)."""
    state = _read_state()
    state["last_check"] = time.time()
    new_dir: Path | None = None
    try:
        current = current_versions()
        state["versions"] = dict(current)                   # what is really in use now (a check that changes nothing used to leave it stale)
        now, min_age = time.time(), tunables.get("maintenance", "deps_min_age_days")
        allow_major = tunables.get("maintenance", "deps_allow_major") > 0
        pypi_cache = state.setdefault("pypi", {})
        targets = {}
        pins = pinned_versions() if _REQUIREMENTS.is_file() else {}
        for name, version in current.items():
            try:
                targets[name] = pick_version(version, fetch_releases(name, pypi_cache), now, min_age, allow_major) or version
            except Exception as e:  # noqa: BLE001 -- one library's lookup failing must not stop the others
                file_log.warning(f"{name}: could not look up releases ({type(e).__name__}: {e}); kept {version}")
                targets[name] = version
            pin = parse_version(pins.get(name, ""))
            if pin and pin > (parse_version(targets[name]) or pin):
                targets[name] = pins[name]                  # never run something older than requirements.txt says
        changes = {name: (current[name], targets[name]) for name in current if targets[name] != current[name]}
        key = ",".join(f"{name}=={version}" for name, version in sorted(targets.items()))
        if not changes or key in state.get("rejected", {}):
            state.pop("retry_after", None)
            _write_state(state)
            return ""
        ROOT.mkdir(parents=True, exist_ok=True)
        new_dir = ROOT / f"set_{time.strftime('%Y%m%d_%H%M%S')}"
        installed, text = _install(new_dir, targets)
        if not installed:
            file_log.warning(f"library update: pip install failed: {text}")
            discard(new_dir)
            _write_state(state)
            return ""
        verdict, why = gate(new_dir, targets)
        if verdict != "pass":
            state.pop("retry_after", None)
            if verdict == "bad":
                state.setdefault("rejected", {})[key] = why[:300]
                state["inconclusive_tries"] = 0
            else:                                   # Google was busy: try again soon instead of waiting a week, a few times at most
                tries = int(state.get("inconclusive_tries", 0) or 0) + 1
                state["inconclusive_tries"] = tries
                if tries < tunables.get("maintenance", "deps_retry_max"):
                    state["retry_after"] = time.time() + tunables.get("maintenance", "deps_retry_hours") * 3600
            file_log.warning(f"library update {key} not used ({verdict}): {why[:300]}")
            discard(new_dir)
            _write_state(state)
            return ""
        previous = _active_name()
        _activate(new_dir.name)
        try:
            record_pins(targets)
        except OSError as e:                        # the new set is already live: a locked file must not undo it
            file_log.warning(f"library update: requirements.txt not updated: {e}")
        state.pop("retry_after", None)
        state.update(last_update=time.time(), versions=targets, restart_pending=True, inconclusive_tries=0)
        _write_state(state)
        prune({new_dir.name, previous})
        trim_cache()
        note = "libraries updated: " + ", ".join(f"{name} {old} -> {new}" for name, (old, new) in changes.items())
        file_log.info(note)
        return note
    except Exception as e:  # noqa: BLE001 -- never raises into the health run
        file_log.warning(f"library update did not run: {type(e).__name__}: {e}")
        if new_dir is not None and new_dir.name != _active_name():
            discard(new_dir)
        try:
            _write_state(state)
        except Exception:  # noqa: BLE001
            pass
        return ""


def maybe_update() -> str:
    """The weekly check (called by the health run): does nothing until maintenance.deps_check_days have passed, or until the time set for
    a retry after an inconclusive check (Google busy) has come."""
    try:
        retire_stale_sets()
    except Exception as e:  # noqa: BLE001 -- housekeeping must never stop the update check
        file_log.warning(f"retiring stale library sets failed: {type(e).__name__}: {e}")
    state = _read_state()
    retry_due = float(state.get("retry_after", 0) or 0)
    try:
        drift = pin_drift()
    except OSError:
        drift = ""
    if drift and state.get("drift_tried") != drift:         # tried once per distinct drift, not every hour
        state["drift_tried"] = drift
        _write_state(state)
        return update()
    if time.time() - float(state.get("last_check", 0) or 0) < tunables.get("maintenance", "deps_check_days") * 86400 \
            and not (retry_due and time.time() >= retry_due):
        return ""
    return update()


def restart_if_pending() -> str:
    """After a switch the listener still runs the old libraries. When nothing is running (no video in the retry/run queue) it is restarted;
    otherwise this tries again at the next hourly run."""
    state = _read_state()
    if not state.get("restart_pending"):
        return ""
    from . import liveness, store
    if store.get_pending_retries():
        return ""
    liveness.restart()
    state["restart_pending"] = False
    _write_state(state)
    file_log.info("listener restarted to load the updated libraries")
    return "listener restarted"
