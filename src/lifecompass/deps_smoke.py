"""What THIS system needs from its libraries, checked against a library set before deps_update.py switches it on (2026-11-28).

A newer major version of a library (google-genai 3.x, say) can rename or drop exactly the calls this system makes, in ways the test
suite (which talks to a fake Gemini) cannot see. So a set is only used when:
  * contract(): offline, no network at all. Every call, class, enum and keyword the system takes from google-genai is built or
    looked up against the new library (the same builders the pipeline uses: llm.max_quality_config_kwargs, llm.media_resolution_level,
    Part.from_bytes / from_uri with media_resolution, UploadFileConfig, FileState, the signatures of generate_content,
    generate_content_stream, files.upload, files.get, models.list).
  * make_test_audio(): offline. The ffmpeg that comes with imageio-ffmpeg writes one second of audio with the arguments the
    downloader uses, and audio.audio_duration() reads it back.
  * live(): real Gemini calls shaped like the pipeline's own, with tiny inputs (about 20 KB in all): a streamed text call with the
    maximum-quality settings, an image call with media_resolution, the one-second recording sent inline, and the same recording sent
    through the Files API. They go through the pipeline's own functions (llm._stream_response, llm._non_empty_text, llm._upload_audio).
    A call that fails only because Google is busy, out of quota or unreachable is "inconclusive", never a verdict on the library.

`python -m lifecompass.deps_smoke` runs live() and prints `OK ...` lines and a last `VERDICT pass|bad|inconclusive` line."""
from __future__ import annotations

import inspect
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# A failure that says nothing about the library: Google busy / out of quota / unreachable.
TRANSIENT = re.compile(r"429|503|504|UNAVAILABLE|RESOURCE_EXHAUSTED|timed out|timeout|ConnectError|ConnectionError|getaddrinfo|10013|10060",
                       re.IGNORECASE)


def _png(width: int = 64, height: int = 64, rgb: tuple = (200, 40, 40)) -> bytes:
    """A small solid-colour PNG made here (a 1x1 image can be refused by the service, a made-up file would be too)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def make_test_audio() -> bytes:
    """One second of 16 kHz mono mp3 written by the library set's own ffmpeg with the downloader's arguments (audio.py), then read back
    by the project's own duration reader. Raises when either step fails. About 4 KB."""
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    (PROJECT_ROOT / "data").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / "data") as folder:       # ours, a second old, removed on exit
        out = Path(folder) / "test.mp3"
        r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                            "-ac", "1", "-ar", "16000", "-b:a", "32k", str(out)], capture_output=True, text=True, timeout=60,
                           creationflags=_NO_WINDOW)
        if r.returncode != 0 or not out.is_file():
            raise RuntimeError(f"ffmpeg could not write the test audio: {(r.stderr or r.stdout).strip()[-200:]}")
        from . import audio
        seconds = audio.audio_duration(out)
        if not 0.5 <= seconds <= 1.6:
            raise RuntimeError(f"the duration reader saw {seconds} s in a 1 s recording")
        return out.read_bytes()


def _signature_has(fn, names: tuple) -> bool:
    params = inspect.signature(fn).parameters
    return all(n in params for n in names) or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def contract() -> list[str]:
    """Problems found (empty = the library still offers everything the system uses). No network."""
    problems: list[str] = []

    def check(label: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 -- every kind of failure is a finding
            problems.append(f"{label}: {type(e).__name__}: {str(e)[:160]}")

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel
        from . import llm
    except Exception as e:  # noqa: BLE001
        return [f"import: {type(e).__name__}: {str(e)[:160]}"]

    class _Answer(BaseModel):
        word: str

    def settings():
        config = types.GenerateContentConfig(system_instruction="x", **llm.max_quality_config_kwargs())
        assert config.thinking_config is not None, "the thinking configuration was dropped"

    def stage_settings():
        for stage in ("match", "caption"):
            types.GenerateContentConfig(**llm.max_quality_config_kwargs(stage))
            part = types.Part.from_bytes(data=_png(), mime_type="image/png", media_resolution=llm.media_resolution_level(stage))
            assert part is not None

    def schema():
        types.GenerateContentConfig(response_mime_type="application/json", response_schema=_Answer)

    def audio_parts():
        types.Part.from_bytes(data=b"abc", mime_type="audio/mp3")
        types.Part.from_uri(file_uri="https://example.com/a", mime_type="audio/mp3")
        types.UploadFileConfig(mime_type="audio/mp3")
        assert types.FileState.PROCESSING != types.FileState.ACTIVE
        assert types.FinishReason is not None

    def surface():
        client = genai.Client(api_key="x" * 20)                         # builds the client; sends nothing
        for path, names in {"models.generate_content": ("model", "contents", "config"),
                            "models.generate_content_stream": ("model", "contents", "config"),
                            "models.list": (), "files.upload": ("file", "config"), "files.get": ("name",)}.items():
            target = client
            for attribute in path.split("."):
                target = getattr(target, attribute)
            assert callable(target), f"{path} is not callable"
            assert _signature_has(target, names), f"{path} no longer takes {names}"

    check("generation settings (thinking level, output limit)", settings)
    check("image settings (media resolution) and image parts", stage_settings)
    check("structured-output settings", schema)
    check("audio parts, upload settings and file states", audio_parts)
    check("client surface (generate, stream, upload, get, list)", surface)
    return problems


_CALL_SECONDS = 240.0          # one call that has not answered by then is a busy Google, not a verdict on the library
_BUDGET_SECONDS = 780.0        # the live checks as a whole (deps_update.py gives them 15 minutes)


def _with_timeout(fn, seconds: float):
    """fn() in a daemon thread: its result, its exception, or TimeoutError when it has not finished in `seconds` (a call stuck on
    Google's side must not hold the whole check; the thread dies with the process)."""
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except Exception as e:  # noqa: BLE001
            box["error"] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _light_config(types, llm, stage: str | None = None):
    """The pipeline's own settings with the two things that only cost time and quota turned down: a small output limit and the LOW
    thinking level (the same fields and the same API as the real HIGH / 65,536; those are built and checked offline by contract())."""
    kwargs = dict(llm.max_quality_config_kwargs(stage))
    kwargs["max_output_tokens"] = 4096
    low = getattr(types.ThinkingLevel, "LOW", None)
    if low is not None:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=low)
    return types.GenerateContentConfig(**kwargs)


def _open_key(chain: list, flagged: dict, now: float) -> str | None:
    """The first key Google has not closed for any model of the chain; the first key set when every one is closed."""
    from . import keys
    slots = [(os.environ.get(env_name, "").strip(), tag) for env_name, tag, _label in keys.configured_slots()]
    slots = [(value, tag) for value, tag in slots if value]
    for value, tag in slots:
        if not any(float(flagged.get(tag + model, 0)) > now for model in chain):
            return value
    return slots[0][0] if slots else None


def live() -> int:
    """Real calls, tiny inputs. Prints `OK ...` per call and a last `VERDICT ...` line; exit code 0 pass / 1 bad / 2 inconclusive.
    Each call goes down the model chain like the pipeline's own (a model that is busy hands over to the next one), so one overloaded
    model does not hold an update back; a call that no model could answer is a real finding unless every failure was a busy Google
    (an error that says so, or no answer within _CALL_SECONDS)."""
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    from google import genai
    from google.genai import types
    from . import llm, modelchain
    chain = modelchain.chain()
    key = _open_key(chain, llm._read_exhausted_until() or {}, time.time())
    if not key:
        print("no GEMINI_API_KEY\nVERDICT inconclusive")
        return 2
    client = genai.Client(api_key=key)
    transient: list[str] = []
    bad: list[str] = []
    deadline = time.time() + _BUDGET_SECONDS

    def probe(label: str, contents, stage: str | None = None) -> bool:
        lines = []
        for model in chain:
            if time.time() > deadline:
                lines.append(f"{label}: timeout, the {_BUDGET_SECONDS:.0f}s budget of the live checks is used up")
                break
            started = time.time()
            try:
                config = _light_config(types, llm, stage)
                text = _with_timeout(lambda: llm._non_empty_text(llm._stream_response(client, model, contents, config)), _CALL_SECONDS)
                print(f"OK {label} {model} ({len(text)} chars, {time.time() - started:.0f}s)", flush=True)
                return True
            except Exception as e:  # noqa: BLE001
                lines.append(f"{label} ({model}, {time.time() - started:.0f}s): {type(e).__name__}: {str(e)[:200]}")
        (transient if all(TRANSIENT.search(line) for line in lines) else bad).extend(lines)
        return False

    def note(label: str, error: Exception) -> None:
        line = f"{label}: {type(error).__name__}: {str(error)[:200]}"
        (transient if TRANSIENT.search(line) else bad).append(line)

    probe("text-stream", "Reply with the single word: ok")
    probe("image", [types.Part.from_bytes(data=_png(), mime_type="image/png", media_resolution=llm.media_resolution_level("caption")),
                    "Name the colour of this image in one word."], stage="caption")
    try:
        audio = make_test_audio()
        probe("audio-inline", [types.Part.from_bytes(data=audio, mime_type="audio/mp3"), "Reply with the single word: ok"])
        started = time.time()
        uploaded = _with_timeout(lambda: llm._upload_audio(client, audio, "audio/mp3"), _CALL_SECONDS)   # once, like the pipeline
        print(f"OK files-api-upload ({time.time() - started:.0f}s)", flush=True)
        probe("audio-files-api", [uploaded, "Reply with the single word: ok"])
    except Exception as e:  # noqa: BLE001
        note("audio", e)
    for line in transient + bad:
        print(line)
    verdict = "bad" if bad else ("inconclusive" if transient else "pass")
    print(f"VERDICT {verdict}", flush=True)
    return {"pass": 0, "bad": 1, "inconclusive": 2}[verdict]

if __name__ == "__main__":
    code = live()
    sys.stdout.flush()
    os._exit(code)                                   # a call still stuck on Google's side must not keep the process alive
