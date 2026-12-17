"""The Gemini API keys: up to MAX_KEYS, each from its own Google project (the quota is per project, not per key).

GEMINI_API_KEY is the first, GEMINI_API_KEY_BACKUP the second, GEMINI_API_KEY_3 ... GEMINI_API_KEY_20 the rest. A quota flag or a daily
request count belongs to one key, so each key has a tag put in front of the model name: "" (first), "backup:", "key3:" ...

What the PERSON reads (a health alert, a log line, the status page) is the label, and the label counts the keys that are set, in order:
"مفتاح 1 (الأساسي)", "مفتاح 2" ... (user, 2026-12-11: with the backup retired, the keys named _3 .. _11 were shown as "رقم 3" .. "رقم 11", which
read as eleven keys with a number 2 missing). The env names and the tags are NOT renamed: files and quota state are keyed by them."""
from __future__ import annotations

import os

MAX_KEYS = 20


def all_slots() -> list[tuple[str, str, str]]:
    """(environment variable, tag, label) of every possible key, set or not."""
    raw = [("GEMINI_API_KEY", ""), ("GEMINI_API_KEY_BACKUP", "backup:")]
    raw += [(f"GEMINI_API_KEY_{n}", f"key{n}:") for n in range(3, MAX_KEYS + 1)]
    slots, position = [], 0
    for env_name, tag in raw:
        if env_name == "GEMINI_API_KEY" or os.environ.get(env_name):          # a key that is set takes the next number
            position += 1
            label = "مفتاح 1 (الأساسي)" if position == 1 else f"مفتاح {position}"
        else:
            label = f"{env_name} (مش متضاف)"                                  # never shown: every reader skips a key that is not set
        slots.append((env_name, tag, label))
    return slots


def configured_slots() -> list[tuple[str, str, str]]:
    """The keys to use, in order: the first always (a missing one is reported where it is read), the others only when set."""
    return [s for s in all_slots() if s[0] == "GEMINI_API_KEY" or os.environ.get(s[0])]


def count() -> int:
    """How many keys are set."""
    return sum(1 for s in all_slots() if os.environ.get(s[0]))
