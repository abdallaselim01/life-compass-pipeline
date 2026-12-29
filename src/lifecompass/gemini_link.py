"""
The "ask Gemini" link under each principle (2026-12-28). The link opens the phone app (package t.lc) with the principle, the video
link and the Telegram file_ids of its pictures. A message is built with a placeholder per principle and rendered once the album has
been sent, because the file_ids exist only then.
"""
from __future__ import annotations

import base64
import json
import re
import zlib

LABEL = "✨ Ask Gemini"
PREFIX = "https://lc.example.com/p?d="
VISIBLE_LENGTH = len(LABEL) + 1
# Telegram refuses a message whose link data is too big (ENTITIES_TOO_LONG). Measured 2026-12-28: 9000 characters of URLs in one
# message were taken, 10000 were not.
URL_BUDGET = 9000
_PER_LINK = 50          # what an entity costs besides its URL
_PER_FILE_ID = 120      # room for one picture's file_id while it is not known yet


def video_link(url: str, video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}" if video_id else (url or "")


def spec(principle: str, link: str, photos: list[str]) -> dict:
    return {"t": principle, "u": link, "p": list(photos)}


def mark(key) -> str:
    return f"\x00ask:{key}\x00"


def _url(principle: str, link: str, file_ids: list[str]) -> str:
    raw = json.dumps({"t": principle, "u": link, "f": file_ids}, ensure_ascii=False).encode("utf-8")
    return PREFIX + base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode("ascii").rstrip("=")


def cost(item: dict) -> int:
    """What this link takes of URL_BUDGET, counted before the file_ids are known."""
    return len(_url(item["t"], item["u"], [])) + _PER_FILE_ID * len(item["p"]) + _PER_LINK


def anchor(item: dict, file_ids: dict[str, str]) -> str:
    """The line added under a principle; nothing when the principle is too big for Telegram to carry in a link."""
    url = _url(item["t"], item["u"], [file_ids[p] for p in item["p"] if p in file_ids])
    if len(url) + _PER_LINK > URL_BUDGET:
        return ""
    return f'\n<a href="{url}">{LABEL}</a>'


def render(text: str, asks: dict, file_ids: dict[str, str]) -> str:
    for key, item in asks.items():
        if mark(key) in text:
            text = text.replace(mark(key), anchor(item, file_ids))
    return text


def strip(text: str) -> str:
    """The same message without its links (used when Telegram refuses them: a principle is never held back for its link)."""
    return re.sub(r'\n<a href="https://lc\.example\.com/[^"]*">[^<]*</a>', "", text)
