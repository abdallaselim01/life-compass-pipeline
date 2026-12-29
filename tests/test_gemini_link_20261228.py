"""The ask-Gemini link under each principle: what it carries, when it is written, and that it never holds a principle back."""
import base64
import json
import zlib

from lifecompass import gemini_link, pipeline, publisher


def _payload(message: str) -> dict:
    data = message.split("?d=")[1].split('"')[0]
    return json.loads(zlib.decompress(base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))))


def test_the_link_carries_the_principle_the_video_and_its_pictures():
    item = gemini_link.spec("idea <1>", gemini_link.video_link("", "abc"), ["a.png", "gone.png"])
    message = gemini_link.render("x" + gemini_link.mark(1), {"1": item}, {"a.png": "FILE"})
    assert _payload(message) == {"t": "idea <1>", "u": "https://www.youtube.com/watch?v=abc", "f": ["FILE"]}
    assert gemini_link.strip(message) == "x"


def test_a_principle_too_big_for_a_link_goes_without_one():
    text = " ".join(str(i * 7919 % 100003) for i in range(8000))
    assert gemini_link.anchor(gemini_link.spec(text, "u", []), {}) == ""


def test_the_queued_links_survive_the_queue():
    item = gemini_link.spec("t", "u", ["a.png"])
    payload = pipeline.parse_delivery_payload(json.dumps({"photos": ["a.png"], "chunks": ["c"], "asks": {"1": item}}))
    assert payload["asks"] == {"1": item}


def test_a_refused_link_does_not_hold_the_message_back(monkeypatch):
    bodies = []

    class Answer:
        def __init__(self, ok):
            self.status_code, self.ok, self.text = (200 if ok else 400), ok, ""

        def json(self):
            return {"ok": True, "result": {}} if self.ok else {"ok": False, "description": "Bad Request: ENTITIES_TOO_LONG"}

    def post(url, json=None, timeout=None):
        bodies.append(json["text"])
        return Answer(len(bodies) > 1)

    monkeypatch.setattr(publisher.requests, "post", post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    linked = "x" + gemini_link.anchor(gemini_link.spec("t", "u", []), {})
    assert publisher.send_message(linked, log=lambda *_: None) is True
    assert bodies == [linked, "x"]
