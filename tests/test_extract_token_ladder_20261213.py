"""The extract stage's thinking-level ladder (design decision 2026-12-13, this stage only): the call runs at the model's own level (XHIGH on
Hydrogen); a reply cut at the output-token limit (finish_reason MAX_TOKENS) is asked again at once at the same level, and when that one
is cut too the third attempt runs at HIGH. Only a token-limit cut counts; every other failure leaves the ladder where it is.
The real generate_json runs against a fake Gemini client, so what is checked is the level that really goes out in the request."""
import types as pytypes

import pytest

from lifecompass import llm, principle_extractor, production, tunables
from lifecompass.document import SourceDocument, Unit
from lifecompass.principle_extractor import TokenCutCounter

pytestmark = pytest.mark.real_model_policy       # the extract stage runs on the Helium family only: the real policy is the point here

MODEL = "gemini-4-helium"
PASSAGE = "فقرة فيها كلام مهم جدا يا جماعة."
DOC = SourceDocument("abcdefghijk", [Unit(0, PASSAGE)])
OWN = llm.thinking_level_for(MODEL, "extract")   # XHIGH when the installed library knows it, otherwise HIGH (nothing to step down from then)


def _chunk(text, finish=None):
    candidates = [pytypes.SimpleNamespace(finish_reason=pytypes.SimpleNamespace(name=finish))] if finish else []
    return pytypes.SimpleNamespace(text=text, candidates=candidates, usage_metadata=None, prompt_feedback=None)


CUT = '{"items": [{"text": "%s"}, {"text": "كلام ناقص' % PASSAGE       # one finished item, then the reply stops in the middle (it is never used)
OK = '{"items": [{"text": "%s"}]}' % PASSAGE


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """A fake Gemini client. `script` is the list of what the next requests do: "cut", "ok" or "503". `levels` records the thinking level
    of every request that was sent."""
    monkeypatch.setattr(llm, "_exhausted_models_this_run", set())
    monkeypatch.setattr(llm, "_mark_gemini_exhausted_on_disk", lambda *a, **k: None)
    monkeypatch.setattr(llm, "_GEMINI_USAGE_PATH", tmp_path / "usage.json")
    monkeypatch.setattr(llm, "_thinking_refused", set())
    monkeypatch.setattr(llm, "_SCHEMA_ENABLED", False)
    monkeypatch.delenv("GEMINI_MODELS_LISTEN", raising=False)
    monkeypatch.setenv("GEMINI_MODELS", MODEL)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    script, levels = [], []

    def stream(model, **kw):
        level = kw["config"].thinking_config.thinking_level
        levels.append(getattr(level, "name", str(level)))
        step = script.pop(0)
        if step == "503":
            raise RuntimeError("503 UNAVAILABLE: the model is overloaded")
        if step == "cut":
            return iter([_chunk(CUT, "MAX_TOKENS")])
        return iter([_chunk(OK, "STOP")])

    client = pytypes.SimpleNamespace(models=pytypes.SimpleNamespace(generate_content_stream=stream))
    monkeypatch.setattr(llm, "_client", lambda backup=False: client)
    return pytypes.SimpleNamespace(script=script, levels=levels)


def run(cuts=None):
    return principle_extractor.extract_principles(DOC, "عنوان", log=lambda *a: None, cuts=cuts)


def test_a_reply_that_finishes_costs_one_request_at_the_models_own_level(fake):
    fake.script[:] = ["ok"]
    cuts = TokenCutCounter()
    out, _model = run(cuts)
    assert out == [PASSAGE]
    assert fake.levels == [OWN]
    assert cuts.count == 0


def test_one_cut_then_an_answer_uses_the_models_own_level_twice(fake):
    fake.script[:] = ["cut", "ok"]
    cuts = TokenCutCounter()
    out, _model = run(cuts)
    assert out == [PASSAGE]                      # the finished item of the cut reply is not what came back: the second answer is
    assert fake.levels == [OWN, OWN]
    assert cuts.count == 1


def test_two_cuts_then_an_answer_steps_the_third_attempt_down_to_high(fake):
    fake.script[:] = ["cut", "cut", "ok"]
    cuts = TokenCutCounter()
    out, _model = run(cuts)
    assert out == [PASSAGE]
    assert fake.levels == [OWN, OWN, "HIGH"]
    assert cuts.count == 2


def test_three_cuts_send_the_video_to_the_queue_and_every_later_attempt_stays_at_high(fake):
    fake.script[:] = ["cut", "cut", "cut"]
    cuts = TokenCutCounter()
    with pytest.raises(llm.StageSkippedError) as raised:
        run(cuts)
    assert raised.value.token_cut is True
    assert fake.levels == [OWN, OWN, "HIGH"]
    assert cuts.count == 3
    fake.levels.clear()
    fake.script[:] = ["cut"]                      # the retry queue's next run: one attempt, at HIGH, no going lower
    with pytest.raises(llm.StageSkippedError):
        run(cuts)
    assert fake.levels == ["HIGH"] and cuts.count == 4
    fake.levels.clear()
    fake.script[:] = ["ok"]
    out, _model = run(cuts)
    assert out == [PASSAGE] and fake.levels == ["HIGH"]


def test_a_google_error_is_not_a_cut_it_changes_nothing_and_is_raised_as_before(fake):
    fake.script[:] = ["503"]
    cuts = TokenCutCounter()
    with pytest.raises(llm.StageSkippedError) as raised:
        run(cuts)
    assert raised.value.token_cut is False
    assert fake.levels == [OWN] and cuts.count == 0


def test_a_google_error_between_two_cuts_does_not_start_the_ladder_over(fake):
    cuts = TokenCutCounter()
    fake.script[:] = ["cut", "503"]               # first run: a cut, then Google is busy: the video goes to the queue
    with pytest.raises(llm.StageSkippedError):
        run(cuts)
    assert cuts.count == 1
    fake.levels.clear()
    fake.script[:] = ["cut", "ok"]                # the next run is attempt 2 (own level), then attempt 3 (HIGH)
    out, _model = run(cuts)
    assert out == [PASSAGE]
    assert fake.levels == [OWN, "HIGH"]


def test_the_number_of_attempts_at_the_models_own_level_is_a_setting(fake, monkeypatch):
    real = tunables.get
    monkeypatch.setattr(principle_extractor.tunables, "get",
                        lambda s, k: 1 if (s, k) == ("extract_retry", "max_level_attempts") else real(s, k))
    fake.script[:] = ["cut", "ok"]
    run(TokenCutCounter())
    assert fake.levels == [OWN, "HIGH"]


def test_the_default_is_two_attempts_at_the_models_own_level_and_config_toml_says_the_same():
    assert tunables.get("extract_retry", "max_level_attempts") == 2


def test_the_count_survives_between_runs_through_the_functions_the_pipeline_passes():
    stored = {}
    first = TokenCutCounter(load=lambda: stored.get("k", "0"), save=lambda n: stored.__setitem__("k", str(n)))
    first.add()
    first.add()
    assert stored["k"] == "2"
    assert TokenCutCounter(load=lambda: stored.get("k", "0"), save=lambda n: None).count == 2
    assert TokenCutCounter(load=lambda: "not a number").count == 0          # an unreadable value starts at zero, it never stops the run


def test_a_count_that_cannot_be_saved_never_stops_the_extraction():
    def broken(_n):
        raise OSError("database is locked")
    assert TokenCutCounter(save=broken).add() == 1


def test_only_the_extract_stage_steps_down_every_other_stage_keeps_its_level():
    assert llm.thinking_level_for(MODEL, "extract", "HIGH") == "HIGH"
    assert llm.thinking_level_for(MODEL, "extract") == OWN
    assert llm.thinking_level_for(MODEL, "listen") == "HIGH"
    assert llm.thinking_level_for(MODEL, "domain") == OWN
    assert llm.thinking_level_for(MODEL, "match") == OWN


def test_the_ladder_is_not_part_of_the_stage_settings_so_a_video_done_at_high_is_never_redone():
    assert "max_level_attempts" not in llm.request_settings("extract")
    assert llm.request_settings("extract")["thinking_level"] == "HIGH"       # the configured values are untouched


def test_a_cut_reply_is_the_one_failure_marked_as_a_token_cut(monkeypatch):
    def fails_with(error):
        def walker(*a, **k):
            raise error
        monkeypatch.setattr(llm, "_chain_with_key_failover", walker)
        llm.set_test_backend()
        with pytest.raises(llm.StageSkippedError) as raised:
            llm.generate_json("p", principle_extractor.ExtractionResult, context="extract[1]", log=lambda *a: None)
        return raised.value
    monkeypatch.setenv("GEMINI_MODELS", MODEL)
    assert fails_with(llm.ReplyCutByTokenLimit("the reply was cut short, finish_reason=MAX_TOKENS")).token_cut is True
    assert fails_with(RuntimeError("the reply was cut short, finish_reason=PROHIBITED_CONTENT")).token_cut is False
    assert fails_with(RuntimeError("429 RESOURCE_EXHAUSTED")).token_cut is False


def test_only_max_tokens_makes_the_cut_error_class():
    for name, cls in (("MAX_TOKENS", llm.ReplyCutByTokenLimit), ("PROHIBITED_CONTENT", RuntimeError), ("SAFETY", RuntimeError)):
        response = pytypes.SimpleNamespace(text="x", finish_reason=pytypes.SimpleNamespace(name=name), candidates=None,
                                           usage_metadata=None, prompt_feedback=None)
        with pytest.raises(cls) as raised:
            llm._require_complete(response)
        assert type(raised.value) is cls


def test_run_production_hands_the_counter_to_the_extract_stage(monkeypatch):
    seen = {}

    def fake_extract(doc, title, *, log=print, cuts=None):
        seen["cuts"] = cuts
        return [PASSAGE], MODEL
    monkeypatch.setattr(production, "extract_principles", fake_extract)
    counter = TokenCutCounter()
    result = production.run_production("vid", "عنوان", doc=DOC, token_cuts=counter)
    assert seen["cuts"] is counter
    assert [item.principle for item in result.items] == [PASSAGE]


# ---- through the pipeline: the count lives in the database, so it survives the retry queue ----------------------------------------------
from lifecompass import audio as audio_mod, pipeline, store          # noqa: E402


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    store._prepared.clear()
    monkeypatch.setattr(pipeline, "send_message", lambda text, log=print: None)
    monkeypatch.setattr(pipeline, "send_photo_group", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(audio_mod, "download_audio", lambda vid: tmp_path / "full.mp3")
    monkeypatch.setattr(audio_mod, "audio_duration", lambda p: 60.0)
    monkeypatch.setattr(audio_mod, "recording_bytes", lambda p: b"audio")
    yield
    llm.set_test_backend()
    store._prepared.clear()


def _heard(audio, prompt, system, context):
    return "\n\n".join(f"فقرة {idx} فيها كلام.\n\nفقرة {idx} تانية فيها مبدأ." for idx in (1, 2, 3))


def _rlog():
    return pipeline._RunLogger("http://u", lambda line: None)


def _saved_counts(video_id):
    with store._connect() as conn:
        return [(r["key"], r["value"]) for r in conn.execute("SELECT key, value FROM settings WHERE key LIKE ?", (f"extract_cuts:{video_id}:%",))]


def _cut_error():
    error = llm.StageSkippedError("extract[1]: all models failed: the reply was cut short, finish_reason=MAX_TOKENS")
    error.token_cut = True
    return error


def test_the_pipeline_saves_the_count_and_the_queued_run_goes_on_from_it(pipe):
    calls = []

    def always_cut(prompt, schema, system, context):
        calls.append(context)
        raise _cut_error()

    llm.set_test_backend(audio=_heard, json=always_cut)
    assert not pipeline.run_stages("vid", "عنوان", "http://u", _rlog()).ok
    assert len(calls) == 3                                           # attempt 1 and 2 at the model's own level, attempt 3 at HIGH
    [(key, value)] = _saved_counts("vid")
    assert value == "3"
    pending = store.get_pending_retries()[0]
    assert pending.stage == "extract"

    calls.clear()
    assert not pipeline.run_stages("vid", "عنوان", "http://u", _rlog(), stage=pending.stage).ok
    assert len(calls) == 1                                           # the queued run asks once, at HIGH
    assert _saved_counts("vid") == [(key, "4")]                      # the same key: the count is per video and per extract fingerprint

    def answers(prompt, schema, system, context):
        return principle_extractor.ExtractionResult(items=[principle_extractor.ExtractedPrinciple(text="فقرة 2 تانية فيها مبدأ.")])

    llm.set_test_backend(audio=_heard, json=answers)
    done = pipeline.run_stages("vid", "عنوان", "http://u", _rlog(), stage="extract")
    assert done.ok and done.added == 1


def test_a_google_error_alone_saves_no_count(pipe):
    def busy(prompt, schema, system, context):
        raise llm.StageSkippedError("extract[1]: all models failed: 503 UNAVAILABLE")

    llm.set_test_backend(audio=_heard, json=busy)
    assert not pipeline.run_stages("vid", "عنوان", "http://u", _rlog()).ok
    assert _saved_counts("vid") == []
