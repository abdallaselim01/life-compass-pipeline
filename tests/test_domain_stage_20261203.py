"""The domain stage (2026-12-03): the domain of a principle is decided by its own stage after the principles exist, from a list of domains
that lives in the database and grows by itself. No model is ever called: every answer here is a fake."""
import json
import sqlite3

import pytest

from lifecompass import domains, llm, pipeline, store
from lifecompass import stage_fingerprints as sf
from lifecompass.domains import DomainItem, DomainResult
from lifecompass.principle_extractor import ExtractedPrinciple, ExtractionResult
from test_stage_rerun import URL, VID, env, heard, rlog, rows, seed  # noqa: F401

pytestmark = pytest.mark.own_domain_backend       # these tests answer the domain stage themselves (see conftest)

SEED_NAMES = ["Self", "Relationships", "Family", "Money", "Career", "Health", "Learning", "Faith", "Society", "Decisions", "Other", "Economy"]


def quiet(*args, **kwargs):
    return None


def answer(*items):
    return lambda prompt, schema, system, context: DomainResult(items=[DomainItem(**i) for i in items])


def down(*args):
    raise llm.StageSkippedError("no model")


def backend(domain_reply):
    """One fake for a whole run: the extract call copies the last paragraph, the domain call is answered by `domain_reply(prompt)`."""
    def fake(prompt, schema, system, context):
        if schema is DomainResult:
            return domain_reply(prompt)
        assert schema is ExtractionResult
        return ExtractionResult(items=[ExtractedPrinciple(text=prompt.split("\n\n")[-1])])
    return fake


# ---- the list of domains ----------------------------------------------------------------------------------------
def test_a_new_database_has_the_eleven_domains_each_with_a_description(env):
    assert [d.name for d in store.get_domains()] == SEED_NAMES
    assert all(d.description for d in store.get_domains())
    assert rows("PRAGMA user_version") == [(10,)]


def test_a_schema_8_database_gets_the_domains_and_loses_nothing(env):
    store.insert_principle(store.Principle(id=None, principle="مبدأ", domain="Self", video_id="v"))
    con = sqlite3.connect(store.DB_PATH)
    con.execute("DROP TABLE domains")
    con.execute("DROP TABLE domain_changes")
    con.execute("PRAGMA user_version = 8")
    con.commit()
    con.close()
    store._prepared.clear()
    assert [d.name for d in store.get_domains()] == SEED_NAMES
    assert [p.principle for p in store.get_principles_for_video("v")] == ["مبدأ"]
    assert rows("PRAGMA user_version") == [(10,)]


def test_one_domain_never_exists_twice_whatever_the_case_spaces_or_plural(env):
    assert store.domain_key("Relationships") == store.domain_key(" relationship ") == store.domain_key("RELATIONSHIP")
    assert store.domain_key("Society") != store.domain_key("Money")
    assert store.add_domain("Environment", "Nature and climate") is True
    assert store.add_domain("environments", "again") is False
    assert store.canonical_domain("ENVIRONMENT ") == "Environment" and store.canonical_domain("nothing") is None
    assert [d.name for d in store.get_domains()] == SEED_NAMES + ["Environment"]


def test_a_change_of_domain_is_recorded_with_the_old_value_and_nothing_else_changes(env):
    a = store.insert_principle(store.Principle(id=None, principle="أ", domain="Self", video_id="v"))
    b = store.insert_principle(store.Principle(id=None, principle="ب", domain="", video_id="v"))
    assert store.apply_domains("v", {a: "Self", b: "Money"}, "why") == 1               # a did not change
    assert [p.domain for p in store.get_principles_for_video("v")] == ["Self", "Money"]
    assert rows("SELECT principle_id, old_domain, new_domain, reason FROM domain_changes") == [(b, "", "Money", "why")]


# ---- what the stage does with an answer -------------------------------------------------------------------------
def test_the_request_has_the_list_as_it_is_now_then_the_numbered_principles(env):
    seen = []

    def spy(prompt, schema, system, context):
        seen.append((prompt, schema, system, context))
        return DomainResult(items=[])
    llm.set_test_backend(json=spy)
    domains.classify(["نص أول\nبسطرين", "تاني"], log=quiet)
    prompt, schema, system, context = seen[0]
    assert prompt.startswith("=== DOMAINS ===\nSelf: ") and "\nMoney: " in prompt
    assert prompt.endswith("=== PRINCIPLES ===\n1. نص أول بسطرين\n2. تاني")
    assert schema is DomainResult and context == "domain[1]"
    assert system.startswith("You assign each principle to ONE life domain")


def test_an_answer_is_read_by_its_number_a_listed_name_maps_to_the_stored_one_a_new_one_joins_the_list(env):
    llm.set_test_backend(json=answer({"n": 1, "domain": "money"}, {"n": 2, "domain": "Relationship"},
                                     {"n": 3, "domain": "environment", "new_description": "Nature and climate"}))
    assert domains.classify(["أ", "ب", "ج"], log=quiet) == ["Money", "Relationships", "Environment"]
    last = store.get_domains()[-1]
    assert (last.name, last.description, last.source) == ("Environment", "Nature and climate", "model")


def test_an_answer_that_is_not_valid_leaves_the_principle_without_a_domain_and_adds_nothing(env):
    llm.set_test_backend(json=answer(
        {"n": 1, "domain": "Brand New"},                                    # a new domain with no description
        {"n": 2, "domain": "X1 Y", "new_description": "d"},                 # not a name made of one or two English words
        {"n": 9, "domain": "Self"},                                         # no such principle
        {"n": 4, "domain": "Self"}, {"n": 4, "domain": "Money"}))           # the second answer for the same number is ignored
    assert domains.classify(["أ", "ب", "ج", "د"], log=quiet) == ["", "", "", "Self"]
    assert [d.name for d in store.get_domains()] == SEED_NAMES


def test_only_a_few_new_domains_are_accepted_in_one_call_and_the_same_new_name_counts_once(env):
    names = ["Alpha", "Beta", "Gamma", "Delta", "Alpha"]
    llm.set_test_backend(json=answer(*[{"n": i, "domain": n, "new_description": "d"} for i, n in enumerate(names, 1)]))
    assert domains.classify(["1", "2", "3", "4", "5"], log=quiet) == ["Alpha", "Beta", "Gamma", "", "Alpha"]
    assert [d.name for d in store.get_domains()][-3:] == ["Alpha", "Beta", "Gamma"]


def test_a_model_that_cannot_answer_raises_so_the_caller_can_queue(env):
    llm.set_test_backend(json=down)
    with pytest.raises(llm.StageSkippedError):
        domains.classify(["أ"], log=quiet)


# ---- the prompt files and the fingerprints ----------------------------------------------------------------------
def test_the_prompt_files_state_the_reply_shape_and_the_extract_prompt_no_longer_asks_for_a_domain():
    prompt = (domains.PROJECT_ROOT / "prompts" / "domain_prompt.txt").read_text(encoding="utf-8")
    request = (domains.PROJECT_ROOT / "prompts" / "domain_request.txt").read_text(encoding="utf-8")
    assert '{"items": [{"n": 1, "domain": "<name>", "new_description": null}]}' in prompt
    assert "{domains}" in request and "{principles}" in request
    extract = (domains.PROJECT_ROOT / "prompts" / "extract_prompt.txt").read_text(encoding="utf-8")
    assert '"domain"' not in extract and "DOMAIN list" not in extract


def test_the_domain_stage_stands_beside_match_neither_covers_the_other():
    up = "u" * 16
    pf = {"domain": "d" * 16, "match": "m" * 16, "caption": "c" * 16}
    base = sf.post_current(up, pf)
    eff = {s: fp.effective_fp for s, fp in base.items()}
    domain_edited = sf.post_current(up, dict(pf, domain="x" * 16))
    assert sf.post_plan(eff, domain_edited).redo == ("domain",)
    match_edited = sf.post_current(up, dict(pf, match="x" * 16))
    assert sf.post_plan(eff, match_edited).redo == ("match", "caption")


def test_a_new_domain_does_not_change_the_fingerprint_so_nothing_is_classified_again(env):
    before = sf.prompt_fp("domain")
    store.add_domain("Environment", "Nature and climate")
    assert sf.prompt_fp("domain") == before == pipeline.post_stage_prompt_fps()["domain"]


# ---- inside a run -----------------------------------------------------------------------------------------------
def test_a_new_video_is_stored_with_the_domain_the_stage_decided(env):
    llm.set_test_backend(audio=heard, json=backend(lambda prompt: DomainResult(items=[DomainItem(n=1, domain="Faith")])))
    res = pipeline.run_stages(VID, "عنوان", URL, rlog())
    assert res.ok and res.added == 1
    assert [p.domain for p in store.get_principles_for_video(VID)] == ["Faith"]
    assert "domain" in store.get_stage_fingerprints(VID) and store.get_pending_retries() == []


def test_when_the_stage_cannot_run_the_principle_is_stored_without_a_domain_and_the_stage_is_queued_then_done_later(env):
    llm.set_test_backend(audio=heard, json=backend(down))
    res = pipeline.run_stages(VID, "عنوان", URL, rlog())
    assert res.ok and res.added == 1                                                   # the video itself is not held back
    assert [p.domain for p in store.get_principles_for_video(VID)] == [""]
    assert "domain" not in store.get_stage_fingerprints(VID)
    [row] = store.get_pending_retries()
    assert row.stage == "supplementary" and json.loads(row.items_json) == {"match": False, "captions": [], "domain": True}
    payload = pipeline.parse_supplementary_payload(row.items_json)

    llm.set_test_backend(json=backend(down))                                           # still down: it stays queued
    assert pipeline.retry_supplementary(VID, payload, rlog()) == {"match": False, "captions": [], "domain": True}
    assert "domain" not in store.get_stage_fingerprints(VID)

    llm.set_test_backend(json=backend(lambda prompt: DomainResult(items=[DomainItem(n=1, domain="Money")])))
    assert pipeline.retry_supplementary(VID, payload, rlog()) is None
    assert [p.domain for p in store.get_principles_for_video(VID)] == ["Money"]
    assert "domain" in store.get_stage_fingerprints(VID)
    assert rows("SELECT old_domain, new_domain FROM domain_changes") == [("", "Money")]


def test_a_queue_row_written_before_the_stage_existed_is_still_read():
    assert pipeline.parse_supplementary_payload('{"match": true, "captions": [3]}') == {"match": True, "captions": [3]}


# ---- videos that were processed before the stage, or whose domain prompt changed --------------------------------
def _forget_domain_fingerprint():
    con = sqlite3.connect(store.DB_PATH)
    con.execute("DELETE FROM stage_fingerprints WHERE video_id = ? AND stage = 'domain'", (VID,))
    con.commit()
    con.close()


def test_a_video_from_before_the_stage_is_classified_by_the_retry_task_with_no_bookmark(env):
    seed()
    _forget_domain_fingerprint()
    assert pipeline.stale_domain_videos() == [VID]
    llm.set_test_backend(json=answer({"n": 1, "domain": "Learning"}))
    assert pipeline.refresh_stale_domains(quiet) == [VID]
    assert [p.domain for p in store.get_principles_for_video(VID)] == ["Learning"]
    assert rows("SELECT old_domain, new_domain FROM domain_changes") == [("Self", "Learning")]      # the old value is kept
    assert "domain" in store.get_stage_fingerprints(VID) and pipeline.stale_domain_videos() == []


def test_a_video_whose_domain_stage_keeps_failing_is_left_alone_after_the_attempt_limit(env):
    seed()
    _forget_domain_fingerprint()
    llm.set_test_backend(json=down)
    for _ in range(pipeline.DOMAIN_BACKFILL_MAX_ATTEMPTS):
        assert pipeline.refresh_stale_domains(quiet) == []
    llm.set_test_backend(json=lambda *a: pytest.fail("tried again after the limit"))
    assert pipeline.refresh_stale_domains(quiet) == []
    assert [p.domain for p in store.get_principles_for_video(VID)] == ["Self"]         # nothing was lost on the way


def test_a_video_in_the_retry_queue_is_not_touched_by_the_refresh(env):
    seed()
    _forget_domain_fingerprint()
    store.save_pending_retry(VID, URL, "عنوان", "supplementary", json.dumps({"match": True, "captions": []}), "", "x")
    assert pipeline.stale_domain_videos() == []


def test_a_changed_domain_prompt_redoes_only_the_domain_on_the_next_bookmark(env, monkeypatch):
    seed()
    new = dict(pipeline.post_stage_prompt_fps(), domain="9" * 16)
    monkeypatch.setattr(pipeline, "post_stage_prompt_fps", lambda: new)
    llm.set_test_backend(json=answer({"n": 1, "domain": "Faith"}))
    res = pipeline.process_video(URL, log=quiet)
    assert res.ok and "domain redone" in res.message
    assert [p.domain for p in store.get_principles_for_video(VID)] == ["Faith"]
    assert rows("SELECT * FROM principles_archive") == [] and env == []                  # no principle redone, nothing sent
    assert store.get_stage_fingerprints(VID)["domain"]["prompt_fp"] == "9" * 16


# ---- the domain review of 2026-12-04 (schema 10) ----------------------------------------------------------------
def test_every_seeded_domain_says_which_framework_supports_it_and_the_model_is_not_shown_that(env):
    seeded = [d for d in store.get_domains() if d.source == "seed"]
    assert len(seeded) == 12 and all(d.reference for d in seeded)
    seen = []

    def spy(prompt, schema, system, context):
        seen.append(prompt)
        return DomainResult(items=[])
    llm.set_test_backend(json=spy)
    domains.classify(["أ"], log=quiet)
    assert "Economy: The economy as a whole" in seen[0] and "JEL" not in seen[0]


def test_money_is_personal_money_and_the_economy_as_a_whole_is_its_own_domain(env):
    by_name = {d.name: d for d in store.get_domains()}
    assert "Personal and household money" in by_name["Money"].description
    assert "inflation" in by_name["Economy"].description and "Community, politics" in by_name["Society"].description
    llm.set_test_backend(json=answer({"n": 1, "domain": "economy"}))
    assert domains.classify(["الناتج المحلي"], log=quiet) == ["Economy"]


def test_a_schema_9_database_gets_economy_and_the_new_descriptions_and_every_video_is_classified_again(env):
    seed()
    store.add_domain("Environment", "Nature and climate")                              # added by the model: must stay as it is
    assert "domain" in store.get_stage_fingerprints(VID)
    con = sqlite3.connect(store.DB_PATH)
    con.execute("ALTER TABLE domains DROP COLUMN reference")
    con.execute("UPDATE domains SET description = 'old' WHERE name = 'Money'")
    con.execute("UPDATE domains SET description = 'mine' WHERE name = 'Environment'")
    con.execute("DELETE FROM domains WHERE name = 'Economy'")
    con.execute("PRAGMA user_version = 9")
    con.commit()
    con.close()
    store._prepared.clear()
    by_name = {d.name: d for d in store.get_domains()}
    assert "Economy" in by_name and by_name["Money"].description != "old" and by_name["Money"].reference
    assert by_name["Environment"].description == "mine" and by_name["Environment"].reference == ""
    assert "domain" not in store.get_stage_fingerprints(VID) and pipeline.stale_domain_videos() == [VID]
    assert rows("PRAGMA user_version") == [(10,)]
