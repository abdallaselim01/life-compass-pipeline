"""The domain review (2026-12-14): the automatic merge and rename of domains. No model is ever called: every answer is a fake."""
import pytest

from lifecompass import domain_review as dr
from lifecompass import llm, store
from lifecompass.domain_review import Merge, Rename, ReviewResult
from test_stage_rerun import env, rows  # noqa: F401


def put(text, domain, video="vid00000001"):
    return store.insert_principle(store.Principle(id=None, principle=text, domain=domain, video_id=video))


def names():
    return [d.name for d in store.get_domains()]


def merge(source, into, reason="same area"):
    return Merge(**{"from": source, "into": into, "reason": reason})


def rename(source, to, description="Training and exercise", reason="typo"):
    return Rename(**{"from": source, "to": to, "description": description, "reason": reason})


def answering(result):
    calls = []

    def fake(prompt, schema, **kw):
        calls.append((prompt, kw.get("context")))
        return result, "fake-model"
    fake.calls = calls
    return fake


def quiet(*args, **kwargs):
    return None


# ---- the store: one merge / one rename is one safe transaction --------------------------------------------------
def test_merge_moves_every_principle_logs_each_move_and_archives_the_domain(env):
    store.add_domain("Fitness", "Exercise and training", "model")
    a, b = put("train every day", "Fitness"), put("sleep well", "Fitness")
    put("look after your health", "Health")
    assert store.merge_domain("Fitness", "Health", "same area") == 2
    assert "Fitness" not in names()
    assert rows("SELECT domain FROM principles ORDER BY id") == [("Health",)] * 3
    changes = rows("SELECT principle_id, old_domain, new_domain, reason FROM domain_changes ORDER BY principle_id")
    assert [c[:3] for c in changes] == [(a, "Fitness", "Health"), (b, "Fitness", "Health")]
    assert all("domain review: merged into Health" in c[3] and "same area" in c[3] for c in changes)
    assert rows("SELECT name, source, merged_into, reason FROM domains_archive") == [("Fitness", "model", "Health", "same area")]


def test_a_base_domain_is_never_merged_away_or_renamed(env):
    with pytest.raises(ValueError):
        store.merge_domain("Money", "Economy", "x")
    with pytest.raises(ValueError):
        store.rename_domain("Money", "Cash", "Cash", "x")
    assert "Money" in names() and rows("SELECT COUNT(*) FROM domains_archive") == [(0,)]


def test_rename_moves_the_principles_and_archives_the_old_row(env):
    store.add_domain("Fitnes", "Training", "model")
    put("train every day", "Fitnes")
    assert store.rename_domain("Fitnes", "Fitness", "Exercise and training", "typo") == 1
    assert "Fitness" in names() and "Fitnes" not in names()
    assert rows("SELECT domain FROM principles") == [("Fitness",)]
    assert rows("SELECT old_domain, new_domain FROM domain_changes") == [("Fitnes", "Fitness")]
    assert rows("SELECT name, reason FROM domains_archive") == [("Fitnes", "renamed to Fitness: typo")]


def test_a_rename_onto_another_domains_name_changes_nothing(env):
    store.add_domain("Fitness", "Training", "model")
    with pytest.raises(ValueError):
        store.rename_domain("Fitness", "Health", "Health", "x")
    assert "Fitness" in names() and rows("SELECT COUNT(*) FROM domains_archive") == [(0,)]


# ---- apply: the reply is checked item by item -------------------------------------------------------------------
def test_apply_ignores_what_breaks_a_rule_and_applies_the_rest(env):
    store.add_domain("Fitness", "Training", "model")
    store.add_domain("Jobs", "Work", "model")
    put("a", "Fitness")
    reply = ReviewResult(merges=[merge("Money", "Economy"),            # a base domain
                                 merge("Nothing", "Health"),          # not listed
                                 merge("Fitness", "Fitness"),         # itself
                                 merge("fitness", "Health"),          # valid (case does not matter)
                                 merge("Fitness", "Self")],           # already merged away in this reply
                         renames=[rename("Jobs", "work in progress!"),    # invalid name
                                  rename("Jobs", "Health"),             # taken
                                  rename("Jobs", "Vocation", "Work and jobs"),
                                  rename("Vocation", "Careers", "Work and jobs")])    # a plural of Career is Career: taken
    out = dr.apply(reply, quiet)
    assert out == {"merged": ["Fitness -> Health"], "renamed": ["Jobs -> Vocation"]}
    assert "Money" in names() and "Fitness" not in names() and "Vocation" in names() and "Careers" not in names()


def test_apply_stops_at_the_limit_per_review(env, monkeypatch):
    for name in ("Aaa", "Bbb"):
        store.add_domain(name, "x", "model")
    monkeypatch.setattr(dr, "_max_changes", lambda: 1)
    out = dr.apply(ReviewResult(merges=[merge("Aaa", "Health"), merge("Bbb", "Health")]), quiet)
    assert out["merged"] == ["Aaa -> Health"] and "Bbb" in names()


def test_two_domains_cannot_be_merged_into_each_other(env):
    store.add_domain("Aaa", "x", "model")
    store.add_domain("Bbb", "y", "model")
    out = dr.apply(ReviewResult(merges=[merge("Aaa", "Bbb"), merge("Bbb", "Aaa")]), quiet)
    assert out["merged"] == ["Aaa -> Bbb"] and "Bbb" in names()


# ---- when a review is due ---------------------------------------------------------------------------------------
def test_nothing_is_due_and_no_model_is_called_while_every_domain_is_a_base_domain(env, monkeypatch):
    fake = answering(ReviewResult())
    monkeypatch.setattr(llm, "generate_json", fake)
    assert dr.pending() is None and dr.run_if_due(quiet) is None and fake.calls == []


def test_a_review_runs_once_per_state_of_the_list(env, monkeypatch):
    store.add_domain("Fitness", "Training", "model")
    put("train every day", "Fitness")
    fake = answering(ReviewResult(merges=[merge("Fitness", "Health")]))
    monkeypatch.setattr(llm, "generate_json", fake)
    out = dr.run_if_due(quiet)
    assert out["status"] == "done" and out["merged"] == ["Fitness -> Health"]
    assert fake.calls[0][1] == "domain[review]"                  # the domain stage's call: model family only
    assert dr.pending() is None                                  # the list as it is now was reviewed
    store.add_domain("Jobs", "Work", "model")
    assert dr.pending() is not None                              # a new domain makes the next review due


def test_the_request_names_the_status_and_shows_examples_only_for_changeable_domains(env):
    store.add_domain("Fitness", "Training", "model")
    put("train every day", "Fitness")
    text = dr.render(store.get_domains(), store.domain_usage(), {"Fitness": store.domain_samples("Fitness", 5)})
    assert "- Fitness [added by the model: may be merged or renamed] (1 principles): Training" in text
    assert "- Money [fixed: can only receive]" in text and "example: train every day" in text
    assert text.count("example:") == 1


# ---- failures: only the model's own bad answer counts -----------------------------------------------------------
def test_a_network_failure_is_never_counted_but_unusable_answers_are(env, monkeypatch):
    store.add_domain("Fitness", "Training", "model")

    def down(*a, **k):
        raise llm.StageSkippedError("extract: all models failed: ConnectError")
    monkeypatch.setattr(llm, "generate_json", down)
    for _ in range(dr._max_attempts() + 3):
        assert dr.run_if_due(quiet)["status"] == "waiting"
    assert dr.pending() is not None                              # never given up because of the internet

    def junk(*a, **k):
        raise llm.StageSkippedError("all models failed: could not parse the response into ReviewResult")
    monkeypatch.setattr(llm, "generate_json", junk)
    for _ in range(dr._max_attempts()):
        assert dr.run_if_due(quiet)["status"] == "waiting"
    assert dr.pending() is None                                  # used up for this exact list, until it (or the prompt) changes
