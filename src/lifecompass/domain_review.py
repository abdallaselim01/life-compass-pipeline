"""
The domain review: the automatic merge and rename of domains (phase 2 of docs/domain_stage_design_20261203.md; built 2026-12-14 by the
user's order). Fully automated: no human decision.

WHY. The domain stage lets the model add a domain when none fits. Over time that can leave near-duplicates ("Fitness" next to "Health")
or a clumsy name. This stage looks at the list together with what is in each domain, merges duplicates and fixes names.

WHEN. Only when a domain that the model added exists AND the list (or this stage's prompt) changed since the last review. With nothing to
review it costs nothing: no model call, no quota. Retried (a few times at most) only when the model's own answer was unusable: a
failure of the internet or of the quota is not counted (the rule of 2026-12-08), the review just waits for the next cycle.

WHAT IT MAY CHANGE. Only domains the model added (source "model"). The reviewed base domains (source "seed", with their references)
are never merged away or renamed: they can only receive a merge. At most config.toml [domains] review_max_changes per review.

HOW IT STAYS SAFE. Code never trusts the reply: every name is resolved against the real list, a new name must pass the same rules as a
new domain (domains.NEW_NAME), an item that breaks a rule is ignored (and logged), and changes are applied one by one, so a domain
merged away earlier in the reply cannot be used again. Each change is one transaction in store.py: every moved principle is recorded in
domain_changes and the old domain row goes to domains_archive. Nothing is deleted.

The call is made with the context "domain[review]": it is the domain stage's call (same model-family-only rule, same settings).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import llm, runstate, store, tunables
from .domains import DESCRIPTION_MAX_CHARS, NAME_MAX_CHARS, NEW_NAME
from .logging_setup import get_logger
from .runlog import detail as _detail

file_log = get_logger("domain_review")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTING_FP = "domain_review_fp"                 # the fingerprint of the list as it was when the last review finished
REASON_MAX_CHARS = 200
SAMPLE_CHARS = 200
_PROMPTS = ("domain_review_prompt.txt", "domain_review_request.txt")
_OWN_ANSWER_MARKERS = ("could not parse", "finish_reason")      # the model answered, and the answer was unusable (or cut)


def _text(value) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _tolerant_strings(data):
    """A missing or non-text field is read as empty: a bad item is ignored by the reader, it never spoils the whole reply."""
    if isinstance(data, dict):
        return {k: (v if isinstance(v, str) else "") for k, v in data.items()}
    return data


class Merge(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    source: str = Field(default="", alias="from")
    into: str = ""
    reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def _tolerant(cls, data):
        return _tolerant_strings(data)


class Rename(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    source: str = Field(default="", alias="from")
    to: str = ""
    description: str = ""
    reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def _tolerant(cls, data):
        return _tolerant_strings(data)


class ReviewResult(BaseModel):
    merges: list[Merge] = []
    renames: list[Rename] = []


def _max_changes() -> int:
    return tunables.get("domains", "review_max_changes")


def _max_attempts() -> int:
    return tunables.get("domains", "backfill_max_attempts")


def _read_prompt(name: str) -> str:
    return (PROJECT_ROOT / "prompts" / name).read_text(encoding="utf-8")


def current_fingerprint() -> str:
    """The list as it is now (key, description, source of each domain) and this stage's prompts: when it equals the one stored at the end
    of the last review, there is nothing new to review. Line endings do not count."""
    domains = [[store.domain_key(d.name), d.description, d.source] for d in store.get_domains()]
    prompts = [_read_prompt(name).replace("\r\n", "\n") for name in _PROMPTS]
    return hashlib.sha256(json.dumps([domains, prompts], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _attempts_key(fp: str) -> str:
    return f"domain_review_attempts:{fp}"


def pending() -> str | None:
    """The fingerprint to review for, or None when nothing is due: no domain added by the model, the list unchanged since the last
    review, or the attempts for this exact list are used up (until the list or the prompt changes)."""
    if not any(d.source == "model" for d in store.get_domains()):
        return None
    fp = current_fingerprint()
    if store.get_setting(SETTING_FP) == fp:
        return None
    if int(store.get_setting(_attempts_key(fp), "0") or 0) >= _max_attempts():
        return None
    return fp


def render(domains: list, usage: dict, samples: dict) -> str:
    """The request: every domain with its status, size and description, and a few example principles of the ones open to change."""
    template = _read_prompt("domain_review_request.txt").rstrip("\n")
    blocks = []
    for d in domains:
        status = "added by the model: may be merged or renamed" if d.source == "model" else "fixed: can only receive"
        lines = [f"- {d.name} [{status}] ({usage.get(d.name, 0)} principles): {d.description}"]
        lines += [f"    example: {_text(t)[:SAMPLE_CHARS]}" for t in samples.get(d.name, [])]
        blocks.append("\n".join(lines))
    return template.format(domains="\n".join(blocks))


def _row(name: str):
    canonical = store.canonical_domain(name)
    return next((d for d in store.get_domains() if d.name == canonical), None) if canonical else None


def apply(reply: ReviewResult, log=print) -> dict:
    """Applies a reply item by item, after checking each one against the real list. Returns {"merged": [...], "renamed": [...]}."""
    limit = _max_changes()
    merged: list = []
    renamed: list = []
    for item in reply.merges:
        if len(merged) + len(renamed) >= limit:
            _detail(f"  REVIEW: the limit of {limit} change(s) per review is reached -> the rest waits for the next review")
            break
        source, target = _row(item.source), _row(item.into)
        if source is None or target is None or source.name == target.name:
            _detail(f"  REVIEW merge {item.source!r} -> {item.into!r}: not two different listed domains -> ignored")
            continue
        if source.source != "model":
            _detail(f"  REVIEW merge {source.name!r} -> {target.name!r}: {source.name!r} is a base domain, never merged away -> ignored")
            continue
        reason = _text(item.reason)[:REASON_MAX_CHARS] or "no reason given"
        try:
            moved = store.merge_domain(source.name, target.name, reason)
        except ValueError as e:
            _detail(f"  REVIEW merge {source.name!r} -> {target.name!r}: {e} -> ignored")
            continue
        merged.append(f"{source.name} -> {target.name}")
        log(f"  Domain review: merged {source.name!r} into {target.name!r} ({moved} principle(s)): {reason}")
    for item in reply.renames:
        if len(merged) + len(renamed) >= limit:
            _detail(f"  REVIEW: the limit of {limit} change(s) per review is reached -> the rest waits for the next review")
            break
        source = _row(item.source)
        name, description = _text(item.to), _text(item.description)
        if source is None or source.source != "model":
            _detail(f"  REVIEW rename {item.source!r}: not a domain the model added -> ignored")
            continue
        if not NEW_NAME.fullmatch(name) or len(name) > NAME_MAX_CHARS or not description or len(description) > DESCRIPTION_MAX_CHARS:
            _detail(f"  REVIEW rename {source.name!r} -> {name!r}: not a valid name or description -> ignored")
            continue
        reason = _text(item.reason)[:REASON_MAX_CHARS] or "no reason given"
        try:
            moved = store.rename_domain(source.name, name, description, reason)
        except ValueError as e:
            _detail(f"  REVIEW rename {source.name!r} -> {name!r}: {e} -> ignored")
            continue
        renamed.append(f"{source.name} -> {name}")
        log(f"  Domain review: renamed {source.name!r} to {name!r} ({moved} principle(s)): {reason}")
    return {"merged": merged, "renamed": renamed}


def review(log=print) -> dict:
    """One review: asks the model, applies what is valid. Raises llm.StageSkippedError when no model could answer."""
    domains = store.get_domains()
    usage = store.domain_usage()
    samples = {d.name: store.domain_samples(d.name, tunables.get("domains", "review_samples")) for d in domains if d.source == "model"}
    reply, model = llm.generate_json(render(domains, usage, samples), ReviewResult, system=_read_prompt("domain_review_prompt.txt"),
                                     context="domain[review]", log=log)
    result = apply(reply, log)
    log(f"  Domain review by {model}: {len(result['merged'])} merged, {len(result['renamed'])} renamed.")
    return result


def _model_own_failure(error: Exception) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in _OWN_ANSWER_MARKERS)


def _count_attempt(fp: str) -> None:
    key = _attempts_key(fp)
    store.set_setting(key, str(int(store.get_setting(key, "0") or 0) + 1))


def run_if_due(log=print) -> dict | None:
    """The scheduled entry (scripts/retry_pending.py): reviews when something is due, records the list as reviewed, never raises.
    Returns None when nothing was due, else {"status": "done" | "waiting" | "failed", ...}."""
    fp = pending()
    if fp is None:
        return None
    runstate.begin("review-domains", "refresh", step="domain")
    try:
        try:
            result = review(log)
        except llm.StageSkippedError as e:
            log(f"x Domain review could not run now (it will be tried again): {e}")
            if _model_own_failure(e):
                _count_attempt(fp)
            return {"status": "waiting", "error": str(e)}
        except Exception as e:  # noqa: BLE001 -- a bug here must never stop the scheduled task
            log(f"x Domain review failed (it will be tried again): {e}")
            file_log.exception("domain review failed")
            _count_attempt(fp)
            return {"status": "failed", "error": str(e)}
        store.set_setting(SETTING_FP, current_fingerprint())          # the list as it is AFTER the changes
        result["status"] = "done"
        return result
    finally:
        runstate.end()
