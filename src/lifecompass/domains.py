"""
The domain stage: which life domain each principle belongs to.

It runs after the principles exist (a post stage, like match and caption), sees the principles alone (never the transcript) and is
asked in its own call, with the list of domains as it is in the database right now (store.domains). The list is dynamic: the model
picks a listed domain or proposes a new one with a one-line description, and a new one is added to the list at once, so the next call
already sees it. prompts/domain_prompt.txt and prompts/domain_request.txt are the stage's prompt (part of its fingerprint); the list
itself is not part of it, so a new domain never makes every video be classified again.

Code does only what is mechanical, and never trusts the reply blindly: it reads each answer by its number, maps a listed name to the
stored one (case, spaces and a plural do not make a new domain), accepts a new domain only with a valid name and description and only
up to config.toml [domains] max_new_per_call per call, and leaves a principle with no valid answer without a domain ("") so that the
caller queues it for another try. Nothing here decides anything about the principle's text.
"""
from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, model_validator

from . import llm, store, tunables
from .runlog import detail as _detail

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAX_NEW_PER_CALL = tunables.get("domains", "max_new_per_call")     # config.toml [domains]
NEW_NAME = re.compile(r"[A-Za-z][A-Za-z\-]*( [A-Za-z][A-Za-z\-]*)?")   # one or two English words
NAME_MAX_CHARS = 30
DESCRIPTION_MAX_CHARS = 200


class DomainItem(BaseModel):
    """One answer of the model. Tolerant on purpose (a bad item is dropped by the reader, never the whole reply): the number may come
    as text, and a missing or non-text domain or description is read as empty."""
    n: int
    domain: str = ""
    new_description: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _tolerant(cls, data):
        if isinstance(data, dict):
            data = dict(data)
            if not isinstance(data.get("domain"), str):
                data["domain"] = ""
            if not isinstance(data.get("new_description"), str):
                data["new_description"] = None
        return data


class DomainResult(BaseModel):
    items: list[DomainItem]


def _load_prompt() -> str:
    return (PROJECT_ROOT / "prompts" / "domain_prompt.txt").read_text(encoding="utf-8")


def render(known: list, texts: list) -> str:
    """The request: the domains as they are now, then the numbered principles (prompts/domain_request.txt, part of the fingerprint)."""
    template = (PROJECT_ROOT / "prompts" / "domain_request.txt").read_text(encoding="utf-8").rstrip("\n")
    domains = "\n".join(f"{d.name}: {d.description}" if d.description else d.name for d in known)
    principles = "\n".join(f"{i}. {' '.join(t.split())}" for i, t in enumerate(texts, 1))
    return template.format(domains=domains, principles=principles)


def _display_name(name: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in name.split())


def classify(texts: list, *, log=print) -> list:
    """The domain of each text, in the same order: the stored name of a listed domain, or the name of a new domain that was just added
    to the list; "" for a principle that got no valid answer. Raises llm.StageSkippedError when no model could answer."""
    if not texts:
        return []
    known = store.get_domains()
    by_key = {store.domain_key(d.name): d.name for d in known}
    reply, model = llm.generate_json(render(known, texts), DomainResult, system=_load_prompt(), context="domain[1]", log=log)
    out = [""] * len(texts)
    created: list = []
    for item in reply.items:
        i = item.n - 1
        if not 0 <= i < len(texts) or out[i]:
            _detail(f"  DOMAIN item n={item.n}: no such principle, or already answered -> ignored")
            continue
        name = " ".join(item.domain.split())
        key = store.domain_key(name)
        if not key:
            _detail(f"  DOMAIN item n={item.n}: empty domain -> no domain for now")
            continue
        if key in by_key:
            out[i] = by_key[key]
            if by_key[key] != name:
                _detail(f"  DOMAIN item n={item.n}: {name!r} read as the listed domain {by_key[key]!r}")
            continue
        description = " ".join((item.new_description or "").split())
        if not NEW_NAME.fullmatch(name) or len(name) > NAME_MAX_CHARS or not description or len(description) > DESCRIPTION_MAX_CHARS:
            _detail(f"  DOMAIN item n={item.n}: {name!r} is not a listed domain and not a valid new one (name or description) -> no domain for now")
            continue
        if len(created) >= MAX_NEW_PER_CALL:
            _detail(f"  DOMAIN item n={item.n}: {name!r} would be new domain number {len(created) + 1}; at most {MAX_NEW_PER_CALL} per call -> no domain for now")
            continue
        display = _display_name(name)
        if store.add_domain(display, description, "model"):
            created.append(display)
            _detail(f"  DOMAIN new domain added: {display!r} -- {description}")
        else:                       # another process added it between the list and now
            display = store.canonical_domain(display) or display
        by_key[key] = display
        out[i] = display
    log(f"  Domain: {sum(1 for d in out if d)} of {len(texts)} principle(s) classified by {model}"
        + (f"; new domain(s): {', '.join(created)}" if created else "") + ".")
    return out
