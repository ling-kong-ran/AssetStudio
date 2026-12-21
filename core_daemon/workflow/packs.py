"""Workflow packages: a cloud asset of family `workflow` that adapts one built-in workflow.

A package changes what the workflow's agents are told and the defaults of its input; it never carries code, so a new
kind of step needs a client release. Like every cloud asset it is delivered encrypted, needs the account's entitlement
(paid tiers: an active subscription and a live grant), and is decrypted in memory for each use; nothing of it is written
to disk in plain form. Its guidance reaches the agent command line the user runs, so it is protected in transit and at
rest, not from that agent.

Payload (JSON):

    {"format": 1,
     "workflow": "<domain>",                     # the workflow it adapts
     "guidance": {"<node id>": "text"            # appended to the built-in section of that node
                  | {"text": "...", "replace": true}},
     "input": {...}}                             # defaults under the user's own input

A run uses a package when its input names it under `workflowPack`.
"""

from __future__ import annotations

import json
from typing import Any

from .. import preset_store
from ..i18n import tr
from ..store import Problem
from . import registry

FAMILY = "workflow"
FORMAT = 1
INPUT_KEY = "workflowPack"
MAX_GUIDANCE = 20_000


def _bad(message: str) -> Problem:
    return Problem(422, tr("工作流包无效：{message}", message=message), code="WORKFLOW_PACK_INVALID")


def parse(raw: bytes) -> dict[str, Any]:
    """The checked package. Raises Problem(422, WORKFLOW_PACK_INVALID) naming what is wrong."""
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _bad(f"not JSON ({exc})") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise _bad(f"format must be {FORMAT}")
    unknown = set(doc) - {"format", "workflow", "guidance", "input"}
    if unknown:
        raise _bad(f"unknown keys {sorted(unknown)}")
    domain = doc.get("workflow")
    if not isinstance(domain, str):
        raise _bad("workflow must name a workflow")
    defn = registry.get(domain)
    guidance = doc.get("guidance") or {}
    if not isinstance(guidance, dict):
        raise _bad("guidance must be an object")
    sections: dict[str, dict[str, Any]] = {}
    for node, value in guidance.items():
        if defn.node(node) is None:
            raise _bad(f"workflow {domain!r} has no node {node!r}")
        if isinstance(value, str):
            value = {"text": value}
        if not isinstance(value, dict) or set(value) - {"text", "replace"} or not isinstance(value.get("text"), str) \
                or not isinstance(value.get("replace", False), bool):
            raise _bad(f"guidance.{node} must be a text or {{text, replace}}")
        text = value["text"].strip()
        if not text or len(text) > MAX_GUIDANCE:
            raise _bad(f"guidance.{node} must hold 1 to {MAX_GUIDANCE} characters")
        sections[node] = {"text": text, "replace": bool(value.get("replace"))}
    defaults = doc.get("input") or {}
    if not isinstance(defaults, dict) or INPUT_KEY in defaults:
        raise _bad("input must be an object of input defaults")
    return {"format": FORMAT, "workflow": domain, "guidance": sections, "input": defaults}


def load(asset_id: str) -> dict[str, Any]:
    """The package `asset_id`, decrypted in memory through the preset store and checked."""
    if not asset_id.startswith(FAMILY + "."):
        raise _bad(f"{asset_id} is not a workflow package")
    return parse(preset_store.open(asset_id, purpose="internal"))


def with_defaults(domain: str, given: dict[str, Any]) -> dict[str, Any]:
    """`given` with the defaults of the package it names (the user's own values win). Checks at the start of a run that
    the account may use the package and that it adapts `domain`."""
    asset_id = given.get(INPUT_KEY)
    if asset_id is None:
        return given
    if not isinstance(asset_id, str) or not asset_id:
        raise _bad(f"{INPUT_KEY} must be an asset id")
    pack = load(asset_id)
    if pack["workflow"] != domain:
        raise _bad(f"{asset_id} adapts {pack['workflow']!r}, not {domain!r}")
    return {**pack["input"], **given}


def guidance(asset_id: str | None, node: str, base: str) -> str:
    """The instructions for `node`: the built-in `base`, with the package's section appended or in its place."""
    if not asset_id:
        return base
    section = load(asset_id)["guidance"].get(node)
    if section is None:
        return base
    if section["replace"] or not base:
        return section["text"]
    return base + "\n\n" + section["text"]


def for_current_node(base: str) -> str:
    """`base` adapted by the package of the run whose node is executing here; unchanged outside a run or without one."""
    from . import gates

    try:
        ctx = gates.context()
    except RuntimeError:
        return base
    root = ctx.records.run(ctx.root_run_id) or {}
    return guidance((root.get("input") or {}).get(INPUT_KEY), ctx.node_id, base)


def catalog(*, refresh: bool = False) -> list[dict[str, Any]]:
    """The workflow packages this account can see (signed out: the public catalogue)."""
    if preset_store.signed_in():
        return preset_store.catalog(FAMILY, refresh=refresh)
    return preset_store.public_catalog(FAMILY, refresh=refresh)
