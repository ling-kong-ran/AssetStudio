"""Registry of the workflows, keyed by workflow id. A workshop (domain) can offer any number of them.

The built-in ones register themselves here. Paid ones (packs.py) are opened for the account when they are used, so they
are not in `all` and `of`; `get` and `of_run` find both."""

from __future__ import annotations

import dataclasses
import importlib
import logging
import pkgutil
import re
import threading
from typing import Any

from .. import store
from ..i18n import SOURCE_LOCALE, current_locale, retranslate, tr, use_locale
from .types import Starts, WorkflowDefinition

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_definitions: dict[str, WorkflowDefinition] = {}
# The same in another interface language: (id, locale) -> (the one it was made from, the translated one).
_translated: dict[tuple[str, str], tuple[WorkflowDefinition, WorkflowDefinition]] = {}
_ID = re.compile(r"[a-z0-9_]+(\.[a-z0-9_]+)+")


def unknown(workflow: str) -> store.Problem:
    return store.Problem(
        404, tr("没有这个工作流：{workflow}", workflow=workflow), code="WORKFLOW_UNKNOWN",
        extra={"field": "workflow", "value": workflow, "allowed": sorted(d.id for d in all())},
    )


def register(defn: WorkflowDefinition) -> None:
    """Add a workflow, or replace the one with the same id. Refuses a second default for the same way of starting
    in the same workshop: which one a request without a choice gets must never depend on the import order."""
    if not _ID.fullmatch(defn.id):
        raise ValueError(f"workflow id {defn.id!r} must be dotted lower-case words, such as 'model_3d.standard'")
    if packs.is_pack(defn.id):
        raise ValueError(f"workflow id {defn.id!r}: names that start with {packs.FAMILY!r} are those of paid workflows")
    if defn.version < 1:
        raise ValueError(f"workflow {defn.id!r} needs a version of 1 or more")
    if not 1 <= defn.input_since <= defn.version:
        raise ValueError(f"workflow {defn.id!r}: input_since must be one of its versions, 1 to {defn.version}")
    if (defn.starts == "edit") != bool(defn.target):
        raise ValueError(f"workflow {defn.id!r}: one that starts as an edit, and only that, says what its target is")
    with _lock:
        if defn.default:
            for other in _definitions.values():
                if other.id != defn.id and other.default and (other.domain, other.starts) == (defn.domain, defn.starts):
                    raise ValueError(f"{defn.id!r} and {other.id!r} are both the default of {defn.domain!r} ({defn.starts})")
        _definitions[defn.id] = defn


def unregister(workflow: str) -> None:
    with _lock:
        _definitions.pop(workflow, None)


def _in_language(defn: WorkflowDefinition) -> WorkflowDefinition:
    """`defn` with its names and descriptions in the language of the request; the modules write them once, on import."""
    locale = current_locale()
    if locale == SOURCE_LOCALE:
        return defn
    made = _translated.get((defn.id, locale))
    if made is None or made[0] is not defn:
        graphs = {name: dataclasses.replace(graph, nodes=tuple(
            dataclasses.replace(spec, label=retranslate(spec.label), saves=retranslate(spec.saves), redo=retranslate(spec.redo))
            for spec in graph.nodes)) for name, graph in defn.graphs.items()}
        stages = tuple(dataclasses.replace(stage, label=retranslate(stage.label)) for stage in defn.stages)
        made = _translated[(defn.id, locale)] = (defn, dataclasses.replace(
            defn, label=retranslate(defn.label), summary=retranslate(defn.summary), graphs=graphs, stages=stages))
    return made[1]


def find(workflow: str) -> WorkflowDefinition | None:
    """The built-in workflow, or None: a stored run may name one this version of the app does not have."""
    with _lock:
        defn = _definitions.get(workflow)
        return _in_language(defn) if defn else None


def get(workflow: str) -> WorkflowDefinition:
    """The workflow to start. A paid one is opened, which checks the account's entitlement."""
    if packs.is_pack(workflow):
        return packs.definition(workflow)
    defn = find(workflow)
    if defn is None:
        raise unknown(workflow)
    return defn


def of_run(run: dict[str, Any], *, live: bool = False) -> WorkflowDefinition:
    """The workflow of a stored run. A paid one is the version the run was made with, opened when this process has not
    opened it yet; `live` checks the entitlement again, for going on with a run."""
    if packs.is_pack(run["workflow_id"]):
        return packs.definition(run["workflow_id"], run["workflow_version"], live=live)
    return get(run["workflow_id"])


def known(run: dict[str, Any]) -> WorkflowDefinition | None:
    """What this process already has of a stored run's workflow, without opening anything: for lists and messages."""
    if packs.is_pack(run["workflow_id"]):
        return packs.opened(run["workflow_id"], run["workflow_version"])
    return find(run["workflow_id"])


def of(domain: str, starts: Starts | None = None) -> list[WorkflowDefinition]:
    """The workflows of a workshop, its default first."""
    found = [d for d in all() if d.domain == domain and starts in (None, d.starts)]
    return sorted(found, key=lambda d: not d.default)


def default(domain: str, starts: Starts) -> WorkflowDefinition:
    """What a request of this workshop runs when it names no workflow."""
    for defn in of(domain, starts):
        if defn.default:
            return defn
    raise store.Problem(404, tr("这个工坊没有默认工作流：{domain}", domain=domain), code="WORKFLOW_UNKNOWN")


def all() -> list[WorkflowDefinition]:  # noqa: A001 - the contract names it `all`
    with _lock:
        return [_in_language(defn) for defn in _definitions.values()]


def load_builtin() -> None:
    from . import graphs

    with use_locale(SOURCE_LOCALE):  # what `_in_language` starts from, whoever asks first
        for info in pkgutil.iter_modules(graphs.__path__):
            importlib.import_module(f"{graphs.__name__}.{info.name}")


# packs builds its definitions from the built-in ones above.
from . import packs  # noqa: E402
