"""Registry of the workshops' workflow definitions, keyed by domain."""

from __future__ import annotations

import importlib
import logging
import pkgutil
import threading

from .. import store
from ..i18n import tr
from .types import WorkflowDefinition

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_definitions: dict[str, WorkflowDefinition] = {}


def register(defn: WorkflowDefinition) -> None:
    with _lock:
        _definitions[defn.domain] = defn


def unregister(domain: str) -> None:
    with _lock:
        _definitions.pop(domain, None)


def get(domain: str) -> WorkflowDefinition:
    with _lock:
        defn = _definitions.get(domain)
    if defn is None:
        raise store.Problem(404, tr("没有这个工作流：{domain}", domain=domain), code="WORKFLOW_UNKNOWN")
    return defn


def all() -> list[WorkflowDefinition]:  # noqa: A001 - the contract names it `all`
    with _lock:
        return list(_definitions.values())


def load_builtin() -> None:
    from . import graphs

    for info in pkgutil.iter_modules(graphs.__path__):
        name = f"{graphs.__name__}.{info.name}"
        try:
            importlib.import_module(name)
        except Exception:
            logger.exception("workflow graph module %s failed to load", name)
