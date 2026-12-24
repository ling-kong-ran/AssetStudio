"""Approval policy evaluation, validation and persisted default settings."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .. import store
from ..i18n import tr
from . import registry
from .types import PolicyMode, WorkflowDefinition, WorkflowPolicy

POLICY_MODES: tuple[PolicyMode, ...] = ("auto", "key", "every", "custom")
DEFAULT_MODES: tuple[PolicyMode, ...] = ("auto", "key", "every")
_DEFAULTS_KEY = "policy_defaults"
# Older saved defaults and active runs may still contain these retired limits.
_RETIRED_CAPS = {"tripoCredits", "meshyCredits"}

DEFAULT_POLICY: WorkflowPolicy = {
    "mode": "auto",
    "stops": {},
    "maxRework": 2,
    "spendCap": {},
}


def _clean_max_rework(raw: Any) -> int:
    if raw is None:
        return DEFAULT_POLICY["maxRework"]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0 or raw > 5:
        raise store.Problem(422, tr("最大返工次数必须为 0 到 5 的整数"), code="INVALID_POLICY")
    return raw


def _clean_spend_cap(raw: Any) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise store.Problem(422, tr("花费上限设置无效"), code="INVALID_POLICY")
    cleaned: dict[str, float] = {}
    for kind, limit in raw.items():
        if not isinstance(kind, str) or not kind.strip():
            raise store.Problem(422, tr("花费上限设置无效"), code="INVALID_POLICY")
        if limit is None or kind in _RETIRED_CAPS:
            continue
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            raise store.Problem(422, tr("花费上限设置无效"), code="INVALID_POLICY")
        value = float(limit)
        if not math.isfinite(value) or value < 0:
            raise store.Problem(422, tr("花费上限不能小于 0"), code="INVALID_POLICY")
        cleaned[kind] = value
    return cleaned


def clean_policy(raw: Any, defn: WorkflowDefinition | None = None) -> WorkflowPolicy:
    """Validate and normalize a workflow policy dict; drops unknown or hidden node ids when `defn` is given."""
    if not isinstance(raw, Mapping):
        raise store.Problem(422, tr("审批策略必须为对象"), code="INVALID_POLICY")

    raw_mode = raw.get("mode", DEFAULT_POLICY["mode"])
    if not isinstance(raw_mode, str) or raw_mode not in POLICY_MODES:
        raise store.Problem(
            422,
            tr("不支持的审批方式：{mode}", mode=str(raw_mode)),
            code="INVALID_POLICY",
        )

    raw_stops = raw.get("stops", {})
    if raw_stops is None:
        raw_stops = {}
    if not isinstance(raw_stops, Mapping):
        raise store.Problem(422, tr("节点停靠设置无效"), code="INVALID_POLICY")

    stops: dict[str, bool] = {}
    for node_id, should_stop in raw_stops.items():
        if not isinstance(node_id, str) or not isinstance(should_stop, bool):
            raise store.Problem(422, tr("节点停靠设置无效"), code="INVALID_POLICY")
        if defn is not None:
            spec = defn.node(node_id)
            if spec is None or spec.hidden:
                continue
        stops[node_id] = should_stop

    max_rework = _clean_max_rework(raw.get("maxRework", DEFAULT_POLICY["maxRework"]))
    spend_cap = _clean_spend_cap(raw.get("spendCap", {}))

    return {
        "mode": raw_mode,  # type: ignore[typeddict-item]
        "stops": stops,
        "maxRework": max_rework,
        "spendCap": spend_cap,
    }


def stops_at(policy: Mapping[str, Any], defn: WorkflowDefinition, node_id: str) -> bool:
    """Whether a run stops for human review after `node_id` under `policy`."""
    spec = defn.node(node_id)
    if spec is None or spec.hidden:
        return False
    mode = policy.get("mode", "auto")
    if mode == "auto":
        return False
    if mode == "key":
        return node_id in defn.key_stops
    if mode == "every":
        return node_id in defn.every_stops
    if mode == "custom":
        raw_stops = policy.get("stops")
        return bool(raw_stops.get(node_id, False)) if isinstance(raw_stops, Mapping) else False
    return False


def over_cap(policy: Mapping[str, Any], spent: Mapping[str, float]) -> list[str]:
    """Return spend kinds whose accumulated amount has reached or exceeded the configured cap."""
    raw_cap = policy.get("spendCap")
    if not isinstance(raw_cap, Mapping):
        return []
    totals = spent or {}
    exceeded: list[str] = []
    for kind, cap in raw_cap.items():
        if cap is None or kind in _RETIRED_CAPS:
            continue
        if float(totals.get(kind, 0.0)) >= float(cap):
            exceeded.append(str(kind))
    return exceeded


def load_defaults(records: Any) -> dict[str, Any]:
    """Load persisted global and per-workflow approval defaults."""
    raw = records.get_setting(_DEFAULTS_KEY)
    base: dict[str, Any] = {
        "mode": DEFAULT_POLICY["mode"],
        "maxRework": DEFAULT_POLICY["maxRework"],
        "spendCap": {},
        "workflows": {},
        # The steps to stop at of each workflow whose mode is "custom".
        "stops": {},
    }
    if not isinstance(raw, Mapping):
        return base
    mode = raw.get("mode")
    if isinstance(mode, str) and mode in DEFAULT_MODES:
        base["mode"] = mode
    max_rework = raw.get("maxRework")
    if not isinstance(max_rework, bool) and isinstance(max_rework, int) and 0 <= max_rework <= 5:
        base["maxRework"] = max_rework
    raw_cap = raw.get("spendCap")
    if isinstance(raw_cap, Mapping):
        spend_cap: dict[str, float] = {}
        for kind, limit in raw_cap.items():
            if (
                isinstance(kind, str)
                and kind.strip()
                and kind not in _RETIRED_CAPS
                and not isinstance(limit, bool)
                and isinstance(limit, (int, float))
                and math.isfinite(float(limit))
                and float(limit) >= 0
            ):
                spend_cap[kind] = float(limit)
        base["spendCap"] = spend_cap
    raw_workflows = raw.get("workflows")
    if isinstance(raw_workflows, Mapping):
        workflows: dict[str, str] = {}
        for flow, flow_mode in raw_workflows.items():
            if isinstance(flow, str) and flow.strip() and isinstance(flow_mode, str) and flow_mode in POLICY_MODES:
                workflows[flow] = flow_mode
        base["workflows"] = workflows
    raw_stops = raw.get("stops")
    if isinstance(raw_stops, Mapping):
        base["stops"] = {
            flow: {node: stop for node, stop in nodes.items() if isinstance(node, str) and isinstance(stop, bool)}
            for flow, nodes in raw_stops.items()
            if isinstance(nodes, Mapping) and base["workflows"].get(flow) == "custom"
        }
    return base


def save_defaults(records: Any, body: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and persist default policy settings; setting a workflow to None clears its override.

    A workflow can stop at steps of its own: mode "custom" with the steps under `stops`.
    """
    if not isinstance(body, Mapping):
        raise store.Problem(422, tr("默认审批设置必须为对象"), code="INVALID_POLICY")

    current = load_defaults(records)
    unknown = sorted(str(key) for key in set(body) - set(current))
    if unknown:
        raise store.Problem(422, tr("{where} 有不认识的字段：{fields}。可用字段：{allowed}。", where="policy", fields=", ".join(unknown),
                                        allowed=", ".join(sorted(current))), code="INVALID_POLICY")

    mode = current["mode"]
    if "mode" in body and body["mode"] is not None:
        raw_mode = body["mode"]
        if not isinstance(raw_mode, str) or raw_mode not in DEFAULT_MODES:
            raise store.Problem(
                422,
                tr("不支持的审批方式：{mode}", mode=str(raw_mode)),
                code="INVALID_POLICY",
            )
        mode = raw_mode

    max_rework = current["maxRework"]
    if "maxRework" in body and body["maxRework"] is not None:
        max_rework = _clean_max_rework(body["maxRework"])

    spend_cap = dict(current["spendCap"])
    if "spendCap" in body:
        spend_cap = _clean_spend_cap(body["spendCap"])

    stops = dict(current["stops"])
    if body.get("stops") is not None:
        if not isinstance(body["stops"], Mapping):
            raise store.Problem(422, tr("节点停靠设置无效"), code="INVALID_POLICY")
        for flow, nodes in body["stops"].items():
            stops[flow] = clean_policy({"mode": "custom", "stops": nodes}, registry.get(flow))["stops"]

    workflows = dict(current["workflows"])
    if "workflows" in body:
        raw_workflows = body["workflows"]
        if raw_workflows is None:
            workflows = {}
        else:
            if not isinstance(raw_workflows, Mapping):
                raise store.Problem(422, tr("工作流默认审批设置无效"), code="INVALID_POLICY")
            for flow, flow_mode in raw_workflows.items():
                if not isinstance(flow, str) or not flow.strip():
                    raise store.Problem(422, tr("工作流默认审批设置无效"), code="INVALID_POLICY")
                if flow_mode is None:
                    workflows.pop(flow, None)
                    continue
                # One saved earlier may belong to a workflow this version of the app does not have; it is kept.
                if flow not in workflows:
                    registry.get(flow)
                if not isinstance(flow_mode, str) or flow_mode not in POLICY_MODES or (flow_mode == "custom" and flow not in stops):
                    raise store.Problem(
                        422,
                        tr("不支持的审批方式：{mode}", mode=str(flow_mode)),
                        code="INVALID_POLICY",
                    )
                workflows[flow] = flow_mode

    saved: dict[str, Any] = {
        "mode": mode,
        "maxRework": max_rework,
        "spendCap": spend_cap,
        "workflows": workflows,
        "stops": {flow: nodes for flow, nodes in stops.items() if workflows.get(flow) == "custom"},
    }
    records.put_setting(_DEFAULTS_KEY, saved)
    return {
        "mode": saved["mode"],
        "maxRework": saved["maxRework"],
        "spendCap": dict(saved["spendCap"]),
        "workflows": dict(saved["workflows"]),
        "stops": dict(saved["stops"]),
    }


def default_policy(records: Any, workflow: str | None = None) -> WorkflowPolicy:
    """Build the starting WorkflowPolicy for `workflow`, preferring the workflow's mode override over the global mode."""
    defaults = load_defaults(records)
    mode = defaults["workflows"].get(workflow, defaults["mode"])
    return {
        "mode": mode,  # type: ignore[typeddict-item]
        "stops": dict(defaults["stops"].get(workflow, {})),
        "maxRework": defaults["maxRework"],
        "spendCap": dict(defaults["spendCap"]),
    }
