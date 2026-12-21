"""Workflow packages (core_daemon/workflow/packs.py): the format, how guidance joins the built-in sections, input
defaults, and that a run without a package is untouched. The preset store is replaced by an in-memory one here; the
cloud path (entitlement, grant, decryption) is covered with the real cloud in the private repository."""
from __future__ import annotations

import json

import pytest

from core_daemon import asset_checks, preset_store
from core_daemon.store import Problem
from core_daemon.workflow import packs, registry


@pytest.fixture(autouse=True)
def _workflows():
    """The real definitions: other test modules replace or unregister them, and an imported module does not register
    again."""
    from core_daemon.workflow.graphs import model_3d, vfx

    registry.register(model_3d.DEFINITION)
    registry.register(vfx.DEFINITION)


def pack(**over) -> bytes:
    doc = {"format": 1, "workflow": "model_3d",
           "guidance": {"shape": "Keep every outline flat-shaded.", "mat": {"text": "Two tones per material.", "replace": True}},
           "input": {"quality": "high", "assetType": "character"}}
    doc.update(over)
    return json.dumps(doc).encode()


@pytest.fixture
def cloud(monkeypatch):
    """Packages the preset store would hand out, by asset id."""
    held: dict[str, bytes] = {}
    opened: list[str] = []

    def open_(asset_id, *, purpose="viewport"):
        opened.append(asset_id)
        if asset_id not in held:
            raise Problem(403, "not entitled", code="NOT_ENTITLED")
        return held[asset_id]

    monkeypatch.setattr(preset_store, "open", open_)
    held["workflow.toon"] = pack()
    return held, opened


def test_a_package_is_checked_against_the_workflow_it_adapts():
    parsed = packs.parse(pack())
    assert parsed["guidance"]["shape"] == {"text": "Keep every outline flat-shaded.", "replace": False}
    assert parsed["guidance"]["mat"]["replace"] is True
    for bad, words in ((pack(format=2), "format"), (pack(workflow="nope"), None),
                       (pack(guidance={"not_a_node": "x"}), "no node"), (pack(extra=1), "unknown keys"),
                       (pack(guidance={"shape": ""}), "1 to"), (pack(input={"workflowPack": "x"}), "input"),
                       (b"{oops", "not JSON")):
        with pytest.raises(Problem) as exc:
            packs.parse(bad)
        if words:
            assert exc.value.code == "WORKFLOW_PACK_INVALID" and words in str(exc.value)


def test_the_publish_check_is_the_same_parse():
    assert asset_checks.check_workflow_pack(pack())["workflow"] == "model_3d"
    with pytest.raises(ValueError, match="no node"):
        asset_checks.check_workflow_pack(pack(guidance={"not_a_node": "x"}))


def test_guidance_is_appended_or_replaces_and_a_run_without_a_package_is_untouched(cloud):
    assert packs.guidance(None, "shape", "BASE") == "BASE"
    assert packs.guidance("workflow.toon", "shape", "BASE") == "BASE\n\nKeep every outline flat-shaded."
    assert packs.guidance("workflow.toon", "mat", "BASE") == "Two tones per material."
    assert packs.guidance("workflow.toon", "review", "BASE") == "BASE"
    assert packs.guidance("workflow.toon", "shape", "") == "Keep every outline flat-shaded."
    assert packs.for_current_node("BASE") == "BASE"  # outside a running node


def test_input_defaults_sit_under_the_users_own_values_and_the_workflow_must_match(cloud):
    held, opened = cloud
    assert packs.with_defaults("model_3d", {"prompt": "a knight"}) == {"prompt": "a knight"}
    assert not opened
    given = packs.with_defaults("model_3d", {"workflowPack": "workflow.toon", "quality": "balanced"})
    assert given == {"assetType": "character", "quality": "balanced", "workflowPack": "workflow.toon"}
    with pytest.raises(Problem, match="adapts 'model_3d'"):
        packs.with_defaults("vfx", {"workflowPack": "workflow.toon"})
    with pytest.raises(Problem) as exc:
        packs.with_defaults("model_3d", {"workflowPack": "workflow.other"})
    assert exc.value.code == "NOT_ENTITLED"
    with pytest.raises(Problem, match="not a workflow package"):
        packs.with_defaults("model_3d", {"workflowPack": "vfx.portal"})


def test_each_use_opens_the_package_again(cloud):
    """Nothing is kept: a lapsed subscription or a withdrawn package stops the next step."""
    held, opened = cloud
    packs.guidance("workflow.toon", "shape", "BASE")
    packs.guidance("workflow.toon", "mat", "BASE")
    assert opened == ["workflow.toon", "workflow.toon"]
    del held["workflow.toon"]
    with pytest.raises(Problem):
        packs.guidance("workflow.toon", "shape", "BASE")
