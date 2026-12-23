"""Every skill a workflow step declares exists in this repository, so no step starts without its instructions."""

from __future__ import annotations

import pytest

from core_daemon import agent_skills
from core_daemon.workflow import registry


def _declared() -> list[tuple[str, str, str]]:
    registry.load_builtin()
    return [(defn.id, node.id, ref) for defn in registry.all() for graph in defn.graphs.values()
            for node in graph.nodes for ref in node.skills]


def test_every_declared_skill_exists():
    declared = _declared()
    assert declared
    for workflow, node, ref in declared:
        skill, chapter, _ = agent_skills.split_ref(ref)
        if chapter:
            entry = agent_skills._pinned_text(None, ref)
            assert entry["content"], (workflow, node, ref)
        else:
            assert agent_skills.read_skill_layered(skill, include_lessons=False)["baseContent"], (workflow, node, ref)


def test_only_steps_that_ask_a_model_declare_skills():
    for defn in registry.all():
        for graph in defn.graphs.values():
            for node in graph.nodes:
                assert not node.skills or node.by == "ai", (defn.id, node.id)


@pytest.mark.parametrize("ref", ["", "skill/", "skill#part", "../secret", "skill/../../x", "Skill/chapter"])
def test_a_malformed_reference_is_an_error(ref):
    with pytest.raises(ValueError, match="skill reference"):
        agent_skills.split_ref(ref)
