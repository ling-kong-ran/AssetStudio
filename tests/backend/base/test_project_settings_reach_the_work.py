"""What the user saves about a project reaches the agents and the effect designer working in it, and only there."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from places import TESTS

from core_daemon import projects, studio_agent
from core_daemon.store import Store
from core_daemon.vfx import design, schema
from core_daemon.workflow import workshop_instructions
from core_daemon.workflow.workshop_steps import WORKSHOPS

BRIEF = "Low-poly harbour town, one unit is one metre"


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def _project(store: Store, **settings) -> str:
    return projects.create_project(store, name="Harbour", settings=settings)["id"]


def _told(store: Store, domain: str) -> str:
    """What the agent of a step in this workshop is told."""
    ctx = SimpleNamespace(store=store, domain=domain, guidance=lambda: "Know this.")
    return workshop_instructions.text(ctx, {"prompt": "a bell"}, {}, store.root, again=False, so_far=[])


def test_agent_turns_carry_the_settings_of_their_own_project(store: Store):
    with projects.use_project(_project(store, brief=BRIEF, targetEngine="unity", platform="vr")):
        sent = {domain: _told(store, domain) for domain in WORKSHOPS}
        chat = studio_agent._build_local_cli_assistant_prompt(store, "a bell", [], {}, lambda folder: [], store.root)
        system = studio_agent._system_prompt(store, {})
    for text in (*sent.values(), chat, system):
        assert BRIEF in text and "target engine: unity" in text and "target platform: vr" in text
    for domain, text in sent.items():
        assert text.startswith(workshop_instructions.TOOLS[domain]) and text.index(BRIEF) < text.index("Know this.") < text.index("User request: a bell")

    # Another project names only what is filled in there, and nothing at all when nothing is.
    with projects.use_project(_project(store, targetEngine="godot")):
        assert [line.strip() for line in projects.agent_lines(store)][1:] == ["target engine: godot"]
    with projects.use_project(_project(store)):
        plain = _told(store, "motion")
        assert projects.agent_lines(store) == []
    assert BRIEF not in plain and "Project settings" not in plain


def test_the_effect_designer_gets_the_brief_as_data_next_to_the_request(store: Store, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    graph = json.loads((TESTS / "fixtures/vfx/shield.json").read_text(encoding="utf-8"))["graph"]
    phase = graph["design"]["phases"][0]["id"]
    answer = {"title": "Spark", "category": schema.CATEGORIES[0], "graph": graph,
              "beats": [{"phase": phase, "frame": frame, "shows": "x"} for frame in (0, 2)]}

    def data(project: str) -> dict:
        asked: list[str] = []
        with projects.use_project(project):
            design.plan(store, "a blue spark", invoke=lambda text: asked.append(text) or answer)
        return json.loads(asked[0].splitlines()[-1])

    with_brief = data(_project(store, brief=BRIEF))
    without = data(_project(store, targetEngine="unity"))
    assert with_brief.pop("projectBrief") == BRIEF
    assert with_brief == without and without["request"] == "a blue spark"
