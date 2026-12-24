"""What the user saves about a project reaches the agents and the effect designer working in it, and only there."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from glb_fixture import sample_glb

from core_daemon import agent_cli, planner, projects, studio_agent
from core_daemon.api import create_app
from core_daemon.store import Store
from core_daemon.vfx import design

BRIEF = "Low-poly harbour town, one unit is one metre"


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def _project(store: Store, **settings) -> str:
    return projects.create_project(store, name="Harbour", settings=settings)["id"]


def _turn(store: Store, scope: str) -> None:
    agent_cli.workshop_turn(store, scope=scope, prompt="a bell", turn_id="t", context={}, attachments=[],
                            cancel_event=threading.Event(), work_dir=store.root)


def test_agent_turns_carry_the_settings_of_their_own_project(store: Store, monkeypatch):
    sent: list[tuple[str, str]] = []

    def turn(_store, instruction, *, scope, **_):
        sent.append((scope, instruction))
        return {"cli": "claude", "label": "Claude", "reply": "ok", "toolLogs": []}

    monkeypatch.setattr(agent_cli, "run_mcp_turn", turn)
    workshops = list(agent_cli._WORKSHOP_SCOPE_INSTRUCTIONS)
    with projects.use_project(_project(store, brief=BRIEF, targetEngine="unity", platform="vr")):
        for scope in workshops:
            _turn(store, scope)
        chat = studio_agent._build_local_cli_assistant_prompt(store, "a bell", [], {})
        system = studio_agent._system_prompt(store, {})
    assert [scope for scope, _ in sent] == workshops  # each workshop's turn has that workshop's tools
    for text in (*(text for _, text in sent), chat, system):
        assert BRIEF in text and "target engine: unity" in text and "target platform: vr" in text
    for _, text in sent:
        assert text.index(BRIEF) < text.index("User request: a bell")

    # Another project names only what is filled in there, and nothing at all when nothing is.
    with projects.use_project(_project(store, targetEngine="godot")):
        assert [line.strip() for line in projects.agent_lines(store)][1:] == ["target engine: godot"]
    with projects.use_project(_project(store)):
        _turn(store, workshops[0])
        assert projects.agent_lines(store) == []
    assert BRIEF not in sent[-1][1] and "Project settings" not in sent[-1][1]


def test_the_effect_designer_gets_the_brief_as_data_next_to_the_request(store: Store, monkeypatch):
    monkeypatch.delenv("ASSET_STUDIO_PLANNER_MODE", raising=False)
    graph = json.loads((Path(__file__).parents[1] / "fixtures/vfx/shield.json").read_text(encoding="utf-8"))["graph"]
    phase = graph["design"]["phases"][0]["id"]
    answer = {"title": "Spark", "category": planner.VFX_PRIMARY_CATEGORIES[0], "graph": graph,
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


def test_exports_refuse_formats_they_would_not_convert_to(store: Store):
    asset = store.import_bytes(sample_glb(), "crate.glb")["id"]
    headers = {"Authorization": "Bearer " + "t" * 32}
    with TestClient(create_app(store, "t" * 32), headers=headers) as client:
        batch = client.post("/production/assets/batch-export", json={"assetIds": [asset]})
        assert batch.status_code == 200 and batch.json()["items"][0]["format"] == "glb"
        for change in ({"format": "fbx"}, {"engine": "unity"}):
            assert client.post("/production/assets/batch-export", json={"assetIds": [asset], **change}).status_code == 422
        # The stored file is binary glTF; it is not handed out under another format's name.
        assert client.post(f"/production/assets/{asset}/export", json={"format": "gltf"}).status_code == 422
        assert client.post(f"/production/assets/{asset}/export", json={"format": "glb"}).status_code == 200
