"""The engines as the tests reach them: one function each, whose body names what the app calls today.

Whoever replaces an engine changes its line here and nothing else in the tests. The arguments of these functions are the tests' own;
what comes back is text for a session, the JSON for a question, bytes or a path for a picture, and an error is the app's own.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, TypedDict

import pytest

from core_daemon import (
    agent_cli, agent_model_jobs, blueprint_vision, component_parallel, media, sfx_judge, studio_agent, vfx_model,
)
from core_daemon.ai import channels, image_channels, net, pictures, programs
from core_daemon.ai.work import Helper, Outside
from core_daemon.store import Problem, Store  # noqa: F401 - Problem for the tests
from core_daemon.workflow import api as workflow_api
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import agent_step
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import ChildSpec, GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

# ------------------------------------------------------------------------------------------------ sessions of agent programs


def workshop_session(store, text, *, cli=None, folder=None, turn=None, cancel=None, skills=("assetstudio-vfx",), limit=600.0) -> str:
    return agent_cli.run_mcp_turn(store, text, cli=cli, scope="vfx", work_dir_override=folder, turn_id=turn, cancel_event=cancel, skills=skills, timeout=limit)["reply"]


def assistant_session(store, text, *, cli=None, talk=None, cancel=None, limit=600.0) -> str:
    return agent_cli.run_mcp_turn(store, text, cli=cli, scope="all", session_id=talk, cancel_event=cancel, timeout=limit)["reply"]


def model_session(text, *, cli=None, files={}, limit=1500.0) -> dict[str, Any]:
    """In a step of a run. The program leaves output.glb and build.py."""
    return agent_step.build_glb("part", text, cli=cli, files=files, timeout=limit)


def website_session(text, folder, *, cli=None, limit=600.0) -> str:
    """In a step of a run."""
    return agent_step.run_cli(text, folder, cli=cli, scope="website", timeout=limit)


def old_job(store, text, picture, *, cli, limit=600.0) -> dict[str, Any]:
    """The older kind of 3D task; it tells of a failure in what it returns."""
    return agent_model_jobs.start_job(store, ref_image_path=picture, prompt=text, cli=cli, component_workflow=True, timeout_s=limit, run_async=False)


def stop_old_jobs(store) -> None:
    for job in agent_model_jobs.list_jobs(store):
        agent_model_jobs.cancel_job(store, job["id"])


def part_of_old_job(store, text, folder, program, *, cli, cancel, limit=600.0) -> tuple[str | None, str, bool]:
    """(what it broke off with, what it printed, whether its time ran out)"""
    return component_parallel._run_isolated_cli_process(store, work_dir=folder, instruction=text, cli_name=cli, timeout_s=limit, cancel_event=cancel, log_path=folder / "session.log")


# ------------------------------------------------------------------------------------------------ questions


def model_question(text, *, cli=None, files={}, schema=None, check=lambda answer: answer, limit=420.0) -> dict[str, Any]:
    """In a step of a run."""
    return agent_step.ask_json("question", text, cli=cli, files=files, output_schema=schema, check=check, timeout=limit)


def edits_of_a_library_model(store, text, *, parts, materials) -> dict[str, Any]:
    """Proposed for the model of a person who changes it by hand, so without a run."""
    token = gates.set_context(Outside(store))
    try:
        return workflow_api._propose_edits({"text": text}, parts, materials)
    finally:
        gates.reset_context(token)


def program_question(store, text, *, cli=None, model=None, picture=None, schema=None, limit=60.0) -> dict[str, Any]:
    return agent_cli.invoke_json(text, store=store, cli=cli, model=model, study_png=picture, output_schema=schema, timeout=limit)


def question(store, text, *, picture=None, limit=60.0) -> dict[str, Any]:
    """Whoever answers questions: the dialogue channel of the person, or an agent program."""
    return vfx_model.request(vfx_model.active(store), text, study_png=picture, store=store, timeout=limit)


def conversation(store, text, *, history=None, cancel=None, attachments=None) -> str:
    """The assistant with the dialogue channel, which may call the tools of the app."""
    return studio_agent.run_studio_agent(store, message=text, history=history, cancel_event=cancel, context={"attachments": attachments or []})["reply"]


def listening(store, sounds, wanted) -> list[dict[str, Any]]:
    return sfx_judge.listen(sfx_judge.available(store), [{"wav": sound} for sound in sounds], wanted)


def critic(store, sheet, *, who) -> dict[str, Any]:
    return blueprint_vision.run_adversarial_critic_audit(sheet, critic_provider=who, store=store)


# ------------------------------------------------------------------------------------------------ pictures


def picture_of_a_run(text, name, *, references=(), channel=None) -> bytes:
    """In a step of a run, which keeps the picture `name`."""
    return Path(media.image(gates.context(), text, references, name, channel=channel)["path"]).read_bytes()


def picture(store, text, *, references=()) -> bytes:
    return media.configured_image(store, text, references)["imageBytes"]


def picture_of_codex(text, *, references=()) -> bytes:
    """In a step of a run."""
    return pictures.drawn_by(gates.context(), Helper("program", "codex", "Codex"), text, references, "a picture of Codex").path.read_bytes()


def ordered_picture(store, turn, text, *, scope="vfx") -> bytes:
    """The one an agent orders with the tool studio_media during its turn."""
    return Path(media.workshop(store, {"scope": scope, "turnId": turn}, "image", text)["path"]).read_bytes()


def drawn_directly(text, *, protocol, address, key="sk-test-key", model="painter", size="2048x2048", references=None) -> str:
    """What the closed repository calls."""
    return image_channels.generate_image_direct(protocol=protocol, base_url=address, api_key=key, model=model, prompt=text, size=size, reference_images=references)["imageBase64"]


def models_of(store, provider) -> dict[str, Any]:
    return channels.fetch_provider_models(store, provider)


# ------------------------------------------------------------------------------------------------ numbers an engine keeps to

PAUSES = ((net, "PAUSES"), (net, "SHORT_PAUSES"))  # before a provider or a program that has hiccuped is asked again: in a run, elsewhere


# ------------------------------------------------------------------------------------------------ settings, as the settings page makes them


def channel(store, name, address, *, protocol="openai", capability="dialogue", model="model-a", key="sk-test-key", size=None) -> None:
    channels.configure_ai_provider(store, name, name=name, base_url=address, protocol=protocol, capability=capability, model=model,
                                   api_key=key, image_size=size, enabled=True, set_active=capability == "dialogue")


def no_channel(store, name) -> None:
    channels.delete_ai_provider(store, name)


def programs_allowed(store, preferred=None, *, custom=None) -> None:
    """Which program the person prefers, and that the ones nobody can confine may run."""
    agent_cli.save_cli_settings(
        store, **({"preferred_cli": preferred} if preferred else {}),
        **({"custom_cli_name": "Mine", "custom_cli_command": custom, "custom_cli_args": "--ask {prompt} --tools {mcp_config}"} if custom else {}),
        allow_unrestricted={name: True for name in programs.UNRESTRICTED_CLIS})


# ------------------------------------------------------------------------------------------------ steps of a run


class _State(TypedDict, total=False):
    job: str
    parts: int
    part: int
    parted: bool


class Runs:
    """A workflow whose steps do what a test hands them: `start(job)` runs `job(None)` in a step, `start(job, parts=3)` runs
    `job(0)`, `job(1)` and `job(2)`, each in a child run of its own as the parts of a model are."""

    ID = "demo.side_by_side"

    def __init__(self, runtime: Any):
        self.runtime = runtime
        self._jobs: dict[str, Callable[[int | None], Any]] = {}
        self.results: dict[str, list[Any]] = {}

        def work(state: dict[str, Any]) -> dict[str, Any]:
            if state.get("parts"):
                gates.wait_children([ChildSpec(graph="part", key=str(i), title=str(i), input={"job": state["job"], "part": i, "parted": True})
                                     for i in range(state["parts"])])
            else:
                self.results[state["job"]].append(self._jobs[state["job"]](state.get("part")))
            return {}

        graph = lambda name: GraphSpec(name=name, state=_State, entry="work", nodes=(  # noqa: E731
            NodeSpec("work", "Work", "all", by="ai", fn=work, skills=("assetstudio-part-sheets/workflow-nodes#split",)),))
        registry.register(WorkflowDefinition(id=self.ID, domain="demo", label="Side by side", graphs={"main": graph("main"), "part": graph("part")},
                                             stages=(StageSpec("all", "All"),), digest=lambda state: {"assetId": None, "summary": "", "passed": True}))

    def start(self, job: Callable[[int | None], Any], *, parts: int = 0, **given: Any) -> str:
        name = f"job-{len(self._jobs)}"
        self._jobs[name], self.results[name] = job, []
        run = self.runtime.start(self.ID, {"job": name, "parts": parts, **given})["run_id"]
        self.results[run] = self.results[name]
        return run

    def status(self, run: str) -> str:
        return self.runtime.records.run(run)["status"]

    def error(self, run: str) -> str:
        return str(self.runtime.records.run(run).get("error") or "")

    def close(self) -> None:
        self.runtime.close()
        registry.unregister(self.ID)


def in_a_step(runs: Runs, job: Callable[[], Any], **given: Any) -> Any:
    """Runs `job` as the work of a step, on the thread of the caller, so that its error arrives here."""
    if not hasattr(runs, "_plain"):
        runs._plain = {}
    key = repr(sorted(given.items()))
    if key not in runs._plain:
        runs._plain[key] = runs.start(lambda _part: None, **given)
    return runs.runtime.run_step(runs._plain[key], "work", job)


def stop_event() -> threading.Event:
    return threading.Event()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "library")


@pytest.fixture
def runs(store):
    """With as many workers as the largest computer has."""
    made = Runs(WorkflowRuntime(store, workers=6))
    yield made
    made.close()
