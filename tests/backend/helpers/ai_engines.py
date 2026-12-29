"""The engines as the tests reach them: one function each, whose body names what the app calls today.

Whoever replaces an engine changes its line here and nothing else in the tests. The arguments of these functions are the tests' own;
what comes back is text for a session, the JSON for a question, bytes or a path for a picture, and an error is the app's own.
"""
from __future__ import annotations

import base64
import copy
import threading
from pathlib import Path
from typing import Any, Callable, TypedDict

import pytest

from joint_fixtures import chest
from core_daemon import (
    ai, blueprint_vision, media, single_asset_jobs, studio_agent,
)
from core_daemon.ai import answer, channels, image_channels, net, pictures, programs
from core_daemon.ai.work import Helper
from core_daemon.store import Problem, Store  # noqa: F401 - Problem for the tests
from core_daemon.workflow import api as workflow_api
from core_daemon.workflow import gates, registry
from core_daemon.workflow.model3d import build_session
from core_daemon.workflow.runtime import WorkflowRuntime
from core_daemon.workflow.types import ChildSpec, GraphSpec, NodeSpec, StageSpec, WorkflowDefinition

from ai_stand_ins import PICTURE, TOOL_INPUTS

# ------------------------------------------------------------------------------------------------ sessions of agent programs


def _step_of(cli: str | None) -> Any:
    """The step at work, of a run that was started with the program `cli`."""
    ctx = copy.copy(gates.context())
    ctx.__class__ = type("Step", (type(ctx),), {"program": cli} if cli else {})
    return ctx


def workshop_session(store, text, *, cli=None, folder=None, turn=None, cancel=None) -> str:
    ctx = ai.Outside(store, program=cli, **({"stopped": cancel.is_set} if cancel else {}))
    return ai.run_agent(ctx, text, scope="vfx", native_skills=False, folder=folder, turn=turn).text


def assistant_session(store, text, *, cli=None, talk=None, cancel=None) -> str:
    ctx = ai.Outside(store, program=cli, **({"stopped": cancel.is_set} if cancel else {}))
    return ai.run_agent(ctx, text, scope="all", native_skills=True, session=talk).text


def model_session(text, *, cli=None, files={}) -> dict[str, Any]:
    """In a step of a run. The program leaves output.glb and build.py."""
    ctx = _step_of(cli)
    return build_session.build(ctx, text, ctx.new_dir(), title="part", files=files)


def website_session(text, folder, *, cli=None, limit=600.0) -> str:
    """In a step of a run."""
    ctx = _step_of(cli)
    return ai.run_session(ctx, text, folder, scope="website", seconds=limit, models=ctx.models, patient=True).text


def job_of_a_picture(store, name, picture, *, cli) -> dict[str, Any]:
    """A session that builds the model of a single concept; it tells of a failure in what it returns."""
    return single_asset_jobs.start_job(store, ref_image_path=picture, single_quality="balanced", name=name, cli=cli, run_async=False)


def stop_jobs_of_pictures(store) -> None:
    for job in single_asset_jobs.list_jobs(store):
        single_asset_jobs.cancel_job(store, job["id"])


# ------------------------------------------------------------------------------------------------ questions


def model_question(text, *, cli=None, files={}, schema=None, check=lambda answer: answer) -> dict[str, Any]:
    """In a step of a run."""
    return ai.ask(_step_of(cli), text, check, files=files, schema=schema, agent=True).value


def edits_of_a_library_model(store, text, *, parts, materials) -> dict[str, Any]:
    """Proposed for the model of a person who changes it by hand, so without a run."""
    view = "data:image/png;base64," + base64.b64encode(PICTURE).decode()
    return workflow_api._propose_edits(ai.Outside(store), {"text": text, "picture": view}, parts, materials)


def program_question(store, text, *, cli=None, picture=None, schema=None) -> dict[str, Any]:
    """From this program, also when there is a channel."""
    ctx = ai.Outside(store, program=cli)
    asked = answer.Program(ctx, {"study.png": picture} if picture else {})
    try:
        return answer.settle(ctx, asked, text, dict, schema)[0]
    finally:
        asked.close()


def question(store, text, *, picture=None) -> dict[str, Any]:
    """Whoever answers questions: the dialogue channel of the person, or an agent program."""
    return ai.ask(ai.here(store), text, dict, files={"study.png": picture} if picture else {}).value


def conversation(store, text, *, history=None, cancel=None, attachments=None) -> str:
    """The assistant with the dialogue channel, which may call the tools of the app."""
    return studio_agent.run_studio_agent(store, message=text, history=history, cancel_event=cancel, context={"attachments": attachments or []})["reply"]


def critic(store, sheet) -> dict[str, Any]:
    return blueprint_vision.run_adversarial_critic_audit(sheet, critic_provider="model", store=store)


# ------------------------------------------------------------------------------------------------ pictures


def picture_of_a_run(text, name, *, references=()) -> bytes:
    """In a step of a run, which keeps the picture `name`. Whoever draws there: the channel of the person, or an agent program."""
    return ai.draw(gates.context(), text, task=name, references=references).path.read_bytes()


def picture(store, text, *, references=()) -> bytes:
    return ai.draw(ai.here(store), text, task="picture", references=references).path.read_bytes()


def picture_of_a_program(text, name="a picture of a program", *, cli, references=()) -> bytes:
    """In a step of a run, from this program also when there is a channel."""
    return pictures.drawn_by(gates.context(), Helper("program", cli, cli), text, references, name).path.read_bytes()


def ordered_picture(store, turn, text, *, scope="vfx") -> bytes:
    """The one an agent orders with the tool studio_media during its turn."""
    return Path(media.workshop(store, {"scope": scope, "turnId": turn}, "image", text)["path"]).read_bytes()


def models_of(store, provider) -> dict[str, Any]:
    return channels.fetch_provider_models(store, provider)


# ------------------------------------------------------------------------------------------------ numbers an engine keeps to

PAUSES = ((net, "PAUSES"), (net, "SHORT_PAUSES"))  # before a provider or a program that has hiccuped is asked again: in a run, elsewhere


# ------------------------------------------------------------------------------------------------ settings, as the settings page makes them


def channel(store, name, address, *, protocol="openai", capability="dialogue", model="model-a", key="sk-test-key", size=None) -> None:
    channels.configure_ai_provider(store, name, name=name, base_url=address, protocol=protocol, capability=capability, model=model,
                                   api_key=key, image_size=size, enabled=True, set_active=capability == "dialogue",
                                   tool_inputs=image_channels.ToolInputs.of(TOOL_INPUTS) if protocol == "mcp_image" else None)


def no_channel(store, name) -> None:
    channels.delete_ai_provider(store, name)


def model_to_change(store, folder) -> dict[str, Any]:
    """The input of a run of the 3D workshop in which a program works on a model of the library."""
    return {"context": {"assetId": store.import_path(chest(folder / "chest.glb"), source="test")["id"]}}


def programs_allowed(store, preferred=None, *, custom=None) -> None:
    """Which program the person prefers, and that the ones nobody can confine may run."""
    programs.save_cli_settings(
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

    ID = "side_by_side.standard"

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
        registry.register(WorkflowDefinition(id=self.ID, domain="side_by_side", label="Side by side", graphs={"main": graph("main"), "part": graph("part")},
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
