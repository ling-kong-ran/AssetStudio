"""The sample package runs from its first step to the delivery with the real step kinds. Every one of them can be stopped, killed, refused
or broken, goes on from there, can be done again, gives what the package declares, and leaves nothing of the package behind."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import os
import re
import zipfile
from pathlib import Path

import pytest
from PIL import Image

import package_flows as flows
import workflow_package_fixture as fx
from core_daemon import agent_files
from core_daemon.workflow.package import read as reader
from every_step import BEGIN, Reference, Run, Walk, World, differences, killed_everywhere, until

pytestmark = [pytest.mark.blender, pytest.mark.skipif(os.name == "nt", reason="the program of the sample package is a shell script")]
FLOW = flows.FLOWS["every kind of step"]

PRIVATE = "what a script says when it breaks can be text of the package, so only its step and how it ended are told"
EXPECTED = {
    **{(graph, node, what, "fail"): PRIVATE for graph, node, what in (
        ("main", "plan", "script:check_plan"), ("main", "order", "script:order"), ("page", "frame", "script:border"), ("main", "arrange", "blender:run_package_script"))},
}


def package_texts() -> list[str]:
    """Every line of the package that a person would recognise. A text that is given to a built-in workflow is the input of that
    run, which is stored like every other one."""
    texts = []
    for path, content in flows.PACKAGE.files.items():
        if path.endswith((".md", ".py", ".json")) and path not in ("workflow.json", "prompts/voice.md"):
            texts += [part.strip() for line in content.decode("utf-8").splitlines() for part in re.split(r"\{\{\w+\}\}", line) if len(part.strip()) > 14]
    assert len(texts) > 40
    return texts


def left_over(library: Path) -> list[str]:
    """Where anything of the package lies in the library: the databases, the folders of the runs, the records of the agents."""
    wanted = [text.encode() for text in package_texts()]
    wanted += [json.dumps(text)[1:-1].encode() for text in package_texts() if json.dumps(text)[1:-1] != text]
    found = [f"{path.relative_to(library)}: {text.decode()}" for path in library.rglob("*") if path.is_file()
             for data in [path.read_bytes()] for text in wanted if text in data]
    own = {_pixels(io.BytesIO(content)) for path, content in flows.PACKAGE.files.items() if path.endswith(".png")}
    found += [f"{path.relative_to(library)}: a picture of the package" for path in library.rglob("*.png") if _pixels(path) in own]
    if (library / agent_files.WORKFLOW_OPEN_DIR).is_dir():
        found += [str(path) for path in (library / agent_files.WORKFLOW_OPEN_DIR).rglob("*") if path.is_file()]
    return found


def _pixels(picture) -> tuple:
    with Image.open(picture) as opened:
        return opened.size, opened.convert("RGBA").tobytes()


@pytest.fixture(scope="module", autouse=True)
def _gone_afterwards():
    yield
    flows.unregister()


@pytest.fixture(scope="module")
def shared(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("shared")


@pytest.fixture(scope="module")
def reference(shared) -> Reference:
    return Reference.of(FLOW, shared / "undisturbed", shared / "blender")


def test_the_sample_goes_from_the_first_step_to_the_delivery(shared, reference, caplog):
    kinds = {step.kind.name for graph in flows.PACKAGE.graphs.values() for step in graph.steps.values()}
    assert kinds == set(reader.APP.kinds)
    steps = {(graph, step) for graph, one in flows.PACKAGE.graphs.items() for step in one.steps}
    assert steps <= reference.steps and "page" in reference.met
    (hand,) = [result for (graph, _, step), result in reference.results.items() if step == "hand"]
    (folder,) = (shared / "undisturbed" / "library" / "workflow_runs").glob("*/hand/_/*/Kitchen")
    delivered = sorted(path.name for path in folder.iterdir())
    assert delivered == ["book.glb", "box.glb", "cup.png", "jug.png", "pan.png", "reading.wav", "sheet.png", "table.json", "title.wav"]
    assert json.loads((folder / "table.json").read_text()) == {"pages": 3, "even": False}
    (archive,) = folder.parent.glob("*.zip")
    assert sorted(Path(name).name for name in zipfile.ZipFile(archive).namelist()) == delivered
    assert hand and left_over(shared / "undisturbed" / "library") == []


def test_without_a_mark_the_same_package_makes_something_new(shared, reference):
    def begin(world):
        return {name: value for name, value in FLOW.begin(world).items() if name != "context"}

    new = Reference.of(dataclasses.replace(FLOW, kind="new", begin=begin), shared / "new", shared / "blender")
    assert reference.steps - new.steps == {("main", name) for name in ("build", "keep", "also")} and not new.steps - reference.steps
    (folder,) = (shared / "new" / "library" / "workflow_runs").glob("*/hand/_/*/Kitchen")
    assert sorted(path.name for path in folder.iterdir()) == ["cup.png", "jug.png", "pan.png", "reading.wav", "sheet.png", "table.json", "title.wav"]


def test_a_step_that_is_stopped_breaks_or_is_done_again_goes_on_from_there(shared, reference, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    with pytest.MonkeyPatch.context() as patch:
        world = World(tmp_path / "library", patch, shared / "blender")
        FLOW.answers(world)
        run = Run.start(world, FLOW)
        try:
            walk = Walk(run, reference.places)
            walk.go()
        finally:
            run.close()
    walk.compare(reference)
    assert walk.redone == walk.steps
    unexpected = [f"{' '.join(step)}: {wrong}" for step, wrong in walk.broken.items() if step not in EXPECTED]
    assert not unexpected, "\n".join(unexpected)
    assert not EXPECTED.keys() - walk.broken.keys(), "these keep their promise now: take them out of the list above"
    assert left_over(tmp_path / "library") == [] and not [text for text in package_texts() if text in caplog.text]


def test_a_run_goes_on_after_the_app_was_killed_at_any_step(shared, reference, tmp_path):
    results, done, library, broken = killed_everywhere(FLOW, reference.places, tmp_path / "library", shared / "blender", flows="package_flows")
    assert broken == {}
    assert done == reference.done, "a step that was done is not done again"
    assert library == reference.library, "what a run makes is there once"
    assert not differences(reference.results, results)
    assert left_over(tmp_path / "library") == []
