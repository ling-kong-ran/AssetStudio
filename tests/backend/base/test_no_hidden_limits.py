"""What a person brings and makes has no size of ours: files arrive as long as the disk has room, and the formats of the
workshops take any number of parts and any length of words."""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import ui_documents
from fastapi.testclient import TestClient
from scene_fixtures import actor, effect
from vfx_designs import ramp, synthetic

from core_daemon import scenes, storage, studio_agent, uploads
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.formats import SpecError, check_fields, fields_in_words, integer, number, plain, vector
from core_daemon.scene_design import schema as scene_format
from core_daemon.store import Problem, Store
from core_daemon.ui_design import schema as ui_format
from core_daemon.vfx import schema as vfx_format
from core_daemon.vfx.compile import compile_design
from core_daemon.workflow.records import Records

TOKEN = "t" * 32
WORDS = "很长的名字 with several words " * 40


def arrival(*blocks: bytes, said: int | None = None, broken: bool = False):
    """A request whose body comes in these pieces, and how many of them were read."""
    read = []

    async def stream():
        for block in blocks:
            read.append(len(block))
            yield block
        if broken:
            raise ConnectionError("the sender is gone")

    return SimpleNamespace(headers={} if said is None else {"content-length": str(said)}, stream=stream), read


@pytest.mark.parametrize("blocks", [[b"a"], [b"x" * 2**20] * 200 + [b"end"]])
def test_a_file_arrives_whole_whatever_its_size(tmp_path, blocks):
    request, _ = arrival(*blocks)
    target = tmp_path / "file"
    got = asyncio.run(uploads.receive(request, target))
    assert got.size == target.stat().st_size == sum(map(len, blocks))
    with target.open("rb") as file:
        file.seek(-len(blocks[-1]), 2)
        assert file.read() == blocks[-1]


def test_a_file_the_disk_has_no_room_for_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _folder: SimpleNamespace(free=5 << 20, total=1 << 40, used=0))
    request, read = arrival(b"x" * 2**20, b"x" * 2**20, said=900 << 20)
    with pytest.raises(Problem, match="900") as refused:
        asyncio.run(uploads.receive(request, tmp_path / "file"))
    assert refused.value.status == 507 and len(read) == 2, "the sender is heard out, or it would never read the answer"
    for request, _ in (arrival(b"half", broken=True), arrival()):
        with pytest.raises((ConnectionError, Problem)):
            asyncio.run(uploads.receive(request, tmp_path / "file"))
    assert not list(tmp_path.iterdir())


# ------------------------------------------------------------------------------------------------ the formats
def crowded_scene():
    scene = scene_format.blank()
    scene["name"] = WORDS
    scene["actors"] = [actor(f"a{i}", "abcd", name=WORDS + str(i)) for i in range(120)]
    scene["items"] = [effect(f"e{i}") for i in range(3)]
    return scene


def long_interface():
    page = ui_documents.settings()
    page["artboards"][0]["root"]["children"].extend(ui_documents.text(f"line{i}", WORDS * 3, "row") for i in range(200))
    return {**page, "name": WORDS}


def rich_effect():
    graph = copy.deepcopy(synthetic("shield")["graph"])
    layer = next(x for x in graph["layers"] if (x.get("look") or {}).get("mask"))
    for i in range(40):
        graph["layers"].append({**copy.deepcopy(layer), "id": f"more_{i}", "name": WORDS,
                                "look": {**layer["look"], "mask": {"type": "image", "texture": f"pic_{i % 15}", "grid": [1, 1], "cycles": 1}}})
    graph["textures"] = {f"pic_{i}": {"prompt": WORDS, "url": ramp(16 + i)} for i in range(15)}
    graph["design"]["markers"] = {f"m_{i}": {"phase": graph["design"]["phases"][0]["id"], "frame": 0} for i in range(20)}
    return graph


def test_a_bound_stands_only_where_something_needs_it():
    fields = dict(near=number(0, None, "", "m"), far=number(None, None, "", "m"), below=number(None, 0, "", "m"), count=integer(1, None, ""), place=vector(None, None, 3, "", "m"))
    said = fields_in_words(fields, 0)
    assert [line.split(": ")[1].split("  //")[0] for line in said.splitlines()] == [
        "number 0 or more m", "number without limits, in m", "number 0 or less m", "integer 1 or more", "vector3 without limits, in m"]
    shown = plain(fields)  # what a panel gets
    assert "max" not in shown["near"] and shown["near"]["min"] == 0 and not {"min", "max"} & set(shown["far"])
    fine = dict(near=123456, far=-98765.5, below=-1e6, count=70000, place=[-5000, 0, 1e6])
    check_fields(fine, fields, "thing", {"null": False})
    for name, value, words in (("near", -1, "不能小于 0"), ("below", 1, "不能大于 0"), ("count", 0, "不能小于 1"), ("far", 1e10, "七位"), ("far", "9", "数字")):
        with pytest.raises(SpecError, match=words):
            check_fields({**fine, name: value}, fields, "thing", {"null": False})


def test_a_scene_of_any_number_of_things_is_kept_with_all_its_words(tmp_path):
    scene = crowded_scene()
    assert not scene_format.problems(scene)
    store = Store(tmp_path)
    kept = scenes.save_scene(store, name=WORDS, scene=scene)
    assert kept["name"] == WORDS.strip()
    assert [row["name"] for row in kept["scene"]["actors"]] == [row["name"] for row in scene["actors"]]


def test_an_interface_of_any_length_follows_the_format():
    assert not [str(p) for p in ui_format.problems(long_interface())]


def test_an_effect_of_many_layers_and_pictures_is_compiled():
    graph = rich_effect()
    assert not [str(p) for p in vfx_format.problems(graph)]
    made = compile_design(graph)
    assert len(made.header["notes"]) == 41, "every one of these layers has its noise rounded to the loop"
    assert len(made.images) > 15


# ------------------------------------------------------------------------------------------------ what is out of sight
def test_a_run_that_waits_for_its_person_is_listed_however_old_it_is(tmp_path):
    records = Records(Store(tmp_path))
    for i, status in enumerate(["waiting_human", "interrupted"] + ["completed", "failed", "cancelled"] * 5):
        records.create_run(run_id=f"r{i}", root_run_id=f"r{i}", workflow_id="w", workflow_version=1, domain="vfx", status=status, created_at=float(i))
    assert {run["run_id"] for run in records.runs(domain="vfx", limit=3, open_first=True)} >= {"r0", "r1"}
    assert [run["run_id"] for run in records.runs(domain="vfx", limit=3)] == ["r16", "r15", "r14"]


# ------------------------------------------------------------------------------------------------ words of a person
def test_the_assistant_reads_the_whole_conversation(tmp_path):
    talk = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"[{i}] " + "说" * 3000} for i in range(40)]
    asked = studio_agent._build_local_cli_assistant_prompt(Store(tmp_path), "go on", talk, {}, lambda folder: [], tmp_path)
    assert all(row["content"] in asked for row in talk)


def test_a_long_command_of_an_own_agent_is_kept_whole(tmp_path):
    store, folder = Store(tmp_path), "C:/tools/" + "deeply/nested/" * 40 + "agent.exe"
    arguments = " ".join(f"--option-{i} value{i}" for i in range(80))
    programs.save_cli_settings(store, custom_cli_name=WORDS, custom_cli_command=folder, custom_cli_args=arguments)
    kept = programs.get_cli_settings(store)
    assert (kept["customCliName"], kept["customCliCommand"], kept["customCliArgs"]) == (WORDS.strip(), folder, arguments)
