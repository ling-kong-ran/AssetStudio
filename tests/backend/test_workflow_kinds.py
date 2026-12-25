"""What single step kinds of workflow packages do with what they are given. That all of them can be stopped, broken and repeated is in
test_workflow_kinds_every.py; the questions to a person and the child runs are walked in test_workflow_package_build.py."""

from __future__ import annotations

import base64
import json
import shutil
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ai_engines as engines
from ai_engines import in_a_step, runs, store  # noqa: F401
from ai_stand_ins import needs_programs, only_this_computer, place, png, programs  # noqa: F401
from core_daemon import agent_files
from core_daemon.mcp_compact import MCP_CLIENT_INFO
from core_daemon.presets import paid_export
from core_daemon.store import Problem
from core_daemon.workflow import gates
from core_daemon.workflow.kinds import KINDS
from core_daemon.workflow.kinds.base import REQUIRED, Step
from core_daemon.workflow.operations import OPERATIONS
from core_daemon.workflow.package import made, paid, types as t, values as v
from glb_fixture import sample_glb
from test_export_licence import paid_answer

PICTURE, MODEL = t.file("picture"), t.file("model")
GLB = base64.b64encode(sample_glb()).decode()


class Unpacked:
    """The files of a package, given as texts, in a folder as `package.build` makes one."""

    def __init__(self, folder: Path, files: dict[str, str]):
        self._folder = folder
        for name, text in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")

    def folder(self) -> Path:
        return self._folder

    def lay_out(self, path: str) -> Path:
        return self._folder / path


@pytest.fixture
def make(store):  # noqa: F811
    """A step with these settings, in the step of a run that `in_a_step` is in."""
    def make(kind: str, settings: dict[str, Any], result: t.Type, *, types=None, package=None, last=None) -> Step:
        folder = agent_files.make_scratch_dir(store, "step_") if kind != "agent" else store.root / agent_files.WORKFLOW_OPEN_DIR / "1-1" / "run" / "make"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        declared = {name: None if one.default is REQUIRED else one.default for name, one in KINDS[kind].settings.items()}
        return Step("make", {**declared, **settings}, result, gates.context(), last, {}, Unpacked(folder, package or {}), lambda name: (types or {})[name])

    return make


@pytest.fixture
def carry(runs, make):  # noqa: F811
    def carry(kind: str, settings: dict[str, Any], result: t.Type = t.ANY, **more: Any) -> Any:
        return in_a_step(runs, lambda: KINDS[kind].run(make(kind, settings, result, **more)))

    return carry


def handed(**files: Any) -> dict[str, t.Type]:
    """The type of the setting `files`."""
    return {"files": t.record(**files)}


def as_file(path: Path, form: str = "picture") -> dict[str, str]:
    return {"type": form, "path": str(path)}


# ---------------------------------------------------------------- files of a result

@pytest.fixture
def step(tmp_path, store):  # noqa: F811
    (tmp_path / "work").mkdir()
    (tmp_path / "run").mkdir()
    return SimpleNamespace(id="make", folder=tmp_path / "work", ctx=SimpleNamespace(store=store, new_dir=lambda: tmp_path / "run"))


def test_only_what_a_result_names_is_kept_and_every_file_once(step, tmp_path):
    work = step.folder
    (work / "in").mkdir()
    for name in ("in/a.png", "b.png", "scrap.png"):
        (work / name).write_bytes(png(8))
    mine = tmp_path / "mine.png"
    mine.write_bytes(png(8))
    kind = t.record(all=t.listing(PICTURE), one=PICTURE, none=PICTURE.or_null(), text=t.TEXT)
    result = made.taken_over({"all": ["in/a.png", "b.png", str(mine)], "one": str(work / "b.png"), "none": None, "text": "b.png"}, kind, step, work, [str(mine)])
    paths = [Path(one["path"]) for one in result["all"]]
    assert result["one"] == result["all"][1] and result["none"] is None and result["text"] == "b.png"
    assert all(one.is_file() for one in paths) and paths[2] == mine, "a file of another step stays where it is"
    assert [one.name for one in work.rglob("*.png")] == ["scrap.png"] and sorted(one.name for one in (tmp_path / "run").rglob("*.png")) == ["a.png", "b.png"]


@pytest.mark.parametrize("name, words", [
    ("../run/x.png", "outside of the folder"), ("gone.png", "not there or is empty"), ("empty.png", "not there or is empty"), ("text.png", "is no picture"),
    ("half.png", "is no picture"), ("words.txt", "a file that ends in"), (7, "must be a text")])
def test_a_file_that_cannot_be_taken_over_is_named_by_its_place_and_nothing_is_moved(step, name, words):
    work = step.folder
    for one, data in {"good.png": png(8), "empty.png": b"", "text.png": b"no picture", "half.png": png(64)[:60], "words.txt": b"words"}.items():
        (work / one).write_bytes(data)
    (work.parent / "run" / "x.png").write_bytes(png(8))
    with pytest.raises(Problem) as wrong:
        made.taken_over({"all": ["good.png", name]}, t.record(all=t.listing(PICTURE)), step, work)
    assert wrong.value.code == made.UNLIKE and "all[1]" in str(wrong.value) and words in str(wrong.value)
    assert (work / "good.png").is_file()


def test_an_asset_in_a_result_has_to_be_in_the_library(step, store):  # noqa: F811
    ident, kind = store.import_bytes(sample_glb(), "box.glb", source="mcp")["id"], t.record(box=t.file("model-asset"))
    assert made.taken_over({"box": ident}, kind, step, step.folder) == {"box": ident}
    with pytest.raises(Problem, match="box: names .* that is not there"):
        made.taken_over({"box": "glb-" + "0" * 64}, kind, step, step.folder)


def test_every_file_of_a_step_has_a_name_of_its_own():
    entry = t.record(id=t.TEXT, look=PICTURE, note=t.TEXT)
    kind = t.record(one=PICTURE, many=t.listing(PICTURE), rows=t.listing(entry), gone=PICTURE.or_null(), text=t.ANY, box=t.file("model-asset"))
    a, b = {"type": "picture", "path": "a"}, {"type": "picture", "path": "b"}
    found = made.numbered({"one": a, "many": [a, b], "rows": [{"id": "cup", "look": b, "note": ""}], "gone": None, "text": v.Packed("files/x.json"), "box": "glb-1"}, kind)
    assert {name: (one.form, one.value) for name, one in found.items()} == {
        "one": ("picture", a), "many-1": ("picture", a), "many-2": ("picture", b), "rows-cup": ("picture", b),
        "text": ("packed", v.Packed("files/x.json")), "box": ("model-asset", "glb-1")}


def test_what_a_step_has_open_belongs_to_its_own_agent_alone(store):  # noqa: F811
    own, other = (store.root / agent_files.WORKFLOW_OPEN_DIR / "1-1" / "run" / name for name in ("make", "other"))
    for folder in (own, other):
        folder.mkdir(parents=True)
    assert not [root for root in agent_files.file_roots(store, assets=True) if own.is_relative_to(root)], "no caller from outside reads there"
    token = MCP_CLIENT_INFO.set({"workDir": str(own)})
    try:
        assert agent_files.workflow_work_dir(store) == own.resolve() and agent_files.current_work_roots(store) == [own.resolve()]
    finally:
        MCP_CLIENT_INFO.reset(token)


# ---------------------------------------------------------------- a question to a model

@pytest.fixture
def model(store, place):  # noqa: F811
    engines.channel(store, "thinker", place.at("thinker", "/v1"), model="mind")
    return place


ANSWER = t.record(answer=t.record(score=t.Type("integer", least=0, most=10)), by=t.TEXT)


def test_a_model_sees_pictures_and_sounds_and_reads_the_texts_of_the_package(carry, model, tmp_path):
    (tmp_path / "look.png").write_bytes(png(16))
    with wave.open(str(tmp_path / "bell.wav"), "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", ""))
        file.writeframes(b"\x00\x20\x00\xe0" * 4000)
    model.text = '{"score": 8}'
    given = carry("ask", {
        "instruction": "How good is it?", "minutes": 1, "skills": [v.Packed("skills/x/SKILL.md")],
        "files": {"look": as_file(tmp_path / "look.png"), "bell": as_file(tmp_path / "bell.wav", "sound"), "scale": v.Packed("files/scale.json")},
    }, ANSWER, types=handed(look=PICTURE, bell=t.file("sound"), scale=t.ANY), package={"skills/x/SKILL.md": "Be strict.", "files/scale.json": '{"best": 10}'})
    assert given["answer"] == {"score": 8} and given["by"] == "thinker"
    (call,) = model.calls
    assert all(words in call for words in ("Be strict.", "How good is it?", "look.png", "bell.png", "bell is a sound", "best"))


def test_an_answer_of_another_form_and_one_the_check_refuses_go_back_and_no_word_is_logged(carry, model, runs, caplog):
    answers = iter(['{"score": "bronze"}', '{"score": 3}', '{"score": 7}'])
    model.answer = lambda call: next(answers)
    check = 'def run(answer, files, out):\n    return "marble is wanted" if answer["score"] < 5 else None\n'
    given = carry("ask", {"instruction": "How good?", "minutes": 1, "check": v.Packed("scripts/check.py")}, ANSWER, types=handed(), package={"scripts/check.py": check})
    assert given["answer"] == {"score": 7} and "must be" in model.calls[1] and "marble is wanted" in model.calls[2]
    database = b"".join(path.read_bytes() for path in runs.runtime.store.root.glob("workflows.db*"))
    assert b"marble" not in database and b"bronze" not in database and "marble" not in caplog.text


def test_a_file_that_is_nothing_a_model_can_read_is_an_error(carry, model, tmp_path):
    (tmp_path / "odd.bin").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(Problem) as wrong:
        carry("ask", {"instruction": "?", "minutes": 1, "files": {"odd": as_file(tmp_path / "odd.bin", "file")}}, ANSWER, types=handed(odd=t.file("file")))
    assert wrong.value.code == "WORKFLOW_FILE" and "odd.bin" in str(wrong.value) and not model.calls


# ---------------------------------------------------------------- an agent

def ends(result: Any) -> list[Any]:
    return ["say", json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": result if isinstance(result, str) else json.dumps(result)})]


@pytest.fixture
def agent(store, place, programs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gates, "task_id", lambda: "one")  # the same step of the same run, every time it is carried out
    programs("claude")
    engines.programs_allowed(store, "claude")
    return place


MAKES = {"instruction": "Make a box.", "scope": "model_3d", "minutes": 5}


@needs_programs
def test_an_agent_is_told_what_is_wrong_and_what_it_made_becomes_the_result(carry, agent, store):  # noqa: F811
    box = store.import_bytes(sample_glb(), "box.glb", source="mcp")["id"]
    answers = iter([{"box": "gone.glb", "copy": box, "asset": box}, {"box": "box.glb", "copy": box, "asset": box}])
    agent.answer = lambda call: [["leave", ["box.glb", GLB]], ends(next(answers))]
    kind = t.record(box=MODEL, copy=MODEL, asset=t.file("model-asset"))
    result = carry("agent", {**MAKES, "files": {"old": box}, "skills": [v.Packed("skills/boxes")]}, kind,
                   types=handed(old=t.file("model-asset")), package={"skills/boxes/SKILL.md": "Cut the corners."})
    assert Path(result["box"]["path"]).read_bytes() == sample_glb() and Path(result["copy"]["path"]).is_file() and result["asset"] == box
    first, second = agent.of("program")
    assert "old.glb" in first.files and "box.glb" in second.files, "the second session goes on in the same folder"
    said = [call.stdin + " ".join(call.argv) for call in (first, second)]
    assert "Cut the corners." in said[0] and "- box: a model" in said[0] and "names a file that is not there" in said[1]
    turns = b"".join(path.read_bytes() for path in (store.root / "agent_turns").rglob("*.json"))
    assert b"Cut the corners" not in turns and b"Make a box" not in turns


@needs_programs
def test_what_an_agent_left_when_it_broke_off_is_there_the_next_time(carry, agent, store):  # noqa: F811
    agent.answer = lambda call: [["leave", ["half.glb", GLB]], ["complain", "no more credit"], ["exit", 3]]
    kind = t.record(box=MODEL)
    with pytest.raises(Problem):
        carry("agent", MAKES, kind, types=handed())
    agent.answer = lambda call: [ends({"box": "half.glb"})]
    assert Path(carry("agent", MAKES, kind, types=handed())["box"]["path"]).read_bytes() == sample_glb()
    assert "half.glb" in agent.of("program")[-1].files


@needs_programs
def test_an_agent_that_does_it_again_gets_the_last_result_with_its_files(carry, agent, tmp_path):
    (tmp_path / "box.glb").write_bytes(sample_glb())
    agent.answer = lambda call: [ends({"box": "previous/1.glb"})]
    result = carry("agent", MAKES, t.record(box=MODEL), types=handed(), last={"box": as_file(tmp_path / "box.glb", "model")})
    (call,) = agent.of("program")
    assert {"previous.json", "previous/1.glb"} <= set(call.files) and Path(result["box"]["path"]).is_file()


# ---------------------------------------------------------------- handing over, and the library



class Is:
    """A setting that is worked out for every entry."""

    def __init__(self, work: Any):
        self.value = lambda **words: work(words) if callable(work) else work


def entry(name: Any, *, each: Any = None, file: Any = None, data: Any = None) -> dict[str, Any]:
    return {"each": each, "name": Is(name), "file": None if file is None else Is(file), "data": None if data is None else Is(data)}


def test_a_delivery_is_a_folder_and_an_archive_with_the_names_given(carry, store, tmp_path):  # noqa: F811
    box = store.import_bytes(sample_glb(), "box.glb", source="mcp")["id"]
    for name in ("cup", "pan"):
        (tmp_path / f"{name}.PNG").write_bytes(png(8))
    given = [entry(lambda words: words["item"]["id"], each=[{"id": one} for one in ("cup", "pan")], file=lambda words: as_file(tmp_path / f"{words['item']['id']}.PNG")),
             entry("table.json", data={"é": 1}), entry("box", file=box)]
    result = carry("deliver", {"name": "My: guide", "target": "files", "files": given})
    folder = Path(result["folder"])
    assert sorted(one.name for one in folder.iterdir()) == ["box.glb", "cup.PNG", "pan.PNG", "table.json"] and ":" not in folder.name
    assert json.loads((folder / "table.json").read_text(encoding="utf-8")) == {"é": 1}
    with zipfile.ZipFile(result["archive"]["path"]) as archive:
        assert len([name for name in archive.namelist() if not name.endswith("/")]) == 4


@pytest.mark.parametrize("names, words", [(("a.json", "A.json"), "同名"), (("../a.json",), "不能用"), (("a.",), "不能用"), (("assetstudio-licence.json",), "同名")])
def test_a_delivery_with_a_name_that_cannot_be_used_makes_nothing(carry, runs, names, words):
    with pytest.raises(Problem, match=words):
        carry("deliver", {"name": "x", "target": "files", "files": [entry(name, data={}) for name in names]})
    assert not list(runs.runtime.store.root.glob("workflow_runs/**/*.json"))


def hands_over(way, tmp_path, content):
    """The settings of a step that lets a model out of the run."""
    (tmp_path / "new.glb").write_bytes(content)
    model = as_file(tmp_path / "new.glb", "model")
    if way == "deliver":
        return way, {"name": "x", "target": "files", "files": [entry("table.json", data={}), entry("box", file=model)]}
    return "tool", {"operation": OPERATIONS[way], "input": {"file": model, "name": "New", "category": "draft"}}


@pytest.mark.parametrize("way", ["deliver", "save_asset"])
def test_nothing_leaves_a_run_before_the_export_is_noted(carry, runs, tmp_path, monkeypatch, way):  # noqa: F811
    store = runs.runtime.store

    def there():
        return [*(path.name for path in store.root.glob("workflow_runs/**/*.*")), *(one["name"] for one in store.list_assets())]

    told, says = [], [Problem(503, "no answer"), None]

    def export(ctx):
        told.append(there())
        if refusal := says.pop(0):
            raise refusal

    monkeypatch.setattr(paid, "export", export)
    settings = hands_over(way, tmp_path, sample_glb())
    with pytest.raises(Problem, match="no answer"):
        carry(*settings)
    assert there() == []
    carry(*settings)
    assert told == [[], []] and there()


def test_what_cannot_be_handed_over_is_not_noted_as_an_export(carry, tmp_path, monkeypatch):
    monkeypatch.setattr(paid, "export", lambda ctx: pytest.fail("nothing has left"))
    with pytest.raises(Problem):
        carry(*hands_over("save_asset", tmp_path, b"no model at all"))
    (tmp_path / "new.glb").unlink()
    with pytest.raises(OSError):
        carry("deliver", {"name": "x", "target": "files", "files": [entry("box", file=as_file(tmp_path / "new.glb", "model"))]})


def test_a_run_that_read_a_paid_asset_delivers_and_saves_everything_as_made_from_it(runs, make, store, tmp_path, monkeypatch):  # noqa: F811
    """A file does not say what it was made from."""
    ident = store.import_bytes(sample_glb(), "paid.glb", source="local")["id"]
    monkeypatch.setattr(store, "combined_origin_presets", lambda *idents: ["paid-1"])
    paid_answer(monkeypatch, assets=[{"assetId": "paid-1", "versionId": "v1"}], accountCode="A-1")
    monkeypatch.setattr(paid_export, "collect_paid_presets", lambda *a, preset_ids=(), **k: [{"assetId": one, "versionId": "v1"} for one in preset_ids])
    asked, saved = [], []
    (tmp_path / "new.glb").write_bytes(sample_glb())
    real = paid_export.authorize_export
    monkeypatch.setattr(paid_export, "authorize_export", lambda *args, preset_ids=(), **more: (asked.append(list(preset_ids)), real(*args, preset_ids=preset_ids, **more))[1])
    monkeypatch.setattr(store, "import_path", lambda path, *, origin_presets, **more: saved.append(origin_presets) or {"id": "glb-new"})

    def deliver():
        result = KINDS["deliver"].run(make("deliver", {"name": "x", "target": "files", "files": [entry("t.json", data={})]}, t.ANY))
        return sorted(path.name for path in Path(result["folder"]).iterdir())

    def save():
        return KINDS["tool"].run(make("tool", {"operation": OPERATIONS["save_asset"], "input": [
            {"file": as_file(tmp_path / "new.glb", "model"), "name": "New", "category": "draft"}] * 2}, t.ANY))

    assert in_a_step(runs, deliver) == ["t.json"]
    in_a_step(runs, lambda: made.library_file(gates.context(), ident))
    assert in_a_step(runs, deliver) == ["assetstudio-licence.json", "t.json"] and in_a_step(runs, save) == {"asset": ["glb-new"] * 2}
    assert asked == [[], ["paid-1"]] and saved == [["paid-1"]] * 2
