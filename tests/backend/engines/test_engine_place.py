"""What is sent into a game project: found again, replaced, never at the cost of what people changed there, and taken back
when it fails. The same for every kind and engine; the editor of Unreal is played by `Game.run`. The last test needs
ASSET_STUDIO_GODOT, the path of a Godot 4 editor."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import engine_place, engine_projects, publish, run_program, ui_vector
from core_daemon.presets import paid_export
from core_daemon.api import create_app
from core_daemon.engine_place import KINDS, NAME, RECORD, ROOT, Shared, digest, godot_uid, unity_guid
from core_daemon.store import Problem, Store
from core_daemon.workflow import procs
from glb_fixture import sample_glb
from limits_fixture import changed
from places import ROOT as CODE
from ui_documents import ALL
from vfx_designs import synthetic

GODOT = os.environ.get("ASSET_STUDIO_GODOT")
MARKS = {"godot": "project.godot", "unity": "ProjectSettings/ProjectVersion.txt", "unreal": "Game.uproject"}
PLAYS = {"play.gd": b"extends Node\n", "look.gdshader": b"shader_type spatial;\n"}
FIRST = {NAME + ".wav": b"RIFF\0one", "set.tres": b'[gd_resource type="Resource" format=3]\n\n[resource]\n', "old/notes.txt": b"one\n"}
SECOND = {NAME + ".wav": b"RIFF\0two", "set.tres": b'[gd_resource type="Resource" format=3]\n\n[resource]\nn = 2\n', "new.txt": b"two\n"}


def test_an_editor_that_hangs_ends_after_the_time_of_the_settings_and_the_error_says_where_it_is(tmp_path, monkeypatch):
    given = []
    monkeypatch.setattr(run_program, "run", lambda *_a, timeout, **_k: given.append(timeout) or (0, b"", b"", True))
    (tmp_path / "big.glb").write_bytes(bytes(20 << 20))
    for minutes in (10, 3):
        with changed(tmp_path, wait__engine=minutes), pytest.raises(Problem, match=f"超过 {minutes + 1} 分钟，已停止.*把「游戏引擎的一个步骤」改长") as failed:
            engine_place.run(["Godot"], reads=[tmp_path / "big.glb"])
        assert failed.value.status == 504 and given.pop() == 60 * minutes + 60


class Killed(BaseException):
    """The daemon ends in the middle of the work."""


class Game:
    def __init__(self, tmp_path, monkeypatch, target, kind="sfx"):
        self.store, self.target, self.kind = Store(tmp_path / "library"), target, kind
        self.project, self.monkeypatch, self.starts, self.gives_up = tmp_path / "my game", monkeypatch, 0, False
        self.player = Shared("Plugins/Common/Player" if target == "unreal" else "Assets/Common/Player", PLAYS)
        mark = self.project / MARKS[target]
        mark.parent.mkdir(parents=True)
        mark.write_text("{}", encoding="utf-8")
        engine_projects.approve(self.store, self.project)
        monkeypatch.setattr(engine_place, "editor_path", lambda kind, store=None: kind)
        monkeypatch.setattr(engine_place.run_in_unreal, "__kwdefaults__", {**engine_place.run_in_unreal.__kwdefaults__, "run": self.run})

    def run(self, args, *, env=None, reads=()):
        """What bridges/unreal/import_files.py does in the editor."""
        self.starts += 1
        job, made = json.loads(Path(env["ASSETSTUDIO_JOB"]).read_text(encoding="utf-8")), []
        for file, name in job["files"].items():
            asset = self.project / "Content" / job["destination"].removeprefix("/Game/") / f"{name}.uasset"
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.write_bytes(b"\0asset of " + Path(file).read_bytes())
            made.append({"path": f"{job['destination']}/{name}.{name}", "class": "SoundWave"})
        Path(env["ASSETSTUDIO_ANSWER"]).write_text(json.dumps({"error": "no such format"} if self.gives_up else {"assets": made}), encoding="utf-8")

    def send(self, files=FIRST, ident="a1", title="Big Door", **more):
        if self.target == "unreal":
            more = {"import_with": engine_place.unreal_import({NAME + ".wav": NAME}), **more}
        grant = paid_export.authorize_export(self.store, target=f"{self.kind}_{self.target}")
        return engine_place.place(self.store, kind=self.kind, ident=ident, title=title, target=self.target, project_path=str(self.project),
                                  files=files, grant=grant, **more)

    def refused(self, status, *args, **more) -> Problem:
        before = self.contents()
        with pytest.raises(Problem) as error:
            self.send(*args, **more)
        assert error.value.status == status, error.value
        assert self.contents() == before
        return error.value

    def files(self):
        return {f.relative_to(self.project).as_posix(): (f.read_bytes(), f.stat().st_mtime_ns) for f in self.project.rglob("*") if f.is_file()}

    def contents(self):
        return {path: content for path, (content, _) in self.files().items()}

    def there(self, ident="a1"):
        return engine_place.deliveries(self.store, kind=self.kind, ident=ident, target=self.target, project_path=str(self.project))

    def identities(self, folder: Path):
        """What the engine knows the files by."""
        ends = {"unity": (".meta",), "godot": (".import", ".uid", ".tres"), "unreal": ()}[self.target]
        return {f.name: re.search(r"guid: \w+|uid://\w+", f.read_text(encoding="utf-8"))[0] for f in folder.rglob("*") if f.name.endswith(ends)}


@pytest.fixture(params=ROOT)
def game(request, tmp_path, monkeypatch):
    return Game(tmp_path, monkeypatch, request.param)


@pytest.fixture(params=[(kind, target) for kind in KINDS for target in ROOT], ids="-".join)
def every(request, tmp_path, monkeypatch):
    return Game(tmp_path, monkeypatch, request.param[1], request.param[0])


def test_first_then_again_then_a_new_version(every):
    assert every.there() == {"delivered": False, "updatable": [], "unreadable": []}
    first = every.send()
    folder, name = Path(first["path"]), first["name"]
    assert folder == every.project / ROOT[every.target] / name and name.startswith("Big_Door_") and first["reused"] is False
    assert first["files"] == {path.replace(NAME, name): hashlib.sha256((folder / path.replace(NAME, name)).read_bytes()).hexdigest() for path in FIRST}
    assert every.there() == {"delivered": True, "updatable": [{"ident": "a1", "name": "Big Door", "path": str(folder)}], "unreadable": []}

    before, known = every.files(), every.identities(folder)
    again = every.send()
    assert again == {**first, "reused": True} and every.files() == before and every.starts == (every.target == "unreal")

    second = every.send(SECOND, title="Small Door")
    assert (second["path"], second["updated"], second["reused"]) == (first["path"], True, False)
    assert set(second["files"]) == {path.replace(NAME, name) for path in SECOND}
    assert (folder / f"{name}.wav").read_bytes() == b"RIFF\0two" and not (folder / "old").exists()
    now = every.identities(folder)
    assert all(now[path] == identity for path, identity in known.items() if not path.startswith("notes"))
    assert not any(path.startswith("notes") for path in now)
    if every.target == "unreal":
        asset = every.project / "Content/AssetStudioAssets" / name / f"{name}.uasset"
        assert asset.read_bytes().endswith(b"two") and [a["path"] for a in second["assets"]] == [f"/Game/AssetStudioAssets/{name}/{name}.{name}"]


def test_a_text_names_the_files_beside_it(game):
    texts = {**FIRST, "set.tres": '[gd_resource type="Resource" format=3]\n\n[ext_resource path="{name}.wav"]\n'}
    folder = Path(game.send(texts)["path"])
    renamed = game.send({**texts, "read.md": "{name}.wav"}, title="Small Door")
    assert f'path="{renamed["name"]}.wav"' in (folder / "set.tres").read_text(encoding="utf-8")
    assert (folder / "read.md").read_text(encoding="utf-8") == f"{renamed['name']}.wav" in renamed["files"]


def test_what_people_changed_is_named_and_stays(game):
    folder = Path(game.send()["path"])
    known = game.identities(folder)
    (folder / "set.tres").write_bytes(b"mine")
    (folder / "old/notes.txt").write_bytes(b"mine too")
    for files in (FIRST, SECOND):
        error = game.refused(409, files)
        assert error.code == "FILES_CHANGED"
        assert [Path(f).name for f in error.extra["files"]] == ["notes.txt", "set.tres"] and "set.tres" in str(error)
    # What was removed comes back as the same thing to the project, and other line ends are not a change.
    for f in folder.iterdir():
        if f.is_file() and f.name != RECORD:
            f.unlink()
    (folder / "old/notes.txt").write_bytes(b"one\r\n")
    assert game.send()["updated"] is True and game.identities(folder) == known


@pytest.mark.parametrize("name, one, two", [("body.fbx", "m0: stone", "m0: stone\n  m1: moss"), ("sky.png", "sRGB: 1", "sRGB: 0")])
def test_import_settings_of_unity_follow_every_version(tmp_path, monkeypatch, name, one, two):
    game = Game(tmp_path, monkeypatch, "unity")
    guid = unity_guid("sfx", "a1", name)

    def files(settings, content=b"\0"):
        return {name: content, name + ".meta": f"fileFormatVersion: 2\nguid: {guid}\nImporter:\n  {settings}\n".encode()}

    meta = Path(game.send(files(one))["path"]) / (name + ".meta")
    # The project gave it another identity, which stays while the settings go on.
    mine = meta.read_text(encoding="utf-8").replace(guid, "ab" * 16)
    meta.write_text(mine.replace("\n", "\r\n"), encoding="utf-8", newline="")
    assert game.send(files(two))["updated"] and meta.read_text(encoding="utf-8") == mine.replace(one, two) and game.send(files(two))["reused"]
    # What people set themselves stays as long as we have nothing new, and then it is named.
    changed = meta.read_text(encoding="utf-8") + "  mine: 1\n"
    meta.write_text(changed, encoding="utf-8")
    assert game.send(files(two, b"\0more"))["updated"] and meta.read_text(encoding="utf-8") == changed
    error = game.refused(409, files(one))
    assert error.code == "FILES_CHANGED" and [Path(file).name for file in error.extra["files"]] == [meta.name]


def test_a_material_that_unity_only_saved_again_is_the_same(tmp_path):
    head = "%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!21 &2100000\nMaterial:\n"
    ours = """  m_Name: "Stone"
  m_Shader: {fileID: 46, guid: 00000000000000000000000000000012, type: 0}
  m_SavedProperties:
    m_Floats:
    - _Smoothness: 0.30000000000000004
    m_Colors:
    - _BaseColor: {r: 0.48452917, g: 1.0, b: 0, a: 1}
"""
    unity = """  m_CorrespondingSourceObject: {fileID: 0}
  m_Name: Stone
  m_Shader: {fileID: 46, guid: 00000000000000000000000000000012, type: 0}
  m_SavedProperties:
    m_Floats:
    - _Smoothness: 0.3
    m_Colors:
    - _BaseColor: {r: 0.48452917, g: 1, b: 0, a: 1}
    - _Color: {r: 0.48452914, g: 1, b: 0, a: 1}
"""
    file = tmp_path / "stone.mat"
    file.write_bytes((head + unity).replace("\n", "\r\n").encode())
    assert digest((head + ours).encode()) == digest(file)
    for before, after in (("0.3\n", "0.31\n"), ("g: 1,", "g: 0.99,"), ("46,", "45,"), ("012,", "013,"), ("    m_Floats:\n", "    m_Floats:\n    - _Metallic: 0\n")):
        assert unity.count(before) >= 1 and digest((head + unity.replace(before, after, 1)).encode()) != digest(file), before
    # Of any other file every letter counts.
    assert digest(ours.encode()) != digest(ours.replace("1.0", "1").encode())


def test_files_that_were_there_before_are_not_ours(game):
    first = game.send()
    folder = Path(first["path"])
    (folder / RECORD).unlink()  # nobody knows any more who wrote them
    if game.target == "unreal":  # whether an asset was made of the same file cannot be seen
        assert game.refused(409).extra["files"] == [f"Content/AssetStudioAssets/{first['name']}/{first['name']}.uasset"]
    else:
        assert game.send()["path"] == first["path"], "the same files need no question"
        (folder / RECORD).unlink()
    assert [Path(f).name for f in game.refused(409, SECOND).extra["files"]] == [f"{first['name']}.wav", "set.tres"]
    (folder / RECORD).write_text("{", encoding="utf-8")
    assert "Expecting" in game.there()["unreadable"][0]
    game.refused(409, SECOND)


@pytest.mark.parametrize("before", [None, FIRST], ids=["first", "update"])
@pytest.mark.parametrize("how", ["error", "killed"])
def test_a_failure_in_the_middle_leaves_nothing_behind(game, before, how):
    if before:
        game.send(before, shared=(game.player,))
    old, write, step = game.contents(), engine_place.write_file, 0
    left = game.project.parent / "left"
    newer = Shared(game.player.folder, {"play.gd": b"extends Node3D\n"})

    def failing(content, destination):
        nonlocal step
        step -= 1
        if step == 0 and how == "killed":
            shutil.copytree(game.project, left)
        if step <= 0:
            raise Killed if how == "killed" else PermissionError("locked")
        write(content, destination)

    for stop in range(1, 20):
        step = stop
        with pytest.MonkeyPatch.context() as m:
            m.setattr(engine_place, "write_file", failing)
            m.setattr(engine_place, "put_back", lambda root, journal: None) if how == "killed" else None
            try:
                game.send(SECOND, shared=(newer,))
            except Problem as error:
                assert error.status in (409, 500), error
                step = 10 ** 6
            except Killed:
                step = 10 ** 6
            else:
                break
        if how == "killed":
            shutil.rmtree(game.project)
            left.rename(game.project)
        engine_place.put_back(game.project, game.project / engine_place.UNDO)
        now = game.contents()
        # Assets the editor had made anew when the daemon ended cannot be told from those of the project.
        assert {k: v for k, v in now.items() if how == "error" or k in old or not k.endswith(".uasset")} == old
        if how == "killed" and now != old:
            shutil.rmtree(game.project / "Content")
    assert stop > 3 and not (game.project / engine_place.UNDO).exists()
    if game.target == "unreal":
        game.gives_up = True
        assert "no such format" in str(game.refused(502, FIRST))


def test_a_project_takes_one_delivery_at_a_time_however_long_it_lasts(game, monkeypatch):
    """While a sound is being written, for an hour already, another sound and a model come."""
    write, clock, refused = engine_place.write_file, time.time, []
    model = game.store.import_bytes(sample_glb(), "chair.glb")["id"]
    monkeypatch.setattr(publish, "editor_path", lambda kind, store=None: kind)

    def slow(content, destination):
        if not refused:
            monkeypatch.setattr(time, "time", lambda: clock() + 3600)
            for other in (lambda: game.send(ident="b2"), lambda: publish.publish(game.store, model, game.target, str(game.project))):
                with pytest.raises(Problem, match="正在接收另一份") as error:
                    other()
                refused.append(error.value.status)
        write(content, destination)

    monkeypatch.setattr(engine_place, "write_file", slow)
    assert game.send()["status"] == "succeeded" and refused == [409, 409]
    assert game.send(ident="b2")["status"] == "succeeded"


def test_a_project_is_free_again_when_the_daemon_that_wrote_there_is_gone(tmp_path, monkeypatch):
    """The editor that daemon had started goes on by itself, and would write into the project beside the next delivery."""
    game, note = Game(tmp_path, monkeypatch, "godot"), tmp_path / "editor.txt"
    editor = "import os, sys, time; print(os.getpid(), file=open(sys.argv[1], 'w'), flush=True); time.sleep(600)"
    script = """if True:
        import sys
        from pathlib import Path
        from core_daemon import engine_place
        from core_daemon.presets import paid_export
        from core_daemon.store import Store
        engine_place.write_file = lambda *_: engine_place.run([sys.executable, "-c", *sys.argv[3:]])
        store = Store(Path(sys.argv[1]))
        engine_place.place(store, kind="sfx", ident="b2", title="Bell", target="godot", project_path=sys.argv[2], files={"bell.txt": b"1"},
                           grant=paid_export.authorize_export(store, target="sfx_godot"))"""
    other = subprocess.Popen([sys.executable, "-c", script, str(game.store.root), str(game.project), editor, str(note)], cwd=CODE)
    try:
        while other.poll() is None and not (note.is_file() and note.read_text().endswith("\n")):
            time.sleep(0.05)
        left = int(note.read_text())
        started = procs.creation_time(left)
        with pytest.raises(Problem, match="正在接收另一份"):
            game.send()
    finally:
        other.kill()
        other.wait()
    try:
        assert procs.same_process(left, started)
        assert game.send()["status"] == "succeeded"
        assert not procs.same_process(left, started)
    finally:
        procs.kill_tree(left, started)


def test_a_project_that_cannot_be_written_is_named_in_the_error(tmp_path, monkeypatch):
    game = Game(tmp_path, monkeypatch, "godot")
    model = game.store.import_bytes(sample_glb(), "chair.glb")["id"]
    monkeypatch.setattr(publish, "editor_path", lambda kind, store=None: kind)
    for taken, send in ((engine_place.UNDO, game.send), ("AssetStudioAssets", lambda: publish.publish(game.store, model, "godot", str(game.project)))):
        (game.project / taken).write_bytes(b"a file where a folder has to be")
        with pytest.raises(Problem, match="读写工程里的文件时出错") as error:
            send()
        assert error.value.status == 409 and taken in str(error.value)
        (game.project / taken).unlink()
    assert game.send()["status"] == "succeeded"
    monkeypatch.setattr(engine_place, "put_back", lambda *_: (tmp_path / "gone").read_bytes())
    with pytest.raises(FileNotFoundError):  # nothing of the project: the person need not look there
        game.send()


def test_a_file_that_cannot_be_written_leaves_everything_as_it_was(game, monkeypatch):
    """Version control keeps files read-only until they are checked out."""
    name, write = game.send()["name"], engine_place.write_file
    for locked in (f"{name}.wav", "set.tres"):
        def failing(content, destination):
            if destination.name == locked:
                raise PermissionError(f"{locked} is read-only")
            write(content, destination)

        monkeypatch.setattr(engine_place, "write_file", failing)
        assert locked in str(game.refused(409, SECOND))


def test_shared_files_are_there_once_as_long_as_something_needs_them(game, monkeypatch):
    player = game.project / game.player.folder
    game.send(ident="a1", shared=(game.player,))
    before = {k: v for k, v in game.files().items() if k.startswith(game.player.folder)}
    game.send(ident="b2", shared=(game.player,))
    assert {k: v for k, v in game.files().items() if k.startswith(game.player.folder)} == before

    newer = Shared(game.player.folder, {**PLAYS, "play.gd": b"extends Node3D\n"})
    monkeypatch.setenv("ASSET_STUDIO_APP_VERSION", "900.0.0")
    game.send(ident="b2", shared=(newer,))
    monkeypatch.setenv("ASSET_STUDIO_APP_VERSION", "800.0.0")
    assert "900.0.0" in game.send(ident="a1", shared=(game.player,))["notes"][0]
    assert (player / "play.gd").read_bytes() == b"extends Node3D\n"

    (player / "play.gd").write_bytes(b"mine")
    monkeypatch.setenv("ASSET_STUDIO_APP_VERSION", "901.0.0")
    assert game.refused(409, ident="a1", shared=(game.player,)).extra["files"] == [f"{game.player.folder}/play.gd"]
    game.send(ident="b2")
    assert (player / "play.gd").is_file()
    assert game.player.folder in game.send(ident="a1")["notes"][0] and (player / "play.gd").read_bytes() == b"mine", "a changed one is not removed"


@pytest.mark.parametrize("target", ["godot", "unity"])
def test_a_shared_file_stays_while_another_delivery_names_it(tmp_path, monkeypatch, target):
    """A newer app has no "look" any more. The model it did not send again still needs it, and only as long as it does."""
    game = Game(tmp_path, monkeypatch, target)
    look = game.project / game.player.folder / "look.gdshader"
    game.send(ident="a1", shared=(game.player,))
    identity = engine_place._identity_in(Path(f"{look}.meta").read_bytes()) if target == "unity" else f"res://{game.player.folder}/look.gdshader"
    wearing = {**FIRST, "wear.txt": identity.encode()}
    game.send(wearing, ident="b2", title="Small Door", shared=(game.player,))
    game.send(FIRST, ident="c3", title="No Door", shared=(game.player,))
    newer = Shared(game.player.folder, {"play.gd": b"extends Node3D\n"})
    game.send(SECOND, ident="a1", shared=(newer,))
    assert look.is_file() and (look.parent / "play.gd").read_bytes() == b"extends Node3D\n"
    assert game.send(SECOND, ident="a1", shared=(newer,))["reused"]
    game.send(SECOND, ident="b2", title="Small Door", shared=(newer,))
    assert not look.exists() and (look.parent / "play.gd").is_file()


def test_the_last_delivery_takes_the_shared_files_along(game):
    player = game.project / game.player.folder
    game.send(ident="a1", shared=(game.player,))
    game.send(ident="b2", shared=(game.player,))
    game.send(ident="a1")
    assert (player / "play.gd").is_file()
    game.send(ident="b2")
    assert not player.exists()
    # Unpacked from an archive: other effects from archives may need it.
    player.mkdir(parents=True)
    for path, content in {**PLAYS, RECORD: engine_place.shared_record(game.player, unpacked=True)}.items():
        (player / path).write_bytes(content)
    game.send(ident="a1", shared=(game.player,))
    game.send(ident="a1")
    assert (player / "play.gd").is_file()


def test_one_delivery_takes_the_place_of_another(game):
    script = unity_guid("shared", game.player.folder, "play.gd")
    refers = {**SECOND, "more.asset": f"wav: {unity_guid(game.kind, 'b2', NAME + '.wav')} {godot_uid(game.kind, 'b2', NAME + '.wav')} {script}".encode()}
    if game.target == "unity":  # the project gave the shared script an identity of its own
        meta = game.project / game.player.folder / "play.gd.meta"
        meta.parent.mkdir(parents=True)
        meta.write_text(f"fileFormatVersion: 2\nguid: {'ab' * 16}\nMonoImporter: {{}}\n", encoding="utf-8")
    first = game.send(shared=(game.player,))
    known = game.identities(Path(first["path"]))
    game.refused(404, refers, ident="b2", replaces="zz")
    done = game.send(refers, ident="b2", title="Gate", replaces="a1", shared=(game.player,))
    assert (done["path"], done["replaced"], done["updated"]) == (first["path"], "a1", True)
    now = game.identities(Path(done["path"]))
    assert {k: now[k] for k in known if k in now} == {k: v for k, v in known.items() if k in now} != {} or game.target == "unreal"
    wav, text = f"{first['name']}.wav", (Path(done["path"]) / "more.asset").read_text(encoding="utf-8")
    if game.target == "unity":
        assert known[wav + ".meta"].removeprefix("guid: ") in text and "ab" * 16 in text and script not in text
    if game.target == "godot":
        assert known[wav + ".import"] in text
    assert game.there("b2")["delivered"] and not game.there("a1")["delivered"]
    assert "Gate" in str(game.refused(409)), "its place is taken"


def test_a_folder_that_was_moved_is_still_the_delivery(game):
    if game.target == "unreal":
        pytest.skip("the files beside Content are nobody's to move")
    first = game.send(shared=(game.player,))
    base = game.project / ("Assets" if game.target == "unity" else ".")
    for folder in (Path(first["path"]), game.project / game.player.folder):
        (base / "Mine").mkdir(exist_ok=True)
        folder.rename(base / "Mine" / folder.name)
    scene = {**SECOND, "a.tscn": f'[gd_scene format=3]\n[ext_resource path="res://{game.player.folder}/play.gd" id="1"]\n'.encode()}
    done = game.send(scene, shared=(game.player,))
    assert Path(done["path"]) == (base / "Mine" / first["name"]).resolve() and not (game.project / game.player.folder).exists()
    assert (Path(done["path"]) / "a.tscn").read_text(encoding="utf-8").count(f"{(base / 'Mine/Player').relative_to(game.project).as_posix()}/play.gd") == 1


def test_a_project_nobody_chose_and_a_folder_that_is_none(game, tmp_path):
    engine_projects.remove(game.store, str(game.project))
    assert game.refused(422).code == "PROJECT_NOT_APPROVED"
    engine_projects.approve(game.store, game.project)
    (game.project / MARKS[game.target]).unlink()
    game.refused(422)


def test_unreal_must_be_closed_and_keeps_changed_assets(tmp_path, monkeypatch):
    game = Game(tmp_path, monkeypatch, "unreal")
    asset = game.project / "Content/AssetStudioAssets" / (name := game.send()["name"]) / f"{name}.uasset"
    with monkeypatch.context() as m:
        m.setattr(engine_place, "unreal_has_open", lambda descriptor: True)
        game.refused(409, SECOND)
    asset.write_bytes(b"\0mine")
    assert game.refused(409, SECOND).extra["files"] == [asset.relative_to(game.project).as_posix()]
    asset.unlink()
    assert game.send()["reused"] is False and asset.is_file()


def test_an_asset_for_people_to_complete_stops_no_update(tmp_path, monkeypatch):
    game, seen = Game(tmp_path, monkeypatch, "unreal"), []

    def import_with(run_script, destination, receipt):
        asset = game.project / "Content" / destination.removeprefix("/Game/") / f"{receipt['name']}.uasset"
        seen.append(asset.read_bytes() if asset.is_file() else None)
        return [{**row, "filled": True} for row in engine_place.unreal_import({NAME + ".wav": NAME})(run_script, destination, receipt)]

    first = game.send(import_with=import_with)
    asset = game.project / "Content/AssetStudioAssets" / first["name"] / f"{first['name']}.uasset"
    asset.write_bytes(b"\0completed")
    assert game.send(import_with=import_with)["reused"] is True and asset.read_bytes() == b"\0completed"
    assert game.send(SECOND, import_with=import_with)["updated"] is True and seen == [None, b"\0completed"]


@pytest.mark.parametrize("target", ROOT)
def test_effects_go_the_same_way_and_only_with_an_authorisation(tmp_path, monkeypatch, target):
    from core_daemon.vfx import native

    game, route = Game(tmp_path, monkeypatch, target, "vfx"), f"/production/vfx/send/{target}"
    monkeypatch.setattr(native, "check_plays_in_unreal", lambda store: None)
    own, other = {**synthetic("shield"), "id": "e1"}, {**synthetic("shield"), "id": "e1", "color": "#ff4a4a", "name": "Renamed"}
    with TestClient(create_app(game.store, "test"), headers={"Authorization": "Bearer test"}) as client:
        def send(item, **more):
            return client.post(route, json={"item": item, "projectPath": str(game.project), **more})

        before = game.files()
        for item, status, code in (({**own, "previewOnly": True}, 402, "NOT_ENTITLED"), ({**own, "originPreset": "vfx.some"}, 401, "AUTH_REQUIRED"),
                                   ({k: v for k, v in own.items() if k != "id"}, 422, "VFX_FORMAT")):
            refused = send(item)
            assert (refused.status_code, refused.json()["code"]) == (status, code) and game.files() == before

        first, again, second = send(own).json(), send(own).json(), send(other).json()
        assert (first["reused"], again["reused"], second.get("updated")) == (False, True, True) and first["path"] == second["path"]
        assert first["shared"] == [native.PLAYER[target]] and first["files"] != second["files"]
        placed = client.get(f"/production/placed/{target}", params={"kind": "vfx", "ident": "e1", "projectPath": str(game.project)}).json()
        assert placed["delivered"] is True and [row["path"] for row in placed["updatable"]] == [first["path"]]
    folder = Path(first["path"])
    assert next(folder.glob("*" + native.ENTRY[target])).stem == ("effect" if target == "godot" else first["name"])
    # Unity finds what a scene changed on an effect by the name inside the file.
    assert not any(b"Renamed" in f.read_bytes() for f in folder.glob("*.studioeffect"))
    for text in [f for f in folder.iterdir() if f.suffix in (".tscn", ".tres")]:
        for ref in re.findall(r'\[ext_resource .*path="([^"]+)"', text.read_text(encoding="utf-8")):
            assert (game.project / ref.removeprefix("res://") if ref.startswith("res://") else folder / ref).is_file(), ref


@pytest.mark.parametrize("kind", ["vfx", "ui"])
def test_what_sending_needs_is_looked_at_before_it_is_paid_for(tmp_path, monkeypatch, kind):
    """An authorized export counts for the month, so a missing editor or project may not come after it."""
    def missing(kind, store):
        raise Problem(503, "no editor", code="EDITOR_NOT_FOUND")

    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: pytest.fail("authorized"))
    for target in ROOT:
        game = Game(tmp_path / target, monkeypatch, target, kind)
        monkeypatch.setattr(engine_place, "editor_path", missing)
        with TestClient(create_app(game.store, "test"), headers={"Authorization": "Bearer test"}) as client:
            path, body = ("/production/vfx/send/", {"item": {**synthetic("shield"), "id": "e1"}}) if kind == "vfx" else (
                "/ui/send/", {"projectId": ui_vector.save_document(game.store, ALL["dialogue"]())["projectId"]})
            if target == "unreal":
                refused = client.post(path + target, json={**body, "projectPath": str(game.project)})
                assert (refused.status_code, refused.json()["code"]) == (503, "EDITOR_NOT_FOUND")
            (game.project / MARKS[target]).unlink()
            assert client.post(path + target, json={**body, "projectPath": str(game.project)}).status_code == 422


@pytest.mark.skipif(not GODOT, reason="needs ASSET_STUDIO_GODOT, the path of a Godot 4 editor")
def test_a_godot_scene_keeps_an_effect_that_is_sent_again(tmp_path):
    from core_daemon.vfx import native

    store, project = Store(tmp_path / "library"), tmp_path / "game"
    project.mkdir()
    (project / "project.godot").write_text('config_version=5\n[application]\nconfig/name="t"\n', encoding="utf-8")
    engine_projects.approve(store, project)

    def send(**changes):
        item = {**synthetic("shield"), **changes}
        return native.send(store, item, "godot", str(project), paid_export.authorize_export(store, target="vfx_godot", vfx_items=[item]), ident="e1")

    def look():
        for args in (["--editor", "--import"], ["-s", "res://look.gd"]):
            done = subprocess.run([GODOT, "--headless", "--path", str(project), *args], capture_output=True, text=True, encoding="utf-8", timeout=180)
        return re.findall(r"SAW (.+)", done.stdout)

    uid = re.search(r"uid://\w+", (Path(send()["path"]) / "effect.tscn").read_text(encoding="utf-8"))[0]
    (project / "game.tscn").write_text(
        f'[gd_scene load_steps=2 format=3]\n\n[ext_resource type="PackedScene" uid="{uid}" path="res://elsewhere.tscn" id="1"]\n\n'
        '[node name="Game" type="Node3D"]\n\n[node name="Shield" parent="." instance=ExtResource("1")]\nradius = 2.5\n', encoding="utf-8")
    (project / "look.gd").write_text(
        'extends SceneTree\nfunc _initialize():\n\tquit()\n\tvar e = load("res://game.tscn").instantiate().get_node("Shield")\n'
        '\tprint("SAW ", e.radius, " ", e.data.bytes.size() > 0, " ", hash(e.data.bytes))\n', encoding="utf-8")
    (first,) = look()
    send(color="#ff4a4a", name="Other")
    (second,) = look()
    assert first.startswith("2.5 true") and second.startswith("2.5 true") and first != second
