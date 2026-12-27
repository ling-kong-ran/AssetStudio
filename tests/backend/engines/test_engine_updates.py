"""Updating a delivered model in Godot and Unreal: the project keeps its references and its own changes, and a failure changes nothing."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from glb_fixture import conversion, sample_glb

from core_daemon import blender, publish
from core_daemon.editors import discover_editor, save_editor_override
from core_daemon.store import Problem, Store


def _glb(parts: dict[str, bytes], image: bytes = b"", wears: str = "") -> bytes:
    """A GLB with these named parts; the bytes only make the content differ. `image` is stored as its texture, which the material
    `wears` of its first part shows."""
    doc = {"asset": {"version": "2.0", "generator": "test"}, "scenes": [{"nodes": list(range(len(parts)))}],
           "nodes": [{"name": name, "extras": {"content": content.decode()}} for name, content in parts.items()]}
    if image:
        image += b" " * (-len(image) % 4)
        doc |= {"images": [{"name": "skin", "mimeType": "image/png", "bufferView": 0}], "buffers": [{"byteLength": len(image)}],
                "bufferViews": [{"buffer": 0, "byteLength": len(image)}]}
    if wears:
        doc["nodes"][0]["mesh"] = 0
        doc |= {"meshes": [{"primitives": [{"attributes": {}, "material": 0}]}], "textures": [{"source": 0}],
                "materials": [{"name": wears, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]}
    raw = json.dumps(doc).encode()
    raw += b" " * (-len(raw) % 4)
    tail = struct.pack("<I4s", len(image), b"BIN\0") + image if image else b""
    return struct.pack("<4sII4s", b"glTF", 2, 20 + len(raw) + len(tail), struct.pack("<I", len(raw))) + b"JSON" + raw + tail


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


class Killed(BaseException):
    """The daemon ends in the middle of the work."""


class Engine:
    target = ""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.store, self.project = Store(tmp_path / "library"), tmp_path / "my game"
        self.project.mkdir()
        self.calls, self.fails_at = [], 0
        monkeypatch.setattr(publish, "editor_path", lambda kind, store: kind)
        monkeypatch.setattr(publish, "run", self.run)

    def run(self, args, *, env=None, reads=()):
        self.calls.append(args)
        if len(self.calls) == self.fails_at:
            raise Problem(502, "the engine gave up")
        return self.work(args, env or {})

    def add(self, name: str, data: bytes, parent: str | None = None) -> str:
        return self.store.import_bytes(data, name, parent_id=parent)["id"]

    def die_after(self, step: int, ident: str, **kw) -> None:
        """The daemon and all it would still have cleaned up end after this start of the engine; the engine's work is done."""
        work, left = self.work, self.project.parent / "left"

        def last(args, env):
            answer = work(args, env)
            if len(self.calls) == step:
                shutil.copytree(self.project, left)
                raise Killed
            return answer

        self.work = last
        with pytest.raises(Killed):
            self.put(ident, **kw)
        self.work = work
        shutil.rmtree(self.project)
        left.rename(self.project)

    def put(self, ident: str, **kw) -> dict:
        self.calls.clear()
        return publish.publish(self.store, ident, self.target, self.project, **kw)

    def refused(self, status: int, ident: str, **kw) -> Problem:
        with pytest.raises(Problem) as refused:
            self.put(ident, **kw)
        assert refused.value.status == status, refused.value
        return refused.value


def test_a_delivered_folder_has_a_name_people_can_read(subtests):
    for name, folder in [
        ("crate.glb", "crate_12345678"),
        ("写实 海盗铁箍宝箱（v2.1）", "写实_海盗铁箍宝箱_v2_1_12345678"),
        ("../../a\\b:c*?.glb", "a_b_c_12345678"),
        (".glb", "12345678"),
        ("★ !!", "12345678"),
        ("x" * 90, "x" * 40 + "_12345678"),
        ("cafe\u0301", "caf\u00e9_12345678"),
    ]:
        with subtests.test(name=name):
            assert publish._folder_name(name, "glb-12345678" + "9" * 56) == folder


class FakeGodot(Engine):
    """Unpacks the texture next to the GLB on import, as Godot does, and saves the scene again if told to."""

    target = "godot"
    resaves = False
    names = ""  # the import script that the project has for all its models

    def disk(self, resource: str) -> Path:
        return self.project / resource.removeprefix("res://")

    def work(self, args, _env):
        if "--import" in args:
            for glb in self.project.rglob("*.glb"):
                doc, raw = publish._read_glb_json(glb), glb.read_bytes()
                state = glb.with_name(glb.name + ".import")
                if not state.exists():
                    state.write_text('[remap]\n\nuid="uid://1"\n\n[params]\n\nimport_script/path="' + self.names + '"\n', encoding="utf-8")
                seen = self.project / ".godot" / (glb.parent.name + ".md5")
                seen.parent.mkdir(exist_ok=True)
                if doc.get("images") and (not seen.exists() or seen.read_text() != _sha(glb)):
                    texture = glb.with_name("model_skin.png")
                    texture.write_bytes(raw[-doc["bufferViews"][0]["byteLength"]:])
                    texture.with_name(texture.name + ".import").write_text("generator_parameters={}", encoding="utf-8")
                seen.write_text(_sha(glb))
            return ""
        script, rest = Path(args[args.index("--script") + 1]).name, args[args.index("--") + 1:]
        if script == "import_model.gd":
            _model, candidate, report, ident = rest
            self.disk(candidate).write_text(f'[gd_scene format=3 uid="uid://new"]\nmetadata/assetstudio_asset_id = "{ident}"\n', encoding="utf-8")
        else:
            phase, _model, scene, state, *more = rest
            if phase == "before":
                Path(state).write_text("{}", encoding="utf-8")
                return ""
            report, candidate = more
            if self.resaves:
                old = self.disk(scene).read_text(encoding="utf-8").partition("\n")[2]
                self.disk(candidate).write_text("[gd_scene format=3]\n" + old + "clips = 2\n", encoding="utf-8")
        Path(report).write_text(json.dumps({"meshes": 1, "actions": 0, "keptAssets": []}), encoding="utf-8")
        return ""


@pytest.fixture()
def godot(tmp_path, monkeypatch):
    game = FakeGodot(tmp_path, monkeypatch)
    (game.project / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    game.v1 = game.add("crate.glb", _glb({"Body": b"1", "Handle": b"1"}, b"red"))
    game.v2 = game.add("crate 2.glb", _glb({"Body": b"2", "Hull": b"2"}, b"blue"), game.v1)
    game.scene = Path(game.put(game.v1)["path"])
    game.folder = game.scene.parent
    game.scene.write_text(game.scene.read_text(encoding="utf-8") + "a light\n", encoding="utf-8")
    (game.folder / "model.glb.import").write_text("uid=1 other settings", encoding="utf-8")
    return game


@pytest.mark.parametrize("resaves", [False, True])
def test_godot_keeps_the_scene_its_uid_and_the_import_settings(godot, resaves):
    godot.resaves = resaves
    done = godot.put(godot.v2, replaces=godot.v1)
    assert done["updated"] is True and done["replaced"] == godot.v1 and Path(done["path"]) == godot.scene
    assert done["missingParts"] == ["Handle"] and done["keptAssets"] == []
    text = godot.scene.read_text(encoding="utf-8")
    assert text.startswith('[gd_scene format=3 uid="uid://new"]\n') and "a light" in text and ("clips = 2" in text) is resaves
    assert godot.v2 in text and godot.v1 not in text
    assert (godot.folder / "model.glb.import").read_text(encoding="utf-8") == "uid=1 other settings"
    assert (godot.folder / "model_skin.png").read_bytes().strip() == b"blue"
    assert json.loads((godot.folder / "asset_manifest.json").read_text())["assetId"] == godot.v2
    assert not list(godot.folder.glob("build-*"))
    assert godot.put(godot.v2)["reused"] is True and godot.calls == []
    assert godot.put(godot.v1, replaces=godot.v2)["missingParts"] == ["Hull"]


def test_godot_does_not_unpack_over_a_texture_the_project_painted(godot):
    painted = godot.folder / "model_skin.png"
    painted.write_bytes(b"painted")
    assert godot.put(godot.v2, replaces=godot.v1)["keptAssets"] == ["model_skin.png"]
    assert painted.read_bytes() == b"painted"
    # It is still the project's after that.
    assert godot.put(godot.v1, replaces=godot.v2)["keptAssets"] == ["model_skin.png"] and painted.read_bytes() == b"painted"


@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_a_failed_godot_update_changes_nothing(godot, step):
    before, godot.fails_at = _files(godot.folder), step
    assert "gave up" in str(godot.refused(502, godot.v2, replaces=godot.v1))
    assert _files(godot.folder) == before
    godot.fails_at = 0
    assert godot.put(godot.v1)["reused"] is True


@pytest.mark.parametrize("step", [2, 3, 4])
@pytest.mark.parametrize("back", [False, True])
def test_a_godot_update_cut_short_can_be_finished_or_taken_back(godot, step, back):
    godot.die_after(step, godot.v2, replaces=godot.v1)
    done = godot.put(godot.v1) if back else godot.put(godot.v2, replaces=godot.v1)
    assert done["updated"] is True and done["keptAssets"] == []
    assert (godot.folder / "model_skin.png").read_bytes().strip() == (b"red" if back else b"blue")
    assert "a light" in godot.scene.read_text(encoding="utf-8")
    assert godot.put(godot.v1 if back else godot.v2)["reused"] is True


def test_a_glb_edited_in_the_godot_project_is_not_overwritten(godot):
    (godot.folder / "model.glb").write_bytes(_glb({"Mine": b"3"}))
    godot.refused(409, godot.v2, replaces=godot.v1)
    assert godot.calls == []


PNG = b"\x89PNG\r\n\x1a\n"


class FakeUnreal(Engine):
    """Writes one asset file per part. `new` is what each model becomes: asset name -> class."""

    target = "unreal"

    def __init__(self, tmp_path, monkeypatch) -> None:
        super().__init__(tmp_path, monkeypatch)
        (self.project / "Game.uproject").write_text("{}", encoding="utf-8")
        self.new, self.specs, self.pictures = {}, [], []
        self.skinned = set()

        def convert(source, output, report, ident, *, store, verify_fbx, **how):
            output.write_bytes(b"fbx of " + ident.encode())
            return {"objects": 1, "meshes": 1, "armatures": int(ident in self.skinned), "actions": 0, "materials": 1, "fbx": {}, "editorVersion": "5",
                    **conversion(source, **how)}

        monkeypatch.setattr(publish, "blender_worker", convert)

    def work(self, _args, env):
        bundle = Path(env["ASSETSTUDIO_UE_BUNDLE"])
        manifest = json.loads((bundle / "asset_manifest.json").read_text())
        spec = json.loads(Path(env["ASSETSTUDIO_UE_UPDATE"]).read_text()) if "ASSETSTUDIO_UE_UPDATE" in env else None
        self.specs.append(spec)
        content, ident, answer = self.project / "Content", manifest["assetId"], Path(env["ASSETSTUDIO_UE_RESPONSE"])
        file = lambda path: content / (path.partition(".")[0].removeprefix("/Game/") + ".uasset")  # noqa: E731
        if spec and "incoming" in spec:
            for path, copy in spec["incoming"].items():
                file(path).write_bytes(file(path).read_bytes() + b" with " + file(copy).read_bytes())
            answer.write_text(json.dumps({"status": "succeeded", "merged": sorted(spec["incoming"])}))
            return ""
        assets, incoming = [], {}
        self.pictures.append({path: Path(picture).read_bytes().strip() for path, picture in spec["pictures"].items()} if spec else {})
        for path in spec["renew"] if spec else ():
            file(path).unlink()
        for name, kind in self.new[ident].items():
            path = f"{manifest['destination']}/{name}.{name}"
            file(path).parent.mkdir(parents=True, exist_ok=True)
            there = file(path).read_bytes() if file(path).exists() else b""
            assert not (spec and path not in spec["assets"] and there), "The project has an asset of its own there"
            assert not (kind == "StaticMesh" and there), "importing over it sets its settings back"
            if kind in ("Skeleton", "SkeletalMesh") or not there or spec and path in spec["pictures"]:  # the importer leaves other ones alone
                file(path).write_bytes(f"{name} of {ident}|".encode() + there.partition(b"|")[2])
            assets.append({"path": path, "class": kind, "sha256": _sha(file(path))})
            if spec and path in spec["copy"]:
                incoming[path] = path.partition(".")[0] + "_AssetStudioIncoming"
                file(incoming[path]).write_bytes(file(path).read_bytes())
        result = json.dumps({"assetId": ident, "status": "succeeded", "sourceFormat": "fbx", "editorVersion": "5.8", "assets": assets,
                                      "fbxSha256": manifest["files"]["model.fbx"], **({"incoming": incoming} if spec else {})})
        saved = self.project / "Saved" / "AssetStudioAssets" / manifest["destination"].rpartition("/")[2] / "import_receipt.json"
        saved.parent.mkdir(parents=True, exist_ok=True)
        for file in (saved, answer):
            file.write_text(result, encoding="utf-8")
        return ""


@pytest.fixture()
def unreal(tmp_path, monkeypatch):
    game = FakeUnreal(tmp_path, monkeypatch)
    game.v1 = game.add("crate.glb", _glb({"Body": b"1", "Lid": b"1", "Handle": b"1"}, PNG + b"red", "Paint"))
    game.v2 = game.add("crate 2.glb", _glb({"Body": b"2", "Lid": b"2", "Hull": b"2"}, PNG + b"blue", "Paint"), game.v1)
    look = {"Paint": "MaterialInstanceConstant", "Paint_baseColor": "Texture2D"}
    game.new = {game.v1: {**{f"model_{n}": "StaticMesh" for n in ("Body", "Lid", "Handle")}, **look},
                game.v2: {**{f"model_{n}": "StaticMesh" for n in ("Body", "Lid", "Hull")}, **look}}
    game.put(game.v1)
    game.content = game.project / "Content" / "AssetStudioAssets" / publish._folder_name("crate.glb", game.v1)
    return game


def test_unreal_assets_keep_their_paths_and_unchanged_ones_become_the_new_version(unreal):
    handle = (unreal.content / "model_Handle.uasset").read_bytes()
    done = unreal.put(unreal.v2, replaces=unreal.v1)
    assert done["updated"] is True and done["missingParts"] == ["model_Handle"] and done["keptAssets"] == []
    now = _files(unreal.content)
    assert set(now) == {f"{n}.uasset" for n in ("model_Body", "model_Lid", "model_Hull", "model_Handle", "Paint", "Paint_baseColor")}
    assert all(unreal.v2.encode() in now[f"{n}.uasset"] for n in unreal.new[unreal.v2]) and now["model_Handle.uasset"] == handle
    assert len(unreal.calls) == 1, "without changes in the project one start of the engine is enough"
    assert [p.name for p in (unreal.project / "Content" / "AssetStudioAssets").iterdir()] == [unreal.content.name]
    assert unreal.put(unreal.v2)["reused"] is True and unreal.calls == []
    # Back again: the part that was left out is known and becomes the model's again.
    assert unreal.put(unreal.v1, replaces=unreal.v2)["missingParts"] == ["model_Hull"]


def test_unreal_keeps_what_the_project_changed_also_the_second_time(unreal):
    for name in ("model_Lid", "Paint", "Paint_baseColor"):
        (unreal.content / f"{name}.uasset").write_bytes(b"old|mine")
    for new, old in ((unreal.v2, unreal.v1), (unreal.v1, unreal.v2)):
        done = unreal.put(new, replaces=old)
        assert done["keptAssets"] == ["Paint"] and len(unreal.calls) == 2
        now = _files(unreal.content)
        assert now["Paint.uasset"] == b"old|mine"
        assert now["Paint_baseColor.uasset"] == f"Paint_baseColor of {new}|mine".encode()
        (file,) = unreal.pictures[-1].values()
        assert file == PNG + (b"blue" if new == unreal.v2 else b"red")
        assert now["model_Lid.uasset"].startswith(b"old|mine") and now["model_Lid.uasset"].endswith(f" with model_Lid of {new}|".encode())
        assert now["model_Body.uasset"] == f"model_Body of {new}|".encode()
        assert not [name for name in now if "Incoming" in name]


def test_an_unreal_delivery_from_before_materials_came_along_gets_them_from_the_same_version(unreal):
    with unreal.store.write() as db:
        for row in db.execute("SELECT asset_id,receipt FROM publications").fetchall():
            older = {key: value for key, value in json.loads(row["receipt"]).items() if key not in ("materialsFor", "notes")}
            db.execute("UPDATE publications SET receipt=? WHERE asset_id=?", (json.dumps(older), row["asset_id"]))
    (unreal.content / "model_Lid.uasset").write_bytes(b"old|mine")
    done = unreal.put(unreal.v1)
    assert done["updated"] and not done.get("reused") and done["materialsFor"] == "unreal"
    assert (unreal.content / "model_Lid.uasset").read_bytes().startswith(b"old|mine")
    assert unreal.put(unreal.v1)["reused"] and unreal.calls == []


@pytest.mark.parametrize("step", [1, 2])
def test_a_failed_unreal_update_changes_nothing(unreal, step):
    (unreal.content / "model_Lid.uasset").write_bytes(b"old|mine")
    (unreal.content / "MyOwn.uasset").write_bytes(b"not ours")
    before, unreal.fails_at = _files(unreal.project), step
    assert "gave up" in str(unreal.refused(502, unreal.v2, replaces=unreal.v1))
    assert _files(unreal.project) == before


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("back", [False, True])
def test_an_unreal_update_cut_short_can_be_finished_or_taken_back(unreal, step, back):
    (unreal.content / "model_Lid.uasset").write_bytes(b"old|mine")
    before = _files(unreal.content)
    unreal.die_after(step, unreal.v2, replaces=unreal.v1)
    assert (unreal.content / "model_Hull.uasset").is_file()
    (unreal.content / "MyOwn.uasset").write_bytes(b"made since")
    done = unreal.put(unreal.v1) if back else unreal.put(unreal.v2, replaces=unreal.v1)
    assert done["updated"] is True
    now = _files(unreal.content)
    assert now.pop("MyOwn.uasset") == b"made since" and now["model_Lid.uasset"].startswith(b"old|mine")
    assert set(now) == set(before) | (set() if back else {"model_Hull.uasset"})


def test_an_unreal_import_that_fails_leaves_nothing_in_the_way_of_the_next(unreal):
    barrel = unreal.add("barrel.glb", _glb({"Body": b"3"}, PNG + b"red", "Paint"))
    unreal.new[barrel] = {"model_Body": "StaticMesh", "Paint": "MaterialInstanceConstant", "Paint_baseColor": "Texture2D"}
    work, before = unreal.work, _files(unreal.project)

    def broken(args, env):  # after it has written assets
        work(args, env)
        Path(env["ASSETSTUDIO_UE_RESPONSE"]).write_text(json.dumps({"status": "failed", "error": "no material for a slot"}), encoding="utf-8")
        return ""

    unreal.work = broken
    assert "no material for a slot" in str(unreal.refused(502, barrel))
    assert _files(unreal.project) == before
    # A version of the app that had no materials for Unreal left its bundle there.
    package = unreal.project / "AssetStudioAssets" / publish._folder_name("barrel.glb", barrel)
    package.mkdir()
    (package / "model.fbx").write_bytes(b"older")
    (package / "asset_manifest.json").write_text(json.dumps({"assetId": barrel, "files": {"model.fbx": hashlib.sha256(b"older").hexdigest()}}), encoding="utf-8")
    (package / "model.fbm").mkdir()
    (package / "model.fbm" / "Image_0").write_bytes(PNG)  # Unreal had taken it out of the FBX
    (package / "notes.txt").write_bytes(b"mine")
    unreal.refused(409, barrel)
    (package / "notes.txt").unlink()
    unreal.work = work
    assert len(unreal.put(barrel)["assets"]) == 3


def test_unreal_refuses_an_update_that_would_not_reach_what_is_in_use(unreal):
    before = _files(unreal.project)
    other = unreal.add("one piece.glb", _glb({"Crate": b"3"}), unreal.v1)
    unreal.new[other] = {"model": "StaticMesh"}
    assert "model_Body" in str(unreal.refused(409, other, replaces=unreal.v1))
    unreal.skinned.add(other)
    assert "SkeletalMesh" in str(unreal.refused(409, other, replaces=unreal.v1)) and unreal.calls == []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(publish, "_unreal_has_open", lambda _descriptor: True)
        unreal.refused(409, unreal.v2, replaces=unreal.v1)
    assert _files(unreal.project) == before


def test_the_materials_of_a_skinned_model_are_renewed_inside_the_engine(unreal):
    one, two = (unreal.add(f"hero {n}.glb", _glb({"Hero": n.encode()}), unreal.v1 if n == "4" else None) for n in "45")
    unreal.skinned |= {one, two}
    unreal.new[one] = unreal.new[two] = {"model": "SkeletalMesh", "model_Skeleton": "Skeleton", "Skin": "Material"}
    folder = Path(unreal.put(one)["manifestPath"]).parent.name
    unreal.put(two, replaces=one)
    root = f"/Game/AssetStudioAssets/{folder}/"
    assert unreal.specs[-1]["renew"] == [root + "Skin.Skin"], "the engine first reads which slot of the mesh shows it"
    assert unreal.specs[-1]["assets"][root + "model.model"] == "SkeletalMesh"


def test_a_bundle_nobody_imported_cannot_be_updated(unreal, monkeypatch):
    unreal.project = None  # no project named
    bundle = unreal.put(unreal.v1)
    assert bundle["mode"] == "ue5_bundle" and bundle["detail"] and unreal.calls == []
    assert publish.deliveries(unreal.store, unreal.v2, "unreal", None)["updatable"] == []
    unreal.refused(422, unreal.v2, replaces=unreal.v1)


def test_a_named_unreal_project_gets_the_model_or_nothing(unreal, monkeypatch):
    """No files for a manual import where an import was asked for, and nothing is paid for it."""
    from core_daemon.presets import paid_export

    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: pytest.fail("paid"))
    before = _files(unreal.project)
    empty = unreal.project.parent / "no project"
    empty.mkdir()
    game, unreal.project = unreal.project, empty
    assert str(empty) in str(unreal.refused(422, unreal.v2)) and not list(empty.iterdir())
    unreal.project = game

    def missing(_kind, store):
        raise Problem(503, "no editor", code="EDITOR_NOT_FOUND")

    monkeypatch.setattr(publish, "editor_path", missing)
    assert unreal.refused(503, unreal.v2).code == "EDITOR_NOT_FOUND"
    assert unreal.refused(503, unreal.v2, replaces=unreal.v1).code == "EDITOR_NOT_FOUND"
    assert _files(unreal.project) == before and unreal.calls == []


PROJECT_FILES = {"blender": "notes.txt", "godot": "project.godot", "unity": "ProjectSettings/ProjectVersion.txt", "unreal": "Game.uproject"}


def _new_delivery(target, tmp_path):
    store, project = Store(tmp_path / "library"), tmp_path / "my game"
    marker = project / PROJECT_FILES[target]
    marker.parent.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")
    return store, store.import_bytes(sample_glb(), "crate.glb")["id"], project


@pytest.mark.parametrize("target, runs", [
    ("blender", ["blender"]), ("godot", ["godot"]), ("unity", ["blender", "unity"]), ("unreal", ["blender", "unreal"]),
])
def test_the_editors_chosen_in_the_app_are_the_ones_that_run(target, runs, tmp_path, monkeypatch):
    """The choice is saved in the library of the daemon, which may lie where nothing else points to."""
    monkeypatch.delenv("ASSET_STUDIO_DATA_DIR")
    store, ident, project = _new_delivery(target, tmp_path)
    chosen = {}
    for kind in runs:
        monkeypatch.delenv("ASSET_STUDIO_" + kind.upper(), raising=False)
        chosen[kind] = tmp_path / "chosen" / kind
        chosen[kind].parent.mkdir(exist_ok=True)
        chosen[kind].write_text("", encoding="utf-8")
        save_editor_override(store, kind, str(chosen[kind]))
    ran = []

    def convert(_script, args, **options):
        ran.append(blender.executable(options.get("store")))
        args[1].write_bytes(b"converted")
        args[2].write_text(json.dumps({"objects": 1, "meshes": 1, "armatures": 0, "actions": 0, "materials": 1,
                                       "fbx": {}, "editorVersion": "5", **conversion(args[0], materials_apart="--materials-apart" in args)}), encoding="utf-8")

    def engine(args, **_):
        ran.append(Path(args[0]))
        raise Problem(502, "far enough")

    monkeypatch.setattr(blender, "run", convert)
    monkeypatch.setattr(publish, "run", engine)
    if target == "blender":
        publish.publish(store, ident, target, project)
    else:
        with pytest.raises(Problem, match="far enough"):
            publish.publish(store, ident, target, project)
    assert ran == [chosen[kind] for kind in runs]


@pytest.mark.parametrize("target, gone", [
    ("blender", "blender"), ("godot", "godot"), ("unity", "unity"), ("unity", "blender"), ("unreal", "unreal"), ("unreal", "blender"),
])
def test_a_delivery_without_its_editor_is_refused_before_it_is_paid_for(target, gone, tmp_path, monkeypatch):
    from core_daemon.presets import paid_export

    def path(kind, store):
        if kind == gone:
            raise Problem(503, "no editor", code="EDITOR_NOT_FOUND")
        return kind

    store, ident, project = _new_delivery(target, tmp_path)
    before = _files(project)
    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: pytest.fail("paid"))
    monkeypatch.setattr(publish, "editor_path", path)
    with pytest.raises(Problem) as refused:
        publish.publish(store, ident, target, project)
    assert refused.value.code == "EDITOR_NOT_FOUND" and _files(project) == before


def _exports_as(monkeypatch, code):
    """Every export passes the gate: as own work, or as paid content of the account with this code."""
    from core_daemon.presets import paid_export

    asked = []
    monkeypatch.setattr(paid_export, "authorize_export", lambda *a, **k: (asked.append(1), paid_export.ExportAuthorization(
        contains_paid=code is not None, paid_presets=(), account_code=code))[1])
    return asked


def _rewrite_receipt(godot, ident, **change):
    """What the project remembers of a delivery, as an earlier version of the app left it."""
    with godot.store.write() as db:
        key, receipt = publish._receipts(db, godot.store, godot.project, "godot")[ident]
        db.execute("UPDATE publications SET receipt = ? WHERE asset_id = ?", (json.dumps({**receipt, **change}), key))


@pytest.mark.parametrize("code, before, lost, refused", [
    (None, {}, False, False), (None, {}, True, True), (None, {"licenceUntil": "2027-01-31"}, False, True), ("A-1", {}, False, True),
])
def test_a_model_delivered_before_needs_its_editor_only_when_it_may_have_to_run(godot, monkeypatch, code, before, lost, refused):
    """Whether paid content has to be delivered again depends on the account, which the cloud names with the export. No
    export is asked for while the editor for it is missing."""
    paid = _exports_as(monkeypatch, code)
    ident = godot.add("lamp.glb", _glb({"A": b"1"}))
    delivered = godot.put(ident)
    _rewrite_receipt(godot, ident, **before)
    if lost:
        next(Path(path) for path in delivered["files"] if path.endswith(".glb")).unlink()

    def missing(_kind, store):
        raise Problem(503, "no editor", code="EDITOR_NOT_FOUND")

    monkeypatch.setattr(publish, "editor_path", missing)
    paid.clear()
    if refused:
        assert godot.refused(503, ident).code == "EDITOR_NOT_FOUND" and not paid
    else:
        assert godot.put(ident)["reused"] and godot.calls == []


def test_paid_content_is_delivered_again_only_when_its_mark_is_another(godot, monkeypatch):
    """What was exported may stay in the project for good, so nothing is renewed there while the same account exports it."""
    marks = {"licence": "commercial", "licenceUntil": "perpetual"}
    _exports_as(monkeypatch, "A-1")
    ident = godot.add("lamp.glb", _glb({"A": b"1"}))
    first = godot.put(ident)
    assert {k: first[k] for k in ("licence", "licenceUntil", "accountCode")} == {**marks, "accountCode": "A-1"}
    assert godot.put(ident)["reused"] is True
    _exports_as(monkeypatch, "A-2")
    other = godot.put(ident)
    assert (other["reused"], other["accountCode"]) == (False, "A-2")
    # Delivered by an earlier version, with the end of a subscription in the mark.
    _rewrite_receipt(godot, ident, licenceUntil="2027-01-31")
    renewed = godot.put(ident)
    assert (renewed["reused"], renewed["licenceUntil"]) == (False, "perpetual")
    # The same files as own work: no mark of an account may stay on them.
    _exports_as(monkeypatch, None)
    own = godot.put(ident)
    assert own["reused"] is False and "accountCode" not in own and godot.put(ident)["reused"] is True


def test_only_a_running_unreal_editor_counts_as_open(tmp_path):
    descriptor = tmp_path / "Game.uproject"
    assert publish._unreal_has_open(descriptor) is False
    log = tmp_path / "Saved" / "Logs" / "Game.log"
    log.parent.mkdir(parents=True)
    log.write_text("closed", encoding="utf-8")
    assert publish._unreal_has_open(descriptor) is False and log.read_text(encoding="utf-8") == "closed"
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.CreateFileW(str(log), 0x40000000, 1, None, 3, 0, None)  # others may read it, as Unreal opens it
        try:
            assert publish._unreal_has_open(descriptor) is True
        finally:
            kernel32.CloseHandle(handle)
    else:
        import fcntl

        with log.open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            assert publish._unreal_has_open(descriptor) is True


def _clips(**lengths: float) -> bytes:
    """The sample model with one clip per name, moved for that many seconds, looped when longer than one."""
    raw = sample_glb()
    size = int.from_bytes(raw[12:16], "little")
    doc, data = json.loads(raw[20:20 + size]), raw[28 + size:]
    clip = doc["animations"][0]
    doc["animations"] = []
    for name, seconds in lengths.items():
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": 8})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [seconds]})
        data += struct.pack("<2f", 0, seconds)
        doc["animations"].append({**clip, "name": name, "extras": {"loop": seconds > 1},
                                  "samplers": [{"input": len(doc["accessors"]) - 1, "output": 2}]})
    doc["buffers"][0]["byteLength"] = len(data)
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text
            + struct.pack("<I4s", len(data), b"BIN\0") + data)


def test_a_real_godot_renews_the_clips_a_scene_holds_and_keeps_edited_ones(tmp_path):
    editor = discover_editor("godot", probe_version=False)
    if not editor["available"]:
        pytest.skip("Godot 4 is not installed")
    project, store = tmp_path / "my game", Store(tmp_path / "library")
    project.mkdir()
    (project / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    v1 = store.import_bytes(_clips(Bounce=2, Shake=3, Drop=1), "sign.glb")["id"]
    v2 = store.import_bytes(_clips(Bounce=4, Shake=5, Spin=1), "sign 2.glb", parent_id=v1)["id"]
    scene = Path(publish.publish(store, v1, "godot", project)["path"])
    resource = "res://" + scene.relative_to(project).as_posix()

    def godot(body: str) -> list[str]:
        (project / "use.gd").write_text("extends SceneTree\nfunc _initialize():\n    call_deferred('go')\nfunc go():\n"
                                        + "".join(f"    {line}\n" for line in body.splitlines()) + "    quit()\n", encoding="utf-8")
        done = subprocess.run([editor["path"], "--headless", "--path", str(project), "--script", "res://use.gd"], timeout=90,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        assert done.returncode == 0 and "SCRIPT ERROR" not in done.stdout, done.stdout
        return [line[4:] for line in done.stdout.splitlines() if line.startswith("SAW ")]

    find = f'''var scene = load("{resource}").instantiate(PackedScene.GEN_EDIT_STATE_MAIN)
var player = scene.find_children("*", "AnimationPlayer", true, false)[0]
'''
    godot(find + f'''var light = OmniLight3D.new()
light.name = "Glow"
scene.add_child(light)
light.owner = scene
var clip = player.get_animation("Shake")
clip.track_insert_key(clip.add_track(Animation.TYPE_METHOD), 0.5, {{"method": "step", "args": []}})
var packed = PackedScene.new()
packed.pack(scene)
ResourceSaver.save(packed, "{resource}")''')
    done = publish.publish(store, v2, "godot", project, replaces=v1)
    assert done["keptAssets"] == ["Shake"] and done["missingParts"] == ["Drop"]
    saw = godot(find + '''print("SAW ", player.autoplay, " ", scene.has_node("Glow"))
for name in player.get_animation_list():
    var clip = player.get_animation(name)
    print("SAW ", name, " ", snapped(clip.length, 0.1), " ", clip.loop_mode, " ", clip.get_track_count())''')
    # The clips marked as loops are looped in the scene, as at the first delivery. The edited one kept its length and its track.
    assert saw[0] == "Bounce true" and sorted(saw[1:]) == ["Bounce 4.0 1 1", "Shake 3.0 1 2", "Spin 1.0 0 1"]
