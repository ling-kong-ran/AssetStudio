from contextlib import closing, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Literal
import uuid

from . import blender, const, godot_materials, materials_apart, motion_doc, unreal_materials
from .engine_place import (
    alone, bridge_scripts, delivery_project as _delivery_project, editor_path, folder_name, put_back as _put_back, run,
    run_in_unreal, undo_on_failure as _undo_on_failure, unreal_descriptor, unreal_file as _unreal_file,
    unreal_has_open as _unreal_has_open, write_file,
)
from .i18n import tr
from .presets import licence_mark
from .store import Problem, Store, file_digest
from .unity import files as unity_files, model as unity_model
from .workflow import procs
from .workflow.edits import read_glb, write_glb
from .workflow.types import Cancelled


def blender_worker(source, output, report, ident, *, store, verify_fbx=False, materials_apart=False):
    try:
        blender.run(bridge_scripts()/"blender"/"import_glb.py",
                    [source, output, report, ident, *(["--verify-fbx"] if verify_fbx else []), *(["--materials-apart"] if materials_apart else [])],
                    cwd=report.parent, what=tr("Blender 资产转换"), writes=[output, report],
                    reads=[source], store=store)
        return json.loads(report.read_text(encoding="utf-8"))
    except blender.BlenderError as exc:
        raise Problem(exc.status, exc.user_message, code=exc.code) from exc


def copy_managed(source, destination):
    """Never overwrite a user-modified managed input or a different editor script."""
    if destination.exists():
        if file_digest(source) != file_digest(destination):
            raise Problem(409, tr("目标文件已有其他内容，请核对 {name}", name=destination.name))
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        shutil.copyfile(source, tmp)
        # Same directory and filesystem. Link atomically, without overwriting a racing creator.
        try:
            os.link(tmp, destination)
        except FileExistsError:
            if file_digest(source) != file_digest(destination):
                raise Problem(409, tr("目标文件被同时修改"))
    finally:
        tmp.unlink(missing_ok=True)


def _delivered_file_for_target(op: dict, target: str, store: Store | None = None) -> Path | None:
    """If the asset's operation record `op` is an M5 `deliver`, return the matching pre-verified engine file if present."""
    if op.get("kind") != "deliver":
        return None
    files = op.get("files")
    if not isinstance(files, list):
        return None
    want = {
        "blender": (("generic", "blend"), ("unreal", "blend"), ("unity", "blend")),
        "godot": (("godot", "glb"), ("generic", "glb")),
        "unity": (("unity", "fbx"), ("generic", "fbx")),
        "unreal": (("unreal", "fbx"), ("generic", "fbx")),
    }.get(target, ())
    for eng, fmt in want:
        for f in files:
            if isinstance(f, dict) and f.get("engine") == eng and f.get("format") == fmt and f.get("path"):
                fp = store.resolve(str(f["path"])) if store is not None else Path(str(f["path"]))
                if fp.is_file():
                    return fp
    return None


def _delivered_materials(op: dict, file: Path, store: Store) -> dict[str, str] | None:
    """{a material of a finished engine file: the one of the stored GLB that it is}. None in records from before this was written down."""
    return next(f.get("materials") for f in op["files"] if f.get("path") and store.resolve(str(f["path"])) == file)


def _folder_name(name: str, ident: str) -> str:
    """Name of the place a model gets in a project. The manifest inside and the receipt say which model it is."""
    return folder_name(name.strip().removesuffix(".glb"), ident.removeprefix("glb-"))


def _folder_for(store: Store, target: str, project: Path, ident: str) -> str:
    """The folder for a model without a receipt: the one an unfinished delivery of it left, else a new one."""
    root = project / ("Assets/AssetStudioAssets" if target == "unity" else "AssetStudioAssets")
    begun = []
    for manifest in root.glob("*/asset_manifest.json"):
        try:
            if json.loads(manifest.read_text(encoding="utf-8"))["assetId"] == ident:
                begun.append(manifest.parent.name)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # not one of ours to continue; if it is in the way, the delivery says so and writes nothing
    name = _folder_name(store.asset(ident)["name"], ident)
    return begun[0] if len(begun) == 1 else name


def export_blender(source, project, tmp, ident, folder, *, store, delivered_blend: Path | None = None):
    project.mkdir(exist_ok=True, parents=True)
    target = project / (folder + ".blend")
    if target.exists():
        raise Problem(409, tr("已有未经当前回执验证的同名 .blend 文件"))
    if delivered_blend is not None and delivered_blend.is_file():
        copy_managed(delivered_blend, target)
        return target, {"source": "deliver"}, []
    out = tmp / "model.blend"
    info = blender_worker(source, out, tmp/"import.json", ident, store=store)
    copy_managed(out, target)
    return target, info, []


def _read_glb_json(path: Path) -> dict:
    """Return the parsed JSON chunk of a GLB file, raising Problem(500) if unreadable or malformed."""
    try:
        with Path(path).open("rb") as f:
            header = f.read(20)
            if len(header) < 20 or header[:4] != b"glTF":
                raise Problem(500, tr("无法读取 GLB 元数据：{name}", name=Path(path).name))
            chunk_len = int.from_bytes(header[12:16], "little")
            chunk_type = header[16:20]
            if chunk_type != b"JSON" or not 0 < chunk_len <= Path(path).stat().st_size - 20:
                raise Problem(500, tr("无法读取 GLB 元数据：{name}", name=Path(path).name))
            raw = f.read(chunk_len)
        doc = json.loads(raw.decode("utf-8"))
    except Problem:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise Problem(500, tr("无法读取 GLB 元数据：{name}（{exc}）", name=Path(path).name, exc=exc)) from exc
    if not isinstance(doc, dict):
        raise Problem(500, tr("无法读取 GLB 元数据：{name}", name=Path(path).name))
    return doc


def _collect_clip_loop_metadata(source: Path, operation: dict | None = None) -> dict[str, dict[str, bool]]:
    """Collect explicit per-clip loop metadata from GLB extras and the asset's operation record."""
    doc = _read_glb_json(source)
    anims = doc.get("animations") if isinstance(doc.get("animations"), list) else []
    clips: dict[str, dict[str, bool]] = {}

    for idx, anim in enumerate(anims):
        if not isinstance(anim, dict):
            continue
        name = str(anim.get("name") or f"animation_{idx}")
        loop = motion_doc.clip_loop(anim, operation)
        if loop is not None:
            clips[name] = {"loop": loop}
    return clips


def _character_states(source: Path) -> list[dict]:
    from . import character_set

    return character_set.read_states(Path(source).read_bytes())


def _collect_gltf_collider_names(source: Path) -> list[str]:
    """Read node names explicitly marked with extras.assetstudio_collider == true in a GLB."""
    doc = _read_glb_json(source)
    nodes = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
    meshes = doc.get("meshes") if isinstance(doc.get("meshes"), list) else []
    found: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        extras = node.get("extras") if isinstance(node.get("extras"), dict) else {}
        is_col = extras.get("assetstudio_collider") is True
        if not is_col and isinstance(node.get("mesh"), int) and 0 <= node["mesh"] < len(meshes):
            mesh_obj = meshes[node["mesh"]]
            m_extras = mesh_obj.get("extras") if isinstance(mesh_obj, dict) and isinstance(mesh_obj.get("extras"), dict) else {}
            is_col = m_extras.get("assetstudio_collider") is True
        if is_col and node.get("name"):
            nm = str(node["name"])
            if nm not in found:
                found.append(nm)
    return found


def _godot_manifest(source: Path, operation: dict | None, ident: str, fields: dict, tmp: Path) -> Path:
    clips = _collect_clip_loop_metadata(source, operation)
    staged = tmp / "godot_asset_manifest.json"
    staged.write_text(json.dumps({"schemaVersion": 1, "assetId": ident, "target": "godot", **fields,
                                  **({"clips": clips} if clips else {})}, indent=2), encoding="utf-8")
    return staged


def _godot_textures(package: Path) -> list[Path]:
    """Files Godot unpacked from the GLB next to it. It writes them again whenever the GLB changes."""
    return [f for f in sorted(package.iterdir()) if f.is_file() and f.with_name(f.name + ".import").is_file()
            and "generator_parameters=" in f.with_name(f.name + ".import").read_text(encoding="utf-8")]


def _embedded_images(glb: Path) -> set[str]:
    """Digests of the images stored in a GLB."""
    doc, raw = _read_glb_json(glb), glb.read_bytes()
    start = 20 + int.from_bytes(raw[12:16], "little") + 8
    views = [doc["bufferViews"][image["bufferView"]] for image in doc.get("images") or [] if "bufferView" in image]
    return {hashlib.sha256(raw[start + v.get("byteOffset", 0):][:v["byteLength"]]).hexdigest() for v in views}


def _godot_glb(source: Path, model: Path, project: Path, tmp: Path) -> tuple[Path, str | None, list[str]]:
    """What to send as `model`, the script that has to lay its pictures after Godot has read it, if it needs one, and what to tell."""
    if not (laid_out := godot_materials.laid_out(read_glb(source))):
        return source, None, []
    script = "res://" + model.with_name(godot_materials.SCRIPT).relative_to(project).as_posix()
    if (other := godot_materials.script_of(model.with_name(model.name + ".import"))) in (None, "", script):
        return write_glb(laid_out, tmp / "laid_out.glb"), script, []
    return source, None, [tr("这个模型有些贴图的位置，Godot 的导入器摆不对，要靠交付带来的导入脚本 {script} 摆好。工程给这个模型设了另一个导入脚本 {other}，所以没有换，这些贴图的位置会和应用里不同。", script=script, other=other)]


def _godot_surfaces(model: Path, script: str, delivered: set[str]) -> list[str]:
    """Has Godot run the script after it has read the model. Returns what somebody has changed of ours, which stays."""
    kept = []
    for file in godot_materials.files():
        there = model.with_name(file.name)
        if there.is_file() and file_digest(there) not in {file_digest(file), *delivered}:
            kept.append(file.name)
        else:
            write_file(file, there)
    godot_materials.attach(model.with_name(model.name + ".import"), script)
    return kept


def _godot_told(source: Path, notes: list[str], title: str) -> dict:
    """What the receipt says of the materials."""
    return {"materialsFor": "godot", "notes": [*materials_apart.differences(gltf := _read_glb_json(source), title, "Godot", godot_materials.KNOWN, godot_materials.not_shown(gltf)), *notes]}


def _godot_ours(package: Path) -> list[Path]:
    return [package / name for name in godot_materials.FILES if (package / name).is_file()]


def export_godot(source, project, tmp, ident, folder, external, *, store, title: str, operation: dict | None = None, account_code: str | None = None):
    fields = licence_mark.manifest_fields(account_code=account_code)
    program = editor_path("godot", store)
    cfg = project / "project.godot"
    if not cfg.exists():
        if external:
            raise Problem(422, tr("请选择含 project.godot 的 Godot 工程"))
        project.mkdir(exist_ok=True, parents=True)
        cfg.write_text('config_version=5\n[application]\nconfig/name="AssetStudio Assets"\n'
                       '[rendering]\nrenderer/rendering_method="gl_compatibility"\n', encoding="utf-8")
    package = project / "AssetStudioAssets" / folder
    model = package / "model.glb"
    scene = package / "model.tscn"
    manifest = package / "asset_manifest.json"
    if scene.exists():
        raise Problem(409, tr("同名 Godot 场景已有内容，请核对后重新发布"))
    sent, script, notes = _godot_glb(Path(source), model, project, tmp)
    copy_managed(sent, model)
    copy_managed(_godot_manifest(Path(source), operation, ident, fields, tmp), manifest)
    base, reads = [program, "--headless", "--path", str(project)], [source]
    run([*base, "--editor", "--import"], reads=reads)
    if script:
        # Godot has written the import settings now, and a project may have a script for all its models.
        sent, script, notes = _godot_glb(Path(source), model, project, tmp)
        if script:
            _godot_surfaces(model, script, set())
        else:
            write_file(sent, model)
        run([*base, "--editor", "--import"], reads=reads)
    report = tmp / "godot.json"
    # Stage the scene within the same resource directory so relative dependencies stay valid.
    candidate = package / ("build-" + uuid.uuid4().hex + ".tscn")
    try:
        run([*base, "--script", str(bridge_scripts()/"godot"/"import_model.gd"), "--",
             "res://" + model.relative_to(project).as_posix(), "res://" + candidate.relative_to(project).as_posix(),
             str(report), ident], reads=reads)
        if not report.is_file() or not candidate.is_file():
            raise Problem(502, tr("Godot 未确认场景可以加载"))
        info = json.loads(report.read_text(encoding="utf-8"))
        made = [f for f in (scene, *(package / name for name in _GODOT_CHARACTER)) if not f.exists()]
        try:
            copy_managed(candidate, scene)
            info.update(_godot_character(base, project, package, tmp, _character_states(source), []))
        except BaseException:
            for f in made:  # a scene without the rest of its character would look like a finished delivery
                f.unlink(missing_ok=True)
            raise
        return scene, {**info, **_godot_told(Path(source), notes, title)}, [model, manifest, *_godot_ours(package), *_godot_textures(package)]
    finally:
        candidate.unlink(missing_ok=True)


# Made once from the clips with a role, then the project's.
_GODOT_CHARACTER = ("states.tres", "character.gd", "character.tscn", "play.tscn")


def _godot_character(base: list[str], project: Path, package: Path, tmp: Path, states: list[dict], previous: list[dict]) -> dict:
    """State machine, character and a scene to try it in, for a model whose clips have a role. On an update only the state
    machine is touched, and only where it is as the version before left it."""
    machine, script = package / "states.tres", package / "character.gd"
    if not states or (previous and not machine.is_file()):  # the project removed it
        return {}
    if not previous and not script.exists():
        copy_managed(bridge_scripts() / "godot" / "character.gd", script)
    given, report = tmp / "states.json", tmp / "character.json"
    given.write_text(json.dumps({"states": states, "previous": previous, "scenes": not previous}), encoding="utf-8")
    run([*base, "--script", str(bridge_scripts()/"godot"/"build_character.gd"), "--",
         "res://" + package.relative_to(project).as_posix(), str(given), str(report)])
    if not report.is_file():
        raise Problem(502, tr("Godot 没能生成角色的状态机"))
    info = json.loads(report.read_text(encoding="utf-8"))
    play = package / "play.tscn"
    return {**({"playScene": play.name} if play.is_file() else {}), "unplacedClips": info["unplacedClips"]}


def _godot_journal(scene: Path, project: Path) -> Path:
    return project / ".godot" / "assetstudio" / scene.parent.name  # Godot does not import from this folder


def update_godot(source, project, tmp, ident, scene: Path, *, store, title: str, delivered: dict, operation: dict | None = None, account_code: str | None = None):
    """Put a model where another version of it was delivered. The GLB and our manifest are replaced; the import settings and
    the wrapper scene stay the project's, except for the clips the scene holds as plain copies of the old GLB's. Textures
    that were painted over stay too; Godot would unpack the new ones over them."""
    fields = licence_mark.manifest_fields(account_code=account_code)
    program = editor_path("godot", store)
    model, manifest = scene.with_name("model.glb"), scene.with_name("asset_manifest.json")
    candidate = scene.with_name("build-" + uuid.uuid4().hex + ".tscn")
    state, report = tmp / "godot-before.json", tmp / "godot.json"
    base, reads = [program, "--headless", "--path", str(project)], [source, model]
    package = scene.parent

    def script(phase: str, *more: str) -> None:
        run([*base, "--script", str(bridge_scripts()/"godot"/"update_model.gd"), "--", phase,
             *("res://" + f.relative_to(project).as_posix() for f in (model, scene)), str(state), *more], reads=reads)

    journal = _godot_journal(scene, project)
    _put_back(project, journal)
    try:
        with _undo_on_failure(project, journal, [f for f in package.iterdir() if f.is_file()], package):
            before, had = _read_glb_json(model), _character_states(model)
            run([*base, "--editor", "--import"], reads=reads)  # the clips to compare with are those of the GLB there now
            script("before")
            # The new version's own are there already when an update was cut short after Godot had unpacked them.
            known = {*delivered["files"].values(), *_embedded_images(model), *_embedded_images(Path(source))}
            painted = {f: tmp / f"painted-{i}" for i, f in enumerate(_godot_textures(package)) if file_digest(f) not in known}
            for f, copy in painted.items():
                shutil.copyfile(f, copy)
            sent, own, notes = _godot_glb(Path(source), model, project, tmp)
            write_file(sent, model)
            kept = _godot_surfaces(model, own, set(delivered["files"].values())) if own else []
            write_file(_godot_manifest(Path(source), operation, ident, fields, tmp), manifest)
            run([*base, "--editor", "--import"], reads=reads)
            lost = [f for f, copy in painted.items() if file_digest(f) != file_digest(copy)]
            for f in lost:
                write_file(painted[f], f)
            if lost:
                run([*base, "--editor", "--import"], reads=reads)
            script("after", str(report), "res://" + candidate.relative_to(project).as_posix())
            if not report.is_file():
                raise Problem(502, tr("Godot 未确认场景可以加载"))
            text = (candidate if candidate.is_file() else scene).read_bytes()
            if candidate.is_file():
                # A scene saved under another name has no uid of its own; the project's scenes may refer to this one by uid.
                head, _, rest = text.partition(b"\n")
                text = scene.read_bytes().partition(b"\n")[0].rstrip(b"\r") + b"\n" + rest
            mark = 'metadata/assetstudio_asset_id = "{}"'
            staged = tmp / "scene.tscn"
            staged.write_bytes(text.replace(mark.format(delivered["assetId"]).encode(), mark.format(ident).encode()))
            if file_digest(staged) != file_digest(scene):
                write_file(staged, scene)
            character = _godot_character(base, project, package, tmp, _character_states(source), had)
    finally:
        candidate.unlink(missing_ok=True)
    info = json.loads(report.read_text(encoding="utf-8"))
    info["keptAssets"] += [*(f.name for f in painted), *kept]
    return scene, {**info, **character, **_godot_told(Path(source), notes, title), "updated": True, "missingParts": _left_out(before, _read_glb_json(model))}, [
        model, manifest, *_godot_ours(package), *(f for f in _godot_textures(package) if f not in painted)]


def _unity_has_open(project: Path) -> bool:
    """Whether a Unity editor has the project open now. One that crashed or was stopped leaves its lock file behind."""
    lock = project / "Temp" / "UnityLockfile"
    if os.name != "nt":
        return lock.exists()
    try:
        with lock.open("r+b"):
            return False
    except FileNotFoundError:
        return False
    except PermissionError:  # a running editor shares the file with nobody
        return True


def _install_unity_receiver(project: Path) -> None:
    receiver = project / "Assets" / "Editor" / "AssetStudioBridge.cs"
    current_receiver = bridge_scripts()/"unity"/"AssetStudioBridge.cs"
    # Only replace known, unedited receivers (LF and CRLF checkouts).
    legacy_hashes = {"fe8f6b4f5474ee0cd0bc653e3e0cc4f85b7211827d95991b497775b7ca26e973",
                     "456db7a76cf13f3a6c7d1d8dc6e390af389a7c25b340e634b82778c0a6d843d7",
                     "9b3cd418e05ca64e7b657697b493a619b31a860d9028d681526f5de275395df4",
                     "9b6752294f2a01e73e4addf5a043405f7aba12c505e35ff16d14198077c3cdac",
                     "f61abf5513dd3e8a6f841b31b689677db93f2892b850dd6727909180e222115e",
                     "aa2e409b0837858d9f8f7ed939e7c78804d07c9706216c69b650d86cde953104",
                     "1ed8e426c085d2e95d77f89075d86aa16837380b68a7425982bf955ac6a01363",
                     "0a024cc6c6ff1781a06d5182c4335a246dd9c0cb7e9a92393da8dc5f96e01ed3",
                     "850ae8e1f6cd75fca483648ba68be11cc4dacb07b3b63eacc9fab3aa8af77fee",
                     "be0d583d1e60fa0dda60416885b467bc2cf55cedf8e4f12cb7585e1e556f1b99",
                     "e56950a3d73249934ee074b927ac432010082a84ad02bf39d247b64eb3742f61",
                     "02a98fc3ad3ac990c26e53786faad89a6d14591e2b803a115c0680a011e16872",
                     "8c27847bcbf31fe49546205ef9164504f20d2d16d2fa9dbb5c3a3c2049aedcd0",
                     "834f9e4037b5ac05cfff13079ce731bdfc75fc0dab143d2ab2ceecbb686e6501",
                     "503972fa696ceeed63380986d0e8e62abf754da051905c5a8c7d5d484df9bec9",
                     "3a1fb2b9a4f0629362966d6f68ee77b00ec13c859febee5ef391049debd9d33e",
                     "03ed040933f96d811287ab271a900c7ec2aec0dd729c53b43a8782432ab46f39",
                     "e1704fc1068a39454727f19076f94de7a90aee5afd88243d4a0ae74a717e2f66",
                     "8784e372238f6794026b21da9837f443e13db513f37829182981eadd27b180b1",
                     "283b1cf0161a570da4b0a9af9167e320f1777f8844b2ebfea6020be9fcbc6d26",
                     "67ef85052de8b4d986344a6bc6f6477c46990423520db9d16967e0699c1a45ce"}
    if receiver.is_file() and file_digest(receiver) in legacy_hashes:
        updated = receiver.with_name("." + uuid.uuid4().hex + ".tmp")
        try:
            shutil.copyfile(current_receiver, updated)
            if file_digest(receiver) not in legacy_hashes:
                raise Problem(409, tr("Unity 接收脚本已被修改"))
            os.replace(updated, receiver)
        finally:
            updated.unlink(missing_ok=True)
    else:
        copy_managed(current_receiver, receiver)

# How Unity writes into its log what the compiler refuses, several times the same.
COMPILER_ERROR = re.compile(r"^.+\(\d+,\d+\): error \w+: .+$", re.M)
ERRORS_SHOWN = 20  # beside how many there are


def _unity_changed():
    return Problem(409, tr("所选 Unity 编辑器或场景已改变，请重新选择。"), code="UNITY_TARGET_CHANGED")


def _unity_pid(project, session):
    from .editors import running_unity
    for editor in running_unity()["editors"]:
        if editor["session"] == session and Path(editor["projectPath"]) == project and _unity_has_open(project):
            return editor["pid"]
    raise _unity_changed()


def unity_scene(store, ident, project_path, session, scene_key):
    """Read the scene first. A separate explicit user action may add the verified prefab, with Undo."""
    project, folder = _delivery_project(store, "unity", project_path)
    _unity_pid(project, session)
    store.check_asset_access(ident)
    with alone(store, folder):
        with closing(store.connect()) as db:
            prior = _receipts(db, store, folder, "unity").get(ident)
        if not prior or not prior[1].get("guid"):
            raise _unity_changed()
        receipt = prior[1]
        prefab = _delivery_place(store, "unity", receipt)
        if not prefab.is_relative_to(project / "Assets" / "AssetStudioAssets") or not prefab.is_file():
            raise _unity_changed()
        _unity_pid(project, session)
        _install_unity_receiver(project)
        payload = {"existing": prefab.relative_to(project).as_posix(),
                   "model": prefab.with_suffix(".fbx").relative_to(project).as_posix(),
                   "sceneRequest": True, "sceneKey": scene_key, "expectedGuid": receipt["guid"]}
        info = _unity_import(None, project, store.stage, payload, session=session)
        if (not info.get("sceneKey") or info.get("guid") != receipt["guid"]
                or bool(info.get("placed")) != bool(scene_key) or (scene_key and info["sceneKey"] != scene_key)):
            raise _unity_changed()
        return {"sceneKey": info["sceneKey"], "sceneName": info["sceneName"], "placed": bool(info.get("placed"))}


def _unity_import(program: Path | None, project: Path, tmp: Path, payload: dict, *, session=None) -> dict:
    """Hand the job to the editor that has the project open, or start one for it. Returns what the receiver reports."""
    queue = project / "Library" / "AssetStudioBridge"
    queue.mkdir(exist_ok=True, parents=True)
    # An older bridge must never treat a targeted request as a regular job.
    is_open, model = _unity_has_open(project), project / payload["model"]
    if session:
        if not is_open:
            raise _unity_changed()
        payload = {**payload, "editorPid": _unity_pid(project, session)}
    job = queue / (uuid.uuid4().hex + (".live" if session else ".job"))
    staging_job = job.with_suffix(".tmp")
    staging_job.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(staging_job, job)
    receipt = job.with_name(job.name + ".result")
    # One that is started here has given its answer when it ends. In one that is open the import runs while we wait.
    wait = const.time_for("wait.unity_open", model) if is_open else 0
    try:
        if not is_open:
            if program is None:
                raise _unity_changed()
            log = tmp / "unity.log"
            try:
                run([str(program), "-batchmode", "-nographics", "-quit", "-projectPath", str(project),
                     "-executeMethod", "AssetStudio.AssetBridge.ImportFromQueue", "-logFile", str(log)],
                    env={**os.environ,"ASSETSTUDIO_UNITY_JOB":str(job)}, reads=[model])
            except Problem as exc:
                said = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
                if exc.extra.get("editorExitCode") == 198 and "No valid Unity Editor license found." in said:
                    raise Problem(422, tr("Unity 编辑器没有有效许可证。请在 Unity Hub 登录并激活许可证后重试。"),
                                  code="UNITY_LICENSE_REQUIRED", extra=exc.extra) from exc
                if "Scripts have compiler errors." in said and (wrong := list(dict.fromkeys(COMPILER_ERROR.findall(said)))):
                    raise Problem(422, tr("Unity 工程里的脚本有 {n} 处编译错误，改好以后再交付：{errors}", n=len(wrong), errors="\n" + "\n".join(wrong[:ERRORS_SHOWN]))) from exc
                raise Problem(exc.status, f"{exc} {said[-1800:]}") from exc
        deadline, stopped = time.monotonic()+wait, procs.stop_event() or threading.Event()
        probe = time.monotonic()
        while not receipt.exists():
            if stopped.wait(.15):
                raise Cancelled()
            if session and time.monotonic() >= probe:
                _unity_pid(project, session)
                probe = time.monotonic() + 1
            if time.monotonic() < deadline:
                continue
            if not is_open:
                raise Problem(504, tr("Unity 尚未确认导入。请检查编辑器的脚本编译状态"))
            raise Problem(504, tr("打开着的 Unity 在 {minutes} 分钟内没有确认导入。请看编辑器有没有编译错误、是不是停在播放状态；工程编译得久时，可以在「设置 → 运行限制」里把「{limit}」改长",
                                  minutes=f"{wait / 60:.3g}", limit=const.shown("wait.unity_open")))
        info = json.loads(receipt.read_text(encoding="utf-8-sig"))
        if session and (info.get("targetChanged") or info.get("editorPid") != payload["editorPid"]):
            raise _unity_changed()
        if info.get("error") or not info.get("guid"):
            raise Problem(502, tr("Unity 未能载入 Prefab: {error}", error=info.get("error")))
        return info
    finally:
        job.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)

# Built-in packages the character script is compiled against.
_UNITY_CHARACTER_MODULES = {"com.unity.modules.animation": "Animation", "com.unity.modules.physics": "Physics", "com.unity.modules.imgui": "IMGUI"}


def _unity_character(project: Path, states: list[dict], previous: list[dict], *, external: bool) -> dict:
    """What the receiver needs to make or extend the state machine of a model whose clips have a role."""
    if not states:
        return {}
    manifest = project / "Packages" / "manifest.json"
    # The lock file also has what other packages bring along; Unity writes it when it opens the project.
    listed = [f for f in (project / "Packages" / "packages-lock.json", manifest) if f.is_file()]
    try:
        has = {name for f in listed for name in json.loads(f.read_text(encoding="utf-8-sig"))["dependencies"]}
        missing = [name for name in _UNITY_CHARACTER_MODULES if name not in has]
        if missing and not external:  # our own project, made without any
            packages = json.loads(manifest.read_text(encoding="utf-8-sig"))
            packages["dependencies"].update(dict.fromkeys(missing, "1.0.0"))
            manifest.write_text(json.dumps(packages, indent=2), encoding="utf-8")
            missing = []
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Problem(422, tr("无法读取 Unity 工程的 Packages/manifest.json：{detail}", detail=exc)) from exc
    if missing:
        raise Problem(422, tr("Unity 工程关闭了角色需要的内置模块：{names}。请在 Package Manager 的 Built-in 里启用后再交付", names=", ".join(_UNITY_CHARACTER_MODULES[m] for m in missing)))
    script = project / "Assets" / "AssetStudioAssets" / "AssetStudioCharacter.cs"
    if not script.exists():  # an edited one is the project's
        copy_managed(bridge_scripts() / "unity" / "AssetStudioCharacter.cs", script)
    return {"states": states, "previous": previous}


def _unity_fbx(source: Path, made: Path, tmp: Path, ident: str, doc, *, store, operation: dict, delivered: Path | None) -> tuple[dict[str, int], list[str]]:
    """Makes the FBX of a model. Returns which material of `doc` each of its own is, see `unity_model.dress`, and what to tell people of it."""
    if delivered is not None:
        shutil.copyfile(delivered, made)
        return unity_model.of_delivered(doc, _delivered_materials(operation, delivered, store)) if doc else ({}, [])
    if doc is None:
        blender_worker(source, made, tmp / "fbx.json", ident, store=store)
        return {}, []
    plain = materials_apart.plain(doc, tmp / "plain.glb", unity_model.slots(doc))
    return blender_worker(plain, made, tmp / "fbx.json", ident, store=store, materials_apart=True)["materialNames"], []


def _unity_told(kind: str | None, worn: unity_model.Worn | None, info: dict, notes: list[str]) -> dict:
    """What the receipt says of the materials, from what the receiver answered."""
    dressed, chosen, bare = info.pop("dressed", False), info.pop("keptMaterials", None) or [], info.pop("bareMaterials", None) or []
    told = {"materialsFor": kind, "notes": notes}
    if worn is None:
        return told
    if not dressed:
        raise Problem(502, tr("Unity 里运行的还是旧的接收脚本，没有给模型换上材质。请切到 Unity 窗口等脚本编译完，再交付一次"))
    if bare:
        notes.append(tr("模型在 Unity 里的这些材质没有对应的材质文件，只有 FBX 自带的颜色，没有贴图：{names}。", names="、".join(bare)))
    return {**told, **({"keptAssets": kept} if (kept := [*worn.files.kept, *chosen]) else {}), **({"retiredFiles": worn.files.left} if worn.files.left else {})}


def export_unity(source, project, tmp, ident, folder, external, *, store, title: str, operation: dict, delivered_fbx: Path | None = None, account_code: str | None = None, editor_session=None):
    fields = licence_mark.manifest_fields(account_code=account_code)
    program = None if editor_session else Path(editor_path("unity", store))
    settings = project / "ProjectSettings" / "ProjectVersion.txt"
    states = _character_states(source)
    if not settings.exists():
        if external:
            raise Problem(422, tr("请选择含 ProjectSettings 的 Unity 工程根目录"))
        settings.parent.mkdir(parents=True, exist_ok=True)
        (project/"Packages").mkdir(parents=True, exist_ok=True)
        (project/"Packages"/"manifest.json").write_text('{"dependencies":{}}',encoding="utf-8")
        # Works out light as the app does. Without its version Unity takes the file for an old one and goes back to Gamma.
        settings.with_name("ProjectSettings.asset").write_bytes(unity_files.alone("PlayerSettings", 1, {"serializedVersion": 28, "m_ActiveColorSpace": 1}))
        version = program.parent.parent.name
        if not version[0].isdigit():
            version = run([str(program), "-version"]).strip().splitlines()[-1]
        settings.write_text(f"m_EditorVersion: {version}\n",encoding="utf-8")
    kind, notes = unity_model.written_for(project)
    doc = materials_apart.opened(Path(source)) if kind else None
    character = _unity_character(project, states, [], external=external)
    _install_unity_receiver(project)
    relative = Path("Assets") / "AssetStudioAssets" / folder
    fbx = project / relative / "model.fbx"
    prefab = fbx.with_suffix(".prefab")
    digest_record = fbx.parent / "model.fbx.sha256"
    # A prefab next to our FBX is from an import that was never confirmed. The receiver then only checks it. An older receiver
    # still loaded in a running editor refuses such a job, so it cannot overwrite what the project did with the prefab.
    unconfirmed = prefab.exists()
    if unconfirmed and not fbx.exists():
        raise Problem(409, tr("目标 Prefab 已有其他内容，请核对后重新发布"))
    begun = file_digest(fbx) if fbx.exists() else None
    # Retrying after a failed editor import is allowed only with our known FBX.
    if begun and (not digest_record.is_file() or digest_record.read_text(encoding="ascii") != begun):
        raise Problem(409, tr("FBX 与转换记录不一致"))
    made, names = tmp / "model.fbx", unity_model.names_known(fbx, begun, kind) if begun and doc and delivered_fbx is None else None
    if not begun or doc and names is None:
        names, said = _unity_fbx(source, made, tmp, ident, doc, store=store, operation=operation, delivered=delivered_fbx)
        notes += said
    worn = unity_model.dress(doc, names, project, fbx, title=title, kind=kind, fbx=file_digest(made) if made.exists() else begun) if names else None
    if worn:
        worn.files.write()
        notes += worn.notes
    if made.exists() and file_digest(made) != begun:
        if begun:
            write_file(made, fbx)
        else:
            copy_managed(made, fbx)
    digest_record.write_text(file_digest(fbx), encoding="ascii")
    manifest = project / relative / "asset_manifest.json"
    collider_names = _collect_gltf_collider_names(Path(source))
    manifest_payload: dict = {"schemaVersion": 1, "assetId": ident, "target": "unity", **fields}
    if collider_names:
        manifest_payload["colliders"] = collider_names
    staged_manifest = tmp / "unity_asset_manifest.json"
    staged_manifest.write_text(
        json.dumps(manifest_payload, indent=2),
        encoding="utf-8",
    )
    copy_managed(staged_manifest, manifest)
    payload: dict = {"model":(relative/"model.fbx").as_posix(),
                     "existing" if unconfirmed else "prefab":(relative/"model.prefab").as_posix()}
    if collider_names:
        payload["colliders"] = collider_names
    payload.update(character, **(worn.job if worn else {}))
    info = _unity_import(program, project, tmp, payload, **({"session": editor_session} if editor_session else {}))
    if not prefab.is_file():
        raise Problem(502, tr("Unity 未能载入 Prefab: {error}", error=prefab.name))
    _unity_character_made(states, info)
    told = _unity_told(kind, worn, info, notes)
    return prefab, {**info, **told}, [fbx, fbx.with_suffix(".fbx.meta"), prefab.with_suffix(".prefab.meta"), manifest, *(worn.files.files() if worn else [])]


def _unity_character_made(states: list[dict], info: dict) -> None:
    if states and info.get("playScene") is None:
        raise Problem(502, tr("Unity 里运行的还是旧的接收脚本，没有生成角色的状态机。请切到 Unity 窗口等脚本编译完，再交付一次"))


def _part_paths(doc: dict) -> set[str]:
    """Paths of the named parts in a GLB, as they appear in an engine's hierarchy."""
    nodes = doc.get("nodes") or []
    found: set[str] = set()
    pending = [(i, "") for scene in doc.get("scenes") or [] for i in scene.get("nodes") or []]
    while pending:
        index, above = pending.pop()
        path = above + str(nodes[index].get("name") or "")
        found.add(path)
        pending += [(child, path + "/") for child in nodes[index].get("children") or []]
    return found


def _left_out(before: dict, after: dict) -> list[str]:
    """Parts and animation clips of the old version that the new one does not have."""
    had, has = ({str(clip.get("name") or "") for clip in doc.get("animations") or []} for doc in (before, after))
    return sorted(_part_paths(before) - _part_paths(after)) + sorted(had - has)


def update_unity(source, project, tmp, ident, prefab: Path, external, *, store, title: str, operation: dict, previous: Path, delivered_fbx: Path | None = None, account_code: str | None = None, editor_session=None):
    """Put a model where another version of it was delivered. Only our own files are written; the .meta files and the prefab
    stay, so everything in the project that refers to the model keeps doing so, and so do materials and pictures that the
    project changed or that this version no longer has. A failed import puts the old files back."""
    after, before = _read_glb_json(Path(source)), _read_glb_json(previous)
    fields = licence_mark.manifest_fields(account_code=account_code)
    program = None if editor_session else Path(editor_path("unity", store))
    fbx, manifest = prefab.with_suffix(".fbx"), prefab.with_name("asset_manifest.json")
    fresh, kept = tmp / "fresh", tmp / "kept"
    fresh.mkdir(), kept.mkdir()
    kind, notes = unity_model.written_for(project)
    doc = materials_apart.opened(Path(source)) if kind else None
    names, said = _unity_fbx(source, fresh / fbx.name, tmp, ident, doc, store=store, operation=operation, delivered=delivered_fbx)
    worn = unity_model.dress(doc, names, project, fbx, title=title, kind=kind, fbx=file_digest(fresh / fbx.name)) if names else None
    notes += [*said, *(worn.notes if worn else [])]
    colliders, had = _collect_gltf_collider_names(Path(source)), _collect_gltf_collider_names(previous)
    (fresh / manifest.name).write_text(json.dumps({"schemaVersion": 1, "assetId": ident, "target": "unity", **fields,
                                                   **({"colliders": colliders} if colliders else {})}, indent=2), encoding="utf-8")
    (fresh / "model.fbx.sha256").write_text(file_digest(fresh / fbx.name), encoding="ascii")
    states = _character_states(source)
    character = _unity_character(project, states, _character_states(previous), external=external)
    _install_unity_receiver(project)
    # The digest goes first: whatever interrupts this, the FBX in the project can be told from one the user changed.
    replaced = ("model.fbx.sha256", manifest.name, fbx.name)
    # The project's own, which the receiver may extend for new clips and new materials.
    extended = (*(("states.controller", "character.prefab") if states else ()), *((fbx.name + ".meta",) if states or worn else ()))
    for name in (*replaced, *extended):
        if (fbx.parent / name).is_file():
            shutil.copyfile(fbx.parent / name, kept / name)

    def put(folder: Path, order) -> None:
        for name in order:
            if (folder / name).is_file():
                write_file(folder / name, fbx.parent / name)
            else:  # was not there before either
                (fbx.parent / name).unlink(missing_ok=True)

    path = prefab.relative_to(project).as_posix()
    with worn.files.written() if worn else nullcontext():
        try:
            put(fresh, replaced)
            info = _unity_import(program, project, tmp, {
                "model": path.removesuffix(".prefab") + ".fbx", "update": path,
                "colliders": [name for name in colliders if name not in had],
                **character, **(worn.job if worn else {})}, **({"session": editor_session} if editor_session else {}))
            if not info.get("updatedPrefab"):
                raise Problem(502, tr("Unity 未能载入 Prefab: {error}", error=prefab.name))
            _unity_character_made(states, info)
            told = _unity_told(kind, worn, info, notes)
        except (Exception, Cancelled) as exc:
            try:
                put(kept, [*reversed(replaced), *extended])
            except OSError as undo:
                raise Problem(500, tr("更新没有完成，也没能恢复原来的文件，请检查 {path}：{detail}", path=str(fbx.parent), detail=f"{exc}; {undo}")) from exc
            if isinstance(exc, OSError):
                raise Problem(409, tr("无法写入工程里的文件，原来的版本没有改动：{detail}", detail=exc)) from exc
            raise
    return prefab, {**info, **told, "updated": True, "missingParts": _left_out(before, after)}, [
        fbx, fbx.with_suffix(".fbx.meta"), prefab.with_suffix(".prefab.meta"), manifest, *(worn.files.files() if worn else [])]


def unreal_target(project, store):
    """The .uproject a delivery goes into and the editor that imports it. Both have to be there."""
    descriptor = unreal_descriptor(project)
    if descriptor is None:
        raise Problem(422, tr("{path} 里没有 .uproject 文件，请指定 Unreal 工程所在的文件夹", path=str(project)))
    return descriptor, editor_path("unreal", store)


_UNREAL_BUNDLE = ("model.glb", "model.fbx", "materials.glb", "import_to_ue5.py", unreal_materials.SCRIPT)
_MATERIALS = ("Material", "MaterialInstanceConstant")  # an older version of the app made the first, now it is the second


def unreal_bundle(source, package, tmp, ident, folder, *, store, title: str, account_code: str | None = None):
    fields = licence_mark.manifest_fields(account_code=account_code)
    destination = "/Game/AssetStudioAssets/" + folder
    script = bridge_scripts() / "unreal" / "import_asset.py"
    manifest = package / "asset_manifest.json"
    names = _UNREAL_BUNDLE
    if not package.exists():
        package.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=package.parent) as directory:
            staged = Path(directory) / "bundle"
            staged.mkdir()
            shutil.copyfile(source, staged / "model.glb")
            doc = unreal_materials.laid_out(materials_apart.opened(staged / "model.glb"))
            shape = materials_apart.plain(doc, tmp / "plain.glb", unreal_materials.slots(doc))
            conversion = blender_worker(shape, staged / "model.fbx", tmp / "fbx.json", ident, store=store, verify_fbx=True, materials_apart=True)
            materials = unreal_materials.write(doc, conversion.pop("materialNames"), staged / "materials.glb", title=title,
                                               bones=bool(conversion["armatures"] or conversion["actions"]))
            shutil.copyfile(script, staged / "import_to_ue5.py")
            shutil.copyfile(unreal_materials.script(), staged / unreal_materials.SCRIPT)
            data = {
                "schemaVersion": 1, "assetId": ident, "target": "unreal",
                **fields,
                "destination": destination,
                "coordinates": {"glb": "right-handed, +Y up, +Z forward",
                                "fbx": "right-handed, +Y up, -Z forward",
                                "unreal": "left-handed, +Z up, +X forward"},
                "units": {"glb": "meter", "fbx": "centimeter", "unreal": "centimeter"},
                "files": {name: file_digest(staged / name) for name in names},
                "conversion": conversion, "materials": materials, "notes": materials_apart.differences(doc.gltf, title, "Unreal", unreal_materials.KNOWN),
            }
            (staged / manifest.name).write_text(json.dumps(data, indent=2), encoding="utf-8")
            try:
                staged.rename(package)
            except OSError:
                if not package.is_dir():
                    raise
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        digests = {name: file_digest(package / name) for name in names}
        conversion = data["conversion"]
        if (data["schemaVersion"] != 1 or data["target"] != "unreal" or data["assetId"] != ident
                or data["destination"] != destination
                or data["files"] != digests or digests["model.glb"] != file_digest(source)
                or digests["import_to_ue5.py"] != file_digest(script) or digests[unreal_materials.SCRIPT] != file_digest(unreal_materials.script())
                or not isinstance(data["materials"], list) or not isinstance(conversion["fbx"], dict)
                or not isinstance(conversion["editorVersion"], str)
                or any(type(conversion[k]) is not int or conversion[k] < 0
                       for k in ("objects", "meshes", "armatures", "actions", "materials"))):
            raise ValueError("manifest mismatch")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise Problem(409, tr("UE5 交换包不完整或内容已变更，请核对目标目录")) from exc
    return manifest, data


def verified_unreal_assets(result, manifest, project_root):
    if (not isinstance(result, dict) or result.get("status") != "succeeded"
            or result.get("assetId") != manifest["assetId"] or result.get("sourceFormat") != "fbx"
            or result.get("fbxSha256") != manifest["files"]["model.fbx"]
            or not str(result.get("editorVersion", "")).startswith("5.")):
        raise ValueError(tr("UE5 未确认完成此资产的导入"))
    native_files = []
    classes = set()
    for asset in result["assets"]:
        package_name, _, object_name = asset["path"].rpartition(".")
        if (not package_name.startswith(manifest["destination"] + "/") or not object_name
                or any(part in ("", ".", "..") for part in package_name[1:].split("/"))
                or "\\" in package_name or ":" in package_name or not asset["class"]):
            raise ValueError(tr("无效的 UE5 资源路径"))
        native = project_root / "Content" / (package_name[len("/Game/"):] + ".uasset")
        if not native.is_file() or file_digest(native) != asset["sha256"]:
            raise ValueError(tr("UE5 资源文件校验失败 {name}", name=native.name))
        native_files.append(native)
        classes.add(asset["class"])
        if asset["class"] == "AnimSequence":
            seconds = asset["durationSeconds"]
            if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(tr("UE5 动画片段时长无效"))
    conversion = manifest["conversion"]
    if not classes.intersection({"SkeletalMesh", "StaticMesh"}):
        raise ValueError(tr("UE5 导入结果缺少网格"))
    if conversion["armatures"] and "SkeletalMesh" not in classes:
        raise ValueError(tr("UE5 导入结果缺少骨骼网格"))
    if conversion["actions"] and "AnimSequence" not in classes:
        raise ValueError(tr("UE5 导入结果缺少动画片段"))
    return native_files


def _unreal_run(editor, descriptor: Path, tmp: Path, package: Path, update: dict | None = None, check=lambda result: result):
    """Have the engine import a bundle, or with `update` work on the assets of an earlier one. Returns what `check` makes of its answer."""
    # A fresh response distinguishes a verified import from a stale receipt or an editor that exited early.
    response = tmp / "unreal-result.json"
    response.unlink(missing_ok=True)
    env = {"ASSETSTUDIO_UE_RESPONSE": str(response), "ASSETSTUDIO_UE_FORMAT": "fbx", "ASSETSTUDIO_UE_BUNDLE": str(package)}
    if update is not None:
        spec = tmp / "unreal-update.json"
        spec.write_text(json.dumps(update), encoding="utf-8")
        env["ASSETSTUDIO_UE_UPDATE"] = str(spec)
    try:
        run_in_unreal(editor, descriptor, bridge_scripts() / "unreal" / "import_asset.py", env, run=run,
                      reads=[package / "model.fbx"])
        return check(json.loads(response.read_text(encoding="utf-8")))
    except (Problem, KeyError, TypeError, ValueError, OSError) as exc:
        detail = str(exc)
        if response.is_file():
            try:
                detail = json.loads(response.read_text(encoding="utf-8")).get("error") or detail
            except (ValueError, AttributeError):
                pass
        raise Problem(getattr(exc, "status", 502), tr("UE5 未返回有效导入回执。{detail}", detail=detail)) from exc


def _unreal_journal(package: Path, root: Path) -> Path:
    return root / "Saved" / "AssetStudioAssets" / package.name / "before-update"


def _unreal_put_back(package: Path, root: Path, receipt: Path) -> None:
    """Undo an update that was cut short with the daemon, and remove what the engine had added for it by then."""
    journal = _unreal_journal(package, root)
    record = journal / "journal.json"
    if record.is_file() and receipt.is_file():
        there = json.loads(record.read_text(encoding="utf-8"))
        # The engine writes the receipt last, so this one may be of the update or still of the version before it.
        written = json.loads(receipt.read_text(encoding="utf-8"))
        added = {_unreal_file(root, a["path"]): a["sha256"] for a in written["assets"]}
        for file, digest in added.items():
            if file.relative_to(root).as_posix() not in there and file.is_file() and file_digest(file) == digest:
                file.unlink()
        for copy in written.get("incoming", {}).values():
            _unreal_file(root, copy + ".").unlink(missing_ok=True)
    _put_back(root, journal)


def update_unreal(source, project, tmp, ident, package: Path, *, store, title: str, delivered: dict, account_code: str | None = None):
    """Put a model where another version of it was delivered: same folder, same asset names, so levels and blueprints keep
    their references. Meshes the project changed keep its settings and get the new geometry; changed materials stay."""
    descriptor, editor = unreal_target(project, store)
    root = descriptor.parent
    if _unreal_has_open(descriptor):
        raise Problem(409, tr("Unreal 编辑器正开着这个工程，请先保存并关闭它再更新"))
    manifest, data = unreal_bundle(source, tmp / "bundle", tmp, ident, package.name, store=store, title=title, account_code=account_code)
    journal = _unreal_journal(package, root)
    receipt = root / "Saved" / "AssetStudioAssets" / package.name / "import_receipt.json"
    _unreal_put_back(package, root, receipt)
    conversion = data["conversion"]
    was, now = (("SkeletalMesh" if skinned else "StaticMesh") for skinned in (
        any(a["class"] == "SkeletalMesh" for a in delivered["assets"]), conversion["armatures"] or conversion["actions"]))
    if was != now:
        raise Problem(409, tr("工程里的 {path} 是 {before}，新版本里变成了 {after}，不能原位更新，请作为新资产交付", path=data["destination"], before=was, after=now))
    names = (*_UNREAL_BUNDLE, manifest.name)
    # Everything any version put here, with the digest it had then.
    known = {a["path"]: a for a in [*delivered.get("retiredAssets", []), *delivered["assets"]]}
    files = {path: _unreal_file(root, path) for path in known}
    changed = {path for path, f in files.items() if f.is_file() and file_digest(f) != known[path]["sha256"]}
    content = root / "Content" / "AssetStudioAssets" / package.name
    with _undo_on_failure(root, journal, [*(package / n for n in names), receipt, *files.values()], content):
        package.mkdir(parents=True, exist_ok=True)
        for name in names:
            write_file(tmp / "bundle" / name, package / name)
        aside, renew = {}, []
        for path, f in files.items():
            # What the project did not change is imported afresh. A changed material makes room too and returns afterwards as it
            # was, for what it refers to is not there while the importer runs, and so does a changed static mesh, for its
            # settings. A skeleton and what hangs on it is updated where it is, and so is a texture with settings of the project.
            kind = known[path]["class"]
            if f.is_file() and (kind in (*_MATERIALS, "StaticMesh") or path not in changed
                                and kind not in ("Skeleton", "SkeletalMesh", "PhysicsAsset", "AnimSequence")):
                aside[path] = tmp / f"aside-{len(aside)}"
                shutil.copyfile(f, aside[path])
                if was == "SkeletalMesh" and kind != "Texture2D":
                    renew.append(path)  # the engine removes it, once it has read which slot of the mesh shows it
                else:
                    f.unlink()
        classes = {path: a["class"] for path, a in known.items()}
        meshes = sorted(path for path in changed if classes[path] == "StaticMesh")
        painted = {path.rpartition(".")[2]: path for path in changed if classes[path] == "Texture2D"}
        renewed = unreal_materials.pictures(package / "materials.glb", painted, tmp)
        result = _unreal_run(editor, descriptor, tmp, package, {"assets": classes, "copy": meshes, "renew": renew,
                                                                "pictures": {painted[name]: str(file) for name, file in renewed.items()}},
                             check=lambda result: verified_unreal_assets(result, data, root) and result)
        shutil.copyfile(tmp / "unreal-result.json", tmp / "receipt.json")
        new = {a["path"] for a in result["assets"]}
        shapes = {path for path, kind in classes.items() if kind in ("StaticMesh", "SkeletalMesh")}
        if not shapes & new:
            # Unreal names the meshes after the parts, and what the project uses has the old names.
            raise Problem(409, tr("新版本里没有一个部件与工程里已交付的对应（{parts}），更新不会改变任何引用，请作为新资产交付", parts=", ".join(sorted(p.rpartition(".")[2] for p in shapes))))
        for path in aside.keys() & new:
            now = next(a["class"] for a in result["assets"] if a["path"] == path)
            if now != known[path]["class"] and not {now, known[path]["class"]} <= {*_MATERIALS}:
                raise Problem(409, tr("工程里的 {path} 是 {before}，新版本里变成了 {after}，不能原位更新，请作为新资产交付", path=path, before=known[path]["class"], after=now))
        for path, copy in aside.items():
            if path in changed or path not in new:
                write_file(copy, files[path])
        incoming = result["incoming"]
        if incoming:
            _unreal_run(editor, descriptor, tmp, package, {"assets": classes, "incoming": incoming},
                        check=lambda merged: merged["merged"])
            for copy in incoming.values():
                _unreal_file(root, copy + ".").unlink()
        write_file(tmp / "receipt.json", receipt)
    kept = sorted(path for path in aside if path in changed and path in new and path not in incoming)
    for asset in result["assets"]:
        if asset["class"] in (*_MATERIALS, "Texture2D") and asset["path"] in changed:
            asset.update(known[asset["path"]])  # still one the project changed, also for the next update
    retired = [known[path] for path in sorted(known) if path not in new and files[path].is_file()]
    parts = ("StaticMesh", "SkeletalMesh", "AnimSequence")
    present = {a["path"] for a in delivered["assets"]}
    info = {k: conversion[k] for k in ("objects", "meshes", "armatures", "actions", "materials", "fbx")}
    info.update(mode="ue5_import", manifestPath=str(package / manifest.name), fbxPath=str(package / "model.fbx"),
                glbPath=str(package / "model.glb"), importScript=str(package / "import_to_ue5.py"),
                assets=result["assets"], editorVersion=result["editorVersion"], receiptPath=str(receipt), uproject=str(descriptor),
                materialsFor="unreal", notes=data["notes"],
                updated=True, retiredAssets=retired, keptAssets=[path.rpartition(".")[2] for path in kept],
                retiredFiles=[a["path"].rpartition(".")[2] for a in retired if a["class"] in (*_MATERIALS, "Texture2D") and a["path"] in present],
                missingParts=[a["path"].rpartition(".")[2] for a in retired if a["class"] in parts and a["path"] in present])
    return receipt, info, [*(package / n for n in names), *(_unreal_file(root, a["path"]) for a in result["assets"])]


def _left_behind(package: Path, ident: str, source: Path) -> bool:
    """Whether a bundle is as the app made it, but not as it makes it now. Earlier versions left one there when the import failed, and beside
    the FBX the pictures that Unreal took out of it."""
    now = {"model.glb": source, "import_to_ue5.py": bridge_scripts() / "unreal" / "import_asset.py", unreal_materials.SCRIPT: unreal_materials.script()}
    try:
        made = json.loads((package / "asset_manifest.json").read_text(encoding="utf-8"))
        files = {name: file_digest(package / name) for name in made["files"]}
    except (OSError, ValueError, KeyError, TypeError):
        return False  # somebody has changed it, and `unreal_bundle` says so
    return (made.get("assetId") == ident and files == made["files"] and {file.name for file in package.iterdir()} <= {*files, "asset_manifest.json", "model.fbm"}
            and any(files.get(name) != file_digest(file) for name, file in now.items()))


def export_unreal(source, project, tmp, ident, folder, external, *, store, title: str, account_code: str | None = None):
    """Import into the project the user named; without one the result is a bundle that is imported by hand."""
    root, descriptor, editor = project, None, None
    if external:
        descriptor, editor = unreal_target(project, store)
        root = descriptor.parent
    package = root / "AssetStudioAssets" / folder
    receipt = root / "Saved" / "AssetStudioAssets" / folder / "import_receipt.json"
    if not receipt.exists() and _left_behind(package, ident, Path(source)):
        shutil.rmtree(package)
    begun = package.exists()
    manifest, data = unreal_bundle(source, package, tmp, ident, folder, store=store, title=title, account_code=account_code)
    fbx, glb, script = [package / name for name in ("model.fbx", "model.glb", "import_to_ue5.py")]
    files = [package / name for name in _UNREAL_BUNDLE]
    stats = ("objects", "meshes", "armatures", "actions", "materials", "editorVersion", "fbx")
    info = {k: data["conversion"][k] for k in stats}
    info.update(mode="ue5_bundle", manifestPath=str(manifest), fbxPath=str(fbx),
                glbPath=str(glb), importScript=str(script), materialsFor="unreal", notes=data["notes"])
    if editor is None:
        return manifest, {**info, "detail": tr("没有指定 Unreal 工程，已生成 UE5 交换包")}, files
    _unreal_put_back(package, root, receipt)
    # The materials are on the disk before the model is: what a failure left of them would be in the way of the next attempt.
    # A later version of the app may make a bundle that can be imported.
    try:
        with _undo_on_failure(root, _unreal_journal(package, root), [receipt], root / "Content" / "AssetStudioAssets" / folder):
            result, native_files = _unreal_run(editor, descriptor, tmp, package,
                                               check=lambda result: (result, verified_unreal_assets(result, data, root)))
            copy_managed(tmp / "unreal-result.json", receipt)
    except BaseException:
        if not begun:
            shutil.rmtree(package, ignore_errors=True)
        raise
    info.update(mode="ue5_import", assets=result["assets"], editorVersion=result["editorVersion"],
                receiptPath=str(receipt), uproject=str(descriptor))
    return receipt, info, [manifest, *files, *native_files]


def _resolve_gui_executable(target: Literal["blender", "godot", "unity", "unreal"], store) -> str:
    """Resolve the interactive GUI executable for the target game/3D engine."""
    exe = editor_path(target, store)
    p = Path(exe)
    if target == "blender" and os.name == "nt":
        # Prefer blender-launcher.exe next to blender.exe so Windows GUI opens cleanly without a console window
        launcher = p.with_name("blender-launcher.exe")
        if launcher.is_file():
            return str(launcher)
    elif target == "unreal":
        # Prefer interactive UnrealEditor.exe over UnrealEditor-Cmd.exe for GUI launch
        if "cmd" in p.stem.lower():
            gui_name = p.name.replace("-Cmd", "").replace("-cmd", "")
            gui_cand = p.with_name(gui_name)
            if gui_cand.is_file():
                return str(gui_cand)
    elif target == "godot":
        # Prefer Godot GUI binary over *_console.exe when opening the desktop editor
        if p.stem.lower().endswith("_console"):
            gui_name = p.name.replace("_console", "").replace("_CONSOLE", "")
            gui_cand = p.with_name(gui_name)
            if gui_cand.is_file():
                return str(gui_cand)
    return exe


def launch_editor_gui(
    target: Literal["blender", "godot", "unity", "unreal"],
    *,
    exported_path: Path,
    project_path: Path,
    store,
) -> dict:
    """Launch the corresponding desktop engine GUI visibly so the user immediately sees the exported asset."""
    exe = _resolve_gui_executable(target, store=store)
    args: list[str]
    if target == "blender":
        args = [str(exported_path)]
    elif target == "godot":
        proj_dir = project_path if project_path.is_dir() else project_path.parent
        args = ["--editor", "--path", str(proj_dir)]
    elif target == "unity":
        proj_dir = project_path if project_path.is_dir() else project_path.parent
        args = ["-projectPath", str(proj_dir)]
    else:
        # Unreal Engine: open the .uproject if present, otherwise launch UnrealEditor
        uproj = project_path if (project_path.is_file() and project_path.suffix.lower() == ".uproject") else None
        if uproj is None and project_path.is_dir():
            found = sorted(project_path.glob("*.uproject"))
            uproj = found[0] if found else None
        args = [str(uproj)] if uproj is not None else []

    cmd = [exe, *args]
    workdir = str(project_path if project_path.is_dir() else project_path.parent)

    if os.name == "nt":
        # core_daemon itself is launched with windowsHide=true (SW_HIDE).
        # Using DETACHED_PROCESS or inheriting STARTUPINFO hides the engine's GUI window (MainWindowHandle=0)!
        # Use native Win32 ShellExecuteW(..., SW_SHOWNORMAL=1) so Windows Explorer brings the GUI to foreground.
        try:
            import ctypes

            params = subprocess.list2cmdline(args)
            SW_SHOWNORMAL = 1
            ret = ctypes.windll.shell32.ShellExecuteW(None, "open", exe, params, workdir, SW_SHOWNORMAL)
            if int(ret) > 32:
                return {"launched": True, "pid": 0, "engineExecutable": exe, "command": cmd}
        except Exception:
            pass

        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 1  # SW_SHOWNORMAL
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            startupinfo=si,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            close_fds=True,
        )
        return {"launched": True, "pid": proc.pid, "engineExecutable": exe, "command": cmd}

    proc = subprocess.Popen(
        cmd,
        cwd=workdir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return {"launched": True, "pid": proc.pid, "engineExecutable": exe, "command": cmd}


# Targets whose receiver can put a new version of a model in the place of a delivered one.
UPDATABLE = ("godot", "unity", "unreal")


def _receipts(db, store: Store, project: Path, target: str) -> dict[str, tuple[str, dict]]:
    """What was delivered into a project: asset id -> (row key, receipt)."""
    folders = [str(project)]
    if project.is_relative_to(store.root):
        # The library was moved: its own export projects moved along, the rows still name the old place.
        folders += [str(Path(root) / project.relative_to(store.root)) for root in store.previous_roots]
    found: dict[str, tuple[str, dict]] = {}
    rows = db.execute("SELECT asset_id,receipt FROM publications WHERE receipt IS NOT NULL").fetchall()
    for folder in folders:
        for row in rows:
            # Rows from before projects had their own are keyed by the bare asset id and belong to none.
            if not row["asset_id"].startswith("["):
                continue
            where, engine, *asset = json.loads(row["asset_id"])
            if where == folder and engine == target and asset:
                found.setdefault(asset[0], (row["asset_id"], json.loads(row["receipt"])))
    return found


def _can_update(target: str, receipt: dict) -> bool:
    """A UE5 bundle nobody imported has no assets in the project."""
    return target in UPDATABLE and (target != "unreal" or receipt.get("mode") == "ue5_import")


def _receipt_file(store: Store, receipt: dict, name: str) -> Path:
    return next(f for f in map(store.resolve, receipt["files"]) if f.name == name)


def _delivery_place(store: Store, target: str, receipt: dict) -> Path:
    """What stands for a delivered model in the project: the scene, the prefab, or the folder of an Unreal bundle."""
    return _receipt_file(store, receipt, "asset_manifest.json").parent if target == "unreal" else store.resolve(receipt["path"])


def _still_there(store: Store, target: str, receipt: dict) -> bool:
    if target == "unreal":  # the bundle and the receipt under Saved are ours; what the project uses is under Content
        return any(f.is_file() for f in map(store.resolve, receipt["files"]) if f.suffix == ".uasset")
    return _delivery_place(store, target, receipt).is_file()


def deliveries(store: Store, ident: str, target: str, project_path=None) -> dict:
    """Whether this model is in the project, and the other versions of it there whose place it could take.

    `direct` marks one this model was made from, or that was made from it, and that is the same kind of asset.
    """
    category = store.asset(ident)["category"]
    if target not in UPDATABLE:
        raise Problem(422, tr("{target} 还不支持原位更新，请作为新资产交付", target=target))
    _, project = _delivery_project(store, target, project_path)
    line, family = store.versions(ident)
    with closing(store.connect()) as db:
        receipts = _receipts(db, store, project, target)
    others = []
    for asset, (_, receipt) in receipts.items():
        # A model the user removed from the project has no place to take.
        if asset not in family or not _can_update(target, receipt) or not _still_there(store, target, receipt):
            continue
        other = store.asset(asset)
        others.append({"assetId": asset, "name": other["name"], "path": str(store.resolve(receipt["path"])),
                       "direct": asset in line and other["category"] == category})
    return {"delivered": ident in receipts, "updatable": others}


def _unchanged_files(store: Store, receipt: dict) -> dict[str, str]:
    """Digests of a delivery's files, or a 409 when one was changed or removed."""
    found = {}
    for path, digest in receipt["files"].items():
        f = store.resolve(path)
        if not f.is_file() or file_digest(f) != digest:
            raise Problem(409, tr("目标工程内的受管资源已变更或移除，请先核对工程"))
        found[str(f)] = digest
    return found


def _delivered_model(store: Store, target: str, receipt: dict) -> tuple[Path, bool]:
    """The place of a delivery that can be updated, and whether the model there is still the one in the receipt.

    What the engine made of the model is the project's to change; the model file is ours, and an edited one is not overwritten."""
    place = _delivery_place(store, target, receipt)
    changed = Problem(409, tr("目标工程内的受管资源已变更或移除，请先核对工程"))
    if target == "unreal":
        root = place.parent.parent
        if _unreal_journal(place, root).exists():
            return place, False
        ours = [_receipt_file(store, receipt, name) for name in ("model.fbx", "model.glb")]
        assets = [_unreal_file(root, a["path"]) for a in receipt["assets"]]
    else:
        if not place.is_file():
            raise changed
        if target == "godot" and _godot_journal(place, store.resolve(receipt["projectPath"])).exists():
            return place, False
        ours = [place.with_suffix(".fbx" if target == "unity" else ".glb")]
        assets = [f for f in map(store.resolve, receipt["files"]) if f.parent == place.parent / unity_model.FOLDER or f.name in godot_materials.FILES]
        if not ours[0].is_file():
            raise changed
    recorded = {store.resolve(path): digest for path, digest in receipt["files"].items()}
    complete = all(f.is_file() for f in (*ours, *assets))
    for model in ours:
        if not model.is_file() or file_digest(model) == recorded.get(model):
            continue
        # An update of Unity that was cut short left its FBX, with the digest next to it, and no receipt.
        record = model.with_name(model.name + ".sha256")
        if target != "unity" or not record.is_file() or record.read_text(encoding="ascii") != file_digest(model):
            raise changed
        complete = False
    return place, complete


def _up_to_date(store: Store, receipt: dict, target: str, project: Path) -> bool:
    """False where an earlier version of the app sent the model without its materials, or the project has another render pipeline now."""
    if target == "godot":  # what its importer lays out rightly needs nothing more
        return "materialsFor" in receipt or not godot_materials.apart(_read_glb_json(_delivery_place(store, target, receipt).with_name("model.glb")))
    if target == "blender":
        return True
    # A receipt that does not say it is from before there were materials, also where none can be written: nobody was told of that.
    return "materialsFor" in receipt and receipt["materialsFor"] == (unity_model.written_for(project)[0] if target == "unity" else "unreal")


def _check_tools(store: Store, ident: str, target: str, project: Path, folder: Path, *,
                 named: bool, replaces: str | None, live_editor: bool = False) -> None:
    """What a delivery runs is installed. Looked at before anything is made for it."""
    if target == "unreal" and named:
        unreal_target(project, store)
    if replaces is None:
        with closing(store.connect()) as db:
            _, receipt = _receipts(db, store, folder, target).get(ident, ("", None))
        # In the project as it was left, and then nothing has to run. What holds paid content is delivered again when
        # another account exports it, which is known only once the cloud has answered.
        if (receipt and licence_mark.marked(receipt) == licence_mark.manifest_fields()
                and all(store.resolve(path).is_file() for path in receipt["files"])
                and _up_to_date(store, receipt, target, project)):
            return
    if target in ("godot", "unity") and not live_editor:
        editor_path(target, store)
    if target == "unreal" or target != "godot" and _delivered_file_for_target(store.operation(ident), target, store) is None:
        editor_path("blender", store)


def publish(
    store: Store,
    ident: str,
    target: Literal["blender", "godot", "unity", "unreal"],
    project_path=None,
    *,
    open_engine: bool = False,
    replaces: str | None = None,
    editor_session: str | None = None,
):
    """Deliver a model into an engine project.

    `replaces` is another version of it that was delivered into the same project: the model then takes its place there, and
    everything in the project that refers to it keeps working. Without it the model is added next to what is there.
    """
    if target not in ("blender","godot","unity","unreal"):
        raise Problem(422, tr("目标编辑器无效"))
    if editor_session is not None:
        if target != "unity" or not project_path:
            raise _unity_changed()
        _unity_pid(Path(project_path).resolve(), editor_session)
        open_engine = False
    if replaces is not None and target not in UPDATABLE:
        raise Problem(422, tr("{target} 还不支持原位更新，请作为新资产交付", target=target))
    # Strict pre-flight: when launching engine is requested, require target engine to be installed/configured!
    if open_engine:
        try:
            _resolve_gui_executable(target, store=store)
        except Problem as exc:
            engine_names = {
                "blender": "Blender",
                "godot": "Godot Engine",
                "unity": "Unity Editor",
                "unreal": "Unreal Engine 5",
            }
            raise Problem(
                412,
                tr("未检测到本机安装的 {engine}，无法直接导出并启动该引擎。请先安装或点击右上角「运行环境」指定 {engine} 路径。", engine=engine_names[target]),
                code="EDITOR_NOT_FOUND",
            ) from exc
    project, lock_project = _delivery_project(store, target, project_path)
    model = store.asset(ident)
    _check_tools(store, ident, target, project, lock_project, named=bool(project_path), replaces=replaces,
                 live_editor=bool(editor_session))
    from .presets import paid_export

    export_auth = paid_export.authorize_export(
        store,
        target=f"publish_{target}",
        asset_ids=[ident],
    )
    account_code = export_auth.account_code
    licence_fields = export_auth.manifest_fields()
    licence_line = export_auth.report_line()
    store.check_asset_access(ident)
    # A second Unity cannot open the project; the running one shows the change by itself.
    editor_has_it = target == "unity" and _unity_has_open(project)
    key = json.dumps([str(lock_project),target,ident])
    with alone(store, lock_project):
        if editor_session:
            _unity_pid(project, editor_session)
        with store.write() as db:
            receipts = _receipts(db, store, lock_project, target)
            prior = receipts.get(ident)
            # Where this model stands in the project, or will: a delivery that is made again keeps its name.
            if prior:
                where = _delivery_place(store, target, prior[1])
                folder = where.stem if target == "blender" else where.name if target == "unreal" else where.parent.name
            else:
                folder = _folder_for(store, target, lock_project, ident)
            # (row key, where it stands in the project, the asset delivered there) of the place this delivery takes over.
            place: tuple[str, Path, str] | None = None
            if replaces is not None and replaces != ident:
                if prior:
                    raise Problem(409, tr("这个版本已经在工程里：{path}", path=str(store.resolve(prior[1]["path"]))))
                if replaces not in receipts:
                    raise Problem(404, tr("工程里没有要更新的模型 {id} 的交付记录", id=replaces))
                row_key, receipt = receipts[replaces]
                if not _can_update(target, receipt):
                    raise Problem(422, tr("这份 UE5 交换包还没导入工程，不能原位更新，请作为新资产交付"))
                place = (row_key, _delivered_model(store, target, receipt)[0], replaces)
            elif not prior:
                taken = next((r for _, r in receipts.values() if target != "blender" and store.resolve(r["path"]).parent.name == folder), None)
                if taken:
                    raise Problem(409, tr("工程里这个模型的位置现在是它的另一个版本 {name}，请选择更新那个版本", name=store.asset(taken["assetId"])["name"]))
            if prior:
                row_key, receipt = prior
                as_it_would_be = licence_mark.marked(receipt) == licence_fields and _up_to_date(store, receipt, target, project)
                if _can_update(target, receipt):
                    where, complete = _delivered_model(store, target, receipt)
                    if not complete or replaces == ident or not as_it_would_be:
                        place = (row_key, where, ident)
                    resolved_files = {str(f): file_digest(f) for f in map(store.resolve, receipt["files"]) if f.is_file()}
                else:
                    resolved_files = _unchanged_files(store, receipt)
                if (place is None and as_it_would_be
                        and not (receipt.get("mode") == "ue5_bundle" and project_path)):
                    reused_out = {
                        # What an earlier delivery changed is not what this one did.
                        **{k: v for k, v in receipt.items() if k not in ("updated", "replaced", "missingParts", "keptAssets", "retiredFiles", "unplacedClips")},
                        "path": str(store.resolve(receipt["path"])),
                        "projectPath": str(store.resolve(receipt["projectPath"])),
                        **({"uproject": str(store.resolve(receipt["uproject"]))} if receipt.get("uproject") else {}),
                        "files": resolved_files,
                        "reused": True,
                    }
                    if open_engine and not editor_has_it:
                        launch_info = launch_editor_gui(
                            target,
                            exported_path=Path(reused_out["path"]),
                            project_path=Path(reused_out.get("uproject") or reused_out["projectPath"]),
                            store=store,
                        )
                        reused_out.update(engineLaunched=True, enginePid=launch_info["pid"], engineExecutable=launch_info["engineExecutable"])
                    return reused_out
                if place is None and not as_it_would_be:
                    # The mark of an earlier version of the app or of another account, and the prior files are unmodified: they
                    # are replaced.
                    for path in resolved_files:
                        Path(path).unlink(missing_ok=True)
                    if target == "unreal":
                        pkg = lock_project / "AssetStudioAssets" / folder
                        if pkg.is_dir():
                            shutil.rmtree(pkg, ignore_errors=True)
        # Unity's licensing client outlives the editor and keeps unity.log open, so Windows may refuse to delete it.
        with tempfile.TemporaryDirectory(dir=store.stage, ignore_cleanup_errors=True) as directory:
            tmp = Path(directory)
            stamped_source = tmp / "model_stamped.glb"
            stamped_source.write_bytes(export_auth.stamp_glb_bytes(store.read_asset_bytes(ident, purpose="internal"), asset_id=ident))
            operation, title = store.operation(ident), model["name"].strip().removesuffix(".glb")
            delivered = _delivered_file_for_target(operation, target, store=store)
            if delivered is not None and delivered.suffix.lower() == ".glb":
                stamped_delivered = tmp / "delivered_stamped.glb"
                stamped_delivered.write_bytes(export_auth.stamp_glb_bytes(delivered.read_bytes(), asset_id=ident))
                delivered = stamped_delivered
            if target == "blender":
                path, info, deps = export_blender(stamped_source, project, tmp, ident, folder, store=store, delivered_blend=delivered)
            elif place is not None:
                marks = {"store": store, "account_code": account_code}
                if target == "godot":
                    path, info, deps = update_godot(delivered or stamped_source, project, tmp, ident, place[1], title=title, delivered=receipts[place[2]][1], operation=operation, **marks)
                elif target == "unreal":
                    path, info, deps = update_unreal(stamped_source, project, tmp, ident, place[1], title=title, delivered=receipts[place[2]][1], **marks)
                else:
                    previous = tmp / "previous.glb"
                    previous.write_bytes(store.read_asset_bytes(place[2], purpose="internal"))
                    path, info, deps = update_unity(stamped_source, project, tmp, ident, place[1], bool(project_path), title=title, operation=operation, previous=previous, delivered_fbx=delivered, editor_session=editor_session, **marks)
                if place[2] != ident:
                    info["replaced"] = place[2]
            elif target == "godot":
                path, info, deps = export_godot(delivered or stamped_source, project, tmp, ident, folder, bool(project_path), store=store, title=title, operation=operation, account_code=account_code)
            elif target == "unity":
                path, info, deps = export_unity(stamped_source, project, tmp, ident, folder, bool(project_path), store=store, title=title, operation=operation, delivered_fbx=delivered, account_code=account_code, editor_session=editor_session)
            else:
                path, info, deps = export_unreal(stamped_source, project, tmp, ident, folder, bool(project_path), store=store, title=title, account_code=account_code)
            receipt = {"assetId":ident,"status":"succeeded","target":target,**licence_fields,"licenceNotice":licence_line,
                       "path":str(path),"projectPath":str(project),"sha256":model["sha256"],"reused":False,
                       "files":{str(f):file_digest(f) for f in [path,*deps]},**info}
            if target == "unreal" and _character_states(stamped_source):
                receipt["withoutStateMachine"] = True
        with store.write() as db:
            if place is not None:
                db.execute("DELETE FROM publications WHERE asset_id=?", (place[0],))
            db.execute("INSERT OR REPLACE INTO publications VALUES(?,NULL,?,?)",(key,time.time(),json.dumps(receipt)))
        if open_engine and not editor_has_it:
            launch_info = launch_editor_gui(
                target,
                exported_path=Path(receipt["path"]),
                project_path=Path(receipt.get("uproject") or receipt["projectPath"]),
                store=store,
            )
            receipt = {
                **receipt,
                "engineLaunched": True,
                "enginePid": launch_info["pid"],
                "engineExecutable": launch_info["engineExecutable"],
            }
        return receipt
