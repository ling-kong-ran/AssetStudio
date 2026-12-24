from contextlib import closing, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from typing import Literal
import uuid

from . import blender, commercial, motion_doc
from .i18n import tr
from .store import Problem, Store, file_digest


def bridge_scripts():
    frozen_root = getattr(sys, "_MEIPASS", None)
    base = Path(frozen_root) if frozen_root else Path(__file__).resolve().parents[1]
    if frozen_root:
        # The packaged core's --self-test resolves this directory before probing its bridges.
        for relative in ("unreal/import_asset.py", "blender_deliver.py", "blender_refine.py"):
            if not (base / "bridges" / relative).is_file():
                raise Problem(503, tr("缺少打包的桥接脚本：{relative}", relative=relative))
    return Path(os.environ.get("ASSET_STUDIO_BRIDGES") or base / "bridges")


def editor_path(kind, store):
    """Needs the store: the editor a person chose is saved in its library."""
    from .editors import resolve_editor_path
    return resolve_editor_path(kind, store=store)


def run(args, *, env=None, timeout=180):
    try:
        # A crash reporter can inherit stdout and outlive the editor on Windows.
        # A file lets the editor exit or time out independently of its descendants.
        with tempfile.TemporaryFile() as log:
            proc = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  env=env, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            log.seek(0)
            output = log.read().decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        raise Problem(504, tr("编辑器处理超过 {timeout} 秒", timeout=timeout)) from exc
    except OSError as exc:
        raise Problem(503, tr("编辑器启动失败: {exc}", exc=exc)) from exc
    if proc.returncode:
        raise Problem(502, tr("编辑器返回 {returncode}: {value}", returncode=proc.returncode, value=output[-1600:]))
    return output


def blender_worker(source, output, report, ident, *, store, verify_fbx=False):
    try:
        blender.run(bridge_scripts()/"blender"/"import_glb.py",
                    [source, output, report, ident, *(["--verify-fbx"] if verify_fbx else [])],
                    cwd=report.parent, what=tr("Blender 资产转换"), writes=[output, report], timeout=180, store=store)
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


def _folder_name(name: str, ident: str) -> str:
    """Name of the place a model gets in a project: readable for the user, and unique by the start of its digest.

    Nothing is read back from it; the manifest inside and the receipt say which model it is."""
    text = unicodedata.normalize("NFC", name.strip().removesuffix(".glb"))
    words = "_".join("".join(c if c.isalnum() else " " for c in text).split())[:40].strip("_")
    return "_".join(filter(None, (words, ident.removeprefix("glb-")[:8])))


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
            if chunk_type != b"JSON" or chunk_len <= 0 or chunk_len > 32 * 1024 * 1024:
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
    clip_names: list[str] = []
    clips: dict[str, dict[str, bool]] = {}

    for idx, anim in enumerate(anims):
        if not isinstance(anim, dict):
            continue
        name = str(anim.get("name") or f"animation_{idx}")
        clip_names.append(name)
        extras = anim.get("extras") if isinstance(anim.get("extras"), dict) else {}
        if isinstance(extras.get("loop"), bool):
            clips[name] = {"loop": extras["loop"]}

    if operation is not None:
        raw_clip_loops = operation.get("clipLoops")
        if isinstance(raw_clip_loops, dict):
            for k, v in raw_clip_loops.items():
                if isinstance(v, bool):
                    clips[str(k)] = {"loop": v}
        else:
            explicit_loop = motion_doc.recorded_loop(operation)
            if explicit_loop is not None:
                for cname in clip_names:
                    clips.setdefault(cname, {"loop": explicit_loop})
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


def _replace_file(source: Path, destination: Path) -> None:
    staged = destination.with_name("." + uuid.uuid4().hex + ".tmp")
    try:
        shutil.copyfile(source, staged)
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def _put_back(root: Path, journal: Path) -> None:
    """Undo a replacement from the copies made before it, also one that was cut short with the daemon."""
    record = journal / "journal.json"
    if record.is_file():
        for index, (name, was_there) in enumerate(json.loads(record.read_text(encoding="utf-8")).items()):
            if was_there:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                _replace_file(journal / str(index), root / name)
            else:
                (root / name).unlink(missing_ok=True)
        record.unlink()
    shutil.rmtree(journal, ignore_errors=True)


@contextmanager
def _undo_on_failure(root: Path, journal: Path, files, folder: Path):
    """Whatever the body does to these files of the project, they are as before when it fails, and files it added to the
    folder of the model are gone. Call `_put_back` first, for a replacement that was cut short."""
    journal.mkdir(parents=True)
    record = {}
    for index, file in enumerate(files):
        record[file.relative_to(root).as_posix()] = file.is_file()
        if file.is_file():
            shutil.copyfile(file, journal / str(index))
    staged = journal / "journal.tmp"
    staged.write_text(json.dumps(record), encoding="utf-8")
    before = {f for f in folder.rglob("*") if f.is_file()}
    os.replace(staged, journal / "journal.json")  # the copies are complete once this name exists
    try:
        yield
    except BaseException as exc:
        try:
            for f in folder.rglob("*"):
                if f.is_file() and f not in before:
                    f.unlink()
            _put_back(root, journal)
        except OSError as undo:
            raise Problem(500, tr("更新没有完成，也没能恢复原来的模型文件，请检查 {path}：{detail}", path=str(journal), detail=f"{exc}; {undo}")) from exc
        if isinstance(exc, OSError):
            raise Problem(409, tr("无法写入工程里的模型文件，原来的版本没有改动：{detail}", detail=exc)) from exc
        raise
    (journal / "journal.json").unlink()
    shutil.rmtree(journal, ignore_errors=True)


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


def export_godot(source, project, tmp, ident, folder, external, *, store, operation: dict | None = None, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    from .presets.licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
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
    copy_managed(source, model)
    copy_managed(_godot_manifest(Path(source), operation, ident, fields, tmp), manifest)
    base = [program, "--headless", "--path", str(project)]
    run([*base, "--editor", "--import"])
    report = tmp / "godot.json"
    # Stage the scene within the same resource directory so relative dependencies stay valid.
    candidate = package / ("build-" + uuid.uuid4().hex + ".tscn")
    try:
        run([*base, "--script", str(bridge_scripts()/"godot"/"import_model.gd"), "--",
             "res://" + model.relative_to(project).as_posix(), "res://" + candidate.relative_to(project).as_posix(),
             str(report), ident])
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
        return scene, info, [model, manifest, *_godot_textures(package)]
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


def update_godot(source, project, tmp, ident, scene: Path, *, store, delivered: dict, operation: dict | None = None, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    """Put a model where another version of it was delivered. The GLB and our manifest are replaced; the import settings and
    the wrapper scene stay the project's, except for the clips the scene holds as plain copies of the old GLB's. Textures
    that were painted over stay too; Godot would unpack the new ones over them."""
    from .presets.licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
    program = editor_path("godot", store)
    model, manifest = scene.with_name("model.glb"), scene.with_name("asset_manifest.json")
    candidate = scene.with_name("build-" + uuid.uuid4().hex + ".tscn")
    state, report = tmp / "godot-before.json", tmp / "godot.json"
    base = [program, "--headless", "--path", str(project)]
    package = scene.parent

    def script(phase: str, *more: str) -> None:
        run([*base, "--script", str(bridge_scripts()/"godot"/"update_model.gd"), "--", phase,
             *("res://" + f.relative_to(project).as_posix() for f in (model, scene)), str(state), *more])

    journal = _godot_journal(scene, project)
    _put_back(project, journal)
    try:
        with _undo_on_failure(project, journal, [f for f in package.iterdir() if f.is_file()], package):
            before, had = _read_glb_json(model), _character_states(model)
            run([*base, "--editor", "--import"])  # the clips to compare with are those of the GLB there now
            script("before")
            # The new version's own are there already when an update was cut short after Godot had unpacked them.
            known = {*delivered["files"].values(), *_embedded_images(model), *_embedded_images(Path(source))}
            painted = {f: tmp / f"painted-{i}" for i, f in enumerate(_godot_textures(package)) if file_digest(f) not in known}
            for f, copy in painted.items():
                shutil.copyfile(f, copy)
            _replace_file(Path(source), model)
            _replace_file(_godot_manifest(Path(source), operation, ident, fields, tmp), manifest)
            run([*base, "--editor", "--import"])
            lost = [f for f, copy in painted.items() if file_digest(f) != file_digest(copy)]
            for f in lost:
                _replace_file(painted[f], f)
            if lost:
                run([*base, "--editor", "--import"])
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
                _replace_file(staged, scene)
            character = _godot_character(base, project, package, tmp, _character_states(source), had)
    finally:
        candidate.unlink(missing_ok=True)
    info = json.loads(report.read_text(encoding="utf-8"))
    info["keptAssets"] += [f.name for f in painted]
    return scene, {**info, **character, "updated": True, "missingParts": _left_out(before, _read_glb_json(model))}, [
        model, manifest, *(f for f in _godot_textures(package) if f not in painted)]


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
    legacy_hashes = {"9b3cd418e05ca64e7b657697b493a619b31a860d9028d681526f5de275395df4",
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
                     "8784e372238f6794026b21da9837f443e13db513f37829182981eadd27b180b1"}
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

def _unity_import(program: Path, project: Path, tmp: Path, payload: dict) -> dict:
    """Hand the job to the editor that has the project open, or start one for it. Returns what the receiver reports."""
    queue = project / "Library" / "AssetStudioBridge"
    queue.mkdir(exist_ok=True, parents=True)
    job = queue / (uuid.uuid4().hex + ".job")
    staging_job = job.with_suffix(".tmp")
    staging_job.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(staging_job, job)
    receipt = job.with_name(job.name + ".result")
    try:
        if not _unity_has_open(project):
            log = tmp / "unity.log"
            try:
                run([str(program), "-batchmode", "-nographics", "-quit", "-projectPath", str(project),
                     "-executeMethod", "AssetStudio.AssetBridge.ImportFromQueue", "-logFile", str(log)],
                    env={**os.environ,"ASSETSTUDIO_UNITY_JOB":str(job)}, timeout=360)
            except Problem as exc:
                detail = log.read_text(encoding="utf-8", errors="replace")[-1800:] if log.exists() else ""
                raise Problem(exc.status, f"{exc} {detail}") from exc
        deadline = time.monotonic()+40
        while not receipt.exists() and time.monotonic()<deadline:
            time.sleep(.15)
        if not receipt.exists():
            raise Problem(504, tr("Unity 尚未确认导入。请检查编辑器的脚本编译状态"))
        info = json.loads(receipt.read_text(encoding="utf-8-sig"))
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


def export_unity(source, project, tmp, ident, folder, external, *, store, delivered_fbx: Path | None = None, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    from .presets.licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
    program = Path(editor_path("unity", store))
    settings = project / "ProjectSettings" / "ProjectVersion.txt"
    states = _character_states(source)
    if not settings.exists():
        if external:
            raise Problem(422, tr("请选择含 ProjectSettings 的 Unity 工程根目录"))
        settings.parent.mkdir(parents=True, exist_ok=True)
        (project/"Packages").mkdir(parents=True, exist_ok=True)
        (project/"Packages"/"manifest.json").write_text('{"dependencies":{}}',encoding="utf-8")
        version = program.parent.parent.name
        if not version[0].isdigit():
            version = run([str(program), "-version"], timeout=30).strip().splitlines()[-1]
        settings.write_text(f"m_EditorVersion: {version}\n",encoding="utf-8")
    character = _unity_character(project, states, [], external=external)
    _install_unity_receiver(project)
    relative = Path("Assets") / "AssetStudioAssets" / folder
    fbx = project / relative / "model.fbx"
    prefab = fbx.with_suffix(".prefab")
    # A prefab next to our FBX is from an import that was never confirmed. The receiver then only checks it. An older receiver
    # still loaded in a running editor refuses such a job, so it cannot overwrite what the project did with the prefab.
    unconfirmed = prefab.exists()
    if unconfirmed and not fbx.exists():
        raise Problem(409, tr("目标 Prefab 已有其他内容，请核对后重新发布"))
    if not fbx.exists():
        if delivered_fbx is not None and delivered_fbx.is_file():
            copy_managed(delivered_fbx, fbx)
        else:
            blender_worker(source, tmp/"model.fbx", tmp/"fbx.json", ident, store=store)
            copy_managed(tmp/"model.fbx", fbx)
    else:
        # Retrying after a failed editor import is allowed only with our known FBX.
        digest_record = fbx.parent / "model.fbx.sha256"
        if not digest_record.is_file() or digest_record.read_text(encoding="ascii") != file_digest(fbx):
            raise Problem(409, tr("FBX 与转换记录不一致"))
    digest_record = fbx.parent / "model.fbx.sha256"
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
    payload.update(character)
    info = _unity_import(program, project, tmp, payload)
    if not prefab.is_file():
        raise Problem(502, tr("Unity 未能载入 Prefab: {error}", error=prefab.name))
    _unity_character_made(states, info)
    return prefab, info, [fbx, fbx.with_suffix(".fbx.meta"), prefab.with_suffix(".prefab.meta"), manifest]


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


def update_unity(source, project, tmp, ident, prefab: Path, external, *, store, previous: Path, delivered_fbx: Path | None = None, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    """Put a model where another version of it was delivered. Only our own files are written; the .meta files and the prefab
    stay, so everything in the project that refers to the model keeps doing so. A failed import puts the old files back."""
    from .presets.licence_mark import manifest_fields

    after, before = _read_glb_json(Path(source)), _read_glb_json(previous)
    fields = manifest_fields(licence, licence_until, account_code=account_code)
    program = Path(editor_path("unity", store))
    fbx, manifest = prefab.with_suffix(".fbx"), prefab.with_name("asset_manifest.json")
    fresh, kept = tmp / "fresh", tmp / "kept"
    fresh.mkdir(), kept.mkdir()
    if delivered_fbx is not None:
        shutil.copyfile(delivered_fbx, fresh / fbx.name)
    else:
        blender_worker(source, fresh / fbx.name, tmp / "fbx.json", ident, store=store)
    colliders, had = _collect_gltf_collider_names(Path(source)), _collect_gltf_collider_names(previous)
    (fresh / manifest.name).write_text(json.dumps({"schemaVersion": 1, "assetId": ident, "target": "unity", **fields,
                                                   **({"colliders": colliders} if colliders else {})}, indent=2), encoding="utf-8")
    (fresh / "model.fbx.sha256").write_text(file_digest(fresh / fbx.name), encoding="ascii")
    states = _character_states(source)
    character = _unity_character(project, states, _character_states(previous), external=external)
    _install_unity_receiver(project)
    # The digest goes first: whatever interrupts this, the FBX in the project can be told from one the user changed.
    names = ("model.fbx.sha256", manifest.name, fbx.name)
    # The project's own, which the receiver may extend for new clips.
    extended = ("states.controller", "character.prefab", fbx.name + ".meta") if states else ()
    for name in (*names, *extended):
        if (fbx.parent / name).is_file():
            shutil.copyfile(fbx.parent / name, kept / name)

    def put(folder: Path, order) -> None:
        for name in order:
            if not (folder / name).is_file():  # was not there before either
                (fbx.parent / name).unlink(missing_ok=True)
                continue
            staged = fbx.parent / ("." + uuid.uuid4().hex + ".tmp")
            try:
                shutil.copyfile(folder / name, staged)
                os.replace(staged, fbx.parent / name)
            finally:
                staged.unlink(missing_ok=True)

    path = prefab.relative_to(project).as_posix()
    try:
        put(fresh, names)
        info = _unity_import(program, project, tmp, {
            "model": path.removesuffix(".prefab") + ".fbx", "update": path,
            "colliders": [name for name in colliders if name not in had],
            **character})
        if not info.get("updatedPrefab"):
            raise Problem(502, tr("Unity 未能载入 Prefab: {error}", error=prefab.name))
        _unity_character_made(states, info)
    except (Problem, OSError) as exc:
        try:
            put(kept, [*reversed(names), *extended])
        except OSError as undo:
            raise Problem(500, tr("更新没有完成，也没能恢复原来的模型文件，请检查 {path}：{detail}", path=str(fbx.parent), detail=f"{exc}; {undo}")) from exc
        if isinstance(exc, OSError):
            raise Problem(409, tr("无法写入工程里的模型文件，原来的版本没有改动：{detail}", detail=exc)) from exc
        raise
    return prefab, {**info, "updated": True, "missingParts": _left_out(before, after)}, [
        fbx, fbx.with_suffix(".fbx.meta"), prefab.with_suffix(".prefab.meta"), manifest]


def unreal_target(project, store):
    """The .uproject a delivery goes into and the editor that imports it. Both have to be there."""
    if project.is_file():
        descriptor = project
    else:
        projects = sorted(p for p in project.glob("*.uproject") if p.is_file())
        if len(projects) > 1:
            raise Problem(422, tr("目录中有多个 Unreal 工程，请指定目标 .uproject 文件"))
        if not projects:
            raise Problem(422, tr("{path} 里没有 .uproject 文件，请指定 Unreal 工程所在的文件夹", path=str(project)))
        descriptor = projects[0]
    return descriptor, editor_path("unreal", store)


def unreal_bundle(source, package, tmp, ident, folder, *, store, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    from .presets.licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
    destination = "/Game/AssetStudioAssets/" + folder
    script = bridge_scripts() / "unreal" / "import_asset.py"
    manifest = package / "asset_manifest.json"
    names = ("model.glb", "model.fbx", "import_to_ue5.py")
    if not package.exists():
        package.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=package.parent) as directory:
            staged = Path(directory) / "bundle"
            staged.mkdir()
            shutil.copyfile(source, staged / names[0])
            conversion = blender_worker(staged / names[0], staged / names[1], tmp / "fbx.json",
                                        ident, store=store, verify_fbx=True)
            shutil.copyfile(script, staged / names[2])
            data = {
                "schemaVersion": 1, "assetId": ident, "target": "unreal",
                **fields,
                "destination": destination,
                "coordinates": {"glb": "right-handed, +Y up, +Z forward",
                                "fbx": "right-handed, +Y up, -Z forward",
                                "unreal": "left-handed, +Z up, +X forward"},
                "units": {"glb": "meter", "fbx": "centimeter", "unreal": "centimeter"},
                "files": {name: file_digest(staged / name) for name in names},
                "conversion": conversion,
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
                or data["files"] != digests or digests[names[0]] != file_digest(source)
                or digests[names[2]] != file_digest(script) or not isinstance(conversion["fbx"], dict)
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
    env = {**os.environ, "ASSETSTUDIO_UE_RESPONSE": str(response), "ASSETSTUDIO_UE_FORMAT": "fbx",
           "ASSETSTUDIO_UE_SCRIPT": str(bridge_scripts() / "unreal" / "import_asset.py"),
           "ASSETSTUDIO_UE_BUNDLE": str(package)}
    if update is not None:
        spec = tmp / "unreal-update.json"
        spec.write_text(json.dumps(update), encoding="utf-8")
        env["ASSETSTUDIO_UE_UPDATE"] = str(spec)
    # UE's commandlet tokenizes -script again. A constant expression also handles spaced project paths.
    launch = "__import__('runpy').run_path(__import__('os').environ['ASSETSTUDIO_UE_SCRIPT'],run_name='__main__')"
    try:
        run([editor, str(descriptor), "-run=pythonscript", "-script=" + launch,
             "-EnablePlugins=PythonScriptPlugin", "-unattended", "-nop4", "-nosplash", "-nullrhi",
             "-nosound"], env=env, timeout=420)
        return check(json.loads(response.read_text(encoding="utf-8")))
    except (Problem, KeyError, TypeError, ValueError, OSError) as exc:
        detail = str(exc)
        if response.is_file():
            try:
                detail = json.loads(response.read_text(encoding="utf-8")).get("error") or detail
            except (ValueError, AttributeError):
                pass
        raise Problem(getattr(exc, "status", 502), tr("UE5 未返回有效导入回执。{detail}", detail=detail)) from exc


def _unreal_has_open(descriptor: Path) -> bool:
    """Whether an Unreal editor has the project open: a running one holds its log for writing."""
    log = descriptor.parent / "Saved" / "Logs" / (descriptor.stem + ".log")
    try:
        with log.open("r+b") as stream:
            if os.name != "nt":
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
    except FileNotFoundError:
        return False
    except (PermissionError, BlockingIOError):
        return True


def _unreal_file(root: Path, object_path: str) -> Path:
    return root / "Content" / (object_path.rpartition(".")[0][len("/Game/"):] + ".uasset")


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


def update_unreal(source, project, tmp, ident, package: Path, *, store, delivered: dict, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    """Put a model where another version of it was delivered: same folder, same asset names, so levels and blueprints keep
    their references. Meshes the project changed keep its settings and get the new geometry; changed materials stay."""
    descriptor, editor = unreal_target(project, store)
    root = descriptor.parent
    if _unreal_has_open(descriptor):
        raise Problem(409, tr("Unreal 编辑器正开着这个工程，请先保存并关闭它再更新"))
    manifest, data = unreal_bundle(source, tmp / "bundle", tmp, ident, package.name, store=store, licence=licence, licence_until=licence_until, account_code=account_code)
    journal = _unreal_journal(package, root)
    receipt = root / "Saved" / "AssetStudioAssets" / package.name / "import_receipt.json"
    _unreal_put_back(package, root, receipt)
    conversion = data["conversion"]
    was, now = (("SkeletalMesh" if skinned else "StaticMesh") for skinned in (
        any(a["class"] == "SkeletalMesh" for a in delivered["assets"]), conversion["armatures"] or conversion["actions"]))
    if was != now:
        raise Problem(409, tr("工程里的 {path} 是 {before}，新版本里变成了 {after}，不能原位更新，请作为新资产交付", path=data["destination"], before=was, after=now))
    names = ("model.glb", "model.fbx", "import_to_ue5.py", manifest.name)
    # Everything any version put here, with the digest it had then.
    known = {a["path"]: a for a in [*delivered.get("retiredAssets", []), *delivered["assets"]]}
    files = {path: _unreal_file(root, path) for path in known}
    changed = {path for path, f in files.items() if f.is_file() and file_digest(f) != known[path]["sha256"]}
    content = root / "Content" / "AssetStudioAssets" / package.name
    with _undo_on_failure(root, journal, [*(package / n for n in names), receipt, *files.values()], content):
        package.mkdir(parents=True, exist_ok=True)
        for name in names:
            _replace_file(tmp / "bundle" / name, package / name)
        aside, renew = {}, []
        for path, f in files.items():
            # What the project did not change is imported afresh. The importer never touches a material that is there, so a
            # changed one makes room too and returns afterwards, and so does a changed static mesh, for its settings. A
            # skeleton and what hangs on it is updated where it is, and so is a texture with settings of the project.
            kind = known[path]["class"]
            if f.is_file() and (kind in ("Material", "MaterialInstanceConstant", "StaticMesh") or path not in changed
                                and kind not in ("Skeleton", "SkeletalMesh", "PhysicsAsset", "AnimSequence")):
                aside[path] = tmp / f"aside-{len(aside)}"
                shutil.copyfile(f, aside[path])
                if was == "SkeletalMesh" and kind != "Texture2D":
                    renew.append(path)  # the engine removes it, once it has read which slot of the mesh shows it
                else:
                    f.unlink()
        classes = {path: a["class"] for path, a in known.items()}
        meshes = sorted(path for path in changed if classes[path] == "StaticMesh")
        result = _unreal_run(editor, descriptor, tmp, package, {"assets": classes, "copy": meshes, "renew": renew},
                             check=lambda result: verified_unreal_assets(result, data, root) and result)
        shutil.copyfile(tmp / "unreal-result.json", tmp / "receipt.json")
        new = {a["path"] for a in result["assets"]}
        shapes = {path for path, kind in classes.items() if kind in ("StaticMesh", "SkeletalMesh")}
        if not shapes & new:
            # Unreal names the meshes after the parts, and what the project uses has the old names.
            raise Problem(409, tr("新版本里没有一个部件与工程里已交付的对应（{parts}），更新不会改变任何引用，请作为新资产交付", parts=", ".join(sorted(p.rpartition(".")[2] for p in shapes))))
        for path in aside.keys() & new:
            now = next(a["class"] for a in result["assets"] if a["path"] == path)
            if now != known[path]["class"]:
                raise Problem(409, tr("工程里的 {path} 是 {before}，新版本里变成了 {after}，不能原位更新，请作为新资产交付", path=path, before=known[path]["class"], after=now))
        for path, copy in aside.items():
            if path in changed or path not in new:
                _replace_file(copy, files[path])
        incoming = result["incoming"]
        if incoming:
            _unreal_run(editor, descriptor, tmp, package, {"assets": classes, "incoming": incoming},
                        check=lambda merged: merged["merged"])
            for copy in incoming.values():
                _unreal_file(root, copy + ".").unlink()
        _replace_file(tmp / "receipt.json", receipt)
    kept = sorted(path for path in aside if path in changed and path in new and path not in incoming)
    for asset in result["assets"]:
        if asset["class"] == "Texture2D" and asset["path"] in changed:
            asset["sha256"] = known[asset["path"]]["sha256"]  # still one with settings of the project, also for the next update
    retired = [known[path] for path in sorted(known) if path not in new and files[path].is_file()]
    parts = ("StaticMesh", "SkeletalMesh", "AnimSequence")
    present = {a["path"] for a in delivered["assets"]}
    info = {k: conversion[k] for k in ("objects", "meshes", "armatures", "actions", "materials", "fbx")}
    info.update(mode="ue5_import", manifestPath=str(package / manifest.name), fbxPath=str(package / "model.fbx"),
                glbPath=str(package / "model.glb"), importScript=str(package / "import_to_ue5.py"),
                assets=result["assets"], editorVersion=result["editorVersion"], receiptPath=str(receipt), uproject=str(descriptor),
                updated=True, retiredAssets=retired, keptAssets=[path.rpartition(".")[2] for path in kept],
                missingParts=[a["path"].rpartition(".")[2] for a in retired if a["class"] in parts and a["path"] in present])
    return receipt, info, [*(package / n for n in names), *(_unreal_file(root, a["path"]) for a in result["assets"])]


def export_unreal(source, project, tmp, ident, folder, external, *, store, licence: str = "commercial", licence_until: str | None = "perpetual", account_code: str | None = None):
    """Import into the project the user named; without one the result is a bundle that is imported by hand."""
    root, descriptor, editor = project, None, None
    if external:
        descriptor, editor = unreal_target(project, store)
        root = descriptor.parent
    package = root / "AssetStudioAssets" / folder
    manifest, data = unreal_bundle(source, package, tmp, ident, folder, store=store, licence=licence, licence_until=licence_until, account_code=account_code)
    fbx, glb, script = [package / name for name in ("model.fbx", "model.glb", "import_to_ue5.py")]
    stats = ("objects", "meshes", "armatures", "actions", "materials", "editorVersion", "fbx")
    info = {k: data["conversion"][k] for k in stats}
    info.update(mode="ue5_bundle", manifestPath=str(manifest), fbxPath=str(fbx),
                glbPath=str(glb), importScript=str(script))
    if editor is None:
        return manifest, {**info, "detail": tr("没有指定 Unreal 工程，已生成 UE5 交换包")}, [fbx, glb, script]
    result, native_files = _unreal_run(editor, descriptor, tmp, package,
                                       check=lambda result: (result, verified_unreal_assets(result, data, root)))
    receipt = root / "Saved" / "AssetStudioAssets" / folder / "import_receipt.json"
    copy_managed(tmp / "unreal-result.json", receipt)
    info.update(mode="ue5_import", assets=result["assets"], editorVersion=result["editorVersion"],
                receiptPath=str(receipt), uproject=str(descriptor))
    return receipt, info, [manifest, fbx, glb, script, *native_files]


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


def _delivery_project(store: Store, target: str, project_path) -> tuple[Path, bool, Path]:
    """The project a delivery goes to, whether it was named by its .uproject file, and the folder that stands for it."""
    project = (Path(project_path) if project_path else store.exports / target).resolve()
    descriptor = target == "unreal" and project.suffix.lower() == ".uproject" and project.is_file()
    if project_path and not project.is_dir() and not descriptor:
        raise Problem(422, tr("目标路径必须是已有工程目录或 Unreal 的 .uproject 文件"))
    # Explicit files and their directory share one lock because both write under Content/.
    return project, descriptor, project.parent if descriptor else project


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
    _, _, project = _delivery_project(store, target, project_path)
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
        ours, assets = [place.with_suffix(".fbx" if target == "unity" else ".glb")], []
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


def _check_tools(store: Store, ident: str, target: str, project: Path, folder: Path, *, named: bool, replaces: str | None) -> None:
    """What a delivery runs is installed. Looked at before anything is made for it."""
    if target == "unreal" and named:
        unreal_target(project, store)
    if replaces is None:
        with closing(store.connect()) as db:
            _, receipt = _receipts(db, store, folder, target).get(ident, ("", None))
        # In the project as it was left, and then nothing has to run. What holds paid content is delivered again once the
        # licence has another date.
        if (receipt and receipt.get("licenceUntil") == commercial.OWN_WORK["licenceUntil"]
                and all(store.resolve(path).is_file() for path in receipt["files"])):
            return
    if target in ("godot", "unity"):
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
    expected_credits: int | None = None,
    replaces: str | None = None,
):
    """Deliver a model into an engine project.

    `replaces` is another version of it that was delivered into the same project: the model then takes its place there, and
    everything in the project that refers to it keeps working. Without it the model is added next to what is there.
    """
    if target not in ("blender","godot","unity","unreal"):
        raise Problem(422, tr("目标编辑器无效"))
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
    project, descriptor, lock_project = _delivery_project(store, target, project_path)
    model = store.asset(ident)
    _check_tools(store, ident, target, project, lock_project, named=bool(project_path), replaces=replaces)
    from .presets import paid_export

    export_auth = paid_export.authorize_export(
        store,
        target=f"publish_{target}",
        asset_ids=[ident],
        expected_credits=expected_credits,
    )
    licence = export_auth.licence
    licence_until = export_auth.licence_until
    account_code = export_auth.account_code
    licence_fields = export_auth.manifest_fields()
    licence_line = export_auth.report_line()
    store.check_asset_access(ident)
    # A second Unity cannot open the project; the running one shows the change by itself.
    editor_has_it = target == "unity" and _unity_has_open(project)
    key = json.dumps([str(lock_project),target,ident])
    lock = json.dumps([str(lock_project),target])
    owner = uuid.uuid4().hex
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
            if _can_update(target, receipt):
                where, complete = _delivered_model(store, target, receipt)
                if not complete or replaces == ident or any(receipt.get(k) != v for k, v in (
                        ("licence", licence), ("licenceUntil", licence_until), ("accountCode", account_code))):
                    place = (row_key, where, ident)
                resolved_files = {str(f): file_digest(f) for f in map(store.resolve, receipt["files"]) if f.is_file()}
            else:
                resolved_files = _unchanged_files(store, receipt)
            if (place is None and receipt.get("licence") == licence
                    and receipt.get("licenceUntil") == licence_until
                    and receipt.get("accountCode") == account_code
                    and not (receipt.get("mode") == "ue5_bundle" and project_path)):
                reused_out = {
                    # What an earlier delivery changed is not what this one did.
                    **{k: v for k, v in receipt.items() if k not in ("updated", "replaced", "missingParts", "keptAssets", "unplacedClips")},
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
            if place is None and (receipt.get("licence") != licence or receipt.get("licenceUntil") != licence_until or receipt.get("accountCode") != account_code):
                # Licence upgraded/changed and prior files are unmodified: replace managed files cleanly on re-export.
                for path in resolved_files:
                    Path(path).unlink(missing_ok=True)
                if target == "unreal":
                    pkg = lock_project / "AssetStudioAssets" / folder
                    if pkg.is_dir():
                        shutil.rmtree(pkg, ignore_errors=True)
        existing = db.execute("SELECT owner,since FROM publications WHERE asset_id=?", (lock,)).fetchone()
        if existing and existing["owner"] and time.time()-existing["since"] < 900:
            raise Problem(409,tr("目标工程正在接收另一份资产"))
        db.execute("INSERT OR REPLACE INTO publications VALUES(?,?,?,NULL)",(lock,owner,time.time()))
    try:
        # Unity's licensing client outlives the editor and keeps unity.log open, so Windows may refuse to delete it.
        with tempfile.TemporaryDirectory(dir=store.stage, ignore_cleanup_errors=True) as directory:
            tmp = Path(directory)
            stamped_source = tmp / "model_stamped.glb"
            stamped_source.write_bytes(export_auth.stamp_glb_bytes(store.read_asset_bytes(ident, purpose="internal"), asset_id=ident))
            operation = store.operation(ident)
            delivered = _delivered_file_for_target(operation, target, store=store)
            if delivered is not None and delivered.suffix.lower() == ".glb":
                stamped_delivered = tmp / "delivered_stamped.glb"
                stamped_delivered.write_bytes(export_auth.stamp_glb_bytes(delivered.read_bytes(), asset_id=ident))
                delivered = stamped_delivered
            if target == "blender":
                path, info, deps = export_blender(stamped_source, project, tmp, ident, folder, store=store, delivered_blend=delivered)
            elif place is not None:
                marks = {"store": store, "licence": licence, "licence_until": licence_until, "account_code": account_code}
                if target == "godot":
                    path, info, deps = update_godot(delivered or stamped_source, project, tmp, ident, place[1], delivered=receipts[place[2]][1], operation=operation, **marks)
                elif target == "unreal":
                    path, info, deps = update_unreal(stamped_source, project, tmp, ident, place[1], delivered=receipts[place[2]][1], **marks)
                else:
                    previous = tmp / "previous.glb"
                    previous.write_bytes(store.read_asset_bytes(place[2], purpose="internal"))
                    path, info, deps = update_unity(stamped_source, project, tmp, ident, place[1], bool(project_path), previous=previous, delivered_fbx=delivered, **marks)
                if place[2] != ident:
                    info["replaced"] = place[2]
            elif target == "godot":
                path, info, deps = export_godot(delivered or stamped_source, project, tmp, ident, folder, bool(project_path), store=store, operation=operation, licence=licence, licence_until=licence_until, account_code=account_code)
            elif target == "unity":
                path, info, deps = export_unity(stamped_source, project, tmp, ident, folder, bool(project_path), store=store, delivered_fbx=delivered, licence=licence, licence_until=licence_until, account_code=account_code)
            else:
                path, info, deps = export_unreal(stamped_source, project, tmp, ident, folder, bool(project_path), store=store, licence=licence, licence_until=licence_until, account_code=account_code)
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
    finally:
        with store.write() as db:
            db.execute("DELETE FROM publications WHERE asset_id=? AND owner=?",(lock,owner))
