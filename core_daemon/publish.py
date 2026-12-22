import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Literal
import uuid

from . import motion_doc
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


def editor_path(kind, store=None):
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


def blender_worker(source, output, report, ident, *, verify_fbx=False):
    run([editor_path("blender"), "--background", "--factory-startup", "--disable-autoexec",
         "--python-exit-code", "10", "--python", str(bridge_scripts()/"blender"/"import_glb.py"),
         "--", str(source), str(output), str(report), ident, *(["--verify-fbx"] if verify_fbx else [])])
    if not output.is_file() or not report.is_file():
        raise Problem(502, tr("Blender 未生成可验证的资源回执"))
    return json.loads(report.read_text(encoding="utf-8"))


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


def export_blender(source, project, tmp, ident, *, delivered_blend: Path | None = None):
    project.mkdir(exist_ok=True, parents=True)
    target = project / (ident + ".blend")
    if target.exists():
        raise Problem(409, tr("已有未经当前回执验证的同名 .blend 文件"))
    if delivered_blend is not None and delivered_blend.is_file():
        copy_managed(delivered_blend, target)
        return target, {"source": "deliver"}, []
    out = tmp / "model.blend"
    info = blender_worker(source, out, tmp/"import.json", ident)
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

    scenes = doc.get("scenes") if isinstance(doc.get("scenes"), list) else []
    if scenes and isinstance(scenes[0], dict):
        s_extras = scenes[0].get("extras") if isinstance(scenes[0].get("extras"), dict) else {}
        vfx_meta = s_extras.get("assetStudioVfx") if isinstance(s_extras.get("assetStudioVfx"), dict) else None
        if vfx_meta is not None:
            items = vfx_meta.get("items") if isinstance(vfx_meta.get("items"), list) else []
            vfx_loops = [
                bool(((it.get("graph") or {}).get("design") or {}).get("loop"))
                for it in items
                if isinstance(it, dict) and isinstance(((it.get("graph") or {}).get("design") or {}).get("loop"), bool)
            ]
            if vfx_loops and "StudioTimeline" not in clips:
                clips["StudioTimeline"] = {"loop": any(vfx_loops)}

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


def export_godot(source, project, tmp, ident, external, *, operation: dict | None = None, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None):
    from .licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
    program = editor_path("godot")
    cfg = project / "project.godot"
    if not cfg.exists():
        if external:
            raise Problem(422, tr("请选择含 project.godot 的 Godot 工程"))
        project.mkdir(exist_ok=True, parents=True)
        cfg.write_text('config_version=5\n[application]\nconfig/name="AssetStudio Assets"\n'
                       '[rendering]\nrenderer/rendering_method="gl_compatibility"\n', encoding="utf-8")
    package = project / "AssetStudioAssets" / ident
    model = package / "model.glb"
    scene = package / "model.tscn"
    manifest = package / "asset_manifest.json"
    if scene.exists():
        raise Problem(409, tr("同名 Godot 场景已有内容，请核对后重新发布"))
    copy_managed(source, model)
    clips_meta = _collect_clip_loop_metadata(Path(source), operation)
    manifest_payload: dict = {"schemaVersion": 1, "assetId": ident, "target": "godot", **fields}
    if clips_meta:
        manifest_payload["clips"] = clips_meta
    staged_manifest = tmp / "godot_asset_manifest.json"
    staged_manifest.write_text(
        json.dumps(manifest_payload, indent=2),
        encoding="utf-8",
    )
    copy_managed(staged_manifest, manifest)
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
        copy_managed(candidate, scene)
        return scene, info, [model, manifest]
    finally:
        candidate.unlink(missing_ok=True)


def _unity_vfx_inputs(source, project, relative, tmp):
    """Keep the original PNG and tint. FBX import can drop transparent texture links."""
    from .motion_edit import _load_glb

    # Our compiler writes asset.generator at the start of the JSON chunk.
    # Avoid loading unrelated models (including large binary payloads) into memory.
    with Path(source).open("rb") as stream:
        header = stream.read(512)
    if not header.startswith(b"glTF") or b"AssetStudio VFX compiler" not in header:
        return [], []
    glb = _load_glb(source)
    doc = glb.gltf
    if doc.get("asset", {}).get("generator") != "AssetStudio VFX compiler":
        return [], []
    shader = project / "Assets/AssetStudioAssets/AssetStudioVfx.shader"
    copy_managed(bridge_scripts() / "unity/AssetStudioVfx.shader", shader)
    files = [shader]
    materials = []
    for spec in doc["materials"]:
        pbr = spec["pbrMetallicRoughness"]
        index = -1
        if "baseColorTexture" in pbr:
            tex = doc["textures"][pbr["baseColorTexture"]["index"]]
            index = tex["source"]
            image = doc["images"][index]
            view = doc["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            stop = start + view["byteLength"]
            if not (0 <= index < len(doc["images"]) and 0 <= start < stop <= len(glb.bin_data)):
                raise Problem(422, tr("特效内嵌贴图范围无效"))
            path = project / relative / f"vfx_{index}.png"
            if path not in files:
                png = tmp / path.name
                png.write_bytes(glb.bin_data[start:stop])
                copy_managed(png, path)
                files.append(path)
        materials.append({"name": spec["name"], "image": index, "tint": pbr["baseColorFactor"],
                          "solid": spec.get("alphaMode") == "OPAQUE", "bothSides": spec.get("doubleSided", False)})
    return materials, files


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


def export_unity(source, project, tmp, ident, external, *, delivered_fbx: Path | None = None, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None):
    from .licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
    mark = fields["licence"]
    program = Path(editor_path("unity"))
    settings = project / "ProjectSettings" / "ProjectVersion.txt"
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
                     "e56950a3d73249934ee074b927ac432010082a84ad02bf39d247b64eb3742f61"}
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
    relative = Path("Assets") / "AssetStudioAssets" / ident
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
            blender_worker(source, tmp/"model.fbx", tmp/"fbx.json", ident)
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
    queue = project / "Library" / "AssetStudioBridge"
    queue.mkdir(exist_ok=True, parents=True)
    job = queue / (uuid.uuid4().hex + ".job")
    payload: dict = {"model":(relative/"model.fbx").as_posix(),
                     "existing" if unconfirmed else "prefab":(relative/"model.prefab").as_posix(),"licence":mark}
    if collider_names:
        payload["colliders"] = collider_names
    materials, vfx_files = _unity_vfx_inputs(source, project, relative, tmp)
    if materials:
        payload["vfx"] = materials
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
        if info.get("error") or not info.get("guid") or not prefab.is_file():
            raise Problem(502, tr("Unity 未能载入 Prefab: {error}", error=info.get("error")))
        if materials:
            if not info.get("vfxMaterials"):
                raise Problem(502, tr("Unity 未确认特效贴图，请等待接收脚本编译完成"))
            vfx_files.extend(fbx.parent.glob("vfx_*.mat"))
            vfx_files.append(fbx.parent / "vfx.controller")
            vfx_files += [Path(str(f) + ".meta") for f in vfx_files]
        return prefab, info, [fbx, fbx.with_suffix(".fbx.meta"), prefab.with_suffix(".prefab.meta"), manifest, *vfx_files]
    finally:
        job.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)


def unreal_target(project):
    if project.is_file():
        descriptor = project
    else:
        projects = sorted(p for p in project.glob("*.uproject") if p.is_file())
        if len(projects) > 1:
            raise Problem(422, tr("目录中有多个 Unreal 工程，请指定目标 .uproject 文件"))
        descriptor = projects[0] if projects else None
    if descriptor is None:
        return None, None, tr("未指定 .uproject，已生成 UE5 交换包")
    try:
        return descriptor, editor_path("unreal"), None
    except Problem as exc:
        return descriptor, None, str(exc)


def unreal_bundle(source, package, tmp, ident, *, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None):
    from .licence_mark import manifest_fields

    fields = manifest_fields(licence, licence_until, account_code=account_code)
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
                                        ident, verify_fbx=True)
            shutil.copyfile(script, staged / names[2])
            data = {
                "schemaVersion": 1, "assetId": ident, "target": "unreal",
                **fields,
                "destination": "/Game/AssetStudioAssets/" + ident,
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
                or data["destination"] != "/Game/AssetStudioAssets/" + ident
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


def export_unreal(source, project, tmp, ident, external, *, licence: str = "non-commercial", licence_until: str | None = None, account_code: str | None = None):
    descriptor, editor, reason = unreal_target(project)
    root = descriptor.parent if descriptor else project
    package = root / "AssetStudioAssets" / ident
    manifest, data = unreal_bundle(source, package, tmp, ident, licence=licence, licence_until=licence_until, account_code=account_code)
    fbx, glb, script = [package / name for name in ("model.fbx", "model.glb", "import_to_ue5.py")]
    stats = ("objects", "meshes", "armatures", "actions", "materials", "editorVersion", "fbx")
    info = {k: data["conversion"][k] for k in stats}
    info.update(mode="ue5_bundle", manifestPath=str(manifest), fbxPath=str(fbx),
                glbPath=str(glb), importScript=str(script))
    if editor is None:
        return manifest, {**info, "detail": reason}, [fbx, glb, script]
    # A fresh response distinguishes a verified import from a stale receipt or an editor that exited early.
    response = tmp / "unreal-result.json"
    env = {**os.environ, "ASSETSTUDIO_UE_RESPONSE": str(response), "ASSETSTUDIO_UE_FORMAT": "fbx",
           "ASSETSTUDIO_UE_SCRIPT": str(bridge_scripts() / "unreal" / "import_asset.py"),
           "ASSETSTUDIO_UE_BUNDLE": str(package)}
    # UE's commandlet tokenizes -script again. A constant expression also handles spaced project paths.
    launch = "__import__('runpy').run_path(__import__('os').environ['ASSETSTUDIO_UE_SCRIPT'],run_name='__main__')"
    try:
        run([editor, str(descriptor), "-run=pythonscript", "-script=" + launch,
             "-EnablePlugins=PythonScriptPlugin", "-unattended", "-nop4", "-nosplash", "-nullrhi",
             "-nosound"], env=env, timeout=420)
        result = json.loads(response.read_text(encoding="utf-8"))
        native_files = verified_unreal_assets(result, data, root)
    except (Problem, KeyError, TypeError, ValueError, OSError) as exc:
        detail = str(exc)
        if response.is_file():
            try:
                detail = json.loads(response.read_text(encoding="utf-8")).get("error") or detail
            except (ValueError, AttributeError):
                pass
        raise Problem(getattr(exc, "status", 502), tr("UE5 未返回有效导入回执。{detail}", detail=detail)) from exc
    receipt = root / "Saved" / "AssetStudioAssets" / ident / "import_receipt.json"
    copy_managed(response, receipt)
    info.update(mode="ue5_import", assets=result["assets"], editorVersion=result["editorVersion"],
                receiptPath=str(receipt), uproject=str(descriptor))
    return receipt, info, [manifest, fbx, glb, script, *native_files]


def _resolve_gui_executable(target: Literal["blender", "godot", "unity", "unreal"], store=None) -> str:
    """Resolve the interactive GUI executable for the target game/3D engine."""
    exe = editor_path(target, store=store)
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
    store=None,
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


def publish(
    store: Store,
    ident: str,
    target: Literal["blender", "godot", "unity", "unreal"],
    project_path=None,
    *,
    open_engine: bool = False,
    expected_credits: int | None = None,
):
    if target not in ("blender","godot","unity","unreal"):
        raise Problem(422, tr("目标编辑器无效"))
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
    from . import paid_export

    model = store.asset(ident)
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
    project = (Path(project_path) if project_path else store.exports / target).resolve()
    descriptor = target == "unreal" and project.suffix.lower() == ".uproject" and project.is_file()
    if project_path and not project.is_dir() and not descriptor:
        raise Problem(422, tr("目标路径必须是已有工程目录或 Unreal 的 .uproject 文件"))
    if descriptor:
        # Explicit files and their directory share one lock because both write under Content/.
        lock_project = project.parent
    else:
        lock_project = project
    key = json.dumps([str(lock_project),target,ident])
    lock = json.dumps([str(lock_project),target])
    owner = uuid.uuid4().hex
    with store.write() as db:
        prior = db.execute("SELECT receipt FROM publications WHERE asset_id=?", (key,)).fetchone()
        if not prior and store.previous_roots:
            try:
                rel_proj = lock_project.relative_to(store.root)
            except ValueError:
                rel_proj = None
            if rel_proj is not None:
                for prev in store.previous_roots:
                    alt_key = json.dumps([str(Path(prev) / rel_proj), target, ident])
                    prior = db.execute("SELECT receipt FROM publications WHERE asset_id=?", (alt_key,)).fetchone()
                    if prior and prior["receipt"]:
                        break
        if prior and prior["receipt"]:
            receipt = json.loads(prior["receipt"])
            resolved_files = {}
            for path, digest in receipt["files"].items():
                f = store.resolve(path)
                if not f.is_file() or file_digest(f) != digest:
                    raise Problem(409, tr("目标工程内的受管资源已变更或移除，请先核对工程"))
                resolved_files[str(f)] = digest
            if (receipt.get("licence") == licence
                    and receipt.get("licenceUntil") == licence_until
                    and receipt.get("accountCode") == account_code
                    and (target != "unreal" or receipt.get("mode") != "ue5_bundle"
                         or not unreal_target(project)[1])):
                reused_out = {
                    **receipt,
                    "path": str(store.resolve(receipt["path"])),
                    "projectPath": str(store.resolve(receipt["projectPath"])),
                    **({"uproject": str(store.resolve(receipt["uproject"]))} if receipt.get("uproject") else {}),
                    "files": resolved_files,
                    "reused": True,
                }
                if open_engine:
                    launch_info = launch_editor_gui(
                        target,
                        exported_path=Path(reused_out["path"]),
                        project_path=Path(reused_out.get("uproject") or reused_out["projectPath"]),
                        store=store,
                    )
                    reused_out.update(engineLaunched=True, enginePid=launch_info["pid"], engineExecutable=launch_info["engineExecutable"])
                return reused_out
            if receipt.get("licence") != licence or receipt.get("licenceUntil") != licence_until or receipt.get("accountCode") != account_code:
                # Licence upgraded/changed and prior files are unmodified: replace managed files cleanly on re-export.
                for path in resolved_files:
                    Path(path).unlink(missing_ok=True)
                if target == "unreal":
                    pkg = (project.parent if descriptor else project) / "AssetStudioAssets" / ident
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
                path, info, deps = export_blender(stamped_source, project, tmp, ident, delivered_blend=delivered)
            elif target == "godot":
                path, info, deps = export_godot(delivered or stamped_source, project, tmp, ident, bool(project_path), operation=operation, licence=licence, licence_until=licence_until, account_code=account_code)
            elif target == "unity":
                path, info, deps = export_unity(stamped_source, project, tmp, ident, bool(project_path), delivered_fbx=delivered, licence=licence, licence_until=licence_until, account_code=account_code)
            else:
                path, info, deps = export_unreal(stamped_source, project, tmp, ident, bool(project_path), licence=licence, licence_until=licence_until, account_code=account_code)
            receipt = {"assetId":ident,"status":"succeeded","target":target,**licence_fields,"licenceNotice":licence_line,
                       "path":str(path),"projectPath":str(project),"sha256":model["sha256"],"reused":False,
                       "files":{str(f):file_digest(f) for f in [path,*deps]},**info}
        with store.write() as db:
            db.execute("INSERT OR REPLACE INTO publications VALUES(?,NULL,?,?)",(key,time.time(),json.dumps(receipt)))
        if open_engine:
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
