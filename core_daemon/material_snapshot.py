"""Apply an explicitly bound material edit to a copy of a verified native assembly."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile

from . import blender, material_binding as binding, materials_apart, model_masters, storage
from .i18n import tr
from .input_checks import InputError
from .store import file_digest, inspect_glb_document
from .workflow.edits import _read_image_bytes, read_glb
from .workflow.model3d import master_source, material_source

_SCRIPT = Path(__file__).with_name("scripts") / "assetstudio_material_patch.py"


def _unmapped():
    return InputError(tr("所选表面与 Blender 母版没有唯一对应关系，请使用该母版原始的预览或交换模型"))


def master_for(store, ident: str) -> dict:
    """Resolve the exact production revision, never accept a client-supplied path."""
    pair = model_masters.lookup(store, ident, verify=True)
    if not pair or not pair.get("version"):
        raise _unmapped()
    digest = pair["masterId"][4:]
    recipe = master_source.source_root(store, digest) / (pair["version"] + ".json")
    if recipe.is_symlink():
        raise _unmapped()
    return {**pair, "path": pair["previewPath"], "sha256": digest, "previewSha256": digest,
            "recipePath": str(recipe), "recipeSha256": pair["version"]}


def _profile(material, description):
    parameters = material.get("extras", {}).get(description, {}).get("parameters")
    if not isinstance(parameters, list):
        raise _unmapped()
    return material_source.material_key(parameters)


def _revision(base, design, description, surface_sha, project_sha, scope, selected, textures, parent):
    """Bind to the original placement contract even when a preceding GLB edit split the mesh."""
    placements = [(cid, p["id"]) for cid in design["order"] for p in design["components"][cid]["placements"]]
    if len(placements) != len(base["nodes"]) or len({p for _, p in placements}) != len(placements):
        raise _unmapped()
    targets = []
    for row in selected.affected:
        cid, placement = placements[row["node"]]
        node = base["nodes"][row["node"]]
        # The assembly writer records the placement ID here. It is a cross-check, never a lookup by name.
        if node.get("name") != placement or "variantMaterial" in row:
            raise _unmapped()
        parts = base["meshes"][node["mesh"]]["primitives"]
        profiles = [_profile(base["materials"][p["material"]], description) for p in parts]
        profile = profiles[row["primitive"]]
        palette = design["recipes"][cid]["palette"]
        if profiles.count(profile) != 1 or not any(material_source.material_key(p) == profile for p in palette.values()):
            raise _unmapped()
        targets.append({**row, "prototype": cid, "placement": placement, "profile": profile})
    revision = {
        "sourceSha256": surface_sha, "projectSha256": project_sha,
        "master": design["master"], "identity": design["identity"], "scope": scope,
        "targets": targets, "patch": selected.patch, "textures": textures,
    }
    if parent:
        revision["parentRevision"] = parent
    return revision


def _stale():
    return InputError(tr("材质修改记录、模型版本或工程副本不一致，无法继续同步"))


def _verify_current(doc, changes):
    """The selected GLB itself must still contain the last value of every edited channel."""
    gltf, images = doc.gltf, {}
    for change in changes:
        node = gltf["nodes"][change["node"]]
        part = gltf["meshes"][node["mesh"]]["primitives"][change["primitive"]]
        material = gltf["materials"][part["material"]]
        for key, value in change["patch"].items():
            if binding.section(material, key).get(key) != value:
                raise _stale()
        for key, digest in change["textures"].items():
            texture = gltf["textures"][binding.section(material, key)[key]["index"]]
            source = materials_apart.image_of(texture)
            if type(source) is not int:
                raise _stale()
            if source not in images:
                images[source] = sha256(_read_image_bytes(doc, source)).hexdigest()
            if images[source] != digest:
                raise _stale()


def _history(master, design, base, description, original_sha, current, current_sha, edits):
    """Replay the index changes, not the rendering. The last project carries the preceding texture bytes."""
    project = Path(master["engineeringPath"])
    project_sha = master["engineeringSha256"]
    previous_sha = original_sha
    parent = None
    changes = {}
    if edits:
        replay = deepcopy(base)
        for edit in edits:
            record = edit["snapshot"]
            surface = edit["surface"]
            if (not record or surface["sha256"] != previous_sha or record["sourceSha256"] != previous_sha
                    or record["projectSha256"] != project_sha or record["masterProjectSha256"] != master["engineeringSha256"]
                    or sorted(edit["slots"]) != sorted(record["textureSha256s"])):
                raise _stale()
            selected = binding.address(replay, surface["node"], surface["primitive"], edit["scope"])
            if selected.affected != record["affected"]:
                raise _stale()
            selected.patch = binding.properties(edit["patch"])
            step = _revision(base, design, description, previous_sha, project_sha, edit["scope"],
                             selected, record["textureSha256s"], parent)
            parent = material_source.material_key(step)
            if parent != record["revision"]:
                raise _stale()
            for row in step["targets"]:
                key = row["placement"], row["profile"]
                state = changes.setdefault(key, {"placement": key[0], "profile": key[1], "patch": {}, "textures": {},
                                                 "node": row["node"], "primitive": row["primitive"]})
                state["patch"].update(step["patch"])
                state["textures"].update(step["textures"])
                state["revision"] = parent
            binding.attach(replay, selected, edit["scope"])
            if selected.affected != edit["affected"]:
                raise _stale()
            previous_sha = edit["sha256"]
            project = Path(edit["blendPath"])
            project_sha = record["sha256"]
        # Splitting a mesh changes only explicit bindings. A re-import or another type of edit
        # cannot silently inherit the previous Blender assignment.
        if (len(replay["materials"]) != len(current["materials"])
                or any(replay.get(k) != current.get(k) for k in ("nodes", "meshes", "accessors", "skins", "animations", "scenes"))):
            raise _stale()
    if previous_sha != current_sha or project.is_symlink() or not project.is_file():
        raise _stale()
    return project, project_sha, parent, list(changes.values())


def sync(store, source: Path, target: Path, *, master: dict, expected_sha256: str, node: int,
         primitive: int, scope: str, patch: dict, textures: dict[str, bytes]) -> dict:
    """Write a new standalone .blend. It is a derivative, never a replacement master."""
    return continue_edit(store, source, target, original=source, master=master, edits=[],
                         expected_sha256=expected_sha256, node=node, primitive=primitive, scope=scope,
                         patch=patch, textures=textures)


def continue_edit(store, source: Path, target: Path, *, original: Path, master: dict, edits: list[dict],
                  expected_sha256: str, node: int, primitive: int, scope: str, patch: dict,
                  textures: dict[str, bytes]) -> dict:
    """Continue from the latest exact native copy in the caller's verified chronological edit records."""
    binding.check_target(target)
    binding.check_source(source, expected_sha256)
    if not master or not all(master.get(k) for k in ("recipePath", "engineeringPath", "previewPath", "sha256")):
        raise _unmapped()
    original_sha = file_digest(original) if original != source else expected_sha256
    if original_sha == master.get("sha256"):
        description = "studioTile"
    elif original_sha == master.get("exchangeSha256"):
        description = "studioSource"
    else:
        raise _unmapped()
    design = master_source.load_recipe(master, Path(master["previewPath"]))
    if not design or design.get("schema") != 2:
        raise _unmapped()
    current = read_glb(source) if edits else None
    gltf = current.gltf if current else inspect_glb_document(source)
    base = inspect_glb_document(original) if edits else gltf
    chosen = binding.select(gltf, node, primitive, scope, patch, textures)
    try:
        project, project_sha, parent, changes = _history(
            master, design, base, description, original_sha, gltf, expected_sha256, edits,
        )
        if current:
            _verify_current(current, changes)
            del current
        revision = _revision(base, design, description, expected_sha256, project_sha, scope, chosen,
                             {key: sha256(raw).hexdigest() for key, raw in textures.items()}, parent)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise _stale() from exc
    storage.need_room(target.parent, 2 * project.stat().st_size + 2 * sum(map(len, textures.values())))
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="as-m-") as temporary:
        folder = Path(temporary).resolve()
        staged = folder / "original.blend"
        shutil.copyfile(project, staged)
        if file_digest(staged) != revision["projectSha256"]:
            raise _unmapped()
        pictures = {}
        for i, (key, data) in enumerate(textures.items()):
            picture = folder / (str(i) + (".png" if chosen.mime[key] == "image/png" else ".jpg"))
            picture.write_bytes(data)
            pictures[key] = picture.name
        config = folder / "edit.json"
        config.write_bytes(material_source._json({"revision": revision, "pictures": pictures,
                                                  "material": chosen.material, "previous": changes}))
        result = folder / "result.blend"
        report = blender.result(blender.run(
            _SCRIPT, [config, staged, result], cwd=folder, what=tr("同步 Blender 工程材质"),
            reads=[staged, *(folder / name for name in pictures.values())], writes=[result], store=store,
        ))
        if (report.get("revision") != material_source.material_key(revision) or report.get("verified") != len(chosen.affected)
                or file_digest(staged) != revision["projectSha256"] or file_digest(project) != revision["projectSha256"]):
            raise _unmapped()
        digest = file_digest(result)
        master_source.check_master(master)
        if edits:
            binding.check_source(original, original_sha)
        binding.check_source(source, expected_sha256)
        binding.publish(result, target)
    notes = []
    if "occlusionTexture" in textures:
        notes.append(tr("遮蔽贴图已接入 glTF 导出的 Occlusion 通道。Blender 的原理化 BSDF 没有单独的遮蔽输入。"))
    return {"sha256": digest, "sourceSha256": expected_sha256, "projectSha256": revision["projectSha256"],
            "masterProjectSha256": master["engineeringSha256"], "revision": report["revision"],
            "textureSha256s": revision["textures"], "affected": chosen.affected, "warnings": notes}
