"""Project-scoped, immutable material sources and non-destructive surface edits."""

from __future__ import annotations

from contextlib import closing
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

from . import (
    blender, damaged_files, material_binding, material_nodes, material_snapshot, materials_apart, model_masters, projects,
    shared_files, storage,
)
from .i18n import tr
from .image_limits import open_texture
from .input_checks import InputError
from .presets import paid_export
from .store import Problem, file_digest


def _place(store, section):
    folder = store.root / "materials" / projects.resolve_write_project(store) / section
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _identity(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise Problem(422, tr("材质版本无效"))
    return value


def _verified(path, expected):
    if path.is_symlink() or not path.is_file() or file_digest(path) != expected:
        raise Problem(409, tr("材质文件已变更，请检查来源"))
    return path


def _record(folder, key):
    path = folder / _identity(key) / "record.json"
    if not path.is_file() or path.is_symlink() or path.parent.is_symlink():
        raise Problem(404, tr("找不到材质版本"))
    try:
        doc = json.loads(shared_files.read_text(path))
    except (ValueError, OSError) as exc:
        raise Problem(409, tr("材质文件已变更，请检查来源")) from exc
    if not isinstance(doc, dict) or material_nodes.digest(doc) != key:
        raise Problem(409, tr("材质文件已变更，请检查来源"))
    return doc


def _publish(folder, child, doc):
    key = material_nodes.digest(doc)
    shared_files.write_text(child / "record.json", material_nodes.canonical(doc))
    # Publish a complete directory. No entry is visible until its maps and metadata are durable.
    child.rename(folder / key)
    return {**doc, "id": key}


def _png(data):
    with open_texture(data, formats=["PNG", "JPEG", "WEBP"]) as im:
        out = BytesIO()
        im.convert("RGBA").save(out, "PNG")
    return out.getvalue()


def archive_image(store, data):
    content = _png(data)
    key = hashlib.sha256(content).hexdigest()
    root = _place(store, "images")
    storage.need_room(root, len(content))
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "upload.png"
        path.write_bytes(content)
        shared_files.replace(path, root / (key + ".png"))
    return {"id": key}


def images_for(store, images):
    root = _place(store, "images")
    return {key: _verified(root / (_identity(key) + ".png"), key) for key in images}


def _surface_image(store, surface, slot):
    """Read exactly the requested channel without flattening factors or altering the source asset."""
    if slot not in material_binding.SLOTS:
        raise Problem(422, tr("找不到材质通道"))
    source = model(store, surface["assetId"], surface["sha256"])
    doc = materials_apart.opened(source)
    gltf = doc.gltf
    mat = material_binding.address(gltf, surface["node"], surface["primitive"], "instance").material
    use = material_binding.section(mat, slot).get(slot)
    key = use.get("index") if isinstance(use, dict) else None
    if type(key) is not int or not 0 <= key < len(gltf.get("textures", [])):
        raise Problem(422, tr("找不到材质通道"))
    image = materials_apart.image_of(gltf["textures"][key])
    if type(image) is not int or not 0 <= image < len(gltf.get("images", [])):
        raise Problem(422, tr("找不到材质通道"))
    data, _ = materials_apart.picture(doc, image, slot)
    material_binding.check_source(source, surface["sha256"])
    return data


def extract(store, surface, slot):
    return archive_image(store, _surface_image(store, surface, slot))


def bound_images(store, images, sources):
    """Pixel identity and source binding are independent. Two channels may share an image."""
    refs = images_for(store, images)
    for row in sources:
        key = row["imageId"]
        if key not in refs or hashlib.sha256(_png(_surface_image(store, row["surface"], row["slot"]))).hexdigest() != key:
            raise Problem(409, tr("材质文件已变更，请检查来源"))
    return refs


def model(store, asset_id, expected=None):
    asset = store.asset(asset_id)
    if not projects.filter_items(store, "asset", [asset], project=projects.resolve_write_project(store)):
        raise Problem(404, tr("模型未入库"))
    ids = [asset_id]
    if (asset.get("protected") or store.is_protected(asset_id)
            or paid_export.collect_paid_presets(store, asset_ids=ids)
            or paid_export.authorize_export(store, target="material_source", asset_ids=ids).contains_paid):
        raise Problem(403, tr("受保护的资产请使用标准导出"))
    path = store.asset_path(asset_id)
    if ((expected is not None and asset["sha256"] != expected) or file_digest(path) != asset["sha256"]):
        raise Problem(409, tr("模型已变更，请重新渲染后再审片"))
    return path


def _stale():
    return Problem(409, tr("材质修改记录、模型版本或工程副本不一致，无法继续同步"))


def _current(store, asset_id):
    history = store.history(asset_id)
    head = model_masters.current_revision(history, asset_id)
    if not head:
        raise _stale()
    return head, {row["id"]: row for row in history}


_EDIT_FIELDS = ("versionId", "scope", "surface", "patch", "slots", "affected")


def _chain(store, head, revisions):
    """Walk the selected revision's exact parent links, including re-imported or branch revisions."""
    row, seen, edits = head, set(), []
    while (row.get("operation") or {}).get("kind") == "material_edit":
        if row["id"] in seen:
            raise _stale()
        seen.add(row["id"])
        op = row["operation"]
        key = _identity(op.get("editId"))
        doc = _record(_place(store, "edits"), key)
        parent = revisions.get(row["parent"])
        if (not parent or doc.get("parentRevision") != parent["id"]
                or parent["asset"] != doc["surface"]["assetId"]
                or "glb-" + doc["sha256"] != row["asset"]
                or any(k not in op or op[k] != doc[k] for k in _EDIT_FIELDS)):
            raise _stale()
        edits.append({**doc, "id": key})
        row = parent
    return row, list(reversed(edits))


def edited_from(store, asset_id, original):
    """Only allow an uninterrupted sequence of recorded material edits from the requested revision."""
    head, revisions = _current(store, asset_id)
    _, edits = _chain(store, head, revisions)
    if asset_id != original:
        for i, edit in enumerate(edits):
            if edit["surface"]["assetId"] == original:
                return edits[i:]
    raise _stale()


def inventory(store, asset_id):
    result = material_binding.inventory(model(store, asset_id))
    head, revisions = _current(store, asset_id)
    history, warnings = [], []
    try:
        _, edits = _chain(store, head, revisions)
        # These are the sources used on this branch, including earlier replacements.
        # Never infer an association from the material name, current index or pixels.
        for edit in reversed(edits):
            if not edit["versionId"]:
                continue
            try:
                recipe = _summary(version(store, edit["versionId"]))
                history.append({"editId": edit["id"], "version": recipe, "slots": edit["slots"],
                                "surfaces": [{"node": r["node"], "primitive": r["primitive"]}
                                             for r in edit["affected"]]})
            except (Problem, OSError, ValueError, KeyError) as exc:
                warnings.append(f'{edit["versionId"]}: {exc}')
        if edits and edits[-1]["snapshot"]:
            key = edits[-1]["id"]
            edit_file(store, key, "blend")
            result["snapshotEditId"] = key
    except (Problem, OSError, ValueError) as exc:
        warnings.append(str(exc))
    result["sourceHistory"] = history
    if warnings:
        result["warnings"] = warnings
    return result


def _sync(store, head, revisions, source, dest, args):
    origin, edits = _chain(store, head, revisions)
    if not edits:
        return material_snapshot.sync(store, source, dest, master=material_snapshot.master_for(store, head["asset"]),
                                      **args)
    for doc in edits:
        if not doc["snapshot"]:
            raise _stale()
        doc["blendPath"] = str(edit_file(store, doc["id"], "blend"))
    original = model(store, origin["asset"], edits[0]["surface"]["sha256"])
    master = material_snapshot.master_for(store, origin["asset"])
    return material_snapshot.continue_edit(store, source, dest, original=original, master=master, edits=edits, **args)


def surface_facts(store, surface, *, bake=None, slots=()):
    path = model(store, surface["assetId"], surface["sha256"])
    return material_nodes.geometry(path, surface["node"], surface["primitive"], bake=bake, slots=slots)


def version(store, key):
    return {**_record(_place(store, "versions"), key), "id": key}


def _summary(row):
    return {k: row[k] for k in ("id", "name", "createdAt", "parent", "side", "files", "tile", "swatch") if k in row}


def accepted(store, key):
    path = _place(store, "versions") / _identity(key) / "accepted"
    if not path.exists() and not path.is_symlink():
        return False
    if not path.is_file() or path.is_symlink() or shared_files.read_text(path) != key:
        raise Problem(409, tr("材质文件已变更，请检查来源"))
    return True


def samples(store):
    """Only explicit independent samples are visible here. Do not expose the editor's private intermediates."""
    items, skipped = [], 0
    for path in _place(store, "versions").glob("*/swatch.png"):
        try:
            key = path.parent.name
            if not accepted(store, key):
                row = version(store, key)
                _verified(path, row["swatch"])
                items.append(_summary(row))
        except (Problem, OSError, ValueError, KeyError) as exc:
            damaged_files.skipped(store, path, exc)
            skipped += 1
    return {"items": sorted(items, key=lambda r: r["createdAt"], reverse=True), "skipped": skipped}


def library(store):
    items, skipped = [], 0
    root = _place(store, "versions")
    for path in root.glob("*/accepted"):
        try:
            key = path.parent.name
            row = version(store, key)
            if not accepted(store, key):
                raise ValueError("invalid material acceptance")
            items.append(_summary(row))
        except (Problem, OSError, ValueError, KeyError) as exc:
            damaged_files.skipped(store, path, exc)
            skipped += 1
    return {"items": sorted(items, key=lambda r: r["createdAt"], reverse=True), "skipped": skipped}


def source_file(store, key, name):
    row = version(store, key)
    if name == "swatch" and "swatch" in row:
        return _verified(_place(store, "versions") / key / "swatch.png", row["swatch"])
    if name not in (*material_binding.SLOTS, "blend") or name not in row["files"]:
        raise Problem(404, tr("找不到材质通道"))
    filename = "source.blend" if name == "blend" else name + ".png"
    return _verified(_place(store, "versions") / key / filename, row["files"][name])


def accept(store, key):
    row = version(store, key)
    # Earlier uploads have archived pixels but no explicit binding to a model channel.
    bound_images(store, row["images"], row.get("sources", ()))
    if row["surface"] is not None:
        model(store, row["surface"]["assetId"], row["surface"]["sha256"])
    for name in row["files"]:
        source_file(store, key, name)
    if "tile" in row:
        source_file(store, key, "swatch")
    shared_files.write_text(_place(store, "versions") / key / "accepted", key)
    return row


def bake(store, *, name, graph, side, parent, images, surface, prompt, sources=()):
    """A candidate is private to the editor until the user elects to keep it."""
    if not name.strip():
        raise ValueError(tr("请填写材质名称"))
    root = _place(store, "versions")
    prior = version(store, parent) if parent else None
    refs = bound_images(store, images, sources)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as directory:
        folder = Path(directory) / "candidate"
        folder.mkdir()
        mesh = folder / "mesh.npz" if surface is not None else None
        geometry = "tile"
        if surface is not None:
            material_nodes.dependencies(graph, refs)
            surface_facts(store, surface, bake=mesh, slots=graph["outputs"])
            geometry = material_nodes.digest(surface)
        result = material_nodes.author(store, folder, graph, refs, side, geometry, mesh=mesh,
                                       prior=prior, previous=root / parent if parent else None)
        if mesh is not None:
            mesh.unlink()
        return _publish(root, folder, {
            **result, "name": name.strip(), "prompt": prompt, "images": list(refs), "parent": parent,
            "surface": surface, "sources": list(sources), "createdAt": time.time(), "seconds": time.monotonic() - start,
        })


def _target(store, surface, version_id, slots, scope):
    source = model(store, surface["assetId"], surface["sha256"])
    textures = {}
    if slots:
        if version_id is None or len(set(slots)) != len(slots) or set(slots) - set(material_binding.SLOTS):
            raise ValueError(tr("请明确选择材质版本和通道"))
        bound = version(store, version_id)["surface"]
        if bound is not None and (bound != surface or scope != "instance"):
            raise ValueError(tr("独立 UV 的烘焙结果只能用于原表面"))
        textures = {k: source_file(store, version_id, k).read_bytes() for k in slots}
    elif version_id is not None:
        raise ValueError(tr("请明确选择材质版本和通道"))
    return source, textures


def preview(store, *, surface, scope, patch, version_id, slots, snapshot):
    root = _place(store, "edits")
    source, textures = _target(store, surface, version_id, slots, scope)
    head, revisions = _current(store, surface["assetId"])
    warnings = []
    args = dict(expected_sha256=surface["sha256"], node=surface["node"], primitive=surface["primitive"],
                scope=scope, patch=patch, textures=textures)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as directory:
        folder = Path(directory) / "candidate"
        folder.mkdir()
        storage.need_room(folder, source.stat().st_size + sum(map(len, textures.values())))
        result = material_binding.apply(source, folder / "view.glb", **args)
        native = None
        if snapshot:
            try:
                native = _sync(store, head, revisions, source, folder / "edit.blend", args)
                warnings.extend(native.get("warnings", []))
            except (InputError, Problem, blender.BlenderError, OSError) as exc:
                detail = exc.user_message if isinstance(exc, InputError) else str(exc)
                warnings.append(tr("未生成工程副本，{reason}", reason=detail))
        return _publish(root, folder, {
            **result, "versionId": version_id, "slots": slots, "scope": scope, "surface": surface,
            "patch": patch, "createdAt": time.time(), "seconds": time.monotonic() - start,
            "parentRevision": head["id"],
            "snapshot": native, "warnings": warnings,
        })


def edit_file(store, key, name):
    root = _place(store, "edits")
    row = _record(root, key)
    model(store, row["surface"]["assetId"], row["surface"]["sha256"])
    if name == "glb":
        return _verified(root / key / "view.glb", row["sha256"])
    if name == "blend" and row["snapshot"]:
        return _verified(root / key / "edit.blend", row["snapshot"]["sha256"])
    raise Problem(404, tr("找不到材质版本"))


def commit(store, key, name):
    """A local edit creates a child asset. The preview is never an independent review pass."""
    if not name.strip():
        raise ValueError(tr("请填写模型名称"))
    root = _place(store, "edits")
    doc = _record(root, key)
    folder = root / key
    lease = shared_files.lease(folder)
    if not lease:
        raise Problem(409, tr("正在保存，请稍候"))
    with closing(lease):
        source = edit_file(store, key, "glb")
        parent = doc["surface"]["assetId"]
        if doc["snapshot"]:
            edit_file(store, key, "blend")
        if doc["versionId"]:
            for slot in doc["slots"]:
                source_file(store, doc["versionId"], slot)
        _, revisions = _current(store, parent)
        parent_revision = doc["parentRevision"]
        if revisions.get(parent_revision, {}).get("asset") != parent:
            raise _stale()
        operation = {"kind": "material_edit", "editId": key, **{k: doc[k] for k in _EDIT_FIELDS}}
        asset = store.import_path(source, source="pbr_variant", parent_id=parent_revision, operation=operation,
                                  name=name.strip())
        return {"asset": asset, "editId": key, "parentId": parent, "warnings": doc["warnings"]}
