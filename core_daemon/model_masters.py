"""Resolve immutable production sources from a library revision, never from a request path."""

from __future__ import annotations

import json
import re
import struct
import tempfile
from pathlib import Path

from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask

from . import storage
from .presets import paid_export
from .i18n import tr
from .store import Problem, file_digest
from .workflow.model3d import lod_checkpoint, master_source, material_source


def _read(root, version=None):
    candidates = sorted(root.glob("*.json"))
    if version:
        candidates = [p for p in candidates if p.stem == version]
        if len(candidates) != 1:
            raise master_source._failure()
    if len(candidates) == 1:
        path = candidates[0]
        if file_digest(path) != path.stem:
            raise master_source._failure()
        raw = json.loads(path.read_bytes())
        if not isinstance(raw, dict) or raw.get("master") != root.name:
            raise master_source._failure()
        if raw.get("schema") != 2:
            return None
        return raw.get("sourceAssets"), path.stem
    marker = root / "source" / "import.json"
    if not candidates and not version and marker.is_file():
        return json.loads(marker.read_bytes()), None
    return None


def current_revision(history, ident):
    """Store.history returns revisions newest first, as used by Store._parent_origins."""
    return next((r for r in history if r["asset"] == ident), None)


def _source(history, ident):
    """Follow the same current revision and parent links as the model inspector.

    The history also contains replaced descendants and other imports of the
    same bytes. Neither is a source of the revision being inspected.
    """
    revisions = {row["id"]: row for row in history}
    row = current_revision(history, ident)
    seen = set()
    while row is not None:
        if row["id"] in seen:
            raise master_source._failure()
        seen.add(row["id"])
        op = row.get("operation") or {}
        if op.get("kind") == "material_edit":
            # Edited materials have their own derivative project. Its ancestor's
            # engineering file would silently discard the edits.
            return ident, None, False
        parent = revisions.get(row.get("parent"))
        if op.get("kind") == "deliver_package" and (op.get("masterId") is not None or op.get("masterVersion") is not None):
            # A delivery is made directly from its master. When both GLBs
            # are identical, the delivery itself has the master's asset id.
            ref, version = op.get("masterId"), op.get("masterVersion")
            if ref != row["asset"] and (parent is None or ref != parent["asset"]):
                raise master_source._failure()
            if version is not None and (not isinstance(version, str) or not re.fullmatch("[0-9a-f]{64}", version)):
                raise master_source._failure()
            return ref, version, True
        if op.get("kind") == "highpoly_master":
            return row["asset"], None, False
        row = parent
    # The asset may itself be an imported, archived GLB.
    return ident, None, False


def lookup(store, ident, *, verify=False, history=None):
    """Only look up an unprotected asset within this project's lineage."""
    if store.asset(ident).get("protected"):
        return None
    key, version, linked = _source(store.history(ident) if history is None else history, ident)
    if not re.fullmatch("glb-[0-9a-f]{64}", key) or store.is_protected(key):
        return None
    root = master_source.source_root(store, key[4:])
    try:
        info = _read(root, version)
        if not info:
            if linked or (verify and len(list(root.glob("*.json"))) > 1):
                raise master_source._failure()
            return None
        resources, version = info
        if isinstance(resources, dict) and "geometry" in resources and "project" not in resources:
            # The older separate geometry and map archive has no paired project.
            return None
        if not isinstance(resources, dict) or not resources.get("project"):
            raise master_source._failure()
        pair = {}
        for tier, slot, ext in (("engineering", "project", "blend"), ("exchange", "file", "glb")):
            name = resources[slot]
            if not re.fullmatch(r"[a-f0-9]{64}\." + ext, name):
                raise master_source._failure()
            p = root / "source" / name
            if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
                raise master_source._failure()
            pair[tier + "Path"] = str(p)
            pair[tier + "Sha256"] = p.stem
        if verify:
            material_source.verify(root, resources)
            if file_digest(root / "preview.glb") != key[4:]:
                raise master_source._failure()
        materials = resources.get("materials", {})
        if not isinstance(materials, dict):
            raise master_source._failure()
        return {
            "masterId": key,
            "version": version,
            "previewPath": str(root / "preview.glb"),
            **pair,
            "maxTexturePx": max((m["side"] for m in materials.values()), default=None),
        }
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise master_source._failure() from exc


def _levels(history, ident):
    """Only the displayed revision itself can own a delivery, never an ancestor or sibling."""
    row = current_revision(history, ident)
    if not row:
        return None
    op = row.get("operation")
    if (not isinstance(op, dict) or op.get("kind") != "deliver_package" or op.get("workflowIntermediate")
            or "lodFiles" not in op):
        return None
    levels = op["lodFiles"]
    if not isinstance(levels, list) or len(levels) != 3:
        raise lod_checkpoint._invalid()
    for i, level in enumerate(levels):
        if (not isinstance(level, dict) or type(level.get("level")) is not int or level["level"] != i
                or not isinstance(level.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", level["sha256"])
                or any(type(level.get(k)) is not int or level[k] <= 0 for k in ("bytes", "triangles"))):
            raise lod_checkpoint._invalid()
    if "glb-" + levels[0]["sha256"] != ident:
        raise lod_checkpoint._invalid()
    return row["id"], levels


def describe(store, ident):
    history = store.history(ident)
    pair = lookup(store, ident, history=history)
    result = {}
    chain = _levels(history, ident)
    if chain and not store.is_protected(ident) and not store.is_protected(_source(history, ident)[0]):
        revision, levels = chain
        result["lods"] = {"revision": revision, "levels": [
            {key: level[key] for key in ("level", "bytes", "triangles")} for level in levels
        ]}
    if not pair:
        return {"available": False, **result}
    return {
        **result,
        "available": True,
        "masterId": pair["masterId"],
        "maxTexturePx": pair["maxTexturePx"],
        **{key + "Bytes": Path(pair[key + "Path"]).stat().st_size for key in ("engineering", "exchange")},
    }


def _exchange(path, grant, ident, *, filename="master.glb"):
    """Stamp only the JSON. Stream the original geometry and PNGs verbatim."""
    size = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(20)
        magic, version, total, n, kind = struct.unpack("<4sIII4s", header)
        if (
            magic != b"glTF"
            or version != 2
            or total != size
            or kind != b"JSON"
            or n > size - 20
        ):
            raise master_source._failure()
        stamped = bytearray(grant.stamp_glb_bytes(header + f.read(n), asset_id=ident))
    updated = len(stamped) + size - 20 - n
    struct.pack_into("<I", stamped, 8, updated)

    def stream():
        yield bytes(stamped)
        with path.open("rb") as data:
            data.seek(20 + n)
            while chunk := data.read(1024 * 1024):
                yield chunk

    return StreamingResponse(
        stream(),
        media_type="model/gltf-binary",
        headers={
            "Cache-Control": "no-store",
            "Content-Length": str(updated),
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


def download_level(store, ident, level, revision):
    """Snapshot a hash-checked LOD before sending a single byte to the client."""
    history = store.history(ident)
    chain = _levels(history, ident)
    if not chain or chain[0] != revision:
        raise Problem(409, tr("交付版本已改变，请重新选择要导出的模型"), code="LOD_REVISION_CHANGED")
    if type(level) is not int or not 0 <= level < len(chain[1]):
        raise Problem(404, tr("交付模型只有 LOD0、LOD1 和 LOD2"))
    ids = list(dict.fromkeys([ident, _source(history, ident)[0]]))
    if any(store.is_protected(key) for key in ids) or paid_export.collect_paid_presets(store, asset_ids=ids):
        raise Problem(403, tr("受保护的资产请使用标准导出"))
    grant = paid_export.authorize_export(store, target="model_lod", asset_ids=ids)
    if grant.contains_paid:
        raise Problem(403, tr("受保护的资产请使用标准导出"))
    data = chain[1][level]
    directory = tempfile.TemporaryDirectory(dir=store.stage, ignore_cleanup_errors=True)
    try:
        source = store.asset_path(ident) if level == 0 else lod_checkpoint.archived_file(
            store, chain[1][0]["sha256"], data["sha256"])
        if not source.is_file() or source.stat().st_size != data["bytes"]:
            raise lod_checkpoint._invalid()
        storage.need_room(store.stage, data["bytes"])
        snapshot = Path(directory.name) / "level.glb"
        lod_checkpoint.copy_level(source, snapshot, data["sha256"])
        response = _exchange(snapshot, grant, ident, filename=f"lod{level}.glb")
        if _levels(store.history(ident), ident) != chain or any(store.is_protected(key) for key in ids):
            raise lod_checkpoint._invalid()
        response.background = BackgroundTask(directory.cleanup)
        return response
    except BaseException as exc:
        directory.cleanup()
        if isinstance(exc, (OSError, struct.error)):
            raise lod_checkpoint._invalid() from exc
        raise


def download(store, ident, tier):
    pair = lookup(store, ident, verify=True)
    if not pair or tier not in {"engineering", "exchange"}:
        raise Problem(404, tr("没有找到可用的高模母版"))
    # Protected preset content stays on the existing licensed export path.
    ids = list(dict.fromkeys([ident, pair["masterId"]]))
    if paid_export.collect_paid_presets(store, asset_ids=ids):
        raise Problem(403, tr("受保护的资产请使用标准导出"))
    grant = paid_export.authorize_export(store, target="master_" + tier, asset_ids=ids)
    if grant.contains_paid:
        raise Problem(403, tr("受保护的资产请使用标准导出"))
    path = Path(pair[tier + "Path"])
    if tier == "exchange":
        return _exchange(path, grant, ident)
    from .workflow.model3d import engineering

    directory = tempfile.TemporaryDirectory(prefix="as-copy-", dir=store.stage, ignore_cleanup_errors=True)
    try:
        result = engineering._run(store, Path(directory.name), {
            "project": str(path), "projectSha256": pair["engineeringSha256"], "licence": grant.manifest_fields(),
        })
        if lookup(store, ident) != pair or any(store.is_protected(key) for key in ids):
            raise master_source._failure()
        return FileResponse(
            result,
            filename="master.blend",
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
            background=BackgroundTask(directory.cleanup),
        )
    except BaseException:
        directory.cleanup()
        raise
