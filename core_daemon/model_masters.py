"""Resolve immutable production sources from a library revision, never from a request path."""

from __future__ import annotations

import json
import re
import struct
import tempfile
from pathlib import Path

from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask

from .presets import paid_export
from .i18n import tr
from .store import Problem, file_digest
from .workflow.model3d import master_source, material_source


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
        if raw.get("master") != root.name or raw.get("schema") != 2:
            return None
        return raw.get("sourceAssets"), path.stem
    marker = root / "source" / "import.json"
    if not candidates and not version and marker.is_file():
        return json.loads(marker.read_bytes()), None
    return None


def lookup(store, ident, *, verify=False):
    """Only look up an unprotected asset within this project's lineage."""
    asset = store.asset(ident)
    if asset.get("protected"):
        return None
    history = store.history(ident)
    by_asset = {r["asset"] for r in history}
    ordered = []
    for row in history:
        op = row.get("operation") or {}
        if row["asset"] == ident and op.get("kind") == "deliver_package":
            ref = op.get("masterId")
            if ref and ref in by_asset:
                ordered.append((ref, op.get("masterVersion")))
    ordered.append((ident, None))
    ordered.extend(
        (r["asset"], None)
        for r in history
        if r["asset"] != ident and (r.get("operation") or {}).get("kind") == "highpoly_master"
    )
    for key, version in ordered:
        if not re.fullmatch("glb-[0-9a-f]{64}", key) or store.is_protected(key):
            continue
        root = master_source.source_root(store, key[4:])
        info = _read(root, version)
        if not info:
            if version:
                raise master_source._failure()
            continue
        resources, version = info
        if not resources or not resources.get("project"):
            continue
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
        return {
            "masterId": key,
            "version": version,
            "previewPath": str(root / "preview.glb"),
            **pair,
            "maxTexturePx": max((m["side"] for m in resources.get("materials", {}).values()), default=None),
        }
    return None


def describe(store, ident):
    pair = lookup(store, ident)
    if not pair:
        return {"available": False}
    return {
        "available": True,
        "masterId": pair["masterId"],
        "maxTexturePx": pair["maxTexturePx"],
        **{key + "Bytes": Path(pair[key + "Path"]).stat().st_size for key in ("engineering", "exchange")},
    }


def _exchange(path, grant, ident):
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
            or n > min(size - 20, 128 * 1024**2)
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
            "Content-Disposition": 'attachment; filename="master.glb"',
        },
    )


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
        result = engineering._run(
            store, Path(directory.name), {"project": str(path), "licence": grant.manifest_fields()}, lambda: None
        )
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
