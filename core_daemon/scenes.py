"""Standalone unified scene persistence (3D models + motions + VFX + bone sockets + SFX audio)."""
from __future__ import annotations

import copy
from contextlib import closing
import json
import time
import uuid

from . import preset_crypto, preset_store
from .i18n import tr
from .store import Problem, Store


MAX_SCENE_JSON_BYTES = 16 * 1024 * 1024


def _item_paid_origin(item: dict) -> str | None:
    if not isinstance(item, dict):
        return None
    prot = item.get("vfxProtected")
    if isinstance(prot, dict) and prot.get("originPreset"):
        return str(prot["originPreset"])
    origin = item.get("originPreset")
    if isinstance(origin, str) and origin.strip():
        return origin.strip()
    aid = str(item.get("assetId") or "").strip()
    if aid.startswith("vfx.") and preset_store.is_paid_preset(aid):
        return aid
    return None


def _protect_scene_for_storage(scene: dict) -> dict:
    """Encrypt the VFX design graph of any paid cloud VFX preset in the scene so no clear copy stays on disk."""
    items = scene.get("items")
    if not isinstance(items, list) or not items:
        return scene
    out = copy.deepcopy(scene)
    for idx, item in enumerate(out.get("items") or []):
        if not isinstance(item, dict):
            continue
        origin = _item_paid_origin(item)
        if not origin:
            continue
        item["originPreset"] = origin
        graph = item.get("vfx")
        if isinstance(graph, dict):
            item_id = str(item.get("id") or f"vfx-{idx}")
            raw = json.dumps(graph, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            enc_blob, versions = preset_store.seal_derivative([origin], raw, f"scene-vfx:{item_id}")
            item["vfxProtected"] = {
                "originPreset": origin,
                "originVersions": versions,
                "blob": preset_crypto.b64u(enc_blob),
            }
            item.pop("vfx", None)
            item.pop("unavailable", None)
    return out


def _unprotect_scene_for_load(scene: dict) -> dict:
    """Decrypt protected VFX items in memory via live grants; unavailable items get a placeholder record rather than
    breaking the scene."""
    items = scene.get("items")
    if not isinstance(items, list) or not items:
        return scene
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        prot = item.get("vfxProtected")
        if not isinstance(prot, dict) or not prot.get("blob"):
            continue
        origin = str(prot.get("originPreset") or item.get("originPreset") or "")
        versions = prot.get("originVersions") if isinstance(prot.get("originVersions"), dict) else {}
        item_id = str(item.get("id") or f"vfx-{idx}")
        item["originPreset"] = origin
        try:
            raw = preset_store.open_derivative([origin], versions, preset_crypto.unb64u(str(prot["blob"])), f"scene-vfx:{item_id}")
            item["vfx"] = json.loads(raw.decode("utf-8"))
            item.pop("unavailable", None)
            item.pop("vfxProtected", None)
        except Problem as exc:
            item["vfx"] = None
            item["unavailable"] = {
                "code": exc.code or "CLOUD_ERROR",
                "detail": str(exc),
                "assetId": origin,
                **exc.extra,
            }
    return scene


WITHHELD = "vfxWithheld"


def called_from_mcp() -> bool:
    """True inside an MCP tool call, whoever started it (an external agent or the one the app launches). The MCP
    handlers mark the context (`mcp`); the app's own HTTP routes never do."""
    from .mcp_compact import MCP_CLIENT_INFO

    return MCP_CLIENT_INFO.get().get("mcp") is True


def redact_paid_vfx(value):
    """A copy of `value` (a scene, an item, a result that carries items or source assets) without the design of any
    paid preset: wherever an object carries an `originPreset` (or is a source asset of one) its `vfx` is dropped and
    `vfxWithheld: true` says so; a sealed envelope (`vfxProtected`) is dropped too. Designs the caller made itself and
    free presets have no `originPreset` and stay as they are. This is what an agent is shown (docs/PRESET_DELIVERY.md,
    paid presets never reach MCP results or the jobs table)."""
    paid: set[str] = set()

    def collect(node) -> None:
        if isinstance(node, dict):
            origin = node.get("originPreset")
            if isinstance(origin, str) and origin.strip():
                paid.add(origin.strip())
            prot = node.get("vfxProtected")
            if isinstance(prot, dict) and prot.get("originPreset"):
                paid.add(str(prot["originPreset"]))
            for child in node.values():
                collect(child)
        elif isinstance(node, list):
            for child in node:
                collect(child)

    def clean(node):
        if isinstance(node, list):
            return [clean(child) for child in node]
        if not isinstance(node, dict):
            return node
        out = {key: clean(child) for key, child in node.items()}
        prot = out.get("vfxProtected")
        origin = out.get("originPreset") or (prot.get("originPreset") if isinstance(prot, dict) else None)
        is_source = out.get("id") in paid or out.get("assetId") in paid
        if isinstance(prot, dict):
            out.pop("vfxProtected", None)
            if origin:
                out["originPreset"] = origin
            out[WITHHELD] = True
        if (origin or is_source) and "vfx" in out and out["vfx"] is not None:
            out.pop("vfx", None)
            out[WITHHELD] = True
        return out

    collect(value)
    return clean(value) if paid else value


def reference_only(scene: dict) -> dict:
    """A scene whose paid items are references (the preset id in `originPreset`, no design, no marker): what an MCP
    caller's `scene.load` hands the app, which fetches each design with its own session."""
    out = copy.deepcopy(scene)
    for item in out.get("items") or []:
        if isinstance(item, dict):
            item.pop(WITHHELD, None)
    return out


def _ensure_schema(db) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS unified_scenes (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            actor_count INTEGER NOT NULL DEFAULT 0,
            vfx_count INTEGER NOT NULL DEFAULT 0,
            audio_count INTEGER NOT NULL DEFAULT 0,
            scene_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
    """)


def _summary_row(row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "actorCount": row["actor_count"],
        "vfxCount": row["vfx_count"],
        "audioCount": row["audio_count"],
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_scenes(store: Store, *, project: str | None = None) -> list[dict]:
    from . import projects

    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute(
            """
            SELECT id, name, description, actor_count, vfx_count, audio_count, created_at, updated_at
            FROM unified_scenes
            ORDER BY updated_at DESC
            LIMIT 200
            """
        ).fetchall()
    return projects.filter_items(store, "scene", [_summary_row(r) for r in rows], project=project)


def get_scene(store: Store, scene_id: str, *, reveal: bool = False) -> dict:
    """A saved scene. The interface (and daemon code whose result never goes to an agent: `reveal=True`) gets the
    designs of paid presets unsealed with the live grants; every MCP caller, app-started or external, gets the scene
    with those designs withheld (`vfxWithheld`), and nothing is decrypted for it."""
    with closing(store.connect()) as db:
        _ensure_schema(db)
        row = db.execute("SELECT * FROM unified_scenes WHERE id = ?", (scene_id,)).fetchone()
    if row is None:
        raise Problem(404, tr("找不到指定的已保存场景"))
    out = _summary_row(row)
    stored = json.loads(row["scene_json"])
    out["scene"] = redact_paid_vfx(stored) if (called_from_mcp() and not reveal) else _unprotect_scene_for_load(stored)
    return out


def stored_scene_json(scene: dict) -> str:
    """The JSON a scene is written to disk as, wherever it is written: designs of paid presets are sealed first."""
    return json.dumps(_protect_scene_for_storage(scene), ensure_ascii=False, separators=(",", ":"))


def save_scene(
    store: Store,
    *,
    name: str,
    scene: dict,
    scene_id: str | None = None,
    description: str = "",
) -> dict:
    clean_name = (name or "").strip()[:80]
    if not clean_name:
        raise Problem(422, tr("请填写场景名称"))
    if not isinstance(scene, dict):
        raise Problem(422, tr("场景数据必须为对象"))
    encoded = stored_scene_json(scene)
    if len(encoded.encode("utf-8")) > MAX_SCENE_JSON_BYTES:
        raise Problem(413, tr("场景数据超过 16 MiB 上限"))
    actors = scene.get("actors") if isinstance(scene.get("actors"), list) else []
    items = scene.get("items") if isinstance(scene.get("items"), list) else []
    audio = scene.get("audioClips") if isinstance(scene.get("audioClips"), list) else []
    now = time.time()
    ident = (scene_id or "").strip() or f"scene-{uuid.uuid4().hex[:10]}"
    with closing(store.connect()) as db:
        _ensure_schema(db)
        existing = db.execute(
            "SELECT created_at FROM unified_scenes WHERE id = ?", (ident,)
        ).fetchone()
        created_at = existing["created_at"] if existing else now
        db.execute(
            """
            INSERT OR REPLACE INTO unified_scenes
            (id, name, description, actor_count, vfx_count, audio_count, scene_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ident,
                clean_name,
                (description or "").strip()[:300],
                len(actors),
                len(items),
                len(audio),
                encoded,
                created_at,
                now,
            ),
        )
        db.commit()
    if existing is None:
        from . import projects
        projects.record_item(store, "scene", ident)
    return get_scene(store, ident)


def delete_scene(store: Store, scene_id: str) -> dict:
    with closing(store.connect()) as db:
        _ensure_schema(db)
        cur = db.execute("DELETE FROM unified_scenes WHERE id = ?", (scene_id,))
        db.commit()
    if cur.rowcount == 0:
        raise Problem(404, tr("找不到指定的已保存场景"))
    from . import projects
    projects.remove_item(store, "scene", scene_id)
    return {"ok": True, "id": scene_id}
