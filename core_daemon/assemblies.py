"""Non-Destructive Character Assemblies (Character Card = Rig + Named Clips).

Eliminates the library clutter caused by saving dozens of intermediate GLB copies on every tweak:
  - One Assembly record tracks the rigged base character and all animation clips (presets or assetIds).
  - `bake_assembly` compiles the entire character into ONE clean game-ready multi-clip GLB
    and automatically replaces/cleans up stale previous bakes when `replacePreviousBake=True`!
"""
from __future__ import annotations

from contextlib import closing
import json
import time
import uuid
from typing import Any

from . import character_set, motion_library
from .i18n import tr
from .store import Problem, Store


def _ensure_schema(db) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS character_assemblies (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            rig_asset_id TEXT NOT NULL,
            baked_asset_id TEXT NOT NULL DEFAULT '',
            spec_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
    """)


def _row_to_dict(row) -> dict[str, Any]:
    spec = json.loads(row["spec_json"]) if row["spec_json"] else {}
    return {
        "id": row["id"],
        "name": row["name"],
        "rigAssetId": row["rig_asset_id"],
        "bakedAssetId": row["baked_asset_id"] or None,
        "clips": spec.get("clips") or [],
        "tags": spec.get("tags") or [],
        "notes": spec.get("notes") or "",
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def list_assemblies(store: Store, *, project: str | None = None) -> list[dict[str, Any]]:
    from . import projects

    with closing(store.connect()) as db:
        _ensure_schema(db)
        rows = db.execute(
            "SELECT * FROM character_assemblies ORDER BY updated_at DESC LIMIT 200"
        ).fetchall()
    return projects.filter_items(store, "assembly", [_row_to_dict(r) for r in rows], project=project)


def get_assembly(store: Store, assembly_id: str) -> dict[str, Any]:
    with closing(store.connect()) as db:
        _ensure_schema(db)
        row = db.execute("SELECT * FROM character_assemblies WHERE id=?", (assembly_id,)).fetchone()
    if not row:
        raise Problem(404, tr("未找到角色动作集：{id}", id=assembly_id))
    return _row_to_dict(row)


def save_assembly(
    store: Store,
    *,
    name: str,
    rig_asset_id: str,
    clips: list[dict[str, Any]] | None = None,
    tags: list[str] | None = None,
    notes: str = "",
    assembly_id: str | None = None,
    baked_asset_id: str | None = None,
) -> dict[str, Any]:
    cleaned_name = name.strip()[:120]
    if not cleaned_name:
        raise Problem(422, tr("角色动作集的名称不能为空"))
    store.asset(rig_asset_id)  # validate rig exists
    character_set.check_clips(clips or [])
    now = time.time()
    aid = assembly_id or f"asm-{uuid.uuid4().hex[:10]}"
    spec = {
        "clips": clips or [],
        "tags": tags or [],
        "notes": notes or "",
    }
    spec_json = json.dumps(spec, ensure_ascii=False)
    with store.write() as db:
        _ensure_schema(db)
        existing = db.execute("SELECT created_at, baked_asset_id FROM character_assemblies WHERE id=?", (aid,)).fetchone()
        created_at = existing["created_at"] if existing else now
        final_baked = baked_asset_id if baked_asset_id is not None else (existing["baked_asset_id"] if existing else "")
        db.execute(
            """
            INSERT INTO character_assemblies(id, name, rig_asset_id, baked_asset_id, spec_json, created_at, updated_at)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                rig_asset_id=excluded.rig_asset_id,
                baked_asset_id=excluded.baked_asset_id,
                spec_json=excluded.spec_json,
                updated_at=excluded.updated_at
            """,
            (aid, cleaned_name, rig_asset_id, final_baked or "", spec_json, created_at, now),
        )
        row = db.execute("SELECT * FROM character_assemblies WHERE id=?", (aid,)).fetchone()
    if existing is None:
        from . import projects
        projects.record_item(store, "assembly", aid)
    return _row_to_dict(row)


def delete_assembly(store: Store, assembly_id: str) -> dict[str, Any]:
    with store.write() as db:
        _ensure_schema(db)
        cur = db.execute("DELETE FROM character_assemblies WHERE id=?", (assembly_id,))
        if cur.rowcount == 0:
            raise Problem(404, tr("未找到角色动作集：{id}", id=assembly_id))
    from . import projects
    projects.remove_item(store, "assembly", assembly_id)
    return {"ok": True, "deleted": assembly_id}


def _bake_in_use(store: Store, assembly_id: str, asset_id: str) -> bool:
    """Whether a baked character has to stay: another assembly or a scene uses it, or it stands in an engine project. The next
    bake can only take its place there while it is known."""
    if any(asset_id in (other["rigAssetId"], other["bakedAssetId"]) for other in list_assemblies(store) if other["id"] != assembly_id):
        return True
    from . import scenes
    for summary in scenes.list_scenes(store):
        actors = (scenes.get_scene(store, summary["id"]).get("scene") or {}).get("actors", [])
        if any(actor.get("assetId") == asset_id for actor in actors):
            return True
    with closing(store.connect()) as db:
        rows = db.execute("SELECT asset_id FROM publications WHERE receipt IS NOT NULL").fetchall()
    # Keys are [project, engine, asset]; rows from before projects had their own are the bare asset id.
    return any(asset_id in (json.loads(key) if key.startswith("[") else [key]) for key in (r["asset_id"] for r in rows))


def bake_assembly(
    store: Store,
    assembly_id: str,
    *,
    replace_previous_bake: bool = True,
) -> dict[str, Any]:
    """Compile a non-destructive Character Assembly (Rig + Named Clips) into ONE clean GLB!"""
    asm = get_assembly(store, assembly_id)
    prev_baked = asm.get("bakedAssetId")
    current_id = asm["rigAssetId"]
    warnings: list[str] = []
    with closing(store.connect()) as db:
        # An assembly without clips has the rig itself as its bake.
        had_one = prev_baked != current_id and db.execute("SELECT 1 FROM assets WHERE id=?", (prev_baked,)).fetchone() is not None
    replace = had_one and replace_previous_bake and not _bake_in_use(store, assembly_id, prev_baked)

    # 1) Pack all animation clips onto the rig (single or multi-clip GLB)
    clips = asm.get("clips") or []
    if clips:
        packed = motion_library.pack_clips_into_glb(
            store,
            current_id,
            clips,
            name=f"{asm['name']}_anim.glb",
            # A bake that stays is what this one is the next version of, so a delivery can take its place.
            parent_id=prev_baked if had_one and not replace else None,
        )
        current_id = packed["asset"]["id"]
        warnings = packed["warnings"]

    # Empty assembly guard: never mutate the source rig asset metadata when nothing was baked!
    if current_id == asm["rigAssetId"]:
        final_asset = store.asset(current_id)
    else:
        final_tags = list(dict.fromkeys((asm.get("tags") or []) + ["角色装配成品"]))
        final_asset = store.update_asset_meta(
            current_id,
            name=f"{asm['name']}.glb",
            category="character_anim" if clips else "rigged_char",
            tags=final_tags,
        )

    # Persist updated bakedAssetId on the assembly
    updated_asm = save_assembly(
        store,
        name=asm["name"],
        rig_asset_id=asm["rigAssetId"],
        clips=clips,
        tags=asm.get("tags"),
        notes=asm.get("notes", ""),
        assembly_id=assembly_id,
        baked_asset_id=final_asset["id"],
    )

    cleaned = 0
    if replace and prev_baked != final_asset["id"]:
        cleaned = len(store.delete_assets([prev_baked])["deleted"])
    return {"ok": True, "assembly": updated_asm, "asset": final_asset, "cleanedIntermediates": cleaned, "warnings": warnings}
