"""Non-Destructive Character Assemblies (Character Card = Rig + Named Clips + Weapon Loadout).

Eliminates the library clutter caused by saving dozens of intermediate GLB copies on every tweak:
  - One Assembly record tracks the rigged base character, all animation clips (presets or assetIds),
    and weapon socket loadouts (bone, gripPreset, weaponAssetId, offset, rotationDeg, scale).
  - `bake_assembly` compiles the entire character into ONE clean game-ready multi-clip + armed GLB
    and automatically replaces/cleans up stale previous bakes when `replacePreviousBake=True`!
"""
from __future__ import annotations

from contextlib import closing
import json
import time
import uuid
from typing import Any

from . import motion_library, motion_tools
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
        "weapons": spec.get("weapons") or [],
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
        raise Problem(404, f"未找到角色装配包：{assembly_id}")
    return _row_to_dict(row)


def save_assembly(
    store: Store,
    *,
    name: str,
    rig_asset_id: str,
    clips: list[dict[str, Any]] | None = None,
    weapons: list[dict[str, Any]] | None = None,
    tags: list[str] | None = None,
    notes: str = "",
    assembly_id: str | None = None,
    baked_asset_id: str | None = None,
) -> dict[str, Any]:
    cleaned_name = name.strip()[:120]
    if not cleaned_name:
        raise Problem(422, "角色装配包名称不能为空")
    store.asset(rig_asset_id)  # validate rig exists
    now = time.time()
    aid = assembly_id or f"asm-{uuid.uuid4().hex[:10]}"
    spec = {
        "clips": clips or [],
        "weapons": weapons or [],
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
            raise Problem(404, f"未找到角色装配包：{assembly_id}")
    from . import projects
    projects.remove_item(store, "assembly", assembly_id)
    return {"ok": True, "deleted": assembly_id}


def bake_assembly(
    store: Store,
    assembly_id: str,
    *,
    replace_previous_bake: bool = True,
) -> dict[str, Any]:
    """Compile a non-destructive Character Assembly (Rig + Named Clips + Weapons) into ONE clean GLB!"""
    asm = get_assembly(store, assembly_id)
    prev_baked = asm.get("bakedAssetId")
    current_id = asm["rigAssetId"]
    intermediate_ids: list[str] = []

    # 1) Pack all animation clips onto the rig (single or multi-clip GLB)
    clips = asm.get("clips") or []
    if clips:
        packed = motion_library.pack_clips_into_glb(
            store,
            current_id,
            clips,
            name=f"{asm['name']}_anim.glb",
        )
        current_id = packed["asset"]["id"]
        if asm.get("weapons"):
            intermediate_ids.append(current_id)

    # 2) Attach each configured weapon socket with semantic grip preset + auto finger curling
    weapons = asm.get("weapons") or []
    for idx, w in enumerate(weapons):
        attached = motion_tools.attach_weapon_to_rig(
            store,
            current_id,
            weapon_asset_id=w.get("weaponAssetId") or None,
            weapon_preset=w.get("weaponPreset") or "rune_staff",
            grip_preset=w.get("gripPreset") or "staff_vertical",
            bone_name=w.get("boneName") or "RightHand",
            offset=w.get("offset") or [0.0, 0.0, 0.0],
            rotation_deg=w.get("rotationDeg") or [0.0, 0.0, 0.0],
            scale=float(w.get("scale", 1.0)),
            grip_fingers=bool(w.get("gripFingers", True)),
            auto_palm_center=bool(w.get("autoPalmCenter", True)),
            name=f"{asm['name']}.glb" if idx == len(weapons) - 1 else f"{asm['name']}_w{idx}.glb",
        )
        current_id = attached["asset"]["id"]
        if idx < len(weapons) - 1:
            intermediate_ids.append(current_id)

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
        weapons=weapons,
        tags=asm.get("tags"),
        notes=asm.get("notes", ""),
        assembly_id=assembly_id,
        baked_asset_id=final_asset["id"],
    )

    # Reference-aware GC: NEVER delete an asset still referenced by ANY other assembly or saved scene!
    protected_ids: set[str] = {final_asset["id"], asm["rigAssetId"]}
    for other in list_assemblies(store):
        if other["id"] != assembly_id:
            if other.get("rigAssetId"):
                protected_ids.add(other["rigAssetId"])
            if other.get("bakedAssetId"):
                protected_ids.add(other["bakedAssetId"])
    try:
        from . import scenes as _scenes
        for sc_sum in _scenes.list_scenes(store):
            sc_full = _scenes.get_scene(store, sc_sum["id"])
            for actor in (sc_full.get("scene") or {}).get("actors", []):
                if actor.get("assetId"):
                    protected_ids.add(actor["assetId"])
    except Exception:
        pass

    cleanup = [i for i in intermediate_ids if i not in protected_ids]
    if replace_previous_bake and prev_baked and prev_baked not in protected_ids:
        cleanup.append(prev_baked)
    if cleanup:
        store.delete_assets(cleanup)

    return {"ok": True, "assembly": updated_asm, "asset": final_asset, "cleanedIntermediates": len(cleanup)}
